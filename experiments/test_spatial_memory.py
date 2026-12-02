import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image
from shapely.geometry import box

from navcore.history_registration import distinct_winner, read_vote, visual_descriptions
from navcore.history import history_policy, passage_in_first_instruction, uses_sector_plan
from navcore.history_route_map import LandmarkMemory
from navcore.history_search import SearchHistory
from navcore.history_course import CourseProbe, directional_view, resume_abandoned
from navcore.geometry import rect_corners
from navcore.history_search import context_window
from experiments import history_cohort
from experiments.history_cohort import validation_quotas
from SatNav.sector_search import angle_likelihood, infer
from SatNav.navigation import PriorSearchAgent
from SatNav.sector_search import calibrated_center, retained_camera


class SpatialMemoryTests(unittest.TestCase):
    def test_nonturning_terminal_sector_must_match_public_stopping_clause(self):
        leg = dict(landmark='container', distance_m=None, arrival_region=None,
                   turn_direction=None, turn_deg=None, align_region='middle_right')
        raw = json.dumps([leg])
        text = 'Turn left. Proceed until the container aligns at the middle-right, then cease movement.'
        plan, note = history_cohort.recovered_statistical_plan(raw,text)
        self.assertEqual(plan['legs'],[dict(leg,arrival_region='middle_right',align_region=None)])
        self.assertEqual(note['terminal_region'],'middle_right')
        for mismatch in ['Stop at middle-left.', 'Turn right to middle-right and stop.', 'Continue forward.']:
            with self.assertRaises(ValueError):
                history_cohort.recovered_statistical_plan(raw,mismatch)

    def test_course_view_requires_new_ground_in_the_forward_sector(self):
        main = dict(view_id='original', width_m=100., height_m=100.,
                    world_corners_xy_m=rect_corners([0,0],0,100,100))
        matrix = [[1,0,250],[0,-1,250],[0,0,1]]
        agent = SimpleNamespace(position=[0.,0.], heading=120., allowed={'original'},
            memory={'visits':[main]}, env=SimpleNamespace(spec={'world_to_raster':matrix, 'image_size':[501,501]},
                                                       check_position=lambda xy: xy))
        pick = directional_view(agent,main,agent.position,0)
        self.assertGreater(pick['xy'][1],0)
        self.assertGreaterEqual(pick['sector_fraction'],.12)
        self.assertAlmostEqual((agent.heading+pick['turn'])%360,pick['heading'])
        agent.memory['visits'] = [dict(view_id='previous',world_corners_xy_m=rect_corners([0,0],0,360,360))]
        agent.allowed.add('previous')
        self.assertIsNone(directional_view(agent,main,agent.position,0))

    def test_course_probe_retains_the_native_proposal_for_two_view_comparison(self):
        main = dict(view_id='start',image_size=[101,101],pixel_to_world=[[1,0,-50],[0,-1,50],[0,0,1]],
                    width_m=100.,height_m=100.,world_corners_xy_m=rect_corners([0,0],0,100,100))
        source = dict(action='locate',target='final',bbox=[440,700,530,790],view_id='start',reason='Observed roof')
        answer = dict(status='ok',response={'text':json.dumps(source)})
        short = dict(status='ok',response={'text':'{"action":"give_up","reason":"No alternative"}'})
        records, comparisons = [], []
        agent = SimpleNamespace(position=[0.,0.],heading=0.,round=0,trajectory=[{'xy_m':[0.,0.]}],
            episode={'agent_input':{'initial_pose':{'xy_m':[0,0],'heading_deg':0.},
                                    'turns':[{'role':'INS','text':"Go towards twelve o'clock."}]}},
            main_parent=lambda v:v,parse_action=json.loads,validate_action=lambda a:a,
            event=lambda kind,**kw:records.append((kind,kw)),allowed={'start'},memory={'visits':[]})
        agent.env = SimpleNamespace(view=lambda name,allowed:main, check_position=lambda xy:xy,
            spec={'world_to_raster':[[1,0,250],[0,-1,250],[0,0,1]],'image_size':[501,501]},
            locate=lambda view,bbox:{'polygon_xy_m':[[0,-20],[5,-20],[5,-25],[0,-25]]})
        controller = SimpleNamespace(cursor=3,max_requests=48,successful_views={'start'},request=lambda c,v:answer)
        raw = SimpleNamespace(request=lambda c,v:comparisons.append([s['view_id'] for s in v]) or short)
        probe = CourseProbe(agent,controller,raw)
        context = {'mode':'decision','rounds_remaining':10}
        first = probe.request(context,[main])
        self.assertTrue(probe.consume_move(json.loads(first['response']['text'])))
        self.assertEqual(records[0][0],'history_course_probe')
        agent.position = records[0][1]['scheduled_xy_m']
        agent.round = 1
        second = probe.request(context,[dict(main,view_id='new')])
        self.assertEqual(comparisons,[['new','start']])
        self.assertEqual(json.loads(second['response']['text']),source)

    def test_branch_resumption_uses_spare_rounds_after_unconfirmed_give_up(self):
        a = SimpleNamespace(termination='give_up',final=None,current_main={},round=2,max_rounds=5,
                            model=SimpleNamespace(cursor=20,max_requests=23),position=[0.,0.])
        calls = []
        a.event = lambda kind, **data: calls.append((kind,a.round,data['prior_request_count']))
        a.move = lambda xy, heading, source: calls.append((source,a.round,xy))
        def normal_rounds(first):
            calls.append(('observe',first))
            a.round = first
            a.termination = 'give_up'
        a.run_remaining_rounds = normal_rounds
        choice = 'ray',dict(xy=[10,20],heading=90.,new_fraction=.2)
        with patch('navcore.history_course.resume_camera', return_value=choice) as planner:
            a.final = {'candidate':1}
            resume_abandoned(a)
            a.final = None
            a.termination = 'step_limit'
            resume_abandoned(a)
            a.termination = 'give_up'
            a.model.max_requests = 21
            resume_abandoned(a)
            planner.assert_not_called()
            a.model.max_requests = 23
            resume_abandoned(a)
            planner.assert_called_once()
        self.assertEqual(calls,[('history_branch_resume',3,20),('explore_history_resume',3,[10,20]),('observe',4)])

    def test_frontier_releases_only_a_reviewed_repeated_region(self):
        main = dict(view_id='native', world_corners_xy_m=[[0,0],[1,0],[1,1],[0,1]])
        a = SimpleNamespace(round=3,events=[])
        a.event = lambda kind, **kw: a.events.append(dict(kind=kind,round=a.round,**kw))
        history = SearchHistory(a,None,None,{'reviewed_frontier'})
        region = box(10,10,20,20)
        self.assertTrue(history.needs_frontier_review(main,region,[]))
        a.event('review_result')
        visit = dict(round=3,index=1,verdict='reject',polygon=region)
        a.round = 4
        self.assertFalse(history.needs_frontier_review(main,region,[visit]))
        self.assertEqual(a.events[-1]['review'],1)
        a.event('tool',input={'tool':'zoom'})
        self.assertTrue(history.needs_frontier_review(main,region,[visit]))
        self.assertTrue(history.needs_frontier_review(main,box(30,30,40,40),[visit]))

    def test_retained_scan_improves_both_masses_within_one_reachable_step(self):
        spec = dict(main_width_m=100,main_height_m=100,image_size=[1000,1000],world_to_raster=np.eye(3))
        cameras = [([200,200],0,100,100),([250,200],0,100,100)]
        def choose(alt):
            return retained_camera([250,200],[250,250],[200,200],alt,0,cameras,spec)
        choice = choose([200,100])
        self.assertGreaterEqual(min(choice['relative_mass']),1.)
        self.assertGreater(choice['combined_gain'],1.15)
        self.assertLessEqual(np.linalg.norm(np.subtract(choice['selected_xy_m'],[250,200])),70.00001)
        self.assertIsNone(choose([220,200]))

    def test_retained_scan_reserves_the_first_native_slot(self):
        a=PriorSearchAgent.__new__(PriorSearchAgent)
        a.prior_area_reached=True
        a.search_prior=dict(search_center_xy_m=[0.,0.],estimated_final_heading_deg=0.)
        a.history_motion=None
        a.prior_scan_index=0
        a.env=SimpleNamespace(spec={'main_height_m':100.})
        a.position=[0.,0.]
        a.heading=0.
        a.event=lambda *args,**kwargs:None
        scan=SimpleNamespace(retain_first=True, exploration_only=True, after_first_scan=lambda *args:None)
        a.sector_scan=scan
        with patch('AVDN.navigation.Agent.move') as move, patch.object(scan,'after_first_scan',
                                                                     return_value=[50.,-40.]) as choose:
            a.advance_search('explore_offset')
            self.assertEqual(move.call_args.args[1],[50.,0.])
            self.assertEqual(a.prior_scan_index,1)
            choose.assert_not_called()
            a.position=[50.,0.]
            a.advance_search('explore_offset')
            choose.assert_called_once_with([0.,0.],[50.,0.],[50.,50.],'explore_offset')
            self.assertEqual(a.prior_scan_index,1)
            self.assertEqual(move.call_args.args[1],[50.,-40.])

    def test_route_search_uses_visible_endpoint_or_executed_ray_prefix(self):
        memory = LandmarkMemory.__new__(LandmarkMemory)
        native = SimpleNamespace()
        native.check_point = lambda view, uv: None if uv == [500.,500.] else self.fail('Wrong projection')
        memory.agent = SimpleNamespace(language_route={'endpoint_xy_m':[50.,50.]}, env=native)
        view = dict(image_size=[101,101],pixel_to_world=np.eye(3))
        self.assertTrue(memory.route_search_visible(view))
        with patch.object(native, 'check_point', side_effect=ValueError('Outside the valid pixels')):
            self.assertFalse(memory.route_search_visible(view))
        memory.agent.language_route = None
        memory.agent.ray_ready = False
        self.assertFalse(memory.route_search_visible(view))
        memory.agent.ray_ready = True
        self.assertTrue(memory.route_search_visible(view))

    def test_balanced_validation_fills_an_exhausted_stratum(self):
        groups = {(s,k):set(range(64)) for s in ('val_seen','val_unseen') for k in range(4)}
        groups['val_seen',3] = set()
        quotas = validation_quotas(groups,set(),96)
        self.assertEqual(quotas['val_seen',3],0)
        self.assertEqual(sum(quotas['val_seen',k] for k in range(4)),48)
        self.assertTrue(all(quotas['val_seen',k]+quotas['val_unseen',k] == 24 for k in range(4)))

    def test_numeric_ray_preparation_does_not_require_a_statistical_plan(self):
        public = dict(instruction_raw='Turn right 60 degrees and continue to the roof.',
                      initial_pose=dict(heading_deg=0))
        ray = dict(anchor_xy_m=[0, 220], heading_deg=60)
        row = dict(scene_id='example',start_position=[0,0])
        with patch.object(history_cohort.satnav, 'public_input', return_value=public), \
             patch.object(history_cohort.satnav, 'raster_spec', return_value={}), \
             patch.object(history_cohort, 'initialized', return_value=({},{})) as parsed, \
             patch.object(history_cohort, 'numeric_route', return_value=None), \
             patch.object(history_cohort, 'final_ray', return_value=ray):
            _, options = history_cohort.sat_input(Path('example'), 'episode', row, None, {})
        self.assertEqual(options['ray'],ray)
        self.assertIsNone(options['prior'])
        parsed.assert_called_once()

    def test_center_alignment_preserves_only_supplied_motion_for_a_statistical_prior(self):
        leg = dict(landmark='roof', distance_m=60, arrival_region='upper_middle',
                   turn_direction='right', turn_deg=None, align_region='middle_center')
        end = dict(landmark='court', distance_m=None, arrival_region='lower_right',
                   turn_direction=None, turn_deg=None, align_region=None)
        plan, diagnostics = history_cohort.recovered_statistical_plan(json.dumps([leg, end]))
        self.assertEqual(diagnostics['legs'], [0])
        self.assertEqual(plan['legs'][0], dict(leg, align_region=None, arrival_region='upper_center'))
        self.assertEqual(plan['legs'][1], end)
        with self.assertRaises(ValueError):
            history_cohort.recovered_statistical_plan(json.dumps([dict(leg, turn_direction=None), end]))
        with self.assertRaises(ValueError):
            history_cohort.recovered_statistical_plan(json.dumps([end, leg]))
        with TemporaryDirectory() as folder:
            path = Path(folder)/'plan'
            messages = [dict(role='user',content='Turn right at the roof and continue to the court.')]
            response = dict(status=200, text=json.dumps([leg,end]))
            with patch.object(history_cohort,'call_model',return_value=response) as model:
                self.assertEqual(history_cohort.initialized_statistical_plan(path,messages,None),plan)
                self.assertEqual(model.call_count,3)
            with patch.object(history_cohort,'call_model',side_effect=AssertionError('Unexpected network call')):
                self.assertEqual(history_cohort.initialized_statistical_plan(path,messages,None,cached_only=True),plan)

    def test_directed_candidate_override_needs_an_intervening_passage(self):
        def stated(text, later=''):
            return passage_in_first_instruction([dict(role='INS',text=text),dict(role='INS',text=later)])
        self.assertTrue(stated('Fly over two planes. The third plane is the destination.'))
        self.assertTrue(stated('After passing the road, look for the white roof.'))
        self.assertFalse(stated('Head to the rectangular building at one o\'clock.', 'Cross the street now.'))
        self.assertFalse(stated('Do not cross the road to the destination.'))
        self.assertFalse(stated('Should I cross the road to find the destination?'))

    def test_context_window_keeps_candidate_and_neighbors_in_observed_pixels(self):
        with TemporaryDirectory() as tmp:
            mask = Path(tmp) / 'valid.png'
            Image.new('L', (201, 201), 255).save(mask)
            source = dict(image_size=[201,201], pixel_to_world=np.eye(3), valid_mask_path=mask)
            detail = dict(world_corners_xy_m=list(box(80,82,120,118).exterior.coords)[:4])
            region = box(90,90,110,110)
            result = context_window(source, region, detail, [('neighbor',box(120,80,136,99))])
            x,y,right,bottom = result['crop_pixels']
            self.assertEqual(result['references'], ['neighbor'])
            center = np.asarray(result['candidate_box'])*(right-x-1)/1000 + [x,y,x,y]
            np.testing.assert_allclose(center, region.bounds, atol=.03)
            self.assertLess(right-x, 201)
            self.assertGreaterEqual(bottom, 110)
            Image.new('L', (201,201), 0).save(mask)
            self.assertIsNone(context_window(source,region,detail,[]))
            self.assertIsNone(context_window(source,box(-2,80,10,100),detail,[]))

    def test_landmark_feedback_waits_for_experienced_displacement(self):
        a = SimpleNamespace(allowed=set(), memory={'visits':[dict(view_id='old',xy_m=[0.,0.])]},
                            position=[20.,0.], events=[])
        memory = LandmarkMemory.__new__(LandmarkMemory)
        memory.agent = a
        self.assertFalse(memory.history_available(dict(height_m=100.)))
        a.allowed.add('old')
        self.assertTrue(memory.history_available(dict(height_m=100.)))
        a.position=[0.,0.]
        self.assertFalse(memory.history_available(dict(height_m=100.)))
        self.assertEqual(history_policy('context_recall+transition_retrieval'), 'transition_retrieval+context_recall')
        with self.assertRaises(ValueError):
            history_policy('context_recall+recall')

    def test_camera_rotation_sign_and_reflection(self):
        angles, right = angle_likelihood('lower_center', 'middle_right', 1, 100., 100.)
        _, left = angle_likelihood('lower_center', 'middle_left', -1, 100., 100.)
        self.assertEqual(angles[np.argmax(right)], 90.)
        np.testing.assert_allclose(right, left, atol=1e-10)
        _, rectangular = angle_likelihood('lower_center', 'middle_right', 1, 160., 80.)
        self.assertLess(rectangular.max(), right.max())

    def test_lacking_or_inconsistent_public_constraints_preserves_native_prior(self):
        leg = dict(distance_m=100., turn_direction='right', turn_deg=None,
                   arrival_region='lower_center', align_region='middle_right')
        end = dict(distance_m=180., turn_direction=None, turn_deg=None, arrival_region=None, align_region=None)
        origin = dict(xy_m=[0., 0.], heading_deg=0.)
        prior = dict(imputed=[dict(leg=0,field='turn_deg',value=90.)],
                     search_center_xy_m=[180.,100.], estimated_final_heading_deg=90.)
        self.assertIsNotNone(infer([leg,end],prior,origin,100.,100.))
        self.assertIsNone(infer([dict(leg,align_region=None),end],prior,origin,100.,100.))
        self.assertIsNone(infer([leg,end],dict(prior,search_center_xy_m=[0,0]),origin,100.,100.))

    def test_competing_instances_require_a_distinct_supported_alternative(self):
        def row(ident, appearance):
            return dict(id=ident, identity='supports', appearance=appearance, relation='supports', reason='RGB')
        panels = [dict(id='C1'),dict(id='C2')]
        def choice(a,b):
            return distinct_winner(dict(assessments=[row('C1',a),row('C2',b)],discovery=None),panels,'C1')
        self.assertIsNone(choice('supports','supports'))
        self.assertIsNone(choice('supports','contradicts'))
        self.assertEqual(choice('contradicts','supports'), 'C2')
        self.assertIsNone(distinct_winner({},panels,'C1'))

    def test_free_text_visual_evidence_and_abstentions(self):
        panels = [dict(id='C1'),dict(id='C2')]
        observation = dict(id='C1', identity='a building', appearance='red roof', reason='Two wings.')
        report = dict(assessments=[observation,dict(observation,id='C2')])
        self.assertEqual(visual_descriptions(report,panels)['C1']['appearance'],'red roof')
        self.assertIsNone(visual_descriptions(dict(assessments=[observation,observation]),panels))
        def vote(raw):
            return read_vote(dict(status='ok',response=dict(text=raw)),panels)
        self.assertIsNone(vote('{"selected_id":"C3","reason":"Unknown box"}'))
        self.assertIsNone(vote('{"selected_id":{},"reason":"Malformed"}'))
        self.assertEqual(vote('{"selected_id":null,"reason":"Same appearance"}')['selected_id'],None)
        self.assertEqual(vote('{"selected_id":"C2","reason":"Unique roof shape"}')['selected_id'],'C2')

    def test_calibration_keeps_explicit_turns_and_reserved_scan_slot(self):
        def leg(d, direction=None, before=None, after=None):
            return dict(landmark='house',distance_m=d,arrival_region=before,align_region=after,
                        turn_direction=direction,turn_deg=None)
        origin=dict(xy_m=[0.,0.],heading_deg=0.)
        plan=dict(legs=[leg(100.,'left','lower_center','middle_left'),leg(100.)],unsupported_reason=None)
        prior=dict(imputed=[dict(leg=0,field='turn_deg',value=120.)],
                   search_center_xy_m=[-86.602540378,50.], estimated_final_heading_deg=240.)
        np.testing.assert_allclose(calibrated_center(plan,prior,origin),[-100.,100.],atol=1e-5)
        plan['legs'][0]['turn_deg']=120.
        self.assertIsNone(calibrated_center(plan,dict(prior,imputed=[]),origin))
        a=PriorSearchAgent.__new__(PriorSearchAgent)
        a.prior_area_reached=True
        a.search_prior=dict(search_center_xy_m=[0.,0.],estimated_final_heading_deg=0.)
        a.sector_scan=SimpleNamespace(after_center=lambda *_:[0.,-50.])
        a.history_motion=None
        a.prior_scan_index=0
        a.env=SimpleNamespace(spec={'main_height_m':100.})
        a.position=[0.,0.]
        a.heading=0.
        a.event=lambda *args,**kwargs:None
        with patch('AVDN.navigation.Agent.move') as move:
            a.advance_search('explore_offset')
            self.assertEqual(move.call_args.args[1],[0.,-50.])
            self.assertEqual(a.prior_scan_index,0)
            a.sector_scan.exploration_only=True
            a.advance_search('prior_review_recovery')
            np.testing.assert_allclose(move.call_args.args[1],[50.,0.])
            self.assertEqual(a.prior_scan_index,1)

    def test_integrated_correction_selects_a_single_motion_policy(self):
        self.assertTrue(uses_sector_plan('transition_retrieval+action_conditioned_correction'))
        self.assertTrue(uses_sector_plan('witness_retrieval+coverage_correction+recall'))
        self.assertFalse(uses_sector_plan('transition_retrieval+motion_correction'))
        self.assertEqual(history_policy('coverage_correction+witness_retrieval'),
                         'witness_retrieval+coverage_correction')
        for option in ('coverage_correction+motion_correction','coverage_correction+sector_text_scan'):
            with self.assertRaises(ValueError):
                history_policy(option)


if __name__ == '__main__':
    unittest.main()
