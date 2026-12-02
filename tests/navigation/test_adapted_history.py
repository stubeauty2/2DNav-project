import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from CityNav.navigation import AdaptedAgent, Agent
from experiments import adapted_history_study as study
from experiments.adapted_history_study import audit_flight, study_policies
from experiments.adapted_history_readout import adjusted_tests, independent_score, map_differences, postflight_geometry
from navcore.geometry import box_points
from navcore.io import digest, save_json
from navcore.runner import invalid_launch_result
from navcore.transport import MODEL, SEED


def camera(ident, x):
    return dict(view_id=ident, source='main', image_size=[101,101], width_m=100, height_m=100,
                pixel_to_world=[[1,0,x],[0,1,0],[0,0,1]],
                world_corners_xy_m=box_points([x,0,x+100,100]))


class AdaptedHistoryTests(unittest.TestCase):
    def test_only_delivered_reference_frame_can_be_retrieved(self):
        old, current = camera('old',0), camera('new',150)
        reference = dict(id='library',name='Smith Library',xy_m=[20,20],bbox_xy_m=[15,15,25,25])
        agent = Agent.__new__(Agent)
        agent.episode = dict(agent_input=dict(instruction_raw='Turn near Smith Library.', named_landmarks=[reference]))
        agent.events = []
        agent.position = [200,50]
        agent.memory = dict(visits=[dict(view_id='old',xy_m=[50,50]),dict(view_id='new',xy_m=agent.position)])
        agent.env = SimpleNamespace(views={'old':old,'new':current})
        agent.allowed = set()
        self.assertIsNone(agent.reference_frame(current,[current]))
        agent.allowed.add('old')
        view, note = agent.reference_frame(current,[current])
        self.assertIs(view,old)
        self.assertEqual(note['displacement_from_prior_xy_m'],[150,0])
        self.assertIsNone(agent.reference_frame(current,[current,old]))
        self.assertIsNone(agent.reference_frame(camera('same',0),[current]))

    def test_unseen_reference_probe_requires_prior_objection_and_is_an_explore_action(self):
        agent = Agent.__new__(Agent)
        agent.round, agent.events = 2,[]
        agent.event = lambda kind,**fields: agent.events.append(dict(kind=kind,round=agent.round,**fields))
        ref = dict(id='st',name='Green Street',xy_m=[120,25],bbox_xy_m=[110,0,130,50])
        probe = dict(xy_m=[120,25],turn_deg=90,step_scale=1.2,unobserved_component_area_m2=1000)
        ctx = dict(instruction_raw='Follow Green Street.', named_landmarks=[ref],
                   navigation=dict(landmarks=[dict(landmark_id='st',unobserved_extent_probes=[probe])]))
        with patch('navcore.history.review_visits',return_value=[]):
            agent.add_reference_probe(ctx,camera('main',0))
            self.assertNotIn('reference_recovery',ctx)
        with patch('navcore.history.review_visits',return_value=[dict(round=1,verdict='reject')]):
            agent.add_reference_probe(ctx,camera('main',0))
            action = ctx['reference_recovery']['optional_action']
            self.assertEqual(Agent.validate_action(action)['action'],'explore')
            agent.add_reference_probe(ctx,camera('main',0))
            self.assertEqual(len(agent.events),1)

    def test_review_fold_keeps_verdict_and_original_box_and_is_opt_in(self):
        action = dict(action='review',verdict='confirm',view_id='crop',bbox=[1,2,7,8],reason='Match',support='Red roof')
        parsed = AdaptedAgent.validate_action(action,review=True)
        self.assertEqual((parsed['verdict'],parsed['bbox']),('confirm',action['bbox']))
        self.assertIn('Red roof',parsed['reason'])
        with self.assertRaises(ValueError):
            Agent.validate_action(action,review=True)

    def test_history_tiers_are_nested_for_every_dataset(self):
        for ds,policies in study_policies().items():
            with self.subTest(ds=ds):
                last = set()
                self.assertEqual(policies['off'],'off')
                for arm in ('retrieval','correction','viewpoint','registration'):
                    current = set(policies[arm].split('+'))
                    self.assertLess(last,current)
                    last = current

    def test_public_start_outside_the_raster_retains_the_episode_without_a_submission(self):
        episode = dict(episode_id='city-test',agent_input=dict(initial_pose=dict(xy_m=[50,-.15])))
        env = Mock()
        self.assertIsNone(invalid_launch_result(episode,env))
        env.check_position.side_effect = ValueError('outside map')
        result = invalid_launch_result(episode,env)
        self.assertEqual((result['episode_id'],result['stage'],result['model_requests']),
                         ('city-test','public_launch_outside_raster',0))
        self.assertIsNone(result['final'])

    def test_remote_denial_needs_an_independent_post_and_cannot_supply_model_text(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            answer = dict(status=200,text='init')
            save_json(folder/'initialization/stage-0.json',answer)
            common = dict(seed=SEED,temperature=0,top_k=1,model=MODEL,attempt=1)
            init = dict(common,id='a',phase='initialization',index=0,http=200,request_sha256='first',
                        response_sha256=digest(answer),text_sha256='init-text')
            denied = dict(common,id='b',phase='navigation',index=1,http=400,request_sha256='second')
            (folder/'wire.jsonl').write_text('\n'.join(json.dumps(w) for w in (init,denied)),encoding='utf8')
            p = folder/'navigation/requests/000.json'
            save_json(p,dict(model=MODEL,status='api_error',error='RuntimeError'))
            result = dict(model_requests=1,termination='interface_error',tool_calls=[],
                          tool_capabilities=dict(sam3='available',dino='available',locate_anything='unavailable'))
            receipt = audit_flight(folder,result)
            self.assertEqual((receipt['nav'],receipt['navigation_http_400'],receipt['replayed']),(0,1,0))
            save_json(p,dict(model=MODEL,status='ok',response=answer))
            with self.assertRaises(AssertionError):
                audit_flight(folder,result)

    def test_readout_uses_strict_iou_submitted_city_center_and_confirmed_satnav_stop(self):
        camera_view = camera('main',0)
        trace = dict(final=dict(view_id='main',bbox=[0,0,100,100],center_xy_m=[5,5]),
                     views=[camera_view],trajectory=[dict(xy_m=[100,100])],termination='confirmed_final')
        self.assertEqual(independent_score('AVDN',trace,[(0,0),(25,0),(25,10),(0,10)]),(.4,False))
        self.assertEqual(independent_score('CityNav',trace,[25,5]),(20,True))
        self.assertEqual(independent_score('SatNav',trace,[130,100]),(30,True))
        trace['termination'] = 'give_up'
        self.assertEqual(independent_score('SatNav',trace,[130,100]),(30,False))

    def test_map_weighting_preserves_paired_ids_and_shows_single_map_sensitivity(self):
        rows = [dict(map='large',off=False,full=True),dict(map='large',off=True,full=True),
                dict(map='small',off=True,full=False)]
        effect = map_differences(rows,'off','full')
        self.assertEqual(effect['equal_map_mean_delta_pp'],-25)
        self.assertEqual(effect['leave_one_map_out_delta_pp'],{'large':-100,'small':50})
        self.assertEqual((effect['maps_up'],effect['maps_down'],effect['maps_tied']),(1,1,0))

    def test_holm_adjustment_keeps_primary_and_adjacent_tests_in_separate_families(self):
        data = {}
        for dataset,p in [('a',.60),('b',.01),('c',.014)]:
            data[dataset] = dict(comparisons=[
                dict(before='off',after='full',exact_mcnemar_p=p,delta_pp=1.),
                dict(before='off',after='retrieval',exact_mcnemar_p=.5,delta_pp=-1.)])
        families = adjusted_tests(data,['off','full'])
        self.assertEqual([r['holm_p'] for r in families['full_vs_off']],[.60,.03,.03])
        self.assertEqual([r['holm_p'] for r in families['adjacent']],[1.,1.,1.])

    def test_postflight_geometry_distinguishes_transit_and_an_unconfirmed_proposal_from_success(self):
        view = camera('main',0)
        trace = dict(views=[view],trajectory=[dict(xy_m=[10,10]),dict(xy_m=[90,90])],termination='give_up',
                     events=[dict(kind='candidate',target='final',candidate=dict(center_xy_m=[15,15]))])
        sat = postflight_geometry('SatNav',trace,[10,10],False)
        self.assertEqual((sat['ever_within_30m'],sat['ended_within_30m'],sat['entered_then_ended_outside_30m']),(1,0,1))
        city = postflight_geometry('CityNav',trace,[10,10],False)
        self.assertEqual((city['any_main_covers_target_center'],city['proposal_met_metric_but_final_failed'],
                          city['covered_and_successful']),(1,1,0))

    def test_interrupted_receipt_is_pending_until_a_new_attempt_replaces_it(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            job = ('formal','CityNav','sample','off')
            rel = 'formal/off/CityNav/sample'
            excluded = {rel:'run-original'}
            receipt = root/rel/'accepted.json'
            self.assertTrue(study.pending_flight(root,job,excluded))
            save_json(receipt,dict(directory='run-original'))
            self.assertTrue(study.pending_flight(root,job,excluded))
            self.assertFalse(study.pending_flight(root,job,{}))
            save_json(receipt,dict(directory='run-fresh'))
            self.assertFalse(study.pending_flight(root,job,excluded))

    def test_recovery_launch_skips_outage_result_and_reuses_only_its_own_completed_retry(self):
        from navcore.io import load_json
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            job = ('formal','CityNav','sample','off')
            rel = 'formal/off/CityNav/sample'
            base = root/rel
            raw = dict(instruction='synthetic test')
            save_json(root/'raw/CityNav/sample.json',raw)
            save_json(base/'run-original/result.json',dict(original=True))
            old = dict(directory='run-original')
            save_json(base/'accepted.json',old)

            def fresh(ds,ident,public,folder,datasets,training,key,**options):
                self.assertEqual((ds,ident,public,options),('CityNav','sample',raw,dict(history='off',adapted=True)))
                answer = dict(status=200,text='synthetic fixture')
                save_json(folder/'initialization/stages-0.json',answer)
                wire = dict(id='independent-test-call',phase='initialization',model=MODEL,http=200,attempt=1,index=0,
                            seed=SEED,temperature=0,top_k=1,request_sha256='test-input',response_sha256=digest(answer),text_sha256='test-output')
                (folder/'wire.jsonl').write_text(json.dumps(wire)+'\n',encoding='utf8')
                result = dict(episode_id=ident,model_requests=0,termination='initialization_failure')
                save_json(folder/'result.json',result)
                return result

            run = Mock(side_effect=fresh)
            settings = dict(policies={'CityNav':{'off':'off'}},datasets=str(root))
            state = patch.dict(study.__dict__,dict(study=root,flight_plan=settings,excluded_attempts={rel:'run-original'},
                                                   current_folder=None))
            runtime = patch.dict(study.baseline.__dict__,dict(public_hashes={'CityNav':{'sample':digest(raw)}},
                                                              training={},run_baseline=run))
            with state,runtime,patch.dict(os.environ,{'DASHSCOPE_API_KEY':'test-only'}):
                study.flight(job)
                first = load_json(base/'accepted.json')
                self.assertNotEqual(first['directory'],'run-original')
                study.flight(job)
                save_json(base/'accepted.json',old)
                study.flight(job)
                self.assertEqual(load_json(base/'accepted.json'),first)
            self.assertEqual(run.call_count,1)
            self.assertEqual(load_json(base/'run-original/result.json'),dict(original=True))

    def test_one_account_denial_stops_later_posts_but_content_denial_keeps_its_native_status(self):
        import requests
        from navcore.transport import DEFAULT_URL
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root/'run-local'
            folder.mkdir()
            save_json(root/'protocol.json',{})
            responses = [Mock(status_code=200),Mock(status_code=400),Mock(status_code=400)]
            responses[1].json.return_value = {'code':'DataInspectionFailed'}
            responses[2].json.return_value = {'error':{'code':'Arrearage'}}
            transport = patch.object(requests.Session,'send',side_effect=responses)
            state = patch.dict(study.__dict__,dict(current_folder=None,study=None,flight_plan={},excluded_attempts={}))
            with state,patch.object(study,'verify_driver'),patch.object(study.baseline,'initialize_worker'),transport as sent:
                study.worker(root)
                study.current_folder = folder
                session = requests.Session()
                prepared = SimpleNamespace(url=DEFAULT_URL)
                self.assertIs(session.send(prepared),responses[0])
                self.assertEqual(session.send(prepared).status_code,400)
                self.assertFalse(study.account_blocked(root))
                self.assertEqual(session.send(prepared).status_code,400)
                self.assertTrue(study.account_blocked(root))
                with self.assertRaisesRegex(RuntimeError,'Provider account unavailable'):
                    session.send(prepared)
                self.assertEqual(sent.call_count,3)
                with self.assertRaisesRegex(RuntimeError,'Provider account unavailable'):
                    study.audit_flight(folder,{})
                restored = root/'service-incident/account-restored.json'
                save_json(restored,dict(probe='healthy-test'))
                stamp = (root/'service-incident/account-blocked.json').stat().st_mtime_ns+1_000_000_000
                os.utime(restored,ns=(stamp,stamp))
                self.assertFalse(study.account_blocked(root))
