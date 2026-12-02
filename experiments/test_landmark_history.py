import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image
from shapely.geometry import box

from AVDN.navigation import Agent
from navcore.views import Environment
from experiments.history_conditional_replay import common_prefix
from experiments.test_history_components import Decisions, episode
from navcore.grounding import SAM3
from navcore.history import enable_history, history_policy
from navcore.history_route_map import Cue, Hit, align_observations, corroborated_hits, noun, route_cues, source_constraint
from navcore.target_evidence import observations


def hit(stage, visit, x, object_x, confidence):
    return Hit(stage, visit, {}, (x, visit), (x, 0), box(object_x, 0, object_x + 2, 2), confidence)


class Landmarks(unittest.TestCase):
    def test_forward_observation_can_return_the_earlier_proposal_for_native_review(self):
        class Compare(Decisions):
            def request(self, context, views):
                result = super().request(context, views)
                if context['mode'] == 'review':
                    action = dict(action='review',verdict='confirm',view_id=views[0]['view_id'],
                                  bbox=[400,400,600,600],reason='The earlier roof matches the instruction.')
                elif any('forward_comparison' in f for f in context.get('feedback',[])):
                    self.compared = [v['view_id'] for v in views]
                    action = dict(action='give_up',reason='No preferable candidate in the new view.')
                else:
                    return result
                return dict(result,response={'text':json.dumps(action)})
        with tempfile.TemporaryDirectory() as tmp:
            model = Compare()
            agent, _ = episode(Path(tmp),'lookahead_frontier','After crossing the street find the roof',model=model)
            self.assertEqual(agent.termination,'confirmed_final')
            self.assertEqual(agent.final['view_id'],'r00-main')
            self.assertEqual(model.compared, ['r01-main','r00-main'])
            self.assertEqual(agent.trajectory[-1]['source'],'history_forward_probe')
            self.assertEqual(agent.trajectory[-1]['xy_m'], [200.,240.])
            self.assertEqual(sum(e['kind']=='history_forward_probe' for e in agent.events),1)
            self.assertTrue(any(e['kind']=='review_result' for e in agent.events))
        with self.assertRaises(ValueError):
            history_policy('frontier+lookahead_frontier')
        with tempfile.TemporaryDirectory() as tmp, patch.object(Agent,'language_route',{'explicit':True},create=True):
            agent, _ = episode(Path(tmp),'lookahead_frontier','Turn and find the roof',model=Compare())
            self.assertEqual(agent.termination,'confirmed_final')
            self.assertFalse(any(e['kind']=='history_forward_probe' for e in agent.events))
        with (tempfile.TemporaryDirectory() as tmp, patch.object(Agent,'search_prior',{'uncertain':True},create=True),
              patch.object(Agent,'prior_area_reached',False,create=True)):
            agent, _ = episode(Path(tmp),'lookahead_frontier','Turn and find the roof',model=Compare())
            self.assertFalse(any(e['kind']=='history_forward_probe' for e in agent.events))

    def test_comparison_rejects_resampling_before_first_input_change(self):
        with tempfile.TemporaryDirectory() as directory:
            left, right = (Path(directory) / name for name in ('left', 'right'))
            record = dict(context={'mode':'decision'}, assets=[], model='fixed', response={'text':'turn'})
            for folder in (left, right):
                (folder / 'requests').mkdir(parents=True)
                (folder / 'requests/000.json').write_text(json.dumps(record))
            self.assertEqual(common_prefix(left, right), 'identical_model_transcript')
            path = right / 'requests/000.json'
            path.write_text(json.dumps(dict(record, response={'text':'stop'})))
            with self.assertRaisesRegex(ValueError, 'Unpaired model answer'):
                common_prefix(left, right)
            path.write_text(json.dumps(dict(record, context={'mode':'review'}, response={'text':'stop'})))
            self.assertEqual(common_prefix(left, right), 'divergent_input')

    def test_source_constraint_requires_distinct_public_evidence(self):
        pool = Cue('blue pool', 'route', 'initialization', 'Proceed until the blue pool.', True)
        bridge = Cue('bridge', 'route', 'initialization', 'Cross the bridge.', True)
        def use(cues, text):
            return source_constraint(cues, [dict(role='INS', text=text)])
        self.assertFalse(use([pool, bridge], 'Move forward past the blue pool.'))
        self.assertTrue(use([pool, bridge], 'Move past the blue pool, then cross the bridge.'))
        self.assertTrue(use([pool], 'Turn as the blue pool moves from top-left to lower-center.'))
        self.assertFalse(use([pool], 'The blue pool appears top-left, then upper left.'))
        self.assertFalse(use([pool], 'Pass the blue pool. At the red building, turn from lower left to upper left.'))
        self.assertFalse(use([Cue('bus', 'pilot_report','t1','I see no bus.',True)], ''))
        self.assertTrue(use([Cue('bus', 'pilot_report','t1','I see a bus.',True)], ''))
        self.assertTrue(use([Cue('road', 'near_goal','final description','beside the road',False)], ''))

    def test_cues_preserve_report_provenance_and_exclude_questions_and_target(self):
        turns = [dict(role='INS', turn_id='t0', text='Continue past the bridge.'),
                 dict(role='QUE', turn_id='t1', text='I see a blue bus. Can I see the fountain?'),
                 dict(role='QUE', turn_id='t2', text='I cannot see the helipad. Am I near a field?')]
        init = dict(final_target='red roof beside the lake', auxiliary=['red roof'])
        self.assertEqual([(c.query, c.role, c.source) for c in route_cues(init, turns)],
                         [('bridge', 'route', 't0'), ('blue bus', 'pilot_report', 't1'),
                          ('lake', 'near_goal', 'final description')])
        self.assertEqual(noun('buses'), noun('bus'))
        with self.assertRaises(ValueError):
            history_policy('landmark_retrieval+retrieval')

    def test_alignment_requires_temporal_order_and_camera_translation(self):
        first = hit(0, 1, 10, 11, .6)
        second = hit(1, 2, 18, 22, .7)
        self.assertEqual(align_observations([second, first], 40), [first, second])
        for incompatible in (hit(1, 0, 18, 22, .9), hit(1, 2, 10, 22, .9),
                             hit(1, 2, 18, 11, .9)):
            self.assertEqual(len(align_observations([incompatible, first], 40)), 1)
        rival = hit(0, 1, 10, 48, .77)
        again = hit(0, 2, 24, 11, .59)
        self.assertEqual(align_observations([first, again, rival], 40), [first])

    def test_corroboration_requires_independent_geometry_and_resolves_competing_instances(self):
        first = hit(0, 1, 10, 11, .6)
        self.assertEqual(corroborated_hits([first], 40), [])
        repeat = hit(0, 2, 10, 11, .9)
        self.assertEqual(corroborated_hits([first, repeat], 40), [])
        again = hit(0, 2, 24, 11, .57)
        rival = hit(0, 1, 10, 49, .64)
        self.assertEqual(corroborated_hits([first, rival, again], 40), [first, again])
        later = hit(1, 3, 28, 35, .68)
        self.assertEqual(corroborated_hits([first, later], 40), [first, later])
        self.assertEqual(corroborated_hits([first, rival, later], 40), [])
        for invalid in (hit(1,0,28,35,.8), hit(1,3,28,3,.8), hit(1,3,28,11,.8)):
            self.assertEqual(corroborated_hits([first, invalid], 40), [])

    def test_auxiliary_boxes_share_the_round_limit_and_cannot_become_final_evidence(self):
        class Detector:
            def available(self):
                return True

            def candidates(self, view, query, path):
                return dict(status='ok', backend='dino', view_id=view['view_id'],
                            candidates=[dict(candidate_id='p1', bbox=[250,300,450,500], score=.72)])

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            raster = root / 'scene.png'
            Image.new('RGB', (300,300), 'green').save(raster)
            spec = dict(image_path=str(raster), image_size=[300,300], main_height_m=80, main_width_m=80,
                        world_to_raster=[[1,0,0],[0,-1,299],[0,0,1]])
            source = dict(dataset='AVDN', setting='visual', instruction_raw='Find a roof beside a blue house.',
                          turns=[], named_landmarks=[], views=[], coordinate_frame='east/north',
                          initial_pose=dict(xy_m=[120,120], heading_deg=0))
            entry = dict(episode_id='registration', environment=spec, agent_input=source,
                         initialization=dict(direction=0, final_target='red roof beside a blue house', auxiliary=[]))
            env = Environment(spec, root / 'views')
            try:
                agent = Agent(entry, env, Decisions('confirm'), SAM3(), root, max_tools=2,
                              grounders={'dino':Detector()}, observation_grounder='dino')
                enable_history(agent, 'landmark_retrieval')
                main, views, tools, feedback = agent.observe()
                self.assertEqual(tools, 2)
                packet = feedback[-1]['route_landmark_memory']
                ref = packet['landmarks'][0]
                self.assertEqual(ref['bbox_in_observed_camera'], [250.,300.,450.,500.])
                self.assertEqual(ref['observed_camera'], main['view_id'])
                self.assertEqual(packet['terminal_reference_distances'][0]['separation_m'], 0)
                self.assertIsNone(agent.final)
                self.assertEqual(agent.memory['confirmed_auxiliary'], [])
                probe = next(e for e in agent.events if e.get('origin') == 'history_landmark')
                self.assertEqual(list(observations(SimpleNamespace(events=[probe]), probe['input']['query'], 'building')), [])
                memory = agent.history_landmarks
                counts = len(memory.hits)
                self.assertEqual(memory.observe(main, views, tools, [])[1], tools)
                self.assertEqual(len(memory.hits), counts)
                agent.allowed.add(main['view_id'])
                agent.position = [155,120]
                agent.round += 1
                new = env.main(agent.position, 0, 'second-view')
                views, used, notes = memory.observe(new, [new], 2, [])
                self.assertEqual(used, 2)
                self.assertEqual(views[-1]['view_id'], main['view_id'])
                self.assertEqual(notes[-1]['route_landmark_memory']['landmarks'][0]['camera_displacement_east_north_m'], [35.,0.])
            finally:
                env.close()
