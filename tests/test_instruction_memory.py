"""Provenance, temporal retrieval and normal-loop checks for instruction memory."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

from AVDN.tools.instruction_memory import SYSTEM, validate_memory, retrieve_memory


class InstructionMemoryTests(unittest.TestCase):
    def test_invalid_extraction_keeps_navigation_running_with_original_dialogue(self):
        from AVDN.agent.io import read_jsonl
        from AVDN.navigation import Agent
        from AVDN.tools.sam3 import SAM3
        from SatNav.environment import Environment
        source = Path('out/satnav/pilot_20261109/inputs.jsonl')
        if not source.exists():
            self.skipTest('Frozen raster fixture required')
        entry = dict(read_jsonl(source)[0], initialization=dict(direction=0., final_target='test', auxiliary=[]))

        class Model:
            def __init__(self):
                self.cursor = 0
                self.successful_views = set()
                self.modes = []

            def request(self, context, views):
                self.modes.append(context['mode'])
                self.successful_views.update(view['view_id'] for view in views)
                if context['mode'] == 'instruction_memory':
                    action = dict(action='instruction_memory', reason='Invalid fixture', nodes=[{}])
                else:
                    action = dict(view_id=views[0]['view_id'], bbox=[400, 400, 600, 600], reason='Test')
                    action.update(dict(action='locate', target='final') if context['mode'] == 'decision'
                                  else dict(action='review', verdict='confirm'))
                self.cursor += 1
                return dict(status='ok', response=dict(text=json.dumps(action)))

        with tempfile.TemporaryDirectory() as directory:
            env = Environment(entry['environment'], Path(directory) / 'views')
            try:
                model = Model()
                agent = Agent(entry, env, model, SAM3(), directory, evidence_memory='instruction_graph')
                self.assertEqual(agent.run()['termination'], 'confirmed_final')
                self.assertEqual(model.modes, ['instruction_memory'] * 3 + ['decision', 'review'])
                self.assertEqual(agent.instruction_memory['nodes'], [])
                self.assertEqual(agent.episode['agent_input']['turns'], entry['agent_input']['turns'])
                self.assertTrue(any(e['kind'] == 'instruction_memory_unavailable' for e in agent.events))
            finally:
                env.close()

    def test_review_trigger_preserves_navigation_until_failed_final_review(self):
        import hashlib
        from AVDN.agent.io import read_jsonl
        from AVDN.navigation import Agent
        from AVDN.tools.sam3 import SAM3
        from SatNav.environment import Environment
        source = Path('out/satnav/pilot_20261109/inputs.jsonl')
        if not source.exists():
            self.skipTest('Frozen raster fixture required')
        entry = dict(read_jsonl(source)[0], initialization=dict(direction=0., final_target='test', auxiliary=[]))

        class Model:
            def __init__(self):
                self.cursor = 0
                self.successful_views = set()
                self.inputs = []
                self.reviews = 0

            def request(self, context, views):
                self.inputs.append((copy.deepcopy(context), [
                    hashlib.sha256(Path(view['image_path']).read_bytes()).hexdigest() for view in views]))
                self.successful_views.update(view['view_id'] for view in views)
                if self.cursor == 0:
                    action = dict(action='explore', mode='offset', turn_deg=0, step_scale=.3, reason='Search')
                elif context['mode'] == 'instruction_memory':
                    action = dict(action='instruction_memory', reason='Test extraction', nodes=[])
                elif context['mode'] == 'review' and self.reviews == 0:
                    self.reviews += 1
                    action = dict(action='review', verdict='reject', reason='Wrong roof')
                else:
                    action = dict(view_id=views[0]['view_id'], bbox=[400, 400, 600, 600], reason='Test')
                    action.update(dict(action='locate', target='final') if context['mode'] == 'decision'
                                  else dict(action='review', verdict='confirm'))
                self.cursor += 1
                return dict(status='ok', response=dict(text=json.dumps(action)))

        captured = {}
        for variant in ('off', 'review_instruction', 'review_independent', 'review_evidence', 'review_decision_only'):
            with self.subTest(variant=variant), tempfile.TemporaryDirectory() as directory:
                env = Environment(entry['environment'], Path(directory) / 'views')
                try:
                    model = Model()
                    agent = Agent(entry, env, model, SAM3(), directory, evidence_memory=variant)
                    self.assertEqual(agent.run()['termination'], 'confirmed_final')
                    self.assertEqual(len(agent.trajectory), 2)
                    captured[variant] = model.inputs
                finally:
                    env.close()
        for variant in ('review_instruction', 'review_independent', 'review_evidence', 'review_decision_only'):
            self.assertEqual(captured['off'][:3], captured[variant][:3])
        self.assertEqual(captured['review_instruction'][3][0]['mode'], 'instruction_memory')
        self.assertIn('instruction_constraints', captured['review_instruction'][4][0])
        self.assertIn('visual_memory_contract', captured['review_independent'][3][0])
        self.assertIn('alternative_candidate_contract', captured['review_independent'][4][0])
        self.assertIn('visual_memory_contract', captured['review_evidence'][3][0])
        self.assertNotIn('instruction_constraints', captured['review_evidence'][3][0])
        self.assertIn('visual_memory_contract', captured['review_decision_only'][3][0])
        self.assertEqual(captured['off'][4], captured['review_decision_only'][4])

    def test_action_trigger_extracts_memory_before_executing_first_move(self):
        from AVDN.agent.io import read_jsonl
        from AVDN.navigation import Agent
        from AVDN.tools.sam3 import SAM3
        from SatNav.environment import Environment
        source = Path('out/satnav/pilot_20261109/inputs.jsonl')
        if not source.exists():
            self.skipTest('Frozen raster fixture required')
        entry = dict(read_jsonl(source)[0], initialization=dict(direction=0., final_target='test', auxiliary=[]))

        class Model:
            def __init__(self):
                self.cursor = 0
                self.successful_views = set()
                self.modes = []

            def request(self, context, views):
                self.modes.append(context['mode'])
                self.successful_views.update(view['view_id'] for view in views)
                if self.cursor == 0:
                    action = dict(action='explore', mode='offset', turn_deg=90, step_scale=1, reason='Search')
                elif context['mode'] == 'instruction_memory':
                    action = dict(action='instruction_memory', reason='Test extraction', nodes=[])
                else:
                    action = dict(view_id=views[0]['view_id'], bbox=[400, 400, 600, 600], reason='Test')
                    action.update(dict(action='locate', target='final') if context['mode'] == 'decision'
                                  else dict(action='review', verdict='confirm'))
                self.cursor += 1
                return dict(status='ok', response=dict(text=json.dumps(action)))

        with tempfile.TemporaryDirectory() as directory:
            env = Environment(entry['environment'], Path(directory) / 'views')
            try:
                model = Model()
                agent = Agent(entry, env, model, SAM3(), directory, evidence_memory='adaptive_instruction')
                self.assertEqual(agent.run()['termination'], 'confirmed_final')
                self.assertEqual(model.modes, ['decision', 'instruction_memory', 'decision', 'review'])
                self.assertEqual(len(agent.trajectory), 1)
                self.assertFalse(any(action['action'] == 'explore' for action in agent.memory['recent_decisions']))
            finally:
                env.close()

    def test_prompt_satisfies_json_object_transport_requirement(self):
        self.assertIn('json', SYSTEM.lower())

    def setUp(self):
        self.turns = [dict(turn_id='t0', text='Go north to the red roof.'),
                      dict(turn_id='t1', text='Correction: go south to the same red roof.')]
        self.value = dict(action='instruction_memory', reason='Explicit correction', nodes=[
            dict(id='c1', turn_id='t0', quote='Go north', kind='motion', frame='world', supersedes=[]),
            dict(id='c2', turn_id='t1', quote='go south', kind='motion', frame='world', supersedes=['c1'])])

    def test_temporal_ablation_retains_same_quotes(self):
        validate_memory(self.value, self.turns)
        full = retrieve_memory(self.value)
        ablated = retrieve_memory(self.value, temporal=False)
        self.assertEqual(full['nodes'][0]['state'], 'superseded')
        self.assertEqual(ablated['nodes'][0]['state'], 'retained')
        self.assertEqual([n['quote'] for n in full['nodes']], [n['quote'] for n in ablated['nodes']])
        self.assertEqual(ablated['nodes'][1]['supersedes'], [])

    def test_invented_quote_and_forward_edge_are_rejected(self):
        value = copy.deepcopy(self.value)
        value['nodes'][0]['quote'] = 'Go east'
        with self.assertRaises(ValueError):
            validate_memory(value, self.turns)
        value = copy.deepcopy(self.value)
        value['nodes'][0]['supersedes'] = ['c2']
        with self.assertRaises(ValueError):
            validate_memory(value, self.turns)

    def test_multiple_known_kinds_preserve_the_source_constraint(self):
        value = copy.deepcopy(self.value)
        value['nodes'][0]['kind'] = 'motion|spatial_relation'
        self.assertEqual(validate_memory(value, self.turns), value)
        value['nodes'][0]['kind'] = 'motion|invented'
        with self.assertRaises(ValueError):
            validate_memory(value, self.turns)

    def test_compilation_and_retrieval_in_navigation_loop(self):
        from AVDN.agent.io import read_jsonl
        from AVDN.navigation import Agent
        from AVDN.tools.sam3 import SAM3
        from SatNav.environment import Environment
        source = Path('out/satnav/pilot_20261109/inputs.jsonl')
        if not source.exists():
            self.skipTest('Frozen raster fixture required')
        entry = dict(read_jsonl(source)[0], initialization=dict(direction=0., final_target='test', auxiliary=[]))
        test = self

        class Model:
            cursor = 0

            def __init__(self):
                self.successful_views = set()

            def request(self, context, views):
                self.successful_views.update(v['view_id'] for v in views)
                if self.cursor == 0:
                    test.assertEqual(context['mode'], 'instruction_memory')
                    turn = context['turns'][0]
                    action = dict(action='instruction_memory', reason='Source instruction', nodes=[dict(
                        id='c1', turn_id=turn['turn_id'], quote=turn['text'],
                        kind='spatial_relation', frame='speaker', supersedes=[])])
                else:
                    test.assertEqual(len(context['instruction_constraints']['nodes']), 1)
                    action = dict(view_id=views[0]['view_id'], bbox=[400, 400, 600, 600], reason='Test')
                    action.update(dict(action='locate', target='final') if self.cursor == 1
                                  else dict(action='review', verdict='confirm'))
                self.cursor += 1
                return dict(status='ok', response=dict(text=json.dumps(action)))

        for variant in ('instruction_graph', 'instruction_isolated'):
            with self.subTest(variant=variant), tempfile.TemporaryDirectory() as directory:
                env = Environment(entry['environment'], Path(directory) / 'views')
                try:
                    agent = Agent(entry, env, Model(), SAM3(), directory, evidence_memory=variant)
                    self.assertEqual(agent.run()['termination'], 'confirmed_final')
                    self.assertEqual(agent.model.cursor, 3)
                    self.assertTrue((Path(directory) / 'instruction_memory.json').exists())
                finally:
                    env.close()


if __name__ == '__main__':
    unittest.main()
