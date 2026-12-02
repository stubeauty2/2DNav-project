import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from experiments import fresh_history_study as fresh


class FreshTrajectory(unittest.TestCase):
    def test_development_audit_scores_selected_arms_and_separate_labels(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            ids = dict(AVDN=['first'], SatNav=['second'])
            arms = ('baseline', 'revision')
            fresh.write(root/'protocol.json', dict(ids=ids))
            for ds, (ident,) in ids.items():
                truth = [[0, 0], [10, 0], [10, 10], [0, 10]] if ds == 'AVDN' else [0, 0]
                fresh.write(root/'scoring'/ds/(ident+'.json'), dict(truth=truth))
                for index, arm in enumerate(arms):
                    base = root/arm/ds/ident
                    folder = base/'run-test'
                    terminal = 'confirmed_final' if ds == 'AVDN' or index else 'step_limit'
                    if ds == 'AVDN':
                        # IoU exactly 0.4 in the first arm, 0.5 in the second.
                        polygon = [[0, 0], [4+index, 0], [4+index, 10], [0, 10]]
                        native = dict(final=dict(evaluation_polygon_xy_m=polygon))
                    else:
                        native = dict(actual_stop_xy_m=[30, 0])
                    fresh.write(folder/'nav/result.json', dict(native, termination=terminal))
                    fresh.write(folder/'nav/verified.json', dict(clean=True, requests=1, live=1, replayed=0,
                                                                reference=None, prefix_sources=[]))
                    answer = dict(text='synthetic test receipt')
                    for phase, journal in [('initialization', folder/'initialization'/ident/'stages-0.json'),
                                           ('navigation', folder/'nav/requests/000.json')]:
                        event = dict(id=f'{ds}-{arm}-{phase}', phase=phase, http=200, request_sha256='identical')
                        fresh.append(folder/'http.jsonl', event)
                        fresh.append(folder/'answers.jsonl', dict(event, response_sha256=fresh.json_hash(answer),
                                                                 text_sha256=fresh.content_hash(answer['text'].encode())))
                        fresh.write(journal, dict(model=fresh.ab.MODEL, status='ok', response=answer))
                    count = fresh.verify_online(folder, ident, initialized=True)
                    fresh.write(base/'accepted.json', dict(dataset=ds, id=ident, arm=arm, directory=folder.name,
                                                          terminal=terminal, **count))
            with patch.multiple(fresh, ROOT=root, ARMS=arms, episode_directory=lambda ds, i, a: root/a/ds/i), \
                    patch('builtins.print'):
                fresh.audit(False, truth_root=root/'scoring', prior_prefix=False)
            scores = fresh.ab.read(root/'result.json')
            self.assertEqual(scores['calls']['navigation_live'], 4)
            self.assertTrue(scores['every_step_positive'])
            self.assertEqual(scores['against_baseline']['SatNav']['after'], 1)
            self.assertEqual(scores['against_baseline']['AVDN']['before'], 0)
            self.assertNotIn('prior_prefix_study_vs_fresh', scores)

    def test_each_journal_answer_requires_an_independent_http_call(self):
        with tempfile.TemporaryDirectory() as name:
            folder=Path(name)
            answer=dict(status=200,text='same output',usage={})
            for phase,ident in [('initialization','one'),('navigation','two')]:
                packet=dict(id=ident,phase=phase,request_sha256='same-input',http=200)
                fresh.append(folder/'http.jsonl',packet)
                fresh.append(folder/'answers.jsonl',dict(packet,response_sha256=fresh.json_hash(answer),
                                                         text_sha256=fresh.content_hash(b'same output')))
            record=dict(response=answer,model=fresh.ab.MODEL,status='ok')
            fresh.write(folder/'initialization/episode/stages-0.json',record)
            fresh.write(folder/'nav/requests/000.json',record)
            fresh.write(folder/'nav/verified.json',dict(clean=True,reference=None,prefix_sources=[],
                                                        replayed=0,requests=1,live=1))
            counts=fresh.verify_online(folder,'episode',initialized=True)
            self.assertEqual((counts['initialization_live'],counts['navigation_live'],counts['replayed']),(1,1,0))
            fresh.write(folder/'nav/requests/000.json',dict(record,prefix_replayed=True))
            with self.assertRaises(AssertionError):
                fresh.verify_online(folder,'episode',initialized=True)
            fresh.write(folder/'nav/requests/000.json',record)
            packets=fresh.records(folder/'http.jsonl')
            (folder/'http.jsonl').unlink()
            fresh.append(folder/'http.jsonl',packets[0])
            with self.assertRaises((KeyError,AssertionError)):
                fresh.verify_online(folder,'episode',initialized=True)
