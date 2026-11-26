"""Focused regressions for ordered retrieval, legal recovery and read-only evidence."""
import json
import math
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from importlib import import_module

from PIL import Image
from shapely.geometry import Polygon

from navcore.geometry import offset, rect_corners
from navcore.history import Frame, enable_history, geometry_suggestion, retrieve, revision_reason


def frame(i, xy, heading, anchor=False, size=40):
    area = Polygon(rect_corners(xy, heading, size, size))
    return Frame(dict(view_id=f'v{i}',height_m=size,width_m=size,world_corners_xy_m=rect_corners(xy,heading,size,size)),xy,heading,area,
                 {'dock'} if anchor else set(), {(10,10)} if anchor else set(), i)


class HistoryTests(unittest.TestCase):
    def test_dense_catalog_encoding_preserves_null_equal_and_distinct_references(self):
        from experiments.keyframe_history import pack_catalog
        a=dict(landmark_id='a',distance_to_center_m=3.,distance_to_extent_m=1.)
        b=dict(landmark_id='b',distance_to_center_m=9.,distance_to_extent_m=0.)
        refs=[dict(name='road',nearest_center=a,nearest_extent=x) for x in (a,b,None)]
        landmarks=[dict(id='a',xy_m=[0,1]),dict(id='b',xy_m=[3,4])]
        packed=pack_catalog(dict(named_landmarks=landmarks,public_reference_distances=refs))
        table=packed['named_landmarks']
        self.assertEqual([dict(zip(table['columns'],row)) for row in table['rows']],landmarks)
        spec=packed['catalog_encoding']
        def expand(ref):
            return dict(zip(spec['reference_columns'],ref)) if ref is not None else None
        decoded=[dict(name=spec['names'][i],nearest_center=expand(center),
                      nearest_extent=expand(center if extent=='=' else extent))
                 for i,center,extent in packed['public_reference_distances']]
        self.assertEqual(decoded,refs)

    def test_revision_requires_a_navigation_failure_signal(self):
        start=frame(0,[0,0],0)
        end=frame(1,[0,10],0)
        back=frame(2,[0,0],0)
        agent=SimpleNamespace(env=SimpleNamespace(check_position=lambda xy:xy))
        context=dict(rounds_remaining=3,feedback=[])
        action=dict(action='explore',mode='offset',turn_deg=0,step_scale=.25)
        self.assertEqual(revision_reason(agent,context,[start,end,back],action,None),'repeated_directed_edge')
        self.assertIsNone(revision_reason(agent,context,[start,end],action,None))
        self.assertIsNone(revision_reason(agent,context,[start,end,back],dict(action='locate'),{'purpose':'test'}))
        self.assertEqual(revision_reason(agent,dict(context,rounds_remaining=1),[start,end],action,None),
                         'no_observation_after_planned_move')

    def test_replay_requires_an_unbroken_sequence_of_equal_inputs(self):
        for dataset in ('CityNav','AVDN'):
            with self.subTest(dataset=dataset), tempfile.TemporaryDirectory() as directory:
                from navcore.budget import AgentBudget
                llm=import_module(dataset+'.tools.llm')
                root=Path(directory)
                raw=root/'camera.png'
                Image.new('RGB',(10,10),'blue').save(raw)
                view=dict(view_id='v',source='main',image_path=str(raw),image_up_heading_deg=0.,
                          world_corners_xy_m=rect_corners([0,0],0,10,10))
                answer=dict(status=200,text=json.dumps(dict(action='give_up',reason='fixture')),usage={})
                def client(dest, source=None):
                    budget=AgentBudget(root/dest/'budget.json',None,llm.save_json)
                    return llm.Model(root/dest/'requests',budget,'qwen3.7-flash','fixture',
                                     prefix_directory=source,decision_model='qwen3.7-plus')
                with patch.object(llm,'call_model',return_value=answer) as transport:
                    original=client('base')
                    for pos in (1,2,3):
                        original.request(dict(mode='decision',step=pos),[view])
                    self.assertEqual(transport.call_count,3)
                    replay=client('replay',root/'base/requests')
                    first=replay.request(dict(mode='decision',step=1),[view])
                    self.assertTrue(first['prefix_replayed'])
                    second=replay.request(dict(mode='decision',step=42),[view])
                    third=replay.request(dict(mode='decision',step=3),[view])
                    self.assertNotIn('prefix_replayed',second)
                    self.assertNotIn('prefix_replayed',third)
                    self.assertEqual(transport.call_count,5)
                    transport.return_value = dict(status=503,text='',usage=None)
                    unavailable=client('unavailable')
                    self.assertEqual(unavailable.request(dict(mode='decision'),[view])['status'],'api_error')
                    coupled=client('coupled',root/'unavailable/requests')
                    coupled.replay_known_errors=True
                    failed=coupled.request(dict(mode='decision'),[view])
                    self.assertEqual(failed['status'],'api_error')
                    self.assertTrue(failed['prefix_replayed'])
                    self.assertEqual(coupled.successful_views,set())
                    self.assertEqual(transport.call_count,6)

    def test_turn_pair_competes_against_redundant_views(self):
        first = frame(0,[0,0],0,True)
        second = frame(1,[1,1],90,True)
        extra = frame(2,[1,2],92)
        current = frame(3,[1,3],91)
        keys = retrieve([first,second,extra,current],'dock')
        self.assertEqual([f.index for f in keys],[0,1])
        self.assertEqual(retrieve([first,first],'dock'),[])
        same = frame(4, current.xy, current.heading)
        keys = retrieve([first, current, same], 'dock')
        self.assertEqual([f.index for f in keys], [0])

    def test_signed_cross_track_error_and_budgeted_backtrack(self):
        class Environment:
            spec = dict(world_to_raster=[[1,0,100],[0,1,100],[0,0,1]], image_size=[250,250])

            def check_position(self, xy):
                if min(xy)<-100 or max(xy)>149:
                    raise ValueError('Outside public raster')
        agent=SimpleNamespace(env=Environment(),round=3,events=[])
        f0=frame(0,[0,0],0)
        f1=frame(1,[15,12],0)
        f2=frame(2,[16,24],0)
        route=dict(semantic_route=dict(phase_start_xy_m=[0,0],phase_heading_deg=0))
        suggestion=geometry_suggestion(agent,[f0,f1,f2],[f0],route)
        self.assertEqual(suggestion['purpose'],'correct_to_instruction_leg')
        action=suggestion['optional_action']
        xy,_=offset(f2.xy,0,action['turn_deg'],action['step_scale'],40)
        self.assertLess(abs(xy[0]),abs(f2.xy[0]))
        self.assertLessEqual(math.dist(xy,f2.xy),18.001)
        self.assertIsNone(geometry_suggestion(agent,[f0,f2],[f0],route))
        agent.events=[dict(kind='invalid_action',round=3) for _ in range(2)]
        branch=geometry_suggestion(agent,[f0,f1,f2],[f0],{})
        self.assertEqual(branch['purpose'],'return_toward_observed_branch')
        self.assertEqual(branch['via_xy_m'], f0.xy)
        self.assertGreaterEqual(branch['estimated_new_coverage'], .25)
        self.assertIsNone(geometry_suggestion(agent,[f0,f1,f2],[f0],
                                              {'language_route_guidance':{'remaining_distance_m':10}}))

    def test_agent_loop_reads_map_only_for_decision(self):
        from AVDN.navigation import Agent
        from AVDN.tools.views import Environment
        from AVDN.tools.sam3 import SAM3
        class Client:
            def __init__(self):
                self.max_requests=48
                self.cursor=0
                self.successful_views=set()
                self.inputs=[]
            def request(self, context, views):
                self.inputs.append((context,views))
                self.successful_views.update(v['view_id'] for v in views)
                if self.cursor==0:
                    action=dict(action='explore',mode='offset',turn_deg=65,step_scale=.35)
                elif self.cursor==1:
                    action=dict(action='give_up')
                elif context['mode']=='review':
                    action=dict(action='review',verdict='confirm',view_id=views[0]['view_id'],bbox=[400,400,600,600])
                else:
                    action=dict(action='locate',target='final',view_id=views[0]['view_id'],bbox=[400,400,600,600])
                self.cursor+=1
                return dict(status='ok',response=dict(text=json.dumps(dict(action,reason='fixture'))))
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            path=root/'tile.png'
            Image.new('RGB',(400,400),'green').save(path)
            spec=dict(image_path=str(path),image_size=[400,400],world_to_raster=[[1,0,0],[0,-1,399],[0,0,1]],
                      main_height_m=80,main_width_m=80)
            entry=dict(episode_id='case',environment=spec,initialization=dict(direction=0,final_target='pool',auxiliary=[]),
                       agent_input=dict(dataset='AVDN',setting='visual',instruction_raw='Find the pool',turns=[],
                                        coordinate_frame='east/north',initial_pose=dict(xy_m=[200,200],heading_deg=0),
                                        named_landmarks=[],views=[]))
            env=Environment(spec,root/'views')
            client=Client()
            try:
                agent=enable_history(Agent(entry,env,client,SAM3(),root),'keyframe')
                result=agent.run()
                self.assertEqual(result['termination'],'confirmed_final')
                baseline,draft,augmented,review=client.inputs
                self.assertNotIn('keyframe_history',baseline[0])
                self.assertNotIn('keyframe_history',draft[0])
                packet=augmented[0]['keyframe_history']
                self.assertEqual(packet['trigger'], 'planned_abandonment')
                self.assertEqual(len(packet['selected']),1)
                self.assertEqual([v['source'] for v in augmented[1]],['main','history_sheet'])
                self.assertNotIn(packet['map_view_id'],agent.allowed)
                self.assertNotIn('keyframe_history',review[0])
                self.assertEqual(len(review[1]),2)
            finally:
                env.close()
