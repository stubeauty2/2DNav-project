import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image, ImageDraw
from shapely.geometry import Polygon

from AVDN.navigation import Agent
from navcore.views import Environment
from experiments.history_ablation import sat_navigation_options
from experiments.history_cohort import recovered_sat_stages, recovered_stages
from experiments.route_registration import register
from experiments.test_history_components import Decisions
from navcore.geometry import box_points, normalized, world
from navcore.grounding import SAM3
from navcore.history import enable_history
from navcore.history_route_map import envelope, observed_box, resolve_region
from navcore.views import build_memory_view
from SatNav.navigation import PriorSearchAgent
from SatNav.route_geometry import final_ray, numeric_route


def scene(root):
    path = root / 'scene.png'
    img = Image.new('RGB', (400,400), 'green')
    ImageDraw.Draw(img).rectangle([205,170,215,180], fill='red')
    img.save(path)
    spec = dict(image_path=str(path),image_size=[400,400],world_to_raster=[[1,0,0],[0,-1,399],[0,0,1]],
                main_width_m=80,main_height_m=80)
    source = dict(dataset='AVDN',setting='visual',instruction_raw='Fly right at three oclock to the red roof.',
                  turns=[],coordinate_frame='east/north',initial_pose=dict(xy_m=[200,200],heading_deg=0),
                  named_landmarks=[],views=[])
    ep = dict(episode_id='frame-test',environment=spec,agent_input=source,
              initialization=dict(direction=90,final_target='red roof',auxiliary=[]))
    return ep, Environment(spec,root/'views')


class FrameMaps(unittest.TestCase):
    def test_reference_heading_mask_and_fine_camera_ownership(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); _,env=scene(root)
            try:
                main=env.main([200,200],0,'main')
                detail=env.zoom(main,[200,200,800,800],'detail')
                overview=build_memory_view([main,detail],[],root,'map',query_heading=90.)
                east,north,center=normalized(overview,[[210,200],[200,210],[200,200]])
                self.assertLess(east[1],center[1])
                self.assertLess(north[0],center[0])
                obj=Polygon(world(detail,box_points([250,200,550,650])))
                bounds=envelope(overview,obj)
                result=resolve_region(env,overview,bounds,[main,detail])
                self.assertEqual(result[0]['view_id'],'detail')
                np.testing.assert_allclose(result[0]['bbox'],[250,200,550,650],atol=.02)
                self.assertFalse(observed_box(overview,[0,0,15,15]))
                self.assertIsNone(resolve_region(env,overview,[-1,0,500,500],[main]))
                other=env.main([310,200],0,'other')
                combined=build_memory_view([main,other],[],root,'gap',query_heading=0)
                gap=Polygon([[230,190],[280,190],[280,210],[230,210]])
                self.assertIsNone(resolve_region(env,combined,envelope(combined,gap),[main,other]))
            finally:
                env.close()

    def test_map_answer_is_reviewed_only_on_a_real_camera(self):
        class Locate(Decisions):
            answer_view = -1
            def request(self,context,views):
                record=super().request(context,views)
                if context['mode']=='review':
                    answer=dict(action='review',verdict='confirm',view_id=views[0]['view_id'],
                                bbox=[210,230,390,450],reason='Confirmed on the observed RGB.')
                elif any('registered_route_map' in v for v in context.get('feedback',[])):
                    answer=dict(action='locate',target='final',view_id=views[self.answer_view]['view_id'],
                                bbox=[200,300,380,490],reason='The roof is to the right of the starting frame.')
                else:
                    return record
                return dict(record,response={'text':json.dumps(answer)})
        for which in [-1,0]:
            with self.subTest(which=which), tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp);ep,env=scene(root)
                try:
                    model=Locate()
                    model.answer_view=which
                    agent=enable_history(Agent(ep,env,model,SAM3(),root,max_rounds=4),'map_retrieval')
                    agent.run()
                    self.assertEqual(agent.termination,'confirmed_final')
                    event=next(e for e in agent.events if e['kind']=='history_route_map')
                    self.assertEqual(event['transferred']['view_id'],'r00-main')
                    if which==0:
                        self.assertEqual(event['transferred']['bbox'],[200,300,380,490])
                    self.assertNotIn(event['map_view_id'],agent.allowed)
                    self.assertNotEqual(agent.final['view_id'],event['map_view_id'])
                    self.assertTrue(any(e['kind']=='review_result' for e in agent.events))
                finally:
                    env.close()

    def test_initializer_recovers_only_a_missing_terminal_array_bracket(self):
        agent={'initial_pose':{'heading_deg':0}}
        plan='<plan>{"stages":[{"move_dir":"90deg","weight":1,"target":"roof"}],"assumptions":[]}</plan>'
        answer='<answer>{"direction":null,"final_target":"roof","auxiliary":["turn right"}</answer>'
        result,diagnostics=recovered_stages(plan+answer,agent)
        self.assertEqual(result['direction'],90.)
        self.assertEqual(result['auxiliary'],['turn right'])
        self.assertIn('closing bracket',diagnostics['recovery'])
        with self.assertRaises(ValueError):
            recovered_stages('<answer>{"direction":null,"final_target":"roof"</answer>',agent)

    def test_sat_stop_recovery_uses_terminal_public_words_only(self):
        value = dict(stages=[], estimated_direction=None, final_target='house', auxiliary=[], assumptions=[])
        public = 'Turn at the field. Keep the grey house in the upper right.  Stop.'
        result, diagnostics = recovered_sat_stages(json.dumps(value), 90, public)
        self.assertEqual(result['final_target'], 'house')
        self.assertEqual(diagnostics['stop_condition'], 'Keep the grey house in the upper right.  Stop.')
        with self.assertRaises(ValueError):
            recovered_sat_stages(json.dumps(value), 90, 'Turn left at the field.')
        value.pop('stages')
        with self.assertRaises(ValueError):
            recovered_sat_stages(json.dumps(value), 90, public)

    def test_supplemental_sat_guidance_matches_normal_constructor(self):
        prior=dict(bearing_deg=317.,estimated_final_heading_deg=250.,search_center_xy_m=[-14.,48.])
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); ep,env=scene(root)
            try:
                for last_heading,last_distance in [(90.,40.),(90.,None),(None,None)]:
                    diag=dict(stages=[dict(heading_deg=0.,distance_m=80.),
                                      dict(heading_deg=last_heading,distance_m=last_distance)])
                    sat=dict(route=numeric_route(diag),ray=final_ray(diag),prior=prior)
                    args=(ep,env,Decisions(),SAM3(),root)
                    native=PriorSearchAgent(*args,search_prior=prior,route_diagnostics=diag,route_stop_gate=True)
                    paired=PriorSearchAgent(*args,**sat_navigation_options(sat))
                    paired.language_route,paired.ray=sat['route'],sat['ray']
                    for field in ('trajectory','heading','search_prior','language_route','ray'):
                        self.assertEqual(getattr(native,field),getattr(paired,field))
            finally:
                env.close()

    def test_two_sector_registration_keeps_unsupported_or_ambiguous_prior(self):
        leg=dict(distance_m=None,turn_deg=None,turn_direction='right',arrival_region='upper_right',
                 align_region='upper_left')
        prior=dict(imputed=[dict(field='distance_m',leg=0,value=120.),dict(field='turn_deg',leg=0,value=90.)],
                   search_center_xy_m=[100.,120.])
        for matches in [[],[dict(landmark_xy_m=[-35.,145.],camera_scores=[.95,.96])]]:
            result=register(leg,prior,np.zeros(2),0.,100.,100.,matches)
            self.assertFalse(result['applied'])
            self.assertEqual(result['search_center_xy_m'],prior['search_center_xy_m'])
