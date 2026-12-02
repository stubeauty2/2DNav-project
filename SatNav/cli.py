"""SatNav commands for preparation, initialization, navigation and evaluation."""
import argparse
import os
from pathlib import Path

from AVDN.adapter import EVIDENCE_MODES
from AVDN.contracts import public_episode
from AVDN.navigation import Model
from navcore.grounding import SAM3, GroundingDINO, LocateAnything
from navcore.history import enable_history, history_policy
from navcore.io import digest, load_json, read_jsonl, save_json
from navcore.runner import baseline_arguments, baseline_command
from navcore.runtime import runtime_hash, snapshot_sources
from SatNav.adapter import Environment

from .navigation import Agent


def check_transport_result(result, output):
    """Stop the batch after API failure; retain the failed episode and journals."""
    if result['termination'] != 'interface_error':
        return
    failures = []
    for path in sorted((Path(output) / 'requests').glob('*.json')):
        record = load_json(path)
        if record.get('status') == 'api_error':
            failures.append(dict(request=path.name, error=record.get('error'),
                                 http_status=record.get('response', {}).get('status')))
    if failures:
        save_json(Path(output).parent.parent / 'transport_failure.json',
                  dict(episode_id=Path(output).name, failures=failures,
                       action='Batch stopped; remaining episodes not attempted. Preserve original failed result.'))
        raise RuntimeError('API transport failure; batch stopped. See transport_failure.json')


def run(root, model='qwen3.7-flash', limit=0, grounder='sam3', prompt_variant='baseline', route_guidance=False, route_guard=False, route_stop_gate=False, semantic_route=False, bounded_exploration=False, partial_route=False, max_rounds=12, max_requests=48, ray_region_stop=False, search_prior=False, evidence_memory="off", prefix_root=None, history_policy='off', decision_model=None, target_evidence='off'):
    root = Path(root)
    if search_prior and (not partial_route or semantic_route):
        raise ValueError('search_prior requires partial_route and excludes semantic_route')
    if ray_region_stop and not partial_route:
        raise ValueError('ray_region_stop requires partial_route')
    if any(isinstance(v,bool) or not isinstance(v,int) or v<=0 for v in (max_rounds,max_requests)):
        raise ValueError('Positive integer round and request limits required')
    if partial_route and (not route_guidance or semantic_route):
        raise ValueError('partial_route requires route_guidance and excludes semantic_route')
    if route_guard and not route_guidance:
        raise ValueError('route_guard requires route_guidance')
    if route_stop_gate and not route_guidance:
        raise ValueError('route_stop_gate requires route_guidance')
    from .prompts import navigation_prompts
    from .route_geometry import numeric_route
    if prompt_variant not in ('baseline', 'satnav', 'exploration'):
        raise ValueError('Unknown prompt variant')
    key = os.environ.get('DASHSCOPE_API_KEY') or os.environ.get('API_KEY')
    if not key:
        raise ValueError('Configure DASHSCOPE_API_KEY or API_KEY')
    episodes = read_jsonl(root / 'episodes.jsonl')
    route_plans = {}
    semantic_plans = {}
    if semantic_route or search_prior:
        from .semantic_plan import validate_plan
        for prediction in read_jsonl(root/'semantic_plans.jsonl'):
            if prediction['status']=='ok':
                semantic_plans[prediction['episode_id']]=validate_plan(prediction['plan'],allow_qualitative=search_prior)
    if route_guidance:
        for prediction in read_jsonl(root/'initialization_results.jsonl'):
            if prediction['status']=='ok':
                # Explicit whitelist: never forward arbitrary diagnostic metadata.
                route_plans[prediction['episode_id']] = dict(stop_condition=prediction.get('diagnostics',{}).get('stop_condition',''),stages=[
                    dict(heading_deg=s['heading_deg'],distance_m=s['distance_m'])
                    for s in prediction.get('diagnostics',{}).get('stages',[])])
    search_priors={}
    if search_prior:
        from SatNav.route_geometry import search_region
        statistics=load_json(root/'frozen_training_text_prior.json')
        for entry in episodes:
            plan=semantic_plans.get(entry['episode_id'])
            if plan:
                search_priors[entry['episode_id']]=search_region(entry['agent_input']['initial_pose']['heading_deg'],plan,statistics)
    for entry in episodes:
        public_episode(entry)
    if limit:
        episodes = episodes[:limit]
    urls = dict(sam3=os.environ.get('SAM3_URL') or os.environ.get('VISION_TOOL_URL'),
                dino=os.environ.get('DINO_URL'), locate_anything=os.environ.get('LOCATE_ANYTHING_URL'))
    grounders = dict(sam3=SAM3(urls['sam3']), dino=GroundingDINO(urls['dino']),
                    locate_anything=LocateAnything(urls['locate_anything']))
    if not grounders[grounder].available():
        raise ValueError('Selected grounding service is unavailable: ' + grounder)
    # Hash imported base implementation as well as SatNav adaptations.
    settings = dict(decision_model=decision_model or model, history_policy=history_policy, target_evidence=target_evidence, prefix_root=str(prefix_root) if prefix_root else None, evidence_memory=evidence_memory, model=model, grounder=grounder, prompt_variant=prompt_variant,
                    route_guidance=route_guidance, route_guard=route_guard, route_stop_gate=route_stop_gate, route_plans_sha256=digest(route_plans), public_sha256=digest(episodes),
                    semantic_route=semantic_route, semantic_plans_sha256=digest(semantic_plans),
                    bounded_exploration=bounded_exploration,
                    partial_route=partial_route,
                    ray_region_stop=ray_region_stop,
                    search_prior=search_prior,search_priors_sha256=digest(search_priors),
                    runtime_sha256=runtime_hash('AVDN','SatNav'),
                    service_configuration_sha256=digest(urls), max_rounds=max_rounds, max_requests=max_requests,
                    request_timeout_s=180, connect_upload_timeout_s=90,
                    action_protocol='continuous project actions', view_size_px=768, footprint_m=100)
    manifest = root / 'run_manifest.json'
    if manifest.exists() and load_json(manifest) != settings:
        raise ValueError('Run configuration changed; use a fresh experiment directory')
    save_json(manifest, settings)
    snapshot_sources(root/'source','AVDN','SatNav')
    for entry in episodes:
        output = root / 'episodes' / entry['episode_id']
        result_path = output / 'result.json'
        if result_path.exists() and load_json(result_path)['completed']:
            print(entry['episode_id'], 'cached', flush=True)
            continue
        env = Environment(entry['environment'], output / 'views')
        try:
            use_semantic = semantic_route and (semantic_plans.get(entry['episode_id'],{}).get('legs') and numeric_route(route_plans.get(entry['episode_id'])) is None)
            decision_prompt, review_prompt = navigation_prompts(prompt_variant, semantic=use_semantic)
            client = Model(output / 'requests', model, key, max_requests=max_requests, request_timeout=180, connect_timeout=90,
                           decision_prompt=decision_prompt,review_prompt=review_prompt,decision_model=decision_model,
                           prefix_directory=Path(prefix_root)/'episodes'/entry['episode_id']/'requests' if prefix_root else None)
            agent_type=Agent
            extras={}
            if partial_route:
                from SatNav.navigation import RayAgent
                agent_type=RayAgent
                extras['region_stop']=ray_region_stop
            if semantic_route:
                from SatNav.navigation import SemanticAgent
                agent_type=SemanticAgent
                extras['semantic_plan']=semantic_plans.get(entry['episode_id'])
            if search_prior:
                from SatNav.navigation import PriorSearchAgent
                agent_type=PriorSearchAgent
                extras['search_prior']=search_priors.get(entry['episode_id'])
                extras['sector_plan']=semantic_plans.get(entry['episode_id'])
            agent = agent_type(entry, env, client, grounders['sam3'], output,
                           target_evidence=target_evidence, max_rounds=max_rounds, evidence_memory=evidence_memory,
                           grounders=grounders, observation_grounder=grounder,
                           route_diagnostics=route_plans.get(entry['episode_id']),route_guard=route_guard,
                           route_stop_gate=route_stop_gate,bounded_exploration=bounded_exploration,**extras)
            result = enable_history(agent, history_policy).run()
            print(entry['episode_id'], result['termination'], flush=True)
            check_transport_result(result, output)
        finally:
            env.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    baseline_arguments(sub)
    prepare_parser = sub.add_parser('prepare')
    prepare_parser.add_argument('--dataset', default='datasets/SatNav')
    prepare_parser.add_argument('--root', required=True)
    prepare_parser.add_argument('--count', type=int, default=5)
    prepare_parser.add_argument('--seed', type=int, default=20261109)
    init = sub.add_parser('initialize')
    init.add_argument('--root', required=True)
    init.add_argument('--model', default='qwen3.7-flash')
    run_parser = sub.add_parser('run')
    run_parser.add_argument('--root', required=True)
    run_parser.add_argument('--model', default='qwen3.7-flash')
    run_parser.add_argument('--limit', type=int, default=0)
    run_parser.add_argument('--grounder', choices=['sam3', 'dino', 'locate_anything'], default='sam3')
    run_parser.add_argument('--prompt-variant', choices=['baseline','satnav','exploration'], default='baseline')
    run_parser.add_argument('--route-guidance', action='store_true')
    run_parser.add_argument('--route-guard', action='store_true')
    run_parser.add_argument('--route-stop-gate', action='store_true')
    run_parser.add_argument('--semantic-route', action='store_true')
    run_parser.add_argument('--bounded-exploration', action='store_true')
    run_parser.add_argument('--partial-route', action='store_true')
    run_parser.add_argument('--max-rounds', type=int, default=12)
    run_parser.add_argument('--max-requests', type=int, default=48)
    run_parser.add_argument('--ray-region-stop', action='store_true')
    run_parser.add_argument('--search-prior', action='store_true')
    run_parser.add_argument('--decision-model')
    run_parser.add_argument('--target-evidence', choices=['off','terminal','active'], default='off')
    run_parser.add_argument('--history-policy', type=history_policy, default='off',
                     help='off, keyframe, or retrieval+correction+recall+frontier and its subsets')
    run_parser.add_argument('--evidence-memory', choices=EVIDENCE_MODES, default='off')
    evaluate_parser = sub.add_parser('evaluate')
    evaluate_parser.add_argument('--root', required=True)
    args = parser.parse_args(argv)
    if args.command == 'baseline':
        baseline_command('SatNav', args)
    elif args.command == 'prepare':
        from SatNav.adapter import prepare
        print(prepare(args.dataset, args.root, args.count, args.seed))
    elif args.command == 'initialize':
        from SatNav.initialization import initialize
        initialize(args.root, args.model)
    elif args.command == 'run':
        run(args.root, args.model, args.limit, args.grounder, args.prompt_variant, args.route_guidance, args.route_guard, args.route_stop_gate, args.semantic_route, args.bounded_exploration, args.partial_route, args.max_rounds, args.max_requests, args.ray_region_stop, args.search_prior, evidence_memory=args.evidence_memory, history_policy=args.history_policy, decision_model=args.decision_model, target_evidence=args.target_evidence)
    else:
        from .evaluate import evaluate
        print(evaluate(args.root))


if __name__ == '__main__':
    main()
