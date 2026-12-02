"""Shared entry points for prepared episodes and fresh online baselines."""
import argparse
import json
import os
from importlib import import_module
from pathlib import Path

from .grounding import SAM3, GroundingDINO, LocateAnything
from .history import enable_history, history_policy
from .io import digest, load_json, read_jsonl, save_json
from .runtime import (
    MAX_OUTPUT_TOKENS,
    MAX_REQUESTS,
    MAX_ROUNDS,
    MAX_TOOLS_PER_ROUND,
    runtime_hash,
    snapshot_sources,
)
from .views import Environment


def grounders(sam_url, dino_url, locate_url=None):
    return dict(sam3=SAM3(sam_url), dino=GroundingDINO(dino_url), locate_anything=LocateAnything(locate_url))


def dataset_main(dataset, argv=None):
    adapter = import_module(dataset + '.adapter')
    parser = argparse.ArgumentParser(prog='python -m navcore ' + dataset.lower())
    commands = parser.add_subparsers(dest='command', required=True)
    baseline_arguments(commands)
    prepare = commands.add_parser('prepare')
    prepare.add_argument('--root', required=True)
    prepare.add_argument('--count', type=int, default=10)
    commands.add_parser('evaluate').add_argument('--root', required=True)
    if dataset == 'CityNav':
        compact = commands.add_parser('compact', help='Select public landmark names mentioned in each instruction')
        compact.add_argument('--inputs', required=True)
        compact.add_argument('--out', required=True)
        compact.add_argument('--audit', required=True)
    run = commands.add_parser('run')
    run.add_argument('--root', required=True)
    run.add_argument('--decision-model', default=adapter.MODEL if dataset == 'CityNav' else None)
    run.add_argument('--model', default=adapter.MODEL)
    run.add_argument('--history-policy', type=history_policy, default='off')
    run.add_argument('--target-evidence', choices=('off', 'terminal', 'active'), default='off')
    run.add_argument('--limit', type=int, default=0)
    run.add_argument('--thinking-budget', type=int, default=0)
    run.add_argument('--sam3-url', default=adapter.SAM3_URL)
    run.add_argument('--dino-url', default=adapter.DINO_URL)
    run.add_argument('--locate-anything-url', default=adapter.LOCATE_ANYTHING_URL)
    run.add_argument('--observation-grounder', choices=('sam3', 'dino', 'locate_anything'))
    run.add_argument('--observation-query-mode', choices=('full', 'category'), default='full')
    if dataset == 'AVDN':
        run.add_argument('--prefix-root')
        run.add_argument('--evidence-memory', choices=adapter.EVIDENCE_MODES, default='off')
    args = parser.parse_args(argv)
    if args.command == 'baseline':
        baseline_command(dataset, args)
    elif args.command == 'prepare':
        print(adapter.prepare(args.root, args.count))
    elif args.command == 'evaluate':
        from .evaluate import evaluate
        print(evaluate(Path(args.root) / dataset.lower()))
    elif args.command == 'compact':
        rows = adapter.compact(args.inputs, args.out, args.audit)
        print(json.dumps(dict(episodes=len(rows), original_landmarks=sum(r['original_count'] for r in rows),
                              retained_landmarks=sum(r['retained_count'] for r in rows))))
    elif args.thinking_budget < 0:
        parser.error('--thinking-budget must be nonnegative')
    else:
        run_prepared(dataset, args)


def run_prepared(dataset, args):
    navigation = import_module(dataset + '.navigation')
    adapter = import_module(dataset + '.adapter')
    folder = Path(args.root) / dataset.lower()
    episodes = read_jsonl(folder / 'episodes.jsonl')
    for entry in episodes:
        navigation.public_episode(entry)
    key = os.environ.get('DASHSCOPE_API_KEY') or os.environ.get('API_KEY')
    if not key:
        raise ValueError('Set DASHSCOPE_API_KEY in the process environment')
    decision_model = getattr(args, 'decision_model', adapter.MODEL if dataset == 'CityNav' else None)
    history = getattr(args, 'history_policy', 'off')
    evidence = getattr(args, 'target_evidence', 'off')
    prefix = getattr(args, 'prefix_root', None)
    memory = getattr(args, 'evidence_memory', 'off')
    settings = dict(decision_model=decision_model or args.model, history_policy=history, target_evidence=evidence,
                    runtime_sha256=runtime_hash(dataset), model=args.model, enable_thinking=args.thinking_budget > 0,
                    thinking_budget=args.thinking_budget, max_rounds=MAX_ROUNDS, max_tools_per_round=MAX_TOOLS_PER_ROUND,
                    max_requests=MAX_REQUESTS, max_output_tokens=MAX_OUTPUT_TOKENS, sam3_url=args.sam3_url,
                    dino_url=args.dino_url, locate_anything_url=args.locate_anything_url,
                    observation_grounder=args.observation_grounder, observation_query_mode=args.observation_query_mode,
                    public_sha256=digest(episodes))
    if dataset == 'AVDN':
        settings.update(prefix_root=prefix, evidence_memory=memory)
    manifest = folder / 'run_manifest.json'
    if manifest.exists() and load_json(manifest) != settings:
        raise ValueError('Runtime or input changed; use a new experiment directory')
    save_json(manifest, settings)
    snapshot_sources(folder / 'source', dataset)
    (folder / 'system_prompt.txt').write_text(navigation.SYSTEM, encoding='utf8')
    sensors = grounders(args.sam3_url, args.dino_url, args.locate_anything_url)
    environment = navigation.Environment if dataset == 'CityNav' else Environment
    for entry in episodes[:args.limit or None]:
        directory = folder / 'episodes' / entry['episode_id']
        result_path = directory / 'result.json'
        if result_path.exists() and load_json(result_path)['completed']:
            print(entry['episode_id'], 'cached', flush=True)
            continue
        env = environment(entry['environment'], directory / 'views')
        try:
            client = navigation.Model(directory / 'requests', args.model, key, decision_model=decision_model,
                                      enable_thinking=args.thinking_budget > 0, thinking_budget=args.thinking_budget,
                                      prefix_directory=Path(prefix) / 'episodes' / entry['episode_id'] / 'requests' if prefix else None)
            agent = navigation.Agent(entry, env, client, sensors['sam3'], directory, grounders=sensors,
                                     observation_grounder=args.observation_grounder, observation_query_mode=args.observation_query_mode,
                                     evidence_memory=memory, target_evidence=evidence)
            print(json.dumps(enable_history(agent, history).run(), ensure_ascii=False), flush=True)
        finally:
            env.close()


def invalid_launch_result(episode, env):
    """Keep an instruction in the denominator when its supplied CityNav start cannot render a first view."""
    try:
        env.check_position(episode['agent_input']['initial_pose']['xy_m'])
    except ValueError as exc:
        return dict(episode_id=episode['episode_id'], termination='initialization_failure',
                    stage='public_launch_outside_raster', detail=str(exc),
                    final=None, actual_stop_xy_m=None, model_requests=0)
    return None


def run_baseline_episode(dataset, ident, public, folder, datasets, training, key, *, history='off', adapted=False):
    """Start at the public launch pose. Each invocation owns a fresh request journal."""
    from .transport import MODEL, InitializationFailure, LiveCalls

    history = history_policy(history)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    calls = LiveCalls(folder, key)
    initialize = import_module(dataset + '.initialization').initialize_episode
    try:
        episode, route = initialize(ident, public, calls, datasets, training)
    except InitializationFailure as exc:
        result = dict(episode_id=ident, termination='initialization_failure',
                      final=None, actual_stop_xy_m=None, model_requests=0, stage=str(exc))
        save_json(folder/'result.json', result)
        return result

    save_json(folder/'initialized.json', dict(episode=episode, route=route))
    navigation = import_module(dataset + '.navigation')
    model_type = navigation.Model if dataset != 'SatNav' else import_module('AVDN.navigation').Model
    directory = folder/'navigation'
    max_rounds, max_requests = (18, 72) if dataset == 'SatNav' else (12, 48)
    client = model_type(directory/'requests', MODEL, key, decision_model=MODEL, max_requests=max_requests,
                        connect_timeout=90, enable_thinking=False)
    client.transport = calls.request
    calls.phase = 'navigation'
    environment = Environment
    agent_type = navigation.Agent
    options = {}
    if dataset == 'AVDN' and adapted:
        # Keep the online direction estimate in the decision context while
        # rendering the first observation at the benchmark's public launch pose.
        options['initial_heading'] = episode['agent_input']['initial_pose']['heading_deg']
    elif dataset == 'CityNav':
        environment = navigation.Environment
        if adapted:
            agent_type = navigation.AdaptedAgent
            client.request = navigation.baseline_request(client.request, public['catalog'])
        elif public['catalog']:
            request = client.request
            client.request = lambda c, v: request(c if c['mode']=='target_evidence' else navigation.pack_catalog(c), v)
    elif dataset == 'SatNav':
        from SatNav.adapter import Environment as SatEnvironment
        from SatNav.prompts import navigation_prompts

        environment = SatEnvironment
        client.decision_prompt, client.review_prompt = navigation_prompts()
        agent_type = navigation.PriorSearchAgent
        # Follow an explicit, fully metric instruction toward the first view of its
        # stated endpoint. Visual confirmation still controls whether the agent stops.
        options.update(route_guard=True, route_stop_gate=True, search_prior=route.get('prior'))
    sensors = grounders('http://127.0.0.1:8765', 'http://127.0.0.1:8766')
    env = environment(episode['environment'], directory/'views')
    try:
        if adapted and dataset == 'CityNav':
            invalid = invalid_launch_result(episode,env)
            if invalid:
                save_json(folder/'result.json',invalid)
                return invalid
        agent = agent_type(episode, env, client, sensors['sam3'], directory,
                           max_rounds=max_rounds, grounders=sensors, target_evidence='active',
                           observation_grounder='dino' if dataset=='AVDN' else 'sam3',
                           observation_query_mode='category' if dataset=='CityNav' else 'full', **options)
        if agent.tool_status != dict(sam3='available', dino='available', locate_anything='unavailable'):
            raise RuntimeError('Baseline requires both local SAM3 and Grounding DINO')
        if dataset == 'SatNav':
            if route.get('route'):
                agent.language_route = route['route']
            if route.get('ray'):
                agent.ray, agent.ray_side = route['ray'], route['side']
        result = enable_history(agent, history).run()
        save_json(folder/'result.json', result)
        return result
    finally:
        env.close()


def baseline_arguments(commands):
    p = commands.add_parser('baseline', help='Initialize and navigate one public episode with fresh Qwen 3.7 Flash calls')
    p.add_argument('--input', required=True, type=Path, help='Public episode JSON, one file per instruction')
    p.add_argument('--output', required=True, type=Path, help='New directory for this independent run')
    p.add_argument('--dataset-root', type=Path, default=Path('datasets'))
    p.add_argument('--training-prior', type=Path, help='SatNav prior from training instruction text')
    p.add_argument('--history-policy', type=history_policy, default='off')
    p.add_argument('--adapted', action='store_true', help='Use the shared, fixed dataset adaptations from the Flash history study')


def baseline_command(dataset, args):
    key = os.environ.get('DASHSCOPE_API_KEY') or os.environ.get('API_KEY')
    if not key:
        raise ValueError('Set DASHSCOPE_API_KEY in the process environment')
    if dataset == 'SatNav' and not args.training_prior:
        raise ValueError('Provide the frozen SatNav training-text prior with --training-prior')
    training = load_json(args.training_prior) if args.training_prior else None
    result = run_baseline_episode(dataset, args.input.stem, load_json(args.input), args.output,
                                  args.dataset_root, training, key, history=args.history_policy, adapted=args.adapted)
    print(json.dumps(result, ensure_ascii=False))
