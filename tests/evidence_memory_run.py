"""Run frozen paired inputs with process-local credentials."""
import argparse
import getpass
import os
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--dataset', choices=['avdn', 'satnav'], required=True)
    replay = parser.add_mutually_exclusive_group()
    replay.add_argument('--prefix-root')
    replay.add_argument('--replay-root', type=Path, help='Reference experiment containing matching variant folders')
    parser.add_argument('--model', choices=['qwen3.7-flash'], default='qwen3.7-flash')
    parser.add_argument('--variants', nargs='+', default=['off', 'full'])
    args = parser.parse_args()
    if not (os.environ.get('DASHSCOPE_API_KEY') or os.environ.get('API_KEY')):
        os.environ['DASHSCOPE_API_KEY'] = getpass.getpass('API key: ')
    os.environ.setdefault('SAM3_URL', 'http://127.0.0.1:8765')
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    for variant in args.variants:
        root = args.root / variant
        prefix_root = args.prefix_root
        if args.replay_root:
            prefix_root = str(args.replay_root / variant / ('avdn' if args.dataset == 'avdn' else ''))
        if args.dataset == 'avdn':
            subprocess.run([sys.executable, '-B', '-m', 'AVDN.navigation', 'run',
                            '--root', str(root), '--budget', str(root / 'budget.json'),
                            '--model', args.model, '--observation-grounder', 'sam3',
                            '--evidence-memory', variant] + (['--prefix-root', prefix_root] if prefix_root else []), check=True)
            import shapely
            if not hasattr(shapely, 'make_valid'):
                from shapely.validation import make_valid
                shapely.make_valid = make_valid
            from AVDN.agent.evaluate import evaluate
            print(evaluate(root / 'avdn'), flush=True)
        else:
            from SatNav.run import run
            from SatNav.evaluate import evaluate
            run(root, model=args.model, route_guidance=True, route_stop_gate=True,
                partial_route=True, search_prior=True, max_rounds=18,
                max_requests=72, evidence_memory=variant, prefix_root=prefix_root)
            print(evaluate(root), flush=True)


if __name__ == '__main__':
    main()
