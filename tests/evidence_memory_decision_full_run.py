"""Run the frozen full AVDN decision-only memory ablation."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import getpass
import os
import subprocess
import sys


def main():
    root = Path('out/evidence_memory_decision_only_full_20261114/avdn')
    previous = Path('out/evidence_memory_full_v1_20261113/avdn')
    if not (os.environ.get('DASHSCOPE_API_KEY') or os.environ.get('API_KEY')):
        os.environ['DASHSCOPE_API_KEY'] = getpass.getpass('API key: ')
    os.environ['SAM3_URL'] = 'http://127.0.0.1:8765'
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    os.environ['OMP_NUM_THREADS'] = '1'

    def run_shard(index):
        shard = root / f'shard_{index}'
        with (shard / 'worker.log').open('a', encoding='utf-8') as log:
            for variant in ('off', 'review_evidence', 'review_decision_only'):
                reference = (previous / f'shard_{index}' / variant / 'avdn'
                             if variant != 'review_decision_only' else shard / 'off/avdn')
                command = [sys.executable, '-B', 'tests/evidence_memory_run.py', str(shard),
                           '--dataset', 'avdn', '--variants', variant,
                           '--model', 'qwen3.7-flash', '--prefix-root', str(reference)]
                print(index, variant, 'started', flush=True)
                subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
                print(index, variant, 'completed', flush=True)

    with ThreadPoolExecutor(max_workers=2) as executor:
        list(executor.map(run_shard, range(2)))


if __name__ == '__main__':
    main()
