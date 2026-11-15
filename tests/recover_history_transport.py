"""Archive new transport-error tails while preserving successful replay prefixes."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import shutil


def recover(root, apply=False):
    workspace = Path(__file__).resolve().parents[1]
    root = root.resolve()
    root.relative_to(workspace / 'out')
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    recovered = []
    for directory in sorted(root.glob('shard_*/*/episodes/*')):
        requests = sorted(path for path in (directory / 'requests').glob('*.json') if path.stem.isdigit())
        failed = []
        for path in requests:
            record = json.loads(path.read_text(encoding='utf-8'))
            if record['status'] == 'pending':
                raise RuntimeError(f'Unresolved pending request: {path}')
            if record['status'] == 'api_error' and not record.get('prefix_replayed'):
                failed.append(path)
        if not failed:
            continue
        first = int(failed[0].stem)
        shard = directory.parents[2]
        destination = shard / f'transport_recovery_{stamp}' / (directory.parent.parent.name + '_' + directory.name)
        files = [path for path in requests if int(path.stem) >= first]
        files.extend(path for path in (directory / 'result.json', directory / 'trace.json') if path.exists())
        recovered.append(dict(episode_id=directory.name, variant=directory.parent.parent.name,
                              first_request=first, archived_requests=sum(path.parent.name == 'requests' for path in files)))
        if apply:
            destination.relative_to(root)
            destination.mkdir(parents=True, exist_ok=False)
            for path in files:
                path.resolve().relative_to(root)
                shutil.move(str(path), str(destination / path.name))
            evaluation = directory.parent.parent / 'evaluation.json'
            if evaluation.exists():
                shutil.move(str(evaluation), str(destination / 'previous_evaluation.json'))
    report = dict(applied=apply, root=str(root), recoveries=recovered)
    if apply:
        (root / f'transport_recovery_{stamp}.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--apply', action='store_true')
    args = parser.parse_args()
    recover(args.root, args.apply)
