"""Default limits for the shared navigation loop and request journal."""
import hashlib
import json
import shutil
from pathlib import Path

MAX_ROUNDS = 12
MAX_TOOLS_PER_ROUND = 2
MAX_REQUESTS = 48
MAX_OUTPUT_TOKENS = 2048


ROOT = Path(__file__).resolve().parents[1]


class Halt(RuntimeError):
    """A terminal condition recorded in the episode result."""


def sources(packages):
    return sorted(path for package in (*packages, 'navcore')
                  for path in (ROOT / package).rglob('*.py'))


def runtime_hash(*packages):
    files = {path.relative_to(ROOT).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
             for path in sources(packages)}
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def snapshot_sources(destination, *packages):
    for path in sources(packages):
        copy = Path(destination) / path.relative_to(ROOT)
        copy.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, copy)


def replay_prefix(client, path, signature, context, assets, model, system, thinking,
                  thinking_budget, max_tokens, digest, save_json):
    """Reuse a response only while every model-visible input matches in order."""
    source_path = client.prefix_directory / path.name
    raw = source_path.read_bytes() if source_path.is_file() else None
    source = json.loads(raw) if raw is not None else {}
    status = source.get('status')
    replayable = status=='ok' or status=='api_error' and getattr(client,'replay_known_errors',False)
    settings = dict(model=model, system_prompt=system, temperature=0,
                    enable_thinking=thinking, thinking_budget=thinking_budget,
                    max_tokens=max_tokens, response_format={'type':'json_object'})
    if (replayable and all(source.get(key) == value for key, value in settings.items())
            and digest(source.get('context')) == digest(context)
            and [a['sha256'] for a in source.get('assets', [])] == [a['sha256'] for a in assets]):
        metadata = {k: v for k, v in source.items() if k not in
                    ('reservation', 'reservation_cny', 'budget_path', 'reserved_output_tokens')}
        record = dict(metadata, signature=signature, context=context, assets=assets,
                      prefix_replayed=True, prefix_source=str(source_path.resolve()),
                      prefix_source_sha256=hashlib.sha256(raw).hexdigest())
        save_json(path, record)
        if status=='ok':
            client.successful_views.update(a['view_id'] for a in assets)
        return record
    client.prefix_active = False
    save_json(client.directory/'prefix_divergence.json', dict(
        request_index=client.cursor-1, source_exists=raw is not None,
        reason='First request whose model input differs from the reference prefix'))
    return None


def model_context(value):
    # All model-facing image coordinates use [0,1000]. Keep internal pixel geometry
    # in the trace/evaluator, not alongside normalized coordinates in the prompt.
    if isinstance(value,dict):
        if 'backend' in value and 'candidates' in value and 'status' in value:
            # Preserve every validated proposal. Omit transport duplicates and local
            # artifacts; the unmodified service response remains in the tool journal.
            value={k:v for k,v in value.items() if k in (
                'backend','status','candidates','error','note','rejected_candidates')}
        return {k:model_context(v) for k,v in value.items()
                if k not in ('bbox_pixels','pixel_to_world','world_to_raster','mask_path')}
    if isinstance(value,list):return [model_context(v) for v in value]
    return value
