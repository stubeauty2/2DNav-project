import hashlib
import json
from pathlib import Path
from ..initialization.cli import save_json, read_jsonl, write_jsonl

def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,allow_nan=False).encode()).hexdigest()

def runtime_hash():
    from navcore.runtime import runtime_hash as hash_sources
    return hash_sources('CityNav')

def load_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

