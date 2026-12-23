"""Local REHiRA experiments. All paths are relative to the project root."""
import hashlib, os, json
from pathlib import Path
DATA = Path(os.environ.get('REHIRA_DATA', 'data'))
OUT = Path('results')
OUT.mkdir(exist_ok=True)
def digest(path):
    with open(path,'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def save(name, value):
    (OUT/name).write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf8')
