# This is to make sure that editing any files in modules makes a new cache

import hashlib
from pathlib import Path

from joblib import Memory


def code_version():
    digest = hashlib.md5()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        digest.update(path.read_bytes())
    return digest.hexdigest()[:10]


memory = Memory(f"cache/{code_version()}", verbose=0)
