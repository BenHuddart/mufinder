"""Opt-in pytest plugin for shard one's independent, unsplit collection."""

import hashlib
import json
from pathlib import Path


def pytest_collection_finish(session):
    ids = sorted(item.nodeid for item in session.items)
    payload = json.dumps(ids).encode()
    Path(".test_ids.shard-1").write_bytes(payload)
    print(f"Collected {len(ids)} IDs, SHA256 {hashlib.sha256(payload).hexdigest()}")
