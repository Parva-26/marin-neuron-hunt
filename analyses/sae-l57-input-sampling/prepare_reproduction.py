"""Prepare the exact archived pilot and pinned inputs for a separate rerun."""
import argparse
import gzip
import json
from pathlib import Path
import shutil
from huggingface_hub import hf_hub_download
import sae_sampling as base
from extend_sampling import PILOT_SHA

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    root = parser.parse_args().root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    source = root / 'pilot_results.json'
    data = gzip.decompress(Path(__file__).with_name('pilot_results.json.gz').read_bytes())
    import hashlib
    base.require(hashlib.sha256(data).hexdigest() == PILOT_SHA, 'Pilot archive mismatch')
    pilot = json.loads(data)
    base.validate_plan(pilot['plan'])
    base.require(not source.exists() or source.read_bytes() == data, 'Existing pilot differs')
    cache = root / 'hf_cache'
    cache.mkdir(exist_ok=True)
    base.require(shutil.disk_usage(cache).free >= pilot['plan']['total_bytes'] + 2*1024**3, 'Insufficient free disk space')
    for f in pilot['plan']['files']:
        path = Path(hf_hub_download(repo_id=f['repo'], repo_type=f['type'], revision=f['revision'], filename=f['path'], cache_dir=cache))
        base.require(path.stat().st_size == f['bytes'] and base.sha(path) == pilot['sha256'][f['path']], 'Cached file mismatch: ' + f['path'])
        print('Verified', f['path'])
    source.write_bytes(data)

if __name__ == '__main__':
    main()
