"""Paired input-sampling pilot for the released Marin layer-57 SAE."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import re
import struct
import time

import numpy as np

ATLAS = 'Station-house/marin-32b-neuron-atlas'
ATLAS_REV = '6402b9eb747e285b2809d0c51a1b1b8bc2da27a8'
MODEL = 'alxcspr/stationhouse'
CHECKPOINT = 'sae_L57w64_final_s21000'
PREFIX = 'pilot/fineweb-1m'
WIDTH, LATENTS, K, RETAIN = 27648, 65536, 32, 64
SEEDS = (42, 43, 44)
ATLAS_FILES = [f'{PREFIX}/summaries/{name}.parquet' for name in ('tokens','neuron_scale')]+[f'{PREFIX}/deep/site={site}/layer=57/part-00000.parquet' for site in ('gate_pre','up')]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(8*1024*1024), b''):
            h.update(b)
    return h.hexdigest()


def top_ids(scores, k):
    # Stable descending ordering, lower index first on ties.
    return np.argsort(-scores, kind='stable', axis=1)[:, :k]


def sparse(x, k, mode, scale=None, seed=42):
    require(x.ndim == 2 and np.isfinite(x).all() and 0 < k <= x.shape[1], 'Invalid input or budget')
    if mode == 'normalized':
        require(scale.shape == (x.shape[1],) and np.isfinite(scale).all() and (scale > 0).all(), 'Invalid scale')
        ids = top_ids(np.abs(x)/scale, k)
    elif mode == 'magnitude':
        ids = top_ids(np.abs(x), k)
    elif mode == 'random':
        rng = np.random.default_rng(seed)
        ids = np.stack([rng.choice(x.shape[1], k, replace=False) for _ in x])
    else:
        raise ValueError(mode)
    y = np.zeros_like(x)
    np.put_along_axis(y, ids, np.take_along_axis(x, ids, 1), 1)
    return y, ids


class Weights:
    """Read-only memory mapping of the four checkpoint tensors."""
    def __init__(self, path):
        self.path = Path(path)
        with self.path.open('rb') as f:
            n = struct.unpack('<Q', f.read(8))[0]
            require(0 < n <= 10_000_000, 'Invalid safetensors header length')
            self.header = json.loads(f.read(n))
        self.base = 8+n
        self.maps = {}
        for name in ('encoder.weight','encoder.bias','W_dec','b_dec'):
            t = self.header[name]
            dt = {'BF16':'<u2','F16':'<f2','F32':'<f4'}[t['dtype']]
            a,b = t['data_offsets']
            require(0 <= a <= b <= self.path.stat().st_size-self.base, 'Invalid tensor offsets')
            require(b-a == np.prod(t['shape'])*np.dtype(dt).itemsize, 'Invalid tensor size')
            self.maps[name] = np.memmap(self.path, dtype=dt, mode='r', offset=self.base+a, shape=tuple(t['shape']))
        self.n, self.d = self.maps['encoder.weight'].shape
        require(self.maps['W_dec'].shape == (self.n,self.d) and self.maps['encoder.bias'].shape == (self.n,) and self.maps['b_dec'].shape == (self.d,), 'Inconsistent checkpoint tensor shapes')

    def get(self, name, rows=slice(None)):
        x = np.asarray(self.maps[name][rows])
        if self.header[name]['dtype'] == 'BF16':
            return (x.astype(np.uint32) << 16).view(np.float32)
        return x.astype(np.float32)


def encode(w, x, k, chunk=512):
    """TopK preactivations, ReLU, and deterministic tie breaking."""
    require(x.ndim == 2 and x.shape[1] == w.d and 0 < k <= w.n and chunk > 0, 'Invalid encoder shape or budget')
    b = w.get('b_dec'); bias = w.get('encoder.bias')
    xc = (x-b).astype(np.float32)
    vals = np.empty((len(x),0),np.float32); ids = np.empty((len(x),0),np.int64)
    for start in range(0,w.n,chunk):
        stop = min(start+chunk,w.n)
        pre = xc @ w.get('encoder.weight',slice(start,stop)).T + bias[start:stop]
        require(np.isfinite(pre).all(), 'Nonfinite encoder outputs')
        v = np.concatenate((vals,pre),axis=1)
        i = np.concatenate((ids,np.broadcast_to(np.arange(start,stop),pre.shape)),axis=1)
        # Existing candidates precede new larger indices; lexsort handles ties explicitly.
        order = np.lexsort((i,-v),axis=1)[:,:k]
        vals = np.take_along_axis(v,order,1); ids = np.take_along_axis(i,order,1)
    return ids,np.maximum(vals,0)


def decode(w, ids, vals):
    out = np.tile(w.get('b_dec'),(len(ids),1))
    for j,(ii,vv) in enumerate(zip(ids,vals)):
        use = vv > 0
        if use.any():
            out[j] += vv[use] @ w.get('W_dec',ii[use])
    require(np.isfinite(out).all(),'Nonfinite reconstruction')
    return out


def ratio(a,b):
    return float(a/b) if b > 0 else None


def metrics(x,y,recon,ids,vals,ref_ids,ref_vals):
    x64 = x.astype(np.float64); err = x64-recon
    var = np.square(x64-x64.mean(axis=0)).sum(axis=0)
    sqerr = np.square(err).sum(axis=0)
    ok = var > 0
    overlaps,cosines = [],[]
    for i,v,ri,rv in zip(ids,vals,ref_ids,ref_vals):
        a = dict(zip(i[v>0].tolist(),v[v>0].tolist())); b = dict(zip(ri[rv>0].tolist(),rv[rv>0].tolist()))
        union = a.keys() | b.keys(); inter = a.keys() & b.keys()
        if union: overlaps.append(len(inter)/len(union))
        na = sum(z*z for z in a.values()); nb = sum(z*z for z in b.values())
        if na and nb: cosines.append(sum(a[t]*b[t] for t in inter)/(na*nb)**0.5)
    return {'tokens':len(x),'raw_energy_retention':ratio(np.square(y,dtype=np.float64).sum(),np.square(x64).sum()),
            'dense_target_fvu':ratio(sqerr.sum(),var.sum()),
            'input_only_fvu':ratio(np.square(x64-y).sum(),var.sum()),
            'median_neuron_r2':float(np.median(1-sqerr[ok]/var[ok])) if ok.any() else None,
            'variable_neurons':int(ok.sum()),'mean_positive_latents':float((vals>0).sum(axis=1).mean()),
            'mean_latent_jaccard':float(np.mean(overlaps)) if overlaps else None,'jaccard_defined_tokens':len(overlaps),
            'mean_latent_cosine':float(np.mean(cosines)) if cosines else None,'cosine_defined_tokens':len(cosines)}


def inventory(cache):
    from huggingface_hub import HfApi
    api = HfApi()
    m = api.model_info(MODEL, files_metadata=True)
    d = api.dataset_info(ATLAS, revision=ATLAS_REV, files_metadata=True)
    require(d.sha == ATLAS_REV and bool(m.sha),'Could not pin revisions')
    matches = [s for s in m.siblings if CHECKPOINT in s.rfilename.split('/') and s.rfilename.endswith('/sae.safetensors') and s.rfilename.startswith('sae-64k/')]
    require(len(matches)==1, f'Expected one exact checkpoint; found {[s.rfilename for s in matches]}')
    files = [{'repo':MODEL,'type':'model','revision':m.sha,'path':matches[0].rfilename,'bytes':matches[0].size}]
    lookup = {s.rfilename:s for s in d.siblings}
    for path in ATLAS_FILES:
        require(path in lookup, f'Missing atlas file: {path}')
        files.append({'repo':ATLAS,'type':'dataset','revision':ATLAS_REV,'path':path,'bytes':lookup[path].size})
    require(all(isinstance(f['bytes'],int) and f['bytes']>0 for f in files),'File sizes unavailable')
    cache.mkdir(parents=True,exist_ok=True)
    return {'files':files,'total_bytes':sum(f['bytes'] for f in files),'free_bytes':shutil.disk_usage(cache).free,
            'layer':57,'tokens_per_doc':16,'documents':[0,1,2],'random_seeds':list(SEEDS),'retention':RETAIN,'latent_k':K}


def validate_plan(plan):
    """Reject changed experiment settings, invalid file records and excessive downloads."""
    require(isinstance(plan, dict), 'Invalid manifest')
    expected = {'layer': 57, 'tokens_per_doc': 16, 'documents': [0, 1, 2],
                'random_seeds': list(SEEDS), 'retention': RETAIN, 'latent_k': K}
    require(all(plan.get(k) == v for k, v in expected.items()), 'Manifest settings changed')
    files = plan.get('files')
    require(isinstance(files, list) and len(files) == 5 and
            all(isinstance(f, dict) for f in files), 'Invalid file inventory')
    model = files[0]
    path = model.get('path', '')
    require(isinstance(path, str) and path.startswith('sae-64k/') and
            CHECKPOINT in path.split('/') and path.endswith('/sae.safetensors') and
            all(p not in ('', '.', '..') for p in path.split('/')) and '\\' not in path,
            'Unexpected checkpoint path')
    require(model.get('repo') == MODEL and model.get('type') == 'model' and
            isinstance(model.get('revision'), str) and
            re.fullmatch(r'[0-9a-f]{40}', model['revision']) is not None,
            'Invalid model revision or repository')
    for record, expected_path in zip(files[1:], ATLAS_FILES):
        require(record.get('repo') == ATLAS and record.get('type') == 'dataset' and
                record.get('revision') == ATLAS_REV and record.get('path') == expected_path,
                'Atlas file or revision changed')
    require(all(type(f.get('bytes')) is int and f['bytes'] > 0 for f in files),
            'Invalid file size')
    total = sum(f['bytes'] for f in files)
    require(type(plan.get('total_bytes')) is int and plan['total_bytes'] == total,
            'Manifest total does not match file sizes')
    require(total <= 12*1024**3, 'Download exceeds 12 GiB limit')


def load_plan(path):
    plan = json.loads(path.read_text(encoding='utf-8'))
    validate_plan(plan)
    return plan


def load_data(paths):
    import pyarrow as pa
    import pyarrow.parquet as pq
    def read(name): return paths[next(p for p in paths if p.endswith(name))]
    t = pq.read_table(read('/tokens.parquet'),columns=['token_idx','doc_id','pos'],filters=[('doc_id','in',[0,1,2]),('pos','>',0)])
    docs = np.asarray(t['doc_id']); pos = np.asarray(t['pos']); tok = np.asarray(t['token_idx'])
    selected = []
    for doc in (0,1,2):
        ii = np.flatnonzero(docs==doc); ii=ii[np.argsort(pos[ii])]
        require(np.array_equal(pos[ii],np.arange(1,2048)), 'Unexpected document coverage')
        selected.extend(ii[np.linspace(0,len(ii)-1,16,dtype=int)])
    selected=np.asarray(selected); ids=tok[selected]; doc_ids=docs[selected]
    require(len(np.unique(ids))==48,'Duplicate selected tokens')
    def site(s):
        p=paths[f'{PREFIX}/deep/site={s}/layer=57/part-00000.parquet']
        t=pq.read_table(p,columns=['token_idx','vec'],filters=[('token_idx','in',ids.tolist())])
        got=np.asarray(t['token_idx']); require(len(got)==len(ids) and len(np.unique(got))==len(ids) and set(got)==set(ids),'Dense token mismatch')
        v=t['vec'].combine_chunks(); require(pa.types.is_fixed_size_list(v.type) and v.type.list_size==WIDTH and not v.null_count and not v.values.null_count,'Invalid dense vector')
        a=v.values.slice(v.offset*WIDTH,len(v)*WIDTH).to_numpy(zero_copy_only=False).reshape(len(v),WIDTH)
        ix={int(z):i for i,z in enumerate(got)}
        return a[[ix[int(z)] for z in ids]].astype(np.float32)
    g=site('gate_pre'); u=site('up'); x=g*np.exp(-np.logaddexp(np.float32(0),-g))*u
    t=pq.read_table(read('/neuron_scale.parquet'),columns=['neuron','scale'],filters=[('layer','=',57)])
    n=np.asarray(t['neuron']); s=np.asarray(t['scale'],dtype=np.float32); o=np.argsort(n)
    require(np.array_equal(n[o],np.arange(WIDTH)) and np.isfinite(s).all() and (s>0).all(),'Invalid scale table')
    require(np.isfinite(x).all(),'Nonfinite activations')
    return x,s[o],ids,doc_ids


def run(plan,cache,out):
    from huggingface_hub import hf_hub_download
    validate_plan(plan)
    cache.mkdir(parents=True, exist_ok=True)
    require(shutil.disk_usage(cache).free >= plan['total_bytes']+2*1024**3,
            'Insufficient free disk space')
    paths={}; hashes={}
    for f in plan['files']:
        p=Path(hf_hub_download(repo_id=f['repo'],repo_type=f['type'],revision=f['revision'],filename=f['path'],cache_dir=cache))
        require(p.stat().st_size==f['bytes'],'Downloaded size mismatch')
        paths[f['path']]=p; hashes[f['path']]=sha(p)
    w=Weights(paths[plan['files'][0]['path']]); require((w.n,w.d)==(LATENTS,WIDTH),'Unexpected checkpoint shape')
    x,s,ids,docs=load_data(paths)
    variants={'dense':x,'atlas_style_64':sparse(x,RETAIN,'normalized',s)[0],'magnitude_64':sparse(x,RETAIN,'magnitude')[0]}
    variants.update({f'random_64_seed_{seed}':sparse(x,RETAIN,'random',seed=seed)[0] for seed in SEEDS})
    # Scan the encoder once for all paired conditions. No full latent matrix or weights loaded in RAM.
    names=list(variants); all_x=np.concatenate(list(variants.values()),axis=0); start=time.monotonic()
    ii,vv=encode(w,all_x,K); r=decode(w,ii,vv); n=len(x)
    results=[]
    for j,name in enumerate(names):
        a=slice(j*n,(j+1)*n)
        for group,mask in [('pooled',np.ones(n,bool))]+[(str(d),docs==d) for d in (0,1,2)]:
            results.append({'condition':name,'document':group,**metrics(x[mask],variants[name][mask],r[a][mask],ii[a][mask],vv[a][mask],ii[:n][mask],vv[:n][mask])})
    result={'plan':plan,'sha256':hashes,'numpy':np.__version__,'elapsed_seconds':time.monotonic()-start,'token_ids':ids.tolist(),'document_ids':docs.tolist(),'results':results,
            'latent_codes':{name:{'indices':ii[j*n:(j+1)*n].tolist(),
                                  'values':vv[j*n:(j+1)*n].tolist()}
                            for j,name in enumerate(names)}}
    tmp=out.with_suffix('.tmp'); tmp.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8'); tmp.replace(out)
    print(json.dumps(results,indent=2)); print('Saved',out)


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--run',action='store_true'); p.add_argument('--cache',type=Path,default=Path('hf_cache')); p.add_argument('--output',type=Path,default=Path('pilot_results.json')); args=p.parse_args()
    manifest = Path('pilot_manifest.json')
    if args.run:
        require(manifest.is_file(), 'Run the metadata check first')
        plan = load_plan(manifest)
        print(json.dumps(plan, indent=2), flush=True)
        run(plan, args.cache, args.output)
    else:
        plan = inventory(args.cache)
        print(json.dumps(plan, indent=2), flush=True)
        validate_plan(plan)
        manifest.write_text(json.dumps(plan, indent=2, allow_nan=False)+'\n', encoding='utf-8')
        print('Metadata only. No weight or activation files downloaded.')


if __name__=='__main__': main()
