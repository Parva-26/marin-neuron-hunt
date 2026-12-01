"""Held-out token evaluation of a fixed Marin layer-57 SAE."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
import sae_sampling as base

PILOT_SHA = '17ea2445f7cb0df4df5c665ff8372feea95e2bc43a4ef8d48a196a7c5abb285c'
BUDGETS = (32, 64, 128, 256, 512)
N_PER_DOC = 64
FREQUENT = (3980, 9090, 18337, 35686, 56872)


def select_positions(token_ids, docs, pos, excluded, n=N_PER_DOC):
    chosen = []
    for doc in (0, 1, 2):
        ix = np.flatnonzero(docs == doc)
        ix = ix[np.argsort(pos[ix])]
        base.require(np.array_equal(pos[ix], np.arange(1, 2048)), 'Unexpected document coverage')
        ix = ix[~np.isin(token_ids[ix], excluded)]
        base.require(len(ix) >= n, 'Insufficient new tokens')
        chosen.extend(ix[np.linspace(0, len(ix)-1, n, dtype=int)])
    chosen = np.asarray(chosen)
    base.require(len(np.unique(token_ids[chosen])) == 3*n, 'Duplicate token IDs')
    return chosen


def load_data(paths, excluded):
    import pyarrow as pa
    import pyarrow.parquet as pq
    def read(name): return paths[next(p for p in paths if p.endswith(name))]
    t = pq.read_table(read('/tokens.parquet'), columns=['token_idx','doc_id','pos'], filters=[('doc_id','in',[0,1,2]),('pos','>',0)])
    docs = np.asarray(t['doc_id']); pos = np.asarray(t['pos']); tok = np.asarray(t['token_idx'])
    ix = select_positions(tok, docs, pos, excluded)
    ids, doc_ids = tok[ix], docs[ix]
    def site(s):
        t = pq.read_table(paths[f'{base.PREFIX}/deep/site={s}/layer=57/part-00000.parquet'], columns=['token_idx','vec'], filters=[('token_idx','in',ids.tolist())])
        got = np.asarray(t['token_idx']); base.require(len(got)==len(ids) and len(np.unique(got))==len(got) and set(got)==set(ids),'Dense token mismatch')
        v = t['vec'].combine_chunks(); base.require(pa.types.is_fixed_size_list(v.type) and v.type.list_size==base.WIDTH and not v.null_count and not v.values.null_count,'Invalid dense vector')
        a = v.values.slice(v.offset*base.WIDTH,len(v)*base.WIDTH).to_numpy(zero_copy_only=False).reshape(len(v),base.WIDTH)
        lookup = {int(z):i for i,z in enumerate(got)}
        return a[[lookup[int(z)] for z in ids]].astype(np.float32)
    g,u=site('gate_pre'),site('up'); x=g*np.exp(-np.logaddexp(np.float32(0),-g))*u
    t=pq.read_table(read('/neuron_scale.parquet'), columns=['neuron','scale'], filters=[('layer','=',57)])
    n=np.asarray(t['neuron']); s=np.asarray(t['scale'],dtype=np.float32); o=np.argsort(n)
    base.require(np.array_equal(n[o],np.arange(base.WIDTH)) and np.isfinite(s).all() and (s>0).all(),'Invalid scale table')
    base.require(np.isfinite(x).all(),'Nonfinite activations')
    return x,s[o],ids,doc_ids


def conditions():
    yield 'dense', None, None, None
    yield 'zero', None, None, None
    for k in BUDGETS:
        yield f'atlas_style_{k}', k, 'normalized', None
        yield f'magnitude_{k}', k, 'magnitude', None
        for seed in ((42,43,44) if k==64 else (42,)):
            yield f'random_{k}_seed_{seed}', k, 'random', seed


def latent_metrics(i,v,ri,rv,excluded=()):
    ex=set(excluded); jaccard=[]; cosine=[]
    for a,b,c,d in zip(i,v,ri,rv):
        x={int(k):float(z) for k,z in zip(a,b) if z>0 and k not in ex}
        y={int(k):float(z) for k,z in zip(c,d) if z>0 and k not in ex}
        u=x.keys()|y.keys(); overlap=x.keys()&y.keys()
        jaccard.append(len(overlap)/len(u) if u else None)
        denom=(sum(z*z for z in x.values())*sum(z*z for z in y.values()))**0.5
        cosine.append(sum(x[k]*y[k] for k in overlap)/denom if denom else None)
    def summary(a):
        valid=[z for z in a if z is not None]
        return {'mean':float(np.mean(valid)) if valid else None,'defined':len(valid),'per_token':a}
    return {'jaccard':summary(jaccard),'cosine':summary(cosine)}


def variance_groups(x):
    var=np.square(x.astype(np.float64)-x.mean(axis=0,dtype=np.float64)).sum(0)
    order=np.argsort(-var,kind='stable')
    return [(f'{lo+1}-{hi}',order[lo:hi]) for lo,hi in ((0,10),(10,100),(100,1000),(1000,x.shape[1])) if hi>lo and hi<=x.shape[1]]


def error_totals(x, y, r):
    """Additive squared-error and energy totals for a fixed group of tokens."""
    a = x.astype(np.float64)
    return {
        'target_energy': float(np.square(a).sum()),
        'retained_energy': float(np.square(y, dtype=np.float64).sum()),
        'target_centered_ss': float(np.square(a-a.mean(axis=0)).sum()),
        'sae_squared_error': float(np.square(a-r).sum()),
        'input_only_squared_error': float(np.square(a-y).sum()),
    }


def variance_metrics(x,y,r,groups):
    out={}
    for label,ii in groups:
        a=x[:,ii].astype(np.float64); denom=np.square(a-a.mean(0)).sum()
        totals = error_totals(a, y[:, ii], r[:, ii])
        out[label] = {**totals, 'sae_fvu': base.ratio(totals['sae_squared_error'], denom),
                      'input_only_fvu': base.ratio(totals['input_only_squared_error'], denom)}
    return out


def cached_inputs(root,pilot):
    from huggingface_hub import hf_hub_download
    base.validate_plan(pilot['plan']); paths={}
    for f in pilot['plan']['files']:
        p=Path(hf_hub_download(repo_id=f['repo'],repo_type=f['type'],revision=f['revision'],filename=f['path'],cache_dir=root/'hf_cache',local_files_only=True))
        base.require(p.stat().st_size==f['bytes'] and base.sha(p)==pilot['sha256'][f['path']],f'Input mismatch: {f["path"]}')
        paths[f['path']]=p
        print('Verified',f['path'],flush=True)
    return paths


def verify_pilot(source):
    base.require(base.sha(source) == PILOT_SHA, 'Pilot file hash does not match the reviewed result')
    pilot = json.loads(source.read_text(encoding='utf-8'))
    base.validate_plan(pilot['plan'])
    base.require(len(pilot['token_ids']) == len(set(pilot['token_ids'])) == 48,
                 'Unexpected pilot token IDs')
    c = pilot['latent_codes']['dense']
    i, v = np.asarray(c['indices']), np.asarray(c['values'])
    base.require(i.shape == v.shape == (48, base.K) and np.isfinite(v).all()
                 and (v >= 0).all(), 'Invalid pilot codes')
    ids, counts = np.unique(i[v > 0], return_counts=True)
    base.require(tuple(ids[counts >= 0.9 * len(i)]) == FREQUENT,
                 'Frequent latent set differs from the reviewed pilot')
    return pilot


def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--root',type=Path,required=True); args=ap.parse_args()
    root=args.root.resolve(); source=root/'pilot_results.json'; output=root/'expanded_results.json'
    base.require(not output.exists(),'expanded_results.json already exists; preserve it before another run')
    pilot=verify_pilot(source); paths=cached_inputs(root,pilot)
    w=base.Weights(paths[pilot['plan']['files'][0]['path']]); base.require((w.n,w.d)==(base.LATENTS,base.WIDTH),'Unexpected checkpoint shape')
    x,s,ids,docs=load_data(paths,pilot['token_ids']); groups=variance_groups(x)
    base.require(not np.isin(ids,pilot['token_ids']).any(),'Pilot token overlap')
    start=time.monotonic(); results=[]; codes={}; ref_i=ref_v=None
    schedule=list(conditions()); print(f'{len(ids)} new positions; {len(schedule)} conditions',flush=True)
    # Process up to three conditions together to bound memory while sharing encoder reads.
    for offset in range(0,len(schedule),3):
        batch=schedule[offset:offset+3]; yy=[]
        for name,k,mode,seed in batch:
            yy.append(x if name=='dense' else np.zeros_like(x) if name=='zero' else base.sparse(x,k,mode,s if mode=='normalized' else None,seed if seed is not None else 42)[0])
        i,v=base.encode(w,np.concatenate(yy),base.K); r=base.decode(w,i,v); n=len(x)
        if ref_i is None: ref_i,ref_v=i[:n].copy(),v[:n].copy()
        for j,(name,*_) in enumerate(batch):
            a=slice(j*n,(j+1)*n); ci,cv,cr=i[a],v[a],r[a]
            codes[name]={'indices':ci.tolist(),'values':cv.tolist()}
            for group,mask in [('pooled',np.ones(n,bool))]+[(str(d),docs==d) for d in (0,1,2)]:
                results.append({'condition':name,'document':group,**base.metrics(x[mask],yy[j][mask],cr[mask],ci[mask],cv[mask],ref_i[mask],ref_v[mask]),'error_totals':error_totals(x[mask], yy[j][mask], cr[mask]), 'excluding_frequent':latent_metrics(ci[mask],cv[mask],ref_i[mask],ref_v[mask],FREQUENT),'variance_groups':variance_metrics(x[mask],yy[j][mask],cr[mask],groups)})
            pooled=results[-4]; print(f'{name}: FVU={pooled["dense_target_fvu"]}, cosine={pooled["mean_latent_cosine"]}',flush=True)
    result={'pilot_sha256':PILOT_SHA,'input_sha256':pilot['sha256'],'pilot_plan':pilot['plan'],'expanded_plan':{'layer':57,'tokens_per_doc':N_PER_DOC,'documents':[0,1,2],'latent_k':base.K,'conditions':[{'name':name,'retention':k,'selection':mode,'seed':seed} for name,k,mode,seed in schedule]},'variance_group_neuron_ids':{label:ii.tolist() for label,ii in groups},'source_sha256':{name:base.sha(Path(__file__).resolve().parent/name) for name in ('sae_sampling.py','extend_sampling.py')},'numpy':np.__version__,'tokens_per_doc':N_PER_DOC,'budgets':list(BUDGETS),'excluded_frequent_latents':list(FREQUENT),'elapsed_seconds':time.monotonic()-start,'token_ids':ids.tolist(),'document_ids':docs.tolist(),'results':results,'latent_codes':codes}
    tmp=output.with_suffix('.tmp'); tmp.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8'); tmp.replace(output); print('Saved',output,flush=True)

if __name__=='__main__': main()
