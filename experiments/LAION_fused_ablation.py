# Section 10B — LAION fused-selector ablation; run in the existing T4 session.
def run_laion():
    import time, json, os
    from pathlib import Path
    from datetime import datetime, timezone
    import numpy as np
    import pandas as pd
    import cupy as cp
    import h5py, requests, joblib
    import matplotlib.pyplot as plt
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from cuvs.neighbors import cagra
    from gpu_bench_v4 import kmeans_gpu, feats_py, _FUSED_SRC
    from IPython.display import display
    root = Path('/content/drive/MyDrive/VectorDB_Final')
    out = root/'results/cross_dataset/laion_clip_fusion'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    out.mkdir(parents=True, exist_ok=False)
    from huggingface_hub import hf_hub_download
    rng = np.random.default_rng(42)
    url = 'https://huggingface.co/datasets/vector-index-bench/vibe/blob/main/laion-clip-512-normalized.hdf5'
    print('Loading LAION embeddings from Hugging Face...',flush=True)
    cache = hf_hub_download(repo_id='vector-index-bench/vibe',repo_type='dataset',filename='laion-clip-512-normalized.hdf5')
    with h5py.File(cache,'r') as f:
        print({k:f[k].shape for k in f.keys()})
        assert f['train'].shape[1]==512
        # Reserve 3000 random images; use 3000 text queries across test/learn.
        image_ids=np.sort(rng.choice(len(f['train']),3000,replace=False))
        keep=np.ones(len(f['train']),dtype=bool); keep[image_ids]=False
        X=cp.empty((int(keep.sum()),512),cp.float32)
        pos=0
        for start in range(0,len(keep),20000):
            chunk=f['train'][start:start+20000][keep[start:start+20000]]
            X[pos:pos+len(chunk)]=cp.asarray(chunk,dtype=cp.float32); pos+=len(chunk)
        idq=cp.asarray(f['train'][image_ids],dtype=cp.float32)
        text_parts=[]
        for key in ['test','learn']:
            if key in f:
                take=min(3000-sum(len(a) for a in text_parts),len(f[key]))
                if take: text_parts.append(f[key][np.sort(rng.choice(len(f[key]),take,replace=False))])
        assert sum(len(a) for a in text_parts)==3000
        Q=cp.concatenate([idq,cp.asarray(np.concatenate(text_parts),dtype=cp.float32)])
    del idq,text_parts
    assert bool(cp.isfinite(X).all()) and bool(cp.isfinite(Q).all())
    # Exact inner-product ground truth, recomputed because image holdouts were removed.
    print('Computing exact ground truth...',flush=True)
    GT=cp.empty((len(Q),10),cp.uint32)
    for start in range(0,len(Q),32):
        q=Q[start:start+32]; best=cp.full((len(q),10),-cp.inf,cp.float32); ids=cp.zeros((len(q),10),cp.int64)
        for j in range(0,len(X),100000):
            sim=q@X[j:j+100000].T
            ix=cp.argpartition(sim,-10,axis=1)[:,-10:]
            score=cp.take_along_axis(sim,ix,axis=1)
            allscore=cp.concatenate([best,score],axis=1); allids=cp.concatenate([ids,ix+j],axis=1)
            pick=cp.argpartition(allscore,-10,axis=1)[:,-10:]
            best=cp.take_along_axis(allscore,pick,axis=1); ids=cp.take_along_axis(allids,pick,axis=1)
        GT[start:start+len(q)]=ids.astype(cp.uint32)
    sync=cp.cuda.runtime.deviceSynchronize
    # Balanced, disjoint splits: 1500+1500 training, 750+750 each validation/test.
    a=rng.permutation(3000); b=rng.permutation(3000)+3000
    train,val,test=[rng.permutation(np.concatenate([a[i:j],b[i:j]])) for i,j in [(0,1500),(1500,2250),(2250,3000)]]
    np.savez(out/'splits.npz',train=train,val=val,test=test,heldout_image_ids=image_ids)
    print('Building LAION index...',flush=True)
    t = time.perf_counter()
    index = cagra.build(cagra.IndexParams(metric='inner_product',graph_degree=64,intermediate_graph_degree=128,build_algo='nn_descent'),X)
    sync(); build_seconds=time.perf_counter()-t
    # Reuse the prior trained model and centroids, even if the folder was moved.
    candidates = [root/'results/cross_dataset'/name/'20261129T200906_087250Z'
                  for name in ['laion_clip','sift1m']]
    previous = next((p for p in candidates if (p/'selector.joblib').exists()
                     and (p/'centroids.npy').exists()), None)
    assert previous is not None, 'Cannot locate the successful LAION run.'
    old_splits = np.load(previous/'splits.npz')
    for key, arr in [('train',train),('val',val),('test',test),('heldout_image_ids',image_ids)]:
        assert np.array_equal(old_splits[key],arr), f'Split mismatch: {key}'
    saved = joblib.load(previous/'selector.joblib')
    scaler,lr,scores = saved['scaler'],saved['model'],saved['train_scores']
    centers = cp.ascontiguousarray(cp.asarray(np.load(previous/'centroids.npy'),dtype=cp.float32))
    print('Loaded original LAION model and centroids. No retraining.',flush=True)
    print('Feature scales:', scaler.scale_,flush=True)
    def search(q,L,k=10):
        d,n=cagra.search(cagra.SearchParams(itopk_size=L,algo='auto'),index,cp.ascontiguousarray(q),k)
        return cp.asarray(d),cp.asarray(n)
    def recall(n,g):
        return (n[:,:10,None]==g[:,None,:10]).any(axis=1).mean(axis=1).get()
    mu,sd,w=[cp.asarray(a,dtype=cp.float64) for a in (scaler.mean_,scaler.scale_,lr.coef_[0])]
    bias=np.float64(lr.intercept_[0])
    # Keep the reference CuPy norm reduction: unit-normalized CLIP vectors have
    # almost constant norms; tiny rounding differences may be amplified by scaling.
    # Compute distance variance stably, and use double precision for model scores.
    src = _FUSED_SRC.replace('const float* q, const int dim,','const float* qnorm, const int dim,')
    src = src.replace('const float* mu, const float* sd, const float* w, const float b, const int nf,','const double* mu, const double* sd, const double* w, const double b, const int nf,')
    src = src.replace('const float thr, float* score,','const double thr, double* score,')
    start = src.index('    float m =')
    end = src.index('    float f[10];',start)
    src = src[:start] + """    double m = 0.0, var = 0.0;
    for (int j=0; j<kf; j++) m += (double)di[j];
    m /= kf;
    for (int j=0; j<kf; j++) { double delta = (double)di[j] - m; var += delta * delta; }
    var /= kf;
""" + src[end:]
    src = src.replace('f[5] = var > 0.f ? sqrtf(var) : 0.f;', 'f[5] = (float)sqrt(var);')
    src = src.replace('f[6] = sqrtf(qn);','f[6] = qnorm[i];')
    src = src.replace('float z = b;', 'double z = b;')
    kernel=cp.RawKernel(src,'score_kernel')
    (out/'selector_kernel.cu').write_text(src)
    def score_unfused(d,q):
        features=feats_py(d,q,centers).astype(cp.float64)
        return ((features-mu)/sd)@w+bias
    def score_fused(d,q,thr):
        q=cp.ascontiguousarray(q,dtype=cp.float32); d=cp.ascontiguousarray(d,dtype=cp.float32)
        cs=cp.ascontiguousarray(q@centers.T)
        qnorm=cp.ascontiguousarray(cp.sqrt((q*q).sum(axis=1)))
        n=len(q); z=cp.empty(n,cp.float64); flag=cp.empty(n,cp.uint8)
        kernel(((n+127)//128,),(128,),(d,np.int32(32),qnorm,np.int32(q.shape[1]),cs,np.int32(256),mu,sd,w,bias,np.int32(10),np.float64(thr),z,flag,np.int32(n)))
        return z,flag
    def select(d,q,thr,selector):
        if selector=='fused':
            _,flag=score_fused(d,q,thr)
            return cp.flatnonzero(flag).get()
        return cp.flatnonzero(score_unfused(d,q)>thr).get()
    # Check score and classification parity on ALL validation queries, at both thresholds.
    # No tolerance is used to excuse different selected query IDs.
    print('Checking corrected fused kernel...',flush=True)
    checks=[]
    for s in range(0,len(val),1024):
        q=Q[val[s:s+1024]]; d,_=search(q,48,32)
        ref=score_unfused(d,q).get()
        for frac in [.25,.5]:
            thr=float(np.quantile(scores,1-frac))
            z,flag=score_fused(d,q,thr); zz=z.get(); ff=flag.get().astype(bool)
            assert np.isfinite(zz).all() and np.isfinite(ref).all()
            mismatch=int(np.count_nonzero(ff!=(ref>thr)))
            checks.append({'batch_start':s,'fraction':frac,'queries':len(q),'max_abs_score_error':float(np.max(np.abs(zz-ref))),'mismatches':mismatch})
    check=pd.DataFrame(checks); check.to_csv(out/'selector_verification.csv',index=False); display(check)
    assert check.mismatches.sum()==0, 'Still mismatched: stop before benchmarking and send verification table.'
    print('Selector decisions match on all validation queries at both thresholds.',flush=True)
    def timed(q,L,fraction=None,window=1024,selector="unfused"):
        n=len(q); hard=np.zeros(n,bool); admitted=np.zeros(n); completed=np.full(n,np.nan)
        sync(); t0=time.perf_counter(); result=cp.empty((n,10),cp.uint32)
        pool=[]; first=None; count=0
        if fraction is not None: thr=float(np.quantile(scores,1-fraction))
        for s in range(0,n,1024):
            e=min(s+1024,n); admitted[s:e]=time.perf_counter()
            if fraction is None:
                _,nn=search(q[s:e],L); result[s:e]=nn; sync(); completed[s:e]=time.perf_counter(); continue
            d,nn=search(q[s:e],48,32); result[s:e]=nn[:,:10]
            ids=select(d,q[s:e],thr,selector)+s; sync(); completed[s:e]=time.perf_counter(); completed[ids]=np.nan; hard[ids]=True
            if len(ids):
                pool.append(ids); count+=len(ids)
                if first is None: first=s
            if count and (count>=1024 or e-first>=window or e==n):
                allids=np.concatenate(pool)
                for j in range(0,count,1024):
                    sub=allids[j:j+1024]; gi=cp.asarray(sub); _,nn=search(q[gi],256); result[gi]=nn; sync(); completed[sub]=time.perf_counter()
                pool=[]; count=0; first=None
        sync(); elapsed=time.perf_counter()-t0
        assert np.isfinite(completed).all()
        return result,hard,(completed-admitted)*1000,elapsed
    methods={f'CAGRA {L}':dict(L=L) for L in [96,128,160,192]}
    for frac in [.25,.5]:
        for mode in ['unfused','fused']:
            methods[f'V4 {frac:.2f} {mode}']=dict(L=48,fraction=frac,selector=mode)
    def evaluate(ids,methods,split):
        q=cp.ascontiguousarray(Q[ids]); g=GT[ids]; rows=[]
        for opts in methods.values(): timed(q,**opts)
        for repeat in range(3):
            for name in rng.permutation(list(methods)):
                nn,hard,lat,elapsed=timed(q,**methods[name]); r=recall(nn,g)
                rows.append({'Method':name,'Repeat':repeat+1,'Recall (%)':100*r.mean(),'ID recall (%)':100*r[ids<3000].mean(),'OOD recall (%)':100*r[ids>=3000].mean(),'QPS':len(ids)/elapsed,'Mean latency (ms)':lat.mean(),'p95 latency (ms)':np.percentile(lat,95),'Rerun (%)':100*hard.mean()})
            pd.DataFrame(rows).to_csv(out/f'{split}_raw.csv',index=False)
            print(split, 'repeat',repeat+1,'/3 complete',flush=True)
        summary=pd.DataFrame(rows).groupby('Method',as_index=False).median(numeric_only=True).drop(columns='Repeat')
        summary.to_csv(out/f'{split}_summary.csv',index=False)
        return summary
    (out/'settings.json').write_text(json.dumps({'dataset_url':url,'metric':'inner_product','batch_size':1024,'repeats':3,'build_seconds':build_seconds,'model_source':str(previous),'test_methods':methods,'timing':'offline batch admission to synchronized result','note':'same rebuilt graph and saved selector for both implementations; fused selector uses separate reference norm reduction and centroid GEMM'},indent=2))
    v=evaluate(val,methods,'validation'); t=evaluate(test,methods,'test')
    display(v.round(3)); display(t.round(3))
    pairs=[]
    for frac in [.25,.5]:
        a=t[t.Method==f'V4 {frac:.2f} unfused'].iloc[0]; b=t[t.Method==f'V4 {frac:.2f} fused'].iloc[0]
        pairs.append({'Fraction':frac,'Recall change (pp)':b['Recall (%)']-a['Recall (%)'],'QPS change (%)':100*(b.QPS/a.QPS-1),'Mean latency reduction (%)':100*(1-b['Mean latency (ms)']/a['Mean latency (ms)']),'p95 reduction (%)':100*(1-b['p95 latency (ms)']/a['p95 latency (ms)'])})
    comparison=pd.DataFrame(pairs); comparison.to_csv(out/'fusion_comparison.csv',index=False); display(comparison.round(3))
    fig,ax=plt.subplots(figsize=(9,5))
    for mode,marker in [('CAGRA','o'),('unfused','s'),('fused','^')]:
        sub=t[t.Method.str.startswith('CAGRA')] if mode=='CAGRA' else t[t.Method.str.endswith(' '+mode)]
        ax.scatter(sub['Recall (%)'],sub.QPS,label=mode,marker=marker)
    ax.set(xlabel='Recall@10 (%)',ylabel='Queries per second',title='LAION: same-graph selector comparison (test)'); ax.legend(); fig.tight_layout(); fig.savefig(out/'recall_qps.png',dpi=180); plt.show()
    print('Saved LAION fusion results:',out)
run_laion()
