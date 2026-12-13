# ImageNet-ALIGN cross-dataset experiment; run in the existing T4 session.
def run_imagenet():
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
    out = root/'results/cross_dataset/imagenet_align'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    out.mkdir(parents=True, exist_ok=False)
    from huggingface_hub import hf_hub_download
    rng = np.random.default_rng(42)
    url = 'https://huggingface.co/datasets/vector-index-bench/vibe/blob/main/imagenet-align-640-normalized.hdf5'
    print('Loading ImageNet-ALIGN embeddings from Hugging Face...',flush=True)
    cache = hf_hub_download(repo_id='vector-index-bench/vibe',repo_type='dataset',filename='imagenet-align-640-normalized.hdf5')
    with h5py.File(cache,'r') as f:
        print({k:f[k].shape for k in f.keys()})
        assert f['train'].shape[1]==640
        # Reserve up to 3000 images and an equal number of text queries.
        nq=min(3000, sum(len(f[k]) for k in ['test','learn'] if k in f))
        nq=(nq//4)*4
        assert nq>=400, 'Insufficient text queries for a balanced experiment.'
        print('Queries per modality:',nq,flush=True)
        image_ids=np.sort(rng.choice(len(f['train']),nq,replace=False))
        keep=np.ones(len(f['train']),dtype=bool); keep[image_ids]=False
        X=cp.empty((int(keep.sum()),640),cp.float32)
        pos=0
        for start in range(0,len(keep),20000):
            chunk=f['train'][start:start+20000][keep[start:start+20000]]
            X[pos:pos+len(chunk)]=cp.asarray(chunk,dtype=cp.float32); pos+=len(chunk)
        idq=cp.asarray(f['train'][image_ids],dtype=cp.float32)
        text_parts=[]
        for key in ['test','learn']:
            if key in f:
                take=min(nq-sum(len(a) for a in text_parts),len(f[key]))
                if take: text_parts.append(f[key][np.sort(rng.choice(len(f[key]),take,replace=False))])
        assert sum(len(a) for a in text_parts)==nq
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
    # Balanced disjoint splits: 50% train, 25% validation, 25% test.
    a=rng.permutation(nq); b=rng.permutation(nq)+nq
    train,val,test=[rng.permutation(np.concatenate([a[i:j],b[i:j]])) for i,j in [(0,nq//2),(nq//2,3*nq//4),(3*nq//4,nq)]]
    np.savez(out/'splits.npz',train=train,val=val,test=test,heldout_image_ids=image_ids)
    # Independently verify the recomputed top-10 on a few validation queries.
    print('Checking exact ground truth against independent float64 dot products...',flush=True)
    for qi in val[:3]:
        q64=Q[int(qi)].get().astype(np.float64)
        all_scores=np.empty(len(X),dtype=np.float64)
        for j in range(0,len(X),20000):
            chunk=X[j:j+20000].get().astype(np.float64)
            all_scores[j:j+len(chunk)]=chunk@q64
        expected=np.argpartition(all_scores,-10)[-10:]
        overlap=len(set(expected.tolist()) & set(GT[int(qi)].get().tolist()))
        print('GT overlap:',overlap,'/10',flush=True)
        assert overlap>=9, 'Ground truth check failed; investigate metric or ties.'
        del all_scores,chunk
    print('Building ImageNet-ALIGN index...',flush=True)
    t = time.perf_counter()
    index = cagra.build(cagra.IndexParams(metric='inner_product',graph_degree=64,intermediate_graph_degree=128,build_algo='nn_descent'),X)
    sync(); build_seconds=time.perf_counter()-t
    print('Building ImageNet-ALIGN centroids...',flush=True)
    centers=kmeans_gpu(X,k=256,iters=15,sample=100000,seed=42)
    np.save(out/'centroids.npy',centers.get())
    def search(q,L,k=10):
        d,n=cagra.search(cagra.SearchParams(itopk_size=L,algo='auto'),index,cp.ascontiguousarray(q),k)
        return cp.asarray(d),cp.asarray(n)
    def recall(n,g):
        return (n[:,:10,None]==g[:,None,:10]).any(axis=1).mean(axis=1).get()
    # Preflight baseline before spending time training and benchmarking.
    pre=[]
    for L in [48,128,256]:
        _,nn=search(Q[val[:256]],L)
        r=recall(nn,GT[val[:256]])
        pre.append({'itopk_size':L,'recall_pct':float(100*r.mean())})
    pre=pd.DataFrame(pre); pre.to_csv(out/'baseline_preflight.csv',index=False); display(pre)
    if pre.iloc[-1].recall_pct<80:
        print('WARNING: low baseline recall; inspect graph quality and metric before interpreting results.',flush=True)
    print('Training ImageNet-ALIGN selector...',flush=True)
    fs,labels=[],[]
    for ids in np.array_split(train,5):
        q=Q[ids]; g=GT[ids]
        d,n=search(q,48,32); _,n2=search(q,256)
        fs.append(feats_py(d,q,centers).get())
        labels.append((recall(n2,g)-recall(n,g)>=0.1-1e-9).astype(int))
    F,y=np.concatenate(fs),np.concatenate(labels)
    assert len(np.unique(y))==2, 'No positive/negative label variation.'
    scaler=StandardScaler().fit(F)
    lr=LogisticRegression(max_iter=3000,random_state=42).fit(scaler.transform(F),y)
    scores=lr.decision_function(scaler.transform(F))
    joblib.dump({'scaler':scaler,'model':lr,'train_scores':scores},out/'selector.joblib')
    print('Feature scales:',scaler.scale_,flush=True)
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
    # Check score and classification parity on ALL validation queries, at all tested thresholds.
    # No tolerance is used to excuse different selected query IDs.
    print('Checking corrected fused kernel...',flush=True)
    checks=[]
    for s in range(0,len(val),1024):
        q=Q[val[s:s+1024]]; d,_=search(q,48,32)
        ref=score_unfused(d,q).get()
        for frac in [.1,.2,.25,.3,.4,.5]:
            thr=float(np.quantile(scores,1-frac))
            z,flag=score_fused(d,q,thr); zz=z.get(); ff=flag.get().astype(bool)
            assert np.isfinite(zz).all() and np.isfinite(ref).all()
            mismatch=int(np.count_nonzero(ff!=(ref>thr)))
            checks.append({'batch_start':s,'fraction':frac,'queries':len(q),'max_abs_score_error':float(np.max(np.abs(zz-ref))),'mismatches':mismatch})
    check=pd.DataFrame(checks); check.to_csv(out/'selector_verification.csv',index=False); display(check)
    assert check.mismatches.sum()==0, 'Still mismatched: stop before benchmarking and send verification table.'
    print('Selector decisions match on all validation queries at all tested thresholds.',flush=True)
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
    methods={f'CAGRA {L}':dict(L=L) for L in [32,48,64,96,128,160,192,256]}
    for frac in [.1,.2,.25,.3,.4,.5]:
        for mode in ['unfused','fused']:
            methods[f'V4 {frac:.2f} {mode}']=dict(L=48,fraction=frac,selector=mode)
    def evaluate(ids,methods,split):
        q=cp.ascontiguousarray(Q[ids]); g=GT[ids]; rows=[]
        for opts in methods.values(): timed(q,**opts)
        for repeat in range(3):
            for name in rng.permutation(list(methods)):
                nn,hard,lat,elapsed=timed(q,**methods[name]); r=recall(nn,g)
                rows.append({'Method':name,'Repeat':repeat+1,'Recall (%)':100*r.mean(),'ID recall (%)':100*r[ids<nq].mean(),'OOD recall (%)':100*r[ids>=nq].mean(),'QPS':len(ids)/elapsed,'Mean latency (ms)':lat.mean(),'p95 latency (ms)':np.percentile(lat,95),'Rerun (%)':100*hard.mean()})
            pd.DataFrame(rows).to_csv(out/f'{split}_raw.csv',index=False)
            print(split, 'repeat',repeat+1,'/3 complete',flush=True)
        summary=pd.DataFrame(rows).groupby('Method',as_index=False).median(numeric_only=True).drop(columns='Repeat')
        summary.to_csv(out/f'{split}_summary.csv',index=False)
        return summary
    (out/'settings.json').write_text(json.dumps({'dataset_url':url,'metric':'inner_product','batch_size':1024,'repeats':3,'build_seconds':build_seconds,'training_positive_fraction':float(y.mean()),'queries_per_modality':nq,'test_methods':methods,'timing':'offline batch admission to synchronized result','note':'same graph and dataset-trained selector for both implementations; fused selector uses separate reference norm reduction and centroid GEMM'},indent=2))
    v=evaluate(val,methods,'validation')
    selected={}
    for _,a in v[v.Method.str.endswith(' fused')].iterrows():
        eligible=v[v.Method.str.startswith('CAGRA') & (v['Recall (%)']>=a['Recall (%)']-.1)]
        if not eligible.empty: selected[a.Method]=eligible.loc[eligible.QPS.idxmax()].Method
    (out/'validation_selected_baselines.json').write_text(json.dumps(selected,indent=2))
    t=evaluate(test,methods,'test')
    display(v.round(3)); display(t.round(3))
    pairs=[]
    for frac in [.1,.2,.25,.3,.4,.5]:
        a=t[t.Method==f'V4 {frac:.2f} unfused'].iloc[0]; b=t[t.Method==f'V4 {frac:.2f} fused'].iloc[0]
        pairs.append({'Fraction':frac,'Recall change (pp)':b['Recall (%)']-a['Recall (%)'],'QPS change (%)':100*(b.QPS/a.QPS-1),'Mean latency reduction (%)':100*(1-b['Mean latency (ms)']/a['Mean latency (ms)']),'p95 reduction (%)':100*(1-b['p95 latency (ms)']/a['p95 latency (ms)'])})
    comparison=pd.DataFrame(pairs); comparison.to_csv(out/'fusion_comparison.csv',index=False); display(comparison.round(3))
    # Choose the fastest fixed baseline meeting the adaptive validation recall
    # minus 0.1 percentage points, before examining test comparisons.
    pairs=[]
    for _,a in v[v.Method.str.endswith(' fused')].iterrows():
        eligible=v[v.Method.str.startswith('CAGRA') & (v['Recall (%)']>=a['Recall (%)']-.1)]
        if eligible.empty: continue
        b=eligible.loc[eligible.QPS.idxmax()]
        at=t[t.Method==a.Method].iloc[0]; bt=t[t.Method==b.Method].iloc[0]
        pairs.append({'Adaptive':a.Method,'Baseline':b.Method,'Validation recall gap (pp)':a['Recall (%)']-b['Recall (%)'],'Test recall gap (pp)':at['Recall (%)']-bt['Recall (%)'],'Test QPS change (%)':100*(at.QPS/bt.QPS-1),'Test mean latency reduction (%)':100*(1-at['Mean latency (ms)']/bt['Mean latency (ms)']),'Test p95 latency reduction (%)':100*(1-at['p95 latency (ms)']/bt['p95 latency (ms)'])})
    matched=pd.DataFrame(pairs); matched.to_csv(out/'baseline_comparison.csv',index=False); display(matched.round(3))
    fig,ax=plt.subplots(figsize=(9,5))
    for mode,marker in [('CAGRA','o'),('unfused','s'),('fused','^')]:
        sub=t[t.Method.str.startswith('CAGRA')] if mode=='CAGRA' else t[t.Method.str.endswith(' '+mode)]
        ax.scatter(sub['Recall (%)'],sub.QPS,label=mode,marker=marker)
    ax.set(xlabel='Recall@10 (%)',ylabel='Queries per second',title='ImageNet-ALIGN: same-graph selector comparison (test)'); ax.legend(); fig.tight_layout(); fig.savefig(out/'recall_qps.png',dpi=180); plt.show()
    print('Saved ImageNet-ALIGN fusion results:',out)
run_imagenet()
