"""Run in the existing 03_latency_and_cross_dataset Colab kernel after sections 1–6."""
def run_online():
    import time, json
    from pathlib import Path
    from datetime import datetime, timezone
    import numpy as np
    import pandas as pd
    import cupy as cp
    import matplotlib.pyplot as plt
    from IPython.display import display
    from gpu_bench_v4 import FusedSelector
    g=globals()
    required=['ROOT','queries_t2i','gt_t2i','is_ood_t2i','test_ids','v4_models','C','v4_search','query_recall']
    missing=[k for k in required if k not in g]
    if missing: raise RuntimeError('Run T2I notebook sections 1–6 first: '+str(missing))
    root=Path(g['ROOT']); search=g['v4_search']; sync=cp.cuda.runtime.deviceSynchronize
    ids=np.asarray(g['test_ids']); Q=cp.ascontiguousarray(g['queries_t2i'][ids]); GT=g['gt_t2i'][ids]; ood=np.asarray(g['is_ood_t2i'])[ids]
    N=len(ids); max_batch=1024; batch_wait=.002; repeats=3
    methods={'CAGRA 128':(128,None,None,None),'CAGRA 160':(160,None,None,None),'CAGRA 192':(192,None,None,None),'V4 original':(48,.40,8192,None),'V4 improved':(48,.25,1024,None),'V4 deadline':(48,.25,1024,.005)}
    profiles=[('Poisson 1000',1000),('Poisson 5000',5000),('Poisson 10000',10000),('Poisson 20000',20000),('Bursty 1000/20000',None)]
    out=root/'results/online'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ'); out.mkdir(parents=True)
    (out/'settings.json').write_text(json.dumps(dict(methods=methods,profiles=profiles,repeats=repeats,max_batch=max_batch,batch_wait_ms=2,deadline_ms=5,split='previously used held-out T2I test queries; exploratory follow-up',timing='real wall clock GPU execution, synthetic scheduled arrivals, single nonpreemptive worker; no networking',seed=42),indent=2))
    def trace(profile,rate,rep):
        rng=np.random.default_rng(42+rep)
        gaps=rng.exponential(1.,N)
        if rate is None:
            # Alternating blocks of 250 requests, not fixed time intervals.
            rates=np.where((np.arange(N)//250)%2==0,1000.,20000.)
        else: rates=rate
        a=np.cumsum(gaps/rates); a-=a[0]
        return a,rng.permutation(N)
    def trial(arr,order,opts):
        L,fraction,window,deadline=opts
        selector=None
        if fraction is not None:
            mdl=g['v4_models'][L]; thr=float(np.quantile(mdl['train_scores'],1-fraction)); selector=FusedSelector(mdl,thr,g['C'])
        q=cp.ascontiguousarray(Q[order]); result=cp.empty((N,10),cp.uint32)
        started=np.full(N,np.nan); finished=np.full(N,np.nan); selected=np.full(N,np.nan); rerun_start=np.full(N,np.nan); hard=np.zeros(N,bool)
        pool=[]; first=None; pos=0; peak=0; batches=[]
        sync(); t0=time.perf_counter()
        def now(): return time.perf_counter()-t0
        def flush():
            nonlocal pool,first
            for offset in range(0,len(pool),max_batch):
                sub=np.asarray(pool[offset:offset+max_batch],dtype=np.int64); gi=cp.asarray(sub); rerun_start[sub]=now()
                _,nn=search(cp.ascontiguousarray(q[gi]),256); result[gi]=nn; sync(); finished[sub]=now()
            pool=[]; first=None
        while pos<N or pool:
            t=now(); ready=int(np.searchsorted(arr,t,side='right')); peak=max(peak,ready-pos+len(pool))
            # Deadline is a scheduling trigger, not a hard latency guarantee.
            if pool and (len(pool)>=max_batch or pos-first>=window or (deadline is not None and t-selected[pool[0]]>=deadline) or pos==N):
                flush(); continue
            available=ready-pos
            if pos<N and available>0 and (available>=max_batch or t-arr[pos]>=batch_wait or ready==N):
                end=min(pos+max_batch,ready); sub=slice(pos,end); started[sub]=now(); batches.append(end-pos)
                if selector is None:
                    _,nn=search(q[sub],L); result[sub]=nn; sync(); finished[sub]=now()
                else:
                    d,nn=search(q[sub],L,32); result[sub]=nn[:,:10]
                    local=cp.asarray(selector(d,q[sub],pos)).get().astype(np.int64).reshape(-1); sync(); t=now()
                    assert np.all((local>=0)&(local<end-pos))
                    chosen=local+pos; finished[sub]=t; finished[chosen]=np.nan; selected[chosen]=t; hard[chosen]=True
                    if len(chosen):
                        if first is None: first=pos
                        pool.extend(chosen.tolist())
                pos=end; continue
            wake=[]
            if pos<N:
                wake.append(arr[pos]+batch_wait)
                if ready<N: wake.append(arr[min(N-1,pos+max_batch-1)])
                if available==0: wake.append(arr[pos])
            if pool and deadline is not None: wake.append(selected[pool[0]]+deadline)
            delay=min(wake)-now() if wake else 0
            if delay>0.0002: time.sleep(delay-0.0001)
        elapsed=now(); assert np.isfinite(finished).all() and np.all(finished>=arr)
        r=g['query_recall'](result,GT[order]).get(); lat=(finished-arr)*1000; queue=(started-arr)*1000; pool_wait=(rerun_start-selected)*1000
        metrics={'Recall (%)':100*r.mean(),'ID recall (%)':100*r[~ood[order]].mean(),'OOD recall (%)':100*r[ood[order]].mean(),'Completed QPS':N/elapsed,'Offered QPS':(N-1)/arr[-1],'Mean latency (ms)':lat.mean(),'p50 (ms)':np.percentile(lat,50),'p95 (ms)':np.percentile(lat,95),'p99 (ms)':np.percentile(lat,99),'Queue mean (ms)':queue.mean(),'Pool wait p95 (ms)':np.percentile(pool_wait[hard],95) if hard.any() else np.nan,'Hard p95 (ms)':np.percentile(lat[hard],95) if hard.any() else np.nan,'Over 50ms (%)':100*(lat>50).mean(),'Rerun (%)':100*hard.mean(),'Peak pending (sampled)':peak,'Mean batch':np.mean(batches),'Drain (ms)':1000*max(0,finished.max()-arr[-1])}
        frame=pd.DataFrame({'Query ID':ids[order],'OOD':ood[order],'Arrival (s)':arr,'Start (s)':started,'Finish (s)':finished,'Rerun':hard,'Recall':r,'Latency (ms)':lat,'Pool wait (ms)':pool_wait})
        return metrics,frame
    # Warm up all search paths without including warmup in results.
    for L,f,w,d in methods.values():
        search(Q[:128],L,32 if f is not None else 10)
        if f is not None:
            mdl=g['v4_models'][L]; sel=FusedSelector(mdl,float(np.quantile(mdl['train_scores'],1-f)),g['C']); ds,_=search(Q[:128],L,32); sel(ds,Q[:128],0); search(Q[:128],256)
    sync(); rows=[]; frames=[]
    for profile,rate in profiles:
        for rep in range(repeats):
            arr,order=trace(profile,rate,rep)
            for name in np.random.default_rng(123+rep).permutation(list(methods)):
                metrics,frame=trial(arr,order,methods[name]); rows.append(dict(Profile=profile,Method=name,Repeat=rep+1,**metrics)); frames.append(frame.assign(Profile=profile,Method=name,Repeat=rep+1))
                pd.DataFrame(rows).to_csv(out/'raw_trials.csv',index=False)
            print(profile,'repeat',rep+1,'/',repeats,flush=True)
    pd.concat(frames,ignore_index=True).to_csv(out/'per_query.csv.gz',index=False,compression='gzip')
    summary=pd.DataFrame(rows).drop(columns='Repeat').groupby(['Profile','Method'],sort=False).median(numeric_only=True).reset_index(); summary.to_csv(out/'summary.csv',index=False); display(summary.round(3))
    for metric in ['Mean latency (ms)','p95 (ms)','Completed QPS','Recall (%)']:
        fig,ax=plt.subplots(figsize=(12,5)); summary.pivot(index='Profile',columns='Method',values=metric).reindex([p[0] for p in profiles])[list(methods)].plot.bar(ax=ax); ax.set_ylabel(metric); ax.set_title('T2I simulated online arrivals'); ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(out/(metric.split(' (')[0].replace(' ','_')+'.png'),dpi=200); plt.show(); plt.close(fig)
    print('Saved online results:',out)
run_online()
