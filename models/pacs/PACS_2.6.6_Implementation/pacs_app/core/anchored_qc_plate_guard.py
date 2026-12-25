"""Prespecified QC-only stronger regularization candidate; not Study adaptation.
Selection on held-out QC injections, conditional on the existing selected family.
No repeated-sample evidence -> no patient offset change. Never mixes material IDs.
"""
import numpy as np

def qc_only_guard(y,h,m,qc,family,baseline,final,fit_response):
    qc=np.asarray(qc,bool); base=np.asarray(baseline,float); old=np.asarray(final,float)
    audit={'attempted':True,'accepted':False,'candidate':'HELP + plate, ridge 32','baseline_family':family,'scope':'QC-only post-calibration, fixed candidate; held-out QC pairs within a confirmed material and across plates; selection evidence, not independent external validation','reason':'not assessed'}
    rows=[]
    def reject(reason):
        audit['reason']=reason;return old.copy(),audit,rows
    if not np.array_equal(base[qc],old[qc]):return reject('Final QC refinement differs from fixed T0; no replacement of accepted refinement.')
    # Multiple same-type material groups are allowed, but their contrasts are never combined.
    # A material with just one QC per plate cannot identify held-out plate effects.
    if m.loc[qc,'material_id'].nunique()!=1:return reject('QC-only candidate requires a single confirmed QC material; analyze QC and LM-QC separately.')
    strata=[]
    for mat,g in m.loc[qc].groupby('material_id',sort=True):
        by=[m.index.get_indexer(v.index) for _,v in g.groupby('plate',sort=True)]
        if len(by)<3 or min(map(len,by))<2:return reject('Need >=3 plates with >=2 same-material QC runs on every plate.')
        strata.append(by)
    if not strata:return reject('No eligible QC material.')
    folds=min(5,min(len(ix) for by in strata for ix in by));Y=y.to_numpy(float)
    for f in range(folds):
        groups=[[int(ix[f]) for ix in by] for by in strata];tr=qc.copy();tr[np.concatenate(groups)]=False
        offsets={'raw':np.zeros_like(Y),'baseline':fit_response(y,h,m,tr,family)[0],'candidate':fit_response(y,h,m,tr,'HELP + plate',ridge=32.)[0]}
        sums={k:0. for k in offsets}; n=0
        for g in groups:
            for u,i in enumerate(g):
                for j in g[u+1:]:
                    ok=np.isfinite(Y[i])&np.isfinite(Y[j]);n+=int(ok.sum())
                    for k,t in offsets.items():
                        v=Y[i,ok]-Y[j,ok]-t[i,ok]+t[j,ok]
                        if not np.isfinite(v).all():return reject('Nonfinite prediction on matched QC cells.')
                        sums[k]+=float(v@v)
        if n<30:return reject('Insufficient matched held-out QC protein pairs.')
        for k,v in sums.items():rows.append(dict(fold=f,model=k,sse=v,n=n,rmse=float(np.sqrt(v/n))))
    a={k:np.array([r['rmse'] for r in rows if r['model']==k]) for k in ('raw','baseline','candidate')}
    def ratio(ref):
        v=a[ref];w=a['candidate'];return np.divide(w,v,out=np.where(w<=1e-12,1.,np.inf),where=v>1e-12)
    a_raw=ratio('raw');a_base=ratio('baseline')
    audit['fold_count']=folds;audit['mean_ratio_vs_raw']=float(a_raw.mean()) if np.isfinite(a_raw).all() else None;audit['mean_ratio_vs_baseline']=float(a_base.mean()) if np.isfinite(a_base).all() else None
    # Prespecified minimum 1% mean reduction vs both, no fold degradation.
    if not all(np.isfinite(r).all() and r.mean()<.99 and r.max()<=1. for r in (a_raw,a_base)):return reject('Cross-plate gate failed: require >=1% mean RMSE improvement versus Raw and existing QC family, no worse fold.')
    cand=fit_response(y,h,m,qc,'HELP + plate',ridge=32.)[0]
    if not np.isfinite(cand[qc]).all():return reject('Nonfinite final candidate.')
    out=old.copy();out[qc]=cand[qc];audit.update(accepted=True,reason='QC-only candidate passed cross-plate gate; all non-QC rows unchanged.');return out,audit,rows
