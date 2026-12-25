"""Technical latent factors learned ONLY from repeated identical materials.
No cross-patient endogenous alignment. Heldout material loadings are fitted on
other materials, and target protein scores are estimated from other proteins.
Observed per-material log2 means are preserved relative to fixed QC normalization.
This stage cannot be transferred to singleton materials without separate evidence.
"""
import json
import numpy as np
import pandas as pd
from study_transfer import _metric,_score,_passes

CONFIGS=[('fixed',0,0.)]+[(src,rank,w) for src in ('raw','residual') for rank in (1,2,4,8) for w in (.5,1.)]

def _center(A,ids):
    v=A[ids]; ok=np.isfinite(v); n=ok.sum(0); mu=np.divide(np.nansum(v,0),n,out=np.zeros(v.shape[1]),where=n>0)
    return np.where(ok&(n>=2)[None,:],v-mu,np.nan)

def _loadings(res,groups,train,maxrank):
    A=np.concatenate([res[k] for k in train],axis=0); nmat=sum((np.isfinite(res[k]).sum(0)>=2) for k in train)
    eligible=nmat>=3; Z=np.nan_to_num(A,nan=0.); Z[:,~eligible]=0
    if Z.shape[0]>200:
        from sklearn.utils.extmath import randomized_svd
        _,sv,vt=randomized_svd(Z,n_components=min(maxrank,min(Z.shape)),n_iter=7,random_state=183)
        keep=sv>max(1e-5,sv[0]*1e-4)
        return vt[keep].T,eligible
    G=Z@Z.T; ev,V=np.linalg.eigh(G);keep=np.flatnonzero(ev>max(1e-10,ev[-1]*1e-8))[-maxrank:][::-1]
    if not len(keep):return np.zeros((A.shape[1],0)),eligible
    L=(Z.T@V[:,keep])/np.sqrt(ev[keep])[None,:]
    return L,eligible

def _predict(res,loading,eligible,folds,rank):
    if loading.shape[1]<rank:return None
    L=loading[:,:rank];n,p=res.shape;pred=np.zeros((n,p));ok=np.isfinite(res);nobs=ok.sum(0)
    for k in np.unique(folds):
        target=folds==k;anchors=(folds!=k)&eligible
        if anchors.sum()<max(20,5*rank):return None
        for i in range(n):
            a=anchors&ok[i]
            if a.sum()<max(20,5*rank):return None
            X=L[a];G=X.T@X;rhs=X.T@res[i,a]
            v=np.linalg.solve(G+.10*np.eye(rank),rhs);pred[i,target]=L[target]@v
    pred[:,~eligible]=0
    pred[:,nobs<2]=0
    # Center using observation mask only, not target intensities.
    avg=np.divide(np.sum(np.where(ok,pred,0.),0),nobs,out=np.zeros(p),where=nobs>0)
    pred-=avg;pred[:,nobs<2]=0
    return pred

def _label(cfg):return 'fixed' if cfg[0]=='fixed' else f'{cfg[0]}_rank{cfg[1]}_weight{cfg[2]:g}'

def repeat_latent(y,m,base,prior,transfer_audit,p,seed):
    """Nested donor/material + cross-protein validation of repeat-only refinement.
    Base is QC-only T0, prior is the independently chosen Study transport output.
    Keep prior on singletons. Never estimate biological signal from disease groups.
    """
    p.mkdir(parents=True,exist_ok=True);Y=y.to_numpy(float);A=Y-base;plates=m.plate.to_numpy();st=m.role.eq('study');
    audit={'attempted':False,'accepted':False,'scope':'Nested held-out material loading training; five disjoint protein folds within target material; same-material observed log2 mean preservation relative to QC T0; internal, not external validation','min_proteins':40,'min_crossplate_materials':9,'anchor_ridge':.10,'policy':'Must improve mean cross-plate RMSE vs QC T0 by 1%, vs raw by 1%, improve >=60% materials; worst <=1.10 or max excess <=0.05 log2; within <=1.02 when available; compare accepted Study transfer on matched materials.'}
    def finish(out,**kw):
        audit.update(kw);(p/'repeat_latent_audit.json').write_text(json.dumps(audit,indent=2,allow_nan=False));return out,audit
    if Y.shape[1]<40:return finish(prior,reason='Fewer than 40 proteins; cross-protein anchor prediction withheld')
    groups={}
    for mat,g in m.loc[st].groupby('material_id',sort=True):
        if 'biological_group' in g and g.biological_group.dropna().nunique()>1:continue
        ids=m.index.get_indexer(g.index)
        if len(ids)>=2 and len(set(plates[ids]))>=2 and ((np.isfinite(Y[ids]).sum(0)>=2).sum()>=40):groups[str(mat)]=ids
    audit['n_materials']=len(groups)
    if len(groups)<9:return finish(prior,reason='Insufficient independent cross-plate repeated materials')
    estimated=int(sum(len(v) for v in groups.values())*Y.shape[1]*8*len(CONFIGS));audit['estimated_candidate_bytes']=estimated
    if estimated>384*1024**2:return finish(prior,reason='Repeat-latent candidate memory guard; no new repeat-only adjustment')
    audit['attempted']=True;res={src:{k:_center(M,v) for k,v in groups.items()} for src,M in [('raw',Y),('residual',A)]}
    # Frozen deterministic protein partitions; each target protein never participates in its scores.
    rng=np.random.default_rng(seed+1984);protein_folds=np.empty(Y.shape[1],int);protein_folds[rng.permutation(Y.shape[1])]=np.arange(Y.shape[1])%5
    keys=np.random.default_rng(seed+732).permutation(sorted(groups));
    def folds(keys):return [list(v) for v in np.array_split(keys,3) if len(v)]
    def predictions(train,te):
        # Returns offsets relative to fixed T0 for each candidate, only on held-out materials.
        loads={src:_loadings(res[src],groups,train,8) for src in res};out={cfg:{} for cfg in CONFIGS}
        for k in te:
            ix=groups[k];valid=np.isfinite(Y[ix]);nobs=valid.sum(0)
            bm=np.divide(np.sum(np.where(valid,base[ix],0.),0),nobs,out=np.zeros(Y.shape[1]),where=nobs>0)
            # Raw-derived contrast replaces rather than double-subtracts fixed T0 contrasts.
            bcenter=base[ix]-bm;out[CONFIGS[0]][k]=np.zeros_like(base[ix])
            for src in res:
                L,eligible=loads[src]
                for rank in (1,2,4,8):
                    pred=_predict(res[src][k],L,eligible,protein_folds,rank)
                    for w in (.5,1.):
                        if pred is None:inc=np.zeros_like(base[ix])
                        else:
                            inc=w*(pred-bcenter if src=='raw' else pred)
                            inc[:,~eligible|(nobs<2)]=0
                        out[(src,rank,w)][k]=inc
        return out
    def rows_for(pr,te,fold):
        rows=[]
        for cfg,by_mat in pr.items():
            for k in te:
                ix=groups[k];aa=A[ix];bb=aa-by_mat[k];rr=_metric(aa,bb,np.arange(len(ix)),plates[ix],k,_label(cfg),fold);rows.extend(rr)
        for k in te:
            ix=groups[k];rows.extend(_metric(A[ix],Y[ix],np.arange(len(ix)),plates[ix],k,'raw',fold))
        return rows
    def choose(pool):
        rows=[]
        for f,te in enumerate(folds(pool)):
            tr=[k for k in pool if k not in te]
            if len(tr)<3:continue
            rows.extend(rows_for(predictions(tr,te),te,f))
        good=[]
        for cfg in CONFIGS[1:]:
            a=_score(rows,_label(cfg));b=_score(rows,_label(cfg),'raw')
            if _passes(a) and b is not None and b['cross_ratio']<.99:good.append((a['cross_ratio'],cfg))
        return min(good,key=lambda r:r[0])[1] if good else CONFIGS[0],rows
    oof=[];choices=[];oof_offsets=np.zeros_like(base)
    for f,te in enumerate(folds(keys)):
        tr=[k for k in keys if k not in te];cfg,inner=choose(tr);pd.DataFrame(inner).to_csv(p/f'repeat_latent_inner_{f}.csv',index=False)
        pred=predictions(tr,te);sub={CONFIGS[0]:pred[CONFIGS[0]]}
        # Compute explicit fixed and selected, even if selected is fixed.
        for k in te:
            ix=groups[k];inc=pred[cfg][k];oof_offsets[ix]=base[ix]+inc
            for name,B in [('fixed',A[ix]),('raw',Y[ix]),('selected',A[ix]-inc)]:oof.extend(_metric(A[ix],B,np.arange(len(ix)),plates[ix],k,name,f))
        choices.append({'fold':f,'training_materials':tr,'heldout_materials':te,'selected':_label(cfg)})
    pd.DataFrame(oof).to_csv(p/'repeat_latent_outer_material_cv.csv',index=False);(p/'repeat_latent_folds.json').write_text(json.dumps(choices,indent=2))
    ii=np.concatenate(list(groups.values()));pd.DataFrame(oof_offsets[ii],index=y.index[ii],columns=y.columns).to_csv(p/'repeat_latent_crossfit_offsets.csv')
    a=_score(oof,'selected');b=_score(oof,'selected','raw');audit.update(outer_score=a,outer_vs_raw=b)
    if not _passes(a) or b is None or b['cross_ratio']>=.99:return finish(prior,reason='Repeat-latent nested material gate failed; prior Study offsets retained')
    if transfer_audit.get('accepted'):
        # Only compare cross-fit performance of two fully specified policies on the same materials/cells.
        tp=p/'study_transfer_outer_material_cv.csv'
        if not tp.is_file():return finish(prior,reason='Cannot compare accepted Study transfer policy')
        t=pd.read_csv(tp);q=pd.DataFrame(oof);t=t[(t.model=='selected')&(t.scope=='cross')].set_index('material_id');q=q[(q.model=='selected')&(q.scope=='cross')].set_index('material_id')
        if set(t.index)!=set(q.index) or not np.array_equal(t.loc[q.index,'n'],q.n):return finish(prior,reason='Repeat-latent and Study transfer evaluated different materials/cells')
        ratio=float(np.mean(q.rmse.to_numpy()/np.maximum(t.loc[q.index,'rmse'].to_numpy(),1e-12)));audit['mean_ratio_to_accepted_transfer']=ratio
        if ratio>=.99:return finish(prior,reason='Repeat-latent did not beat accepted Study transport by 1% on cross-fit materials')
    cfg,inner=choose(keys);pd.DataFrame(inner).to_csv(p/'repeat_latent_final_tuning.csv',index=False)
    if cfg[0]=='fixed':return finish(prior,reason='No full-training repeat-latent candidate')
    pred=predictions(list(keys),list(keys))[cfg];out=prior.copy();inc=np.zeros_like(base);meanerr=0.
    for k in keys:
        ix=groups[k];delta=pred[k];out[ix]=base[ix]+delta;inc[ix]=delta
        ok=np.isfinite(Y[ix]);cnt=ok.sum(0);avg=np.divide(np.sum(np.where(ok,delta,0.),0),cnt,out=np.zeros(Y.shape[1]),where=cnt>0);meanerr=max(meanerr,float(np.max(np.abs(avg))))
    if meanerr>1e-9:return finish(prior,reason='Observed same-material mean preservation failed')
    pd.DataFrame(inc,index=y.index,columns=y.columns).to_csv(p/'repeat_latent_increment.csv')
    return finish(out,accepted=True,selected=_label(cfg),observed_material_mean_change_max_log2=meanerr,applied_repeated_runs=len(ii),reason='Repeat-specific latent correction accepted by nested held-out materials and cross-protein inference. Singleton offsets unchanged. Final refit on all training materials is descriptive.')
