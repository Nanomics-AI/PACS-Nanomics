"""Exact leave-one-protein-out technical score estimation on held-out materials.
Research candidate: no singleton inference, no disease labels, no change to QC.
Loads are trained without the target material. Ridge score for each observed
protein excludes that protein via the analytic ridge hat-matrix downdate.
Final offsets are the selected out-of-fold offsets, not in-sample refits.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from repeat_latent import _center, _loadings, _predict
from study_transfer import _metric, _score, _passes

RANKS=(1,2,4,8)
CONFIGS=[('fixed','fixed',0,0.)]+[(method,src,r,w) for method in ('fold','lopo','masked') for src in ('raw','residual') for r in RANKS for w in (.5,1.)]

def name(c):
    return 'fixed' if c[0]=='fixed' else f'{c[0]}_{c[1]}_r{c[2]}_w{c[3]:g}'

def exact_lopo(res,loading,eligible,rank,ridge=.10,min_anchors=None):
    """Predict the observed-target-excluded ridge score for every protein.
    A protein is supported only if every run that observed it has sufficient
    other observed anchors. Missing entries are not used to estimate scores.
    Returns (prediction, target support), with observed within-material means
    of the predictions equal to zero. Missing targets receive no prediction
    if the group has insufficient matched observations. No target outcomes
    enter its own held-out score or final centering, except the observed mask.
    """
    n,p=res.shape; pred=np.zeros_like(res); ok=np.isfinite(res); obs=ok.sum(0)
    supported=eligible.copy()&(obs>=2)
    if loading.shape[1]<rank:return pred,np.zeros(p,bool)
    L=loading[:,:rank];need=max(20,5*rank) if min_anchors is None else min_anchors
    I=np.eye(rank)
    for i in range(n):
        a=eligible&ok[i]; cnt=int(a.sum()); enough=(cnt-a.astype(int))>=need
        supported &= ~ok[i] | enough
        if cnt<need:continue
        X=L[a];G=X.T@X+ridge*I;v=np.linalg.solve(G,X.T@res[i,a]);f=L@v
        # Sherman-Morrison leave-one-out: remove l_j l_j^T and l_j y_j.
        influence=np.einsum('ij,ji->i',X,np.linalg.solve(G,X.T));den=1.-influence
        stable=den>1e-9
        inds=np.flatnonzero(a);supported[inds[~stable]]=False
        f[inds[stable]]=(f[inds[stable]]-influence[stable]*res[i,inds[stable]])/den[stable]
        f[inds[~stable]]=0.;pred[i]=np.where(enough,f,0.)
    avg=np.divide(np.where(ok,pred,0.).sum(0),obs,out=np.zeros(p),where=obs>0)
    pred-=avg;pred[:,~supported]=0.
    return pred,supported

def masked_loadings(res,groups,train,rank,iterations=8,ridge=.1):
    """Fit observed-only contrast ALS; no missing residual is assigned a target.
    Orthogonalize final protein span for the matched held-out score ridge.
    Both factor blocks use a positive ridge and exact conditional solves.
    """
    A=np.concatenate([res[k] for k in train],axis=0);L,eligible=_loadings(res,groups,train,rank)
    if L.shape[1]<rank:return L,eligible
    O=np.isfinite(A)&eligible[None,:];Z=np.where(O,A,0.);I=np.eye(rank);V=L[:,:rank].copy()
    # Balanced initial scale; orthonormal protein span alone may yield huge scores.
    U=Z@V;scale=np.sqrt(np.maximum(np.linalg.norm(U,axis=0),1e-6));U/=scale;V*=scale
    for _ in range(iterations):
        G=np.einsum('np,pk,pl->nkl',O,V,V,optimize=True)+ridge*I
        U=np.linalg.solve(G,(Z@V)[...,None])[...,0]
        G=np.einsum('np,nk,nl->pkl',O,U,U,optimize=True)+ridge*I
        V=np.linalg.solve(G,(Z.T@U)[...,None])[...,0];V[~eligible]=0.
    if not np.isfinite(V).all():return np.zeros((A.shape[1],0)),eligible
    Q,s,_=np.linalg.svd(V,full_matrices=False);keep=s>max(1e-9,s[0]*1e-6)
    return Q[:,keep],eligible

def run_candidate(y,m,base,prior,p,seed=183,prior_rows=None,min_improvement=.01):
    p=Path(p);p.mkdir(parents=True,exist_ok=True);Y=y.to_numpy(float);A=Y-base;st=m.role.eq('study').to_numpy();plates=m.plate.to_numpy();groups={}
    audit={'attempted':False,'accepted':False,'research_only':True,'scope':'Nested held-out biological materials and exact leave-target-protein-out score; research candidate offsets are outer-fold predictions; established output unchanged. QC and singleton offsets unchanged. Internal developmental validation only.'}
    def finish(reason,out=prior,**kw):
        audit.update(reason=reason,**kw);(p/'lopo_audit.json').write_text(json.dumps(audit,indent=2,allow_nan=False));return out,audit
    if Y.shape[1]<22:return finish('Insufficient proteins for independent technical scores')
    for k,g in m.loc[st].groupby('material_id',sort=True):
        ix=m.index.get_indexer(g.index)
        if len(ix)>=2 and len(set(plates[ix]))>=2 and (np.isfinite(Y[ix]).sum(0)>=2).sum()>=22:groups[str(k)]=ix
    if len(groups)<9:return finish('Insufficient independently repeated Study materials',n_materials=len(groups))
    if sum(map(len,groups.values()))*Y.shape[1]*8*len(CONFIGS)>384*1024**2:return finish('Candidate memory guard')
    audit.update(attempted=True,n_materials=len(groups),n_proteins=Y.shape[1])
    res={src:{k:_center(M,v) for k,v in groups.items()} for src,M in [('raw',Y),('residual',A)]}
    rng=np.random.default_rng(seed+1984);pf=np.empty(Y.shape[1],int);pf[rng.permutation(Y.shape[1])]=np.arange(Y.shape[1])%5
    keys=list(np.random.default_rng(seed+732).permutation(sorted(groups)))
    def folds(ks):return [list(v) for v in np.array_split(ks,3) if len(v)]
    def predictions(train,te):
        loads={s:_loadings(res[s],groups,train,8) for s in res}; masked={(s,r):masked_loadings(res[s],groups,train,r) for s in res for r in RANKS};ret={c:{} for c in CONFIGS}
        for k in te:
            ix=groups[k];ok=np.isfinite(Y[ix]);n=ok.sum(0);bm=np.divide(np.where(ok,base[ix],0.).sum(0),n,out=np.zeros(Y.shape[1]),where=n>0);bc=base[ix]-bm
            ret[CONFIGS[0]][k]=base[ix].copy()
            for method in ('fold','lopo','masked'):
                for src in res:
                    L,eligible=loads[src]
                    for rank in RANKS:
                        if method in ('lopo','masked'):
                            LL,ee=masked[(src,rank)] if method=='masked' else (L,eligible)
                            pred,support=exact_lopo(res[src][k],LL,ee,rank)
                        else:
                            pred=_predict(res[src][k],L,eligible,pf,rank);support=eligible&(n>=2) if pred is not None else np.zeros(Y.shape[1],bool)
                            if pred is None:pred=np.zeros_like(base[ix])
                        delta=pred-bc if src=='raw' else pred
                        delta[:,~support]=0.
                        for w in (.5,1.):ret[(method,src,rank,w)][k]=base[ix]+w*delta
        return ret
    def rows_for(pr,te,f):
        rr=[]
        for k in te:
            ix=groups[k];ll=np.arange(len(ix));aa=Y[ix];rr+=_metric(aa,aa,ll,plates[ix],k,'raw',f)
            for c in CONFIGS:rr+=_metric(aa,aa-pr[c][k],ll,plates[ix],k,name(c),f)
        return rr
    def choose(pool):
        rr=[]
        for f,te in enumerate(folds(pool)):
            tr=[k for k in pool if k not in te];rr+=rows_for(predictions(tr,te),te,f)
        def select(method):
            good=[]
            for c in CONFIGS[1:]:
                if c[0]!=method:continue
                a=_score(rr,name(c),'fixed');b=_score(rr,name(c),'raw')
                if _passes(a) and _passes(b):good.append((a['cross_ratio'],c))
            return min(good,key=lambda z:z[0])[1] if good else CONFIGS[0]
        return select('fold'),select('lopo'),select('masked')
    outer=[];allrows=[];choices=[];proposed=prior.copy();masked_proposed=prior.copy();fold_proposed=prior.copy()
    for f,te in enumerate(folds(keys)):
        tr=[k for k in keys if k not in te];b,c,d=choose(tr);pr=predictions(tr,te);rr=rows_for(pr,te,f);allrows+=rr
        for label,cfg in [('legacy_nested',b),('lopo_nested',c),('masked_nested',d)]:outer += [dict(x,model=label) for x in rr if x['model']==name(cfg)]
        outer += [x for x in rr if x['model'] in ('raw','fixed')]
        for k in te:
            proposed[groups[k]]=pr[c][k];masked_proposed[groups[k]]=pr[d][k];fold_proposed[groups[k]]=pr[b][k]
        choices.append({'fold':f,'heldout_materials':te,'legacy':name(b),'lopo':name(c),'masked':name(d)})
    pd.DataFrame(outer).to_csv(p/'lopo_nested_pairs.csv',index=False);pd.DataFrame(allrows).to_csv(p/'lopo_fixed_pairs.csv',index=False)
    (p/'lopo_folds.json').write_text(json.dumps(choices,indent=2))
    for label,arr in [('fold',fold_proposed),('lopo',proposed),('masked',masked_proposed)]:pd.DataFrame(arr,index=y.index,columns=y.columns).to_csv(p/f'{label}_oof_candidate_offsets.csv')
    audit['masked_comparisons']={label:_score(outer,'masked_nested',label) for label in ('legacy_nested','lopo_nested','fixed','raw')}
    s={label:_score(outer,'lopo_nested',label) for label in ('legacy_nested','fixed','raw')};audit.update(choices=choices,comparisons=s)
    supported=np.concatenate(list(groups.values()));prior_changed=not np.allclose(prior[supported],base[supported],atol=1e-12,rtol=0)
    if prior_changed:
        if prior_rows is None:return finish('Prior correction differs from T0 but matched independent evidence unavailable')
        s['prior']=_score(outer+prior_rows,'lopo_nested','accepted_prior')
    # Every required comparator must be noninferior and meet minimum improvement.
    if not all(_passes(v) and v['cross_ratio']<=1-min_improvement for v in s.values()):return finish('Exact leave-protein-out candidate did not pass all matched outer gates')
    meanerr=0.
    for k,ix in groups.items():
        v=proposed[ix]-base[ix];ok=np.isfinite(Y[ix]);n=ok.sum(0);mu=np.divide(np.where(ok,v,0.).sum(0),n,out=np.zeros(Y.shape[1]),where=n>0);meanerr=max(meanerr,float(np.max(np.abs(mu))))
    if meanerr>1e-9 or not np.isfinite(proposed).all():return finish('Final support or same-material mean preservation failed')
    return finish('Matched nested pair gate passed, but research-only: retain established offsets; independent truth and full-cohort solver evidence required',prior,pair_gate_passed=True,observed_mean_error=meanerr)
