"""Research candidate: one nested policy for HELP/plate transport + repeat residual latent.
No target protein in its latent score; no held-out material in response or loadings.
QC evidence enters via the fixed reference or design, never as another residual target.
Only confirmed repeated Study materials can receive this experimental update.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from study_transfer import _stats, _fit, _metric, _score, _passes
from repeat_latent import _center, _loadings, _predict

# Compact prespecified search. Rank zero provides the transport ablation.
CONFIGS=[('fixed',0.,0,0.)]+[(src,r,k,w) for src in ('direct','residual') for r in (.1,1.) for k,w in ((0,0.),(2,1.),(4,.5),(4,1.))]
def label(c):return 'fixed' if c[0]=='fixed' else f'{c[0]}_ridge{c[1]:g}_rank{c[2]}_weight{c[3]:g}'

def hybrid_repeat(y,h,m,qc,base,prior,fit_response,seed,p,transfer_audit=None,latent_audit=None):
    p=Path(p);p.mkdir(parents=True,exist_ok=True);Y=y.to_numpy(float);A=Y-base;plates=m.plate.to_numpy();st=m.role.eq('study').to_numpy();qc=np.asarray(qc,bool)
    audit=dict(attempted=False,accepted=False,scope='Nested three-fold material CV, five protein folds; repeated Study only; QC and singleton offsets unchanged; exploratory internal gate, not external validation')
    def finish(reason,out=prior,**kw):
        audit.update(reason=reason,**kw);(p/'hybrid_repeat_audit.json').write_text(json.dumps(audit,indent=2,allow_nan=False));return out,audit
    if Y.shape[1]<40:return finish('Fewer than 40 proteins; cannot infer cross-protein technical scores')
    _,flag,X=fit_response(y,h,m,qc,'HELP + plate',return_design='transfer')
    if not X.shape[1]:return finish('No supported HELP design')
    groups={}
    for key,g in m.loc[st].groupby('material_id',sort=True):
        ids=m.index.get_indexer(g.index)
        if g.biological_group.dropna().nunique()>1 or len(ids)<2 or len(set(plates[ids]))<2:continue
        if flag[ids].any() or (np.isfinite(Y[ids]).sum(0)>=2).sum()<40:continue
        groups[str(key)]=ids
    audit['n_materials']=len(groups)
    if len(groups)<9:return finish('Fewer than 9 supported repeated cross-plate materials')
    nrep=sum(map(len,groups.values()));d=X.shape[1];estimated=int(8*Y.shape[1]*(2*len(groups)*(d*d+d+1)+len(CONFIGS)*nrep*2));audit['estimated_bytes']=estimated
    if estimated>384*1024**2:return finish('Memory guard: candidate statistics exceed 384 MiB')
    audit['attempted']=True
    keys=np.random.default_rng(seed+732).permutation(sorted(groups));pf=np.empty(Y.shape[1],int);pf[np.random.default_rng(seed+1984).permutation(Y.shape[1])]=np.arange(Y.shape[1])%5
    stats={src:{k:_stats(M,X,ix) for k,ix in groups.items()} for src,M in [('direct',Y),('residual',A)]}
    def folds(k):return [list(x) for x in np.array_split(k,3) if len(x)]
    def predict(train,te):
        out={c:{} for c in CONFIGS};out[CONFIGS[0]]={k:base[groups[k]].copy() for k in te}
        tr=np.concatenate([groups[k] for k in train]);outside=flag|((X<X[tr].min(0)-.1)|(X>X[tr].max(0)+.1)).any(1)|~np.isin(plates,np.unique(plates[tr]));
        for src in ('direct','residual'):
            for r in (.1,1.):
                b,n=_fit(stats[src],train,r);inc=X@b
                if src=='direct':inc-=base
                inc[:,n<3]=0;inc[outside]=0;off=base+inc
                residual=Y-off;res={k:_center(residual,groups[k]) for k in set(train)|set(te)};L,eligible=_loadings(res,groups,train,4)
                for k in te:
                    ix=groups[k]
                    # Do not change a sample outside training response support via transport.
                    out[(src,r,0,0.)][k]=off[ix].copy()
                    for rank in (2,4):
                        pred=_predict(res[k],L,eligible,pf,rank)
                        for w in ((1.,) if rank==2 else (.5,1.)):
                            out[(src,r,rank,w)][k]=off[ix]+(w*pred if pred is not None else 0.)
        return out
    def metrics(pred,te,f):
        rows=[]
        for k in te:
            ix=groups[k];ll=np.arange(len(ix));a=A[ix]
            rows+=_metric(a,Y[ix],ll,plates[ix],k,'raw',f)
            for cfg,v in pred.items():rows+=_metric(a,Y[ix]-v[k],ll,plates[ix],k,label(cfg),f)
        return rows
    def choose(pool):
        rows=[]
        for f,te in enumerate(folds(pool)):
            tr=[k for k in pool if k not in te]
            if len(tr)>=3:rows+=metrics(predict(tr,te),te,f)
        good=[]
        for c in CONFIGS[1:]:
            a=_score(rows,label(c));b=_score(rows,label(c),'raw')
            if _passes(a) and b is not None and b['cross_ratio']<.99:good.append((a['cross_ratio'],c))
        return min(good,key=lambda q:q[0])[1] if good else CONFIGS[0],rows
    rows=[];choices=[];oof=base.copy()
    for f,te in enumerate(folds(keys)):
        tr=[k for k in keys if k not in te];c,inner=choose(tr);pd.DataFrame(inner).to_csv(p/f'hybrid_inner_{f}.csv',index=False);pred=predict(tr,te)[c]
        choices.append(dict(fold=f,train=tr,heldout=te,candidate=label(c)))
        for k in te:
            ix=groups[k];oof[ix]=pred[k];a=A[ix]
            for name,v in [('fixed',a),('raw',Y[ix]),('selected',Y[ix]-pred[k])]:rows+=_metric(a,v,np.arange(len(ix)),plates[ix],k,name,f)
    pd.DataFrame(rows).to_csv(p/'hybrid_outer_material_cv.csv',index=False);(p/'hybrid_folds.json').write_text(json.dumps(choices,indent=2));ii=np.concatenate(list(groups.values()));pd.DataFrame(oof[ii],index=y.index[ii],columns=y.columns).to_csv(p/'hybrid_crossfit_offsets.csv')
    a=_score(rows,'selected');b=_score(rows,'selected','raw');audit.update(outer_score=a,outer_vs_raw=b)
    if not _passes(a) or b is None or b['cross_ratio']>=.99:return finish('Nested gate versus Raw and Fixed T0 failed')
    # Compare prior 2.0 policy on exact matched materials, counts and folds.
    # Never compare hybrid crossfit against a final in-sample prior fit.
    ta=transfer_audit or {};la=latent_audit or {};prior_name='repeat_latent' if la.get('accepted') else 'study_transfer' if ta.get('accepted') else 'fixed'
    if prior_name=='fixed':
        if not np.allclose(prior[ii],base[ii],atol=1e-9,rtol=0):return finish('Prior QC path has no comparable held-out Study offsets')
    else:
        fn=p.parent/f'{prior_name}_outer_material_cv.csv'
        if not fn.is_file():return finish('Prior held-out evidence unavailable')
        df=pd.read_csv(fn,dtype={'material_id':str});q=pd.DataFrame(rows);df=df[df.model.eq('selected')].set_index(['material_id','scope','fold']);q=q[q.model.eq('selected')].set_index(['material_id','scope','fold']);
        if set(df.index)!=set(q.index) or not np.array_equal(df.loc[q.index,'n'],q.n):return finish('Prior and hybrid held-out folds or observation counts differ')
        old=df.loc[q.index].reset_index();old['model']='prior2';compare_rows=rows+old.to_dict('records');s=_score(compare_rows,'selected','prior2');audit['outer_vs_prior2']=s
        if not _passes(s):return finish('Hybrid did not beat prior 2.0 by prespecified material gate')
    c,inner=choose(keys);pd.DataFrame(inner).to_csv(p/'hybrid_final_tuning.csv',index=False)
    if c[0]=='fixed':return finish('Full training selected fixed')
    pred=predict(list(keys),list(keys))[c];out=prior.copy()
    for k,ix in groups.items():out[ix]=pred[k]
    if not np.isfinite(out).all():return finish('Nonfinite candidate withheld')
    pd.DataFrame(out-prior,index=y.index,columns=y.columns).to_csv(p/'hybrid_increment_vs_prior.csv')
    return finish('Hybrid internal gate passed; full-training refit is descriptive, not independent evidence',out,accepted=True,selected=label(c),prior_policy=prior_name,increment_rms_log2=float(np.sqrt(np.mean((out[ii]-prior[ii])**2))))
