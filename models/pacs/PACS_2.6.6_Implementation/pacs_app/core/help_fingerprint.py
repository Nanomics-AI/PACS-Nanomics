"""Study-trained HELP response fingerprint, nested held-out material test.
Only same-material contrasts train response; no biological labels in fitting.
Retains prior PACS selected offsets if independently matched comparison fails.
"""
import json
from pathlib import Path
import numpy as np,pandas as pd
from study_transfer import _stats,_fit,_metric,_score,_passes

CONFIGS=[(r,reg,w) for r in (2,5,8) for reg in (1.,10.) for w in (.5,1.)]
def label(c):return 'PC%d_ridge%g_weight%g'%c

def fingerprint(y,h,m,qc,base,prior,p,seed,prior_audit=None):
    p=Path(p);p.mkdir(parents=True,exist_ok=True);Y=y.to_numpy(float);A=Y-base;st=m.role.eq('study').to_numpy();qc=np.asarray(qc,bool);plates=m.plate.to_numpy();H=h.to_numpy(float)-m.spike_log2.to_numpy(float)[:,None];eligible=np.isfinite(H[qc]).mean(0)>=.8
    audit=dict(attempted=False,accepted=False,scope='HELP fingerprint learned from training Study material contrasts; nested material folds; QC and singleton outputs untouched; only residual correction to Fixed T0')
    def finish(reason,off=prior,**kw):
        audit.update(reason=reason,**kw);(p/'fingerprint_audit.json').write_text(json.dumps(audit,indent=2,allow_nan=False));return off,audit
    if eligible.sum()<6:return finish('Fewer than six QC-supported HELP targets')
    H=H[:,eligible];center=np.nanmedian(H[qc],0);D=H-center;coverage=np.isfinite(D).mean(1);med=np.array([np.nanmedian(v) if np.isfinite(v).any() else 0 for v in D]);S=np.nan_to_num(D-med[:,None]);groups={}
    for k,g in m.loc[st].groupby('material_id',sort=True):
        ix=m.index.get_indexer(g.index)
        if len(ix)<2 or len(set(plates[ix]))<2 or np.any(coverage[ix]<.8) or not np.isin(plates[ix],plates[qc]).all() or ('biological_group' in g and g.biological_group.dropna().nunique()>1):continue
        groups[str(k)]=ix
    audit.update(n_materials=len(groups),eligible_HELP=int(eligible.sum()))
    if len(groups)<9:return finish('Fewer than nine cross-plate materials with HELP coverage')
    if len(groups)*Y.shape[1]*12**2*8>384*1024**2:return finish('Fingerprint memory guard')
    audit['attempted']=True;keys=list(np.random.default_rng(seed+732).permutation(sorted(groups)));folds=lambda ks:[list(v) for v in np.array_split(ks,3) if len(v)];P=np.column_stack([plates==k for k in sorted(set(plates[qc]))]).astype(float);P-=P[qc].mean(0)
    def designs(train):
        Z=np.concatenate([S[groups[k]]-S[groups[k]].mean(0) for k in train]);_,sv,V=np.linalg.svd(Z,full_matrices=False);rk=min(int((sv>max(1e-9,sv[0]*1e-6)).sum()),8);out={};ix=np.concatenate([groups[k] for k in train])
        for r in (2,5,8):
            rr=min(r,rk);X=np.column_stack([med,S@V[:rr].T,P]);scale=np.maximum(X[ix].std(0),.15);X=(X-X[qc].mean(0))/scale;out[r]=X
        return out
    def predictions(train,te):
        xs=designs(train);ix=np.concatenate([groups[k] for k in train]);result={}
        for r in (2,5,8):
            X=xs[r];parts={k:_stats(A,X,groups[k]) for k in train};outside=(coverage<.8)|((X<X[ix].min(0)-.1)|(X>X[ix].max(0)+.1)).any(1)
            for reg in (1.,10.):
                beta,n=_fit(parts,train,reg);delta=X@beta;delta[outside|~st]=0.;delta[:,n<3]=0
                for w in (.5,1.):result[(r,reg,w)]={k:base[groups[k]]+w*delta[groups[k]] for k in te}
        return result
    def metric(te,pr,f):
        rows=[]
        for k in te:
            ix=groups[k];ll=np.arange(len(ix));a=A[ix];rows+=_metric(a,a,ll,plates[ix],k,'fixed',f)+_metric(a,Y[ix],ll,plates[ix],k,'raw',f)
            for c in CONFIGS:rows+=_metric(a,Y[ix]-pr[c][k],ll,plates[ix],k,label(c),f)
        return rows
    def choose(pool):
        rows=[]
        for f,te in enumerate(folds(pool)):
            tr=[k for k in pool if k not in te];rows+=metric(te,predictions(tr,te),f)
        good=[]
        for c in CONFIGS:
            s=_score(rows,label(c));r=_score(rows,label(c),'raw')
            if _passes(s) and r is not None and r['cross_ratio']<.99:good.append((s['cross_ratio'],c))
        return min(good)[1] if good else None,rows
    rows=[];allrows=[];oof=base.copy();choices=[]
    for f,te in enumerate(folds(keys)):
        tr=[k for k in keys if k not in te];c,inner=choose(tr);pd.DataFrame(inner).to_csv(p/f'inner_{f}.csv',index=False);pr=predictions(tr,te);allrows+=metric(te,pr,f);choices.append(dict(fold=f,selected=label(c) if c else 'fixed',heldout=te))
        for k in te:
            ix=groups[k];ll=np.arange(len(ix));off=pr[c][k] if c else base[ix];oof[ix]=off
            for nm,v in [('fixed',A[ix]),('raw',Y[ix]),('selected',Y[ix]-off)]:rows+=_metric(A[ix],v,ll,plates[ix],k,nm,f)
    pd.DataFrame(rows).to_csv(p/'fingerprint_outer_material_cv.csv',index=False);pd.DataFrame(allrows).to_csv(p/'fingerprint_outer_candidates.csv',index=False);(p/'folds.json').write_text(json.dumps(choices,indent=2));s=_score(rows,'selected');r=_score(rows,'selected','raw');audit.update(outer_vs_fixed=s,outer_vs_raw=r,outer_candidate_scores={label(c):_score(allrows,label(c)) for c in CONFIGS})
    if not _passes(s) or r is None or r['cross_ratio']>=.99:return finish('Nested fingerprint gate failed; retain 2.2')
    ii=np.concatenate(list(groups.values()));a=prior_audit or {}
    if not np.allclose(prior[ii],base[ii],atol=1e-9,rtol=0):
        if a.get('help_guided_repeat',{}).get('accepted'):fn=p.parent/'help_guided'/'guided_outer_material_cv.csv'
        elif a.get('hybrid_repeat',{}).get('accepted'):fn=p.parent/'hybrid'/'hybrid_outer_material_cv.csv'
        elif a.get('repeat_latent',{}).get('accepted'):fn=p.parent/'repeat_latent_outer_material_cv.csv'
        elif a.get('study_transfer',{}).get('accepted'):fn=p.parent/'study_transfer_outer_material_cv.csv'
        else:return finish('No matched prior evidence')
        if not fn.is_file():return finish('No matched prior file')
        z=pd.read_csv(fn,dtype={'material_id':str});z=z[z.model.eq('selected')].set_index(['material_id','scope','fold']);q=pd.DataFrame(rows);q=q[q.model.eq('selected')].set_index(['material_id','scope','fold'])
        if set(z.index)!=set(q.index) or not np.array_equal(z.loc[q.index,'n'],q.n):return finish('Prior heldout folds or matched counts differ')
        z=z.loc[q.index].reset_index();z['model']='prior2';sc=_score(rows+z.to_dict('records'),'selected','prior2');audit['outer_vs_prior2']=sc
        if not _passes(sc):return finish('Did not beat matched 2.2 heldout policy')
    c,inner=choose(keys)
    if c is None:return finish('Final selection retained fixed')
    off=prior.copy();pr=predictions(keys,keys)
    for k,ix in groups.items():off[ix]=pr[c][k]
    pd.DataFrame(off-prior,index=y.index,columns=y.columns).to_csv(p/'fingerprint_increment.csv');return finish('Nested HELP fingerprint improvement accepted',off,accepted=True,selected=label(c))
