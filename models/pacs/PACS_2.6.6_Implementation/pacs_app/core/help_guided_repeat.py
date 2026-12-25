"""HELP-informed technical latent scoring on identical-material contrasts.
HELP is an informative score predictor, not a second independent QC likelihood.
Outer held-out material and target protein values cannot enter their score estimates.
Repeated material mean log2 correction preserved relative to T0. Research candidate.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from repeat_latent import _center,_loadings,_predict
from study_transfer import _metric,_score,_passes

CONFIGS=[(s,r,w,kind) for s in ('raw','residual') for r in (2,4,8) for w in (.15,.6,2.) for kind in (('full',) if r==2 else ('full','projected'))]
def label(c):return f'{c[0]}_rank{c[1]}_HELPprior{c[2]:g}_{c[3]}'

def help_prior_fit(res,groups,train,L,eligible,H,rank):
    """Reduced-rank regression directly on observed training contrasts.
    Fit H_i B L_j without using noisy estimated sample scores as response.
    """
    d=H[train[0]].shape[1];G=np.zeros((d*rank,d*rank));R=np.zeros((d,rank));n=0
    for k in train:
        for v,x in zip(res[k],H[k]):
            ok=np.isfinite(v)&eligible
            if ok.sum()<max(20,5*rank):continue
            a=L[ok,:rank];weight=1/max(len(res[k])-1,1)
            G+=weight*np.kron(np.outer(x,x),a.T@a);R+=weight*np.outer(x,a.T@v[ok]);n+=1
    if n<max(6,d+1) or np.linalg.norm(G)<1e-8:return None
    ridge=max(np.trace(G)/len(G),1e-6)*.25
    return np.linalg.solve(G+ridge*np.eye(len(G)),R.ravel()).reshape(d,rank)

def help_projector(coef):
    # Only directions identifiable from HELP response are constrained. The same
    # projection is used for the matched no-HELP ablation.
    ev,V=np.linalg.eigh(coef.T@coef);keep=ev>max(1e-10,ev[-1]*.01)
    return V[:,keep]@V[:,keep].T

def guided_predict(res,L,eligible,folds,rank,H,coef,weight,kind='full',use_help=True):
    if L.shape[1]<rank or coef is None:return None
    if weight==0:return _predict(res,L,eligible,folds,rank)
    n,p=res.shape;ok=np.isfinite(res);nobs=ok.sum(0);pred=np.zeros((n,p));L=L[:,:rank];prior=H@coef;P=help_projector(coef) if kind=='projected' else np.eye(rank)
    for f in np.unique(folds):
        target=folds==f;anchors=(folds!=f)&eligible
        for i in range(n):
            a=anchors&ok[i]
            if a.sum()<max(20,5*rank):return None
            X=L[a];G=X.T@X;v=np.linalg.solve(G+.10*np.eye(rank)+weight*P,X.T@res[i,a]+(weight*(P@prior[i]) if use_help else 0.));pred[i,target]=L[target]@v
    pred[:,~eligible]=0;pred[:,nobs<2]=0
    pred-=np.divide(np.sum(np.where(ok,pred,0.),0),nobs,out=np.zeros(p),where=nobs>0);pred[:,nobs<2]=0
    return pred

def guided_repeat(y,h,m,qc,base,prior,fit_response,seed,p,transfer_audit=None,latent_audit=None,hybrid_audit=None):
    p=Path(p);p.mkdir(parents=True,exist_ok=True);Y=y.to_numpy(float);plates=m.plate.to_numpy();st=m.role.eq('study').to_numpy();qc=np.asarray(qc,bool)
    audit=dict(attempted=False,accepted=False,scope='Nested material and five protein folds; HELP score prior fit only on training material contrasts; QC and singleton offsets unchanged; original transfer retained as comparator')
    def finish(reason,out=prior,**kw):
        audit.update(reason=reason,**kw);(p/'help_guided_audit.json').write_text(json.dumps(audit,indent=2,allow_nan=False));return out,audit
    if Y.shape[1]<40:return finish('Fewer than 40 proteins')
    # Pure HELP design, without plate coefficients. QC supplies reference and scale, not another loss.
    _,flag,X=fit_response(y,h,m,qc,'HELP multidimensional',return_design='transfer')
    if not X.shape[1]:return finish('No HELP response available')
    groups={}
    for key,g in m.loc[st].groupby('material_id',sort=True):
        ids=m.index.get_indexer(g.index)
        if len(ids)<2 or len(set(plates[ids]))<2 or g.biological_group.dropna().nunique()>1 or flag[ids].any() or (np.isfinite(Y[ids]).sum(0)>=2).sum()<40:continue
        groups[str(key)]=ids
    audit.update(n_materials=len(groups),help_dimensions=X.shape[1],unsupported_study_runs=int((flag&st).sum()))
    if len(groups)<9:return finish('Fewer than 9 supported repeated materials')
    if sum(map(len,groups.values()))*Y.shape[1]*8*(len(CONFIGS)*2+4)>384*1024**2:return finish('Candidate memory guard')
    audit['attempted']=True;H={k:X[ix]-X[ix].mean(0) for k,ix in groups.items()};res={src:{k:_center(A,ix) for k,ix in groups.items()} for src,A in [('raw',Y),('residual',Y-base)]}
    keys=list(np.random.default_rng(seed+732).permutation(sorted(groups)));pf=np.empty(Y.shape[1],int);pf[np.random.default_rng(seed+1984).permutation(Y.shape[1])]=np.arange(Y.shape[1])%5
    def folds(ks):return [list(v) for v in np.array_split(ks,3) if len(v)]
    def predict(train,te):
        out={c:{} for c in CONFIGS};abl={c:{} for c in CONFIGS}
        for src in ('raw','residual'):
            L,eligible=_loadings(res[src],groups,train,8)
            for rank in (2,4,8):
                if L.shape[1]<rank:coef=None
                else:coef=help_prior_fit(res[src],groups,train,L,eligible,H,rank)
                for k in te:
                    ix=groups[k];valid=np.isfinite(Y[ix]);cnt=valid.sum(0);bm=np.divide(np.sum(np.where(valid,base[ix],0.),0),cnt,out=np.zeros(Y.shape[1]),where=cnt>0);bc=base[ix]-bm
                    # Matched ablation keeps the same regularization, but removes the HELP score signal.
                    for c in [c for c in CONFIGS if c[0]==src and c[1]==rank]:
                        _,_,w,kind=c;pred=guided_predict(res[src][k],L,eligible,pf,rank,H[k],coef,w,kind);unguided=guided_predict(res[src][k],L,eligible,pf,rank,H[k],coef,w,kind,use_help=False)
                        def offset(v):
                            if v is None:return base[ix].copy()
                            inc=v-bc if src=='raw' else v.copy();inc[:,~eligible|(cnt<2)]=0
                            return base[ix]+inc
                        out[c][k]=offset(pred);abl[c][k]=offset(unguided)
        return out,abl
    def metrics(pred,abl,te,f):
        rows=[]
        for k in te:
            ix=groups[k];ll=np.arange(len(ix));A=Y[ix]-base[ix]
            rows+=_metric(A,A,ll,plates[ix],k,'fixed',f)+_metric(A,Y[ix],ll,plates[ix],k,'raw',f)
            for c in CONFIGS:
                rows+=_metric(A,Y[ix]-pred[c][k],ll,plates[ix],k,label(c),f)+_metric(A,Y[ix]-abl[c][k],ll,plates[ix],k,label(c)+'_noHELP',f)
        return rows
    def choose(pool):
        rows=[]
        for f,te in enumerate(folds(pool)):
            tr=[k for k in pool if k not in te];a,b=predict(tr,te);rows+=metrics(a,b,te,f)
        good=[]
        for c in CONFIGS:
            s=_score(rows,label(c));r=_score(rows,label(c),'raw');abl=_score(rows,label(c),label(c)+'_noHELP')
            if _passes(s) and r is not None and r['cross_ratio']<.99 and abl is not None and abl['cross_ratio']<.995:good.append((s['cross_ratio'],c))
        return min(good,key=lambda x:x[0])[1] if good else None,rows
    rows=[];choices=[];oof=base.copy()
    for f,te in enumerate(folds(keys)):
        tr=[k for k in keys if k not in te];c,inner=choose(tr);pd.DataFrame(inner).to_csv(p/f'guided_inner_{f}.csv',index=False);a,b=predict(tr,te)
        choices.append(dict(fold=f,train=tr,heldout=te,candidate=label(c) if c else 'fixed'))
        for k in te:
            ix=groups[k];A=Y[ix]-base[ix];ll=np.arange(len(ix));off=a[c][k] if c else base[ix];no=b[c][k] if c else base[ix];oof[ix]=off
            for nm,v in [('raw',Y[ix]),('fixed',A),('selected',Y[ix]-off),('noHELP',Y[ix]-no)]:rows+=_metric(A,v,ll,plates[ix],k,nm,f)
    pd.DataFrame(rows).to_csv(p/'guided_outer_material_cv.csv',index=False);(p/'guided_folds.json').write_text(json.dumps(choices,indent=2));ii=np.concatenate(list(groups.values()));pd.DataFrame(oof[ii],index=y.index[ii],columns=y.columns).to_csv(p/'guided_crossfit_offsets.csv')
    s=_score(rows,'selected');r=_score(rows,'selected','raw');a=_score(rows,'selected','noHELP');audit.update(outer_vs_fixed=s,outer_vs_raw=r,outer_vs_noHELP=a)
    if not _passes(s) or r is None or r['cross_ratio']>=.99 or a is None or a['cross_ratio']>=.995:return finish('Nested gate vs fixed, raw or HELP ablation failed')
    prior_name='hybrid' if (hybrid_audit or {}).get('accepted') else 'repeat_latent' if (latent_audit or {}).get('accepted') else 'study_transfer' if (transfer_audit or {}).get('accepted') else 'fixed'
    if prior_name=='fixed':
        if not np.allclose(prior[ii],base[ii],atol=1e-9,rtol=0):return finish('No matched independent evidence for prior offsets')
    else:
        fn=p.parent/'hybrid'/'hybrid_outer_material_cv.csv' if prior_name=='hybrid' else p.parent/f'{prior_name}_outer_material_cv.csv'
        if not fn.is_file():return finish('Prior held-out evidence unavailable')
        df=pd.read_csv(fn,dtype={'material_id':str});q=pd.DataFrame(rows);df=df[df.model.eq('selected')].set_index(['material_id','scope','fold']);q=q[q.model.eq('selected')].set_index(['material_id','scope','fold'])
        if set(df.index)!=set(q.index) or not np.array_equal(df.loc[q.index,'n'],q.n):return finish('Prior and guided folds or counts differ')
        old=df.loc[q.index].reset_index();old['model']='prior2';score=_score(rows+old.to_dict('records'),'selected','prior2');audit['outer_vs_prior2']=score
        if not _passes(score):return finish('Guided candidate did not beat matched prior policy')
    c,inner=choose(keys);pd.DataFrame(inner).to_csv(p/'guided_final_tuning.csv',index=False)
    if c is None:return finish('Final tuning rejected guided candidate')
    pred,abl=predict(keys,keys);out=prior.copy();nohelp=prior.copy()
    for k,ix in groups.items():out[ix]=pred[c][k];nohelp[ix]=abl[c][k]
    if not np.isfinite(out).all():return finish('Nonfinite candidate')
    pd.DataFrame(out-prior,index=y.index,columns=y.columns).to_csv(p/'guided_increment_vs_prior.csv');pd.DataFrame(out-nohelp,index=y.index,columns=y.columns).to_csv(p/'guided_HELP_contribution.csv')
    return finish('HELP-guided repeat candidate passed nested and matched prior gates',out,accepted=True,selected=label(c),prior_policy=prior_name,HELP_contribution_rms_log2=float(np.sqrt(np.mean((out[ii]-nohelp[ii])**2))))
