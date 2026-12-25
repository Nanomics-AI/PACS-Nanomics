"""Frozen, disease-blind singleton inference. Independent reference research profile.
Only supported plate/HELP contrasts are transportable; no repeat latent on new singletons.
The reference is immutable and inference fits a score per run, not cohort parameters.
"""
import json, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from unified_gmf import read_inputs, groups_for, UnifiedGMF, _screen
from gated_technical import _gate, _pair_metrics

SCHEMA=1

def _sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def _features(m,h,state=None):
    fit=state is None
    if fit:
        ref=np.flatnonzero(m.role.eq('calibration')); groups=[g for g in groups_for(m) if len(g)>1]
        if len(ref)<3:ref=np.concatenate(groups) if groups else np.arange(len(m))
        levels=sorted(set(m.plate.iloc[ref].astype(str)));state={'plates':levels,'help_ids':[],'help_center':[],'help_loadings':[],'center':[],'scale':[],'lower':[],'upper':[]}
        if h.shape[1] and groups:
            a=h.to_numpy()-m.spike_log2.to_numpy()[:,None];ok=np.isfinite(a[ref]).mean(0)>=.8
            if ok.any():
                a=a[:,ok];center=np.nanmedian(a[ref],axis=0);v=a-center;md=np.array([np.nanmedian(z) if np.isfinite(z).any() else 0. for z in v]);S=np.nan_to_num(v-md[:,None]);_,_,vt=np.linalg.svd(S[ref],full_matrices=False)
                state.update(help_ids=h.columns[ok].tolist(),help_center=center.tolist(),help_loadings=vt[:min(2,len(vt))].tolist())
    plates=m.plate.astype(str).to_numpy();inside=np.isin(plates,state['plates']);X=np.column_stack([plates==k for k in state['plates'][1:]]).astype(float) if len(state['plates'])>1 else np.zeros((len(m),0));dplate=X.shape[1]
    if state['help_ids']:
        a=h.reindex(columns=state['help_ids']).to_numpy()-m.spike_log2.to_numpy()[:,None];v=a-np.asarray(state['help_center']);cov=np.isfinite(v).mean(1);md=np.array([np.nanmedian(z) if np.isfinite(z).any() else 0. for z in v]);S=np.nan_to_num(v-md[:,None]);H=np.column_stack([md,S@np.asarray(state['help_loadings']).T]);X=np.column_stack([X,H]);inside &= cov>=.8
    if fit:
        center=X[ref].mean(0);scale=np.maximum(.15,X[ref].std(0));X=(X-center)/scale
        a=np.concatenate(groups) if groups else ref
        state.update(center=center.tolist(),scale=scale.tolist(),lower=X[a].min(0).tolist(),upper=X[a].max(0).tolist(),plate_columns=dplate)
    else:X=(X-np.asarray(state['center']))/np.asarray(state['scale'])
    inside &= ((X>=np.asarray(state['lower'])-.1)&(X<=np.asarray(state['upper'])+.1)).all(1)
    X[~inside]=0
    return X,inside,state

def _linear(Y,X,groups):
    if X.shape[1]==0 or not groups:return np.zeros((X.shape[1],Y.shape[1]))
    # Select linearly independent directions on reference contrasts, not study outcomes.
    from scipy.linalg import qr
    a=np.vstack([X[g]-X[g].mean(0) for g in groups]);_,_,piv=qr(a,pivoting=True,mode='economic');r=np.linalg.matrix_rank(a,tol=1e-8);keep=sorted(piv[:r]);C=np.zeros((X.shape[1],Y.shape[1]))
    if keep:C[keep]=_screen(Y,np.ones((len(Y),1)),X[:,keep],groups,True)[0]
    return C

def train_technical(Y,m,h):
    groups=groups_for(m);st=[g for g in groups if len(g)>1 and m.role.iloc[g[0]]=='study'];qc=[g for g in groups if len(g)>1 and m.role.iloc[g[0]]=='calibration'];records=[]
    # Separate plate-only and HELP feature support; the ablation must not inherit HELP coverage restrictions.
    names=['plate']+(['help_plate'] if h.shape[1] else [])
    def build(name,rows):
        hh=h if name=='help_plate' else h.iloc[:,:0]
        _,_,sf=_features(m.iloc[rows],hh.iloc[rows]);xf,support,_=_features(m,hh,sf)
        return xf,support,sf
    zero=np.zeros_like(Y)
    for f in range(3):
        tr=[g for i,g in enumerate(st) if i%3!=f]+qc;te=[g for i,g in enumerate(st) if i%3==f]
        if not tr:continue
        ix=np.concatenate(tr)
        for name in names:
            xf,support,sf=build(name,ix);coef=_linear(Y,xf,tr);off=xf@coef
            for g in te:
                e=_pair_metrics(Y,g,off);raw=_pair_metrics(Y,g,zero)
                if e is not None:records.append(dict(key=str(m.material_id.iloc[g[0]]),model=name,n=e[0],rmse=e[1]))
                if name=='plate' and raw is not None:records.append(dict(key=str(m.material_id.iloc[g[0]]),model='raw',n=raw[0],rmse=raw[1]))
    a={name:_gate(records,name,minimum=6) for name in names};selected='raw'
    if a['plate']['passed']:selected='plate'
    if 'help_plate' in a and a['help_plate']['passed'] and (selected=='raw' or _gate(records,'help_plate','plate',minimum=6)['passed']):selected='help_plate'
    X,inside,state=build(selected if selected!='raw' else 'plate',np.arange(len(m)))
    C=_linear(Y,X,st+qc) if selected!='raw' else np.zeros((X.shape[1],Y.shape[1]))
    return X@C,C,state,dict(selected=selected,candidates=a,validation='Held-out biological samples; no test protein intensity used in technical prediction; HELP transform fitted separately per fold; plate-only ablation uses no HELP features.',pairs=records)

def fit_reference(d,out,rank=2,fixture=False):
    c,y,h,m,Z,files=read_inputs(d,fixture)
    if c.get('feature_file') or c.get('detection_mode','mar')!='mar':raise ValueError('Frozen reference v1 supports MAR and no feature covariates only')
    if set(c.get('technical_covariates',['plate']))!={'plate'}:raise ValueError('Frozen reference v1 supports plate and HELP only')
    if not c.get('use_help',True):h=h.iloc[:,:0]
    Y=y.to_numpy();off,C,state,audit=train_technical(Y,m,h);st=m.role.eq('study').to_numpy();A=Y[st]-off[st];sm=m.iloc[np.flatnonzero(st)];groups=groups_for(sm);gmap=np.empty(len(A),int)
    for j,g in enumerate(groups):gmap[g]=j
    # One biological latent score per true biological sample; do not train on QC biology.
    g=UnifiedGMF(rank=rank,variance='fixed').fit(A,np.ones((len(groups),1)),np.zeros((len(A),0)),gmap,groups,True,np.zeros((A.shape[1],0)),~np.isfinite(A),frozen_offset=np.zeros_like(A))
    if not g.converged:raise RuntimeError('Frozen reference GMF not converged')
    out.mkdir(parents=True,exist_ok=False);p=out/'reference.npz';np.savez_compressed(p,coef=C,intercept=g.A[0],loadings=g.V,sigma=g.sigma,supported=np.isfinite(A).any(0))
    meta=dict(schema=SCHEMA,model='PACS frozen singleton research',proteins=y.columns.tolist(),features=state,technical=audit,rank=int(g.actual_rank),penalty=float(g.penalty),reference_sha256=_sha(p),training_input_sha256=files,training_run_ids=m.index.tolist(),training_study_ids=m.loc[st,'material_id'].tolist(),help_spike_mode=c.get('help_spike_mode'),scope='Frozen MAR reference; no repeat latent transfer, no MNAR, no disease labels, no validated absolute singleton truth. Unknown plate or HELP outside support withheld.')
    (out/'reference.json').write_text(json.dumps(meta,indent=2,allow_nan=False));return meta

def apply_reference(d,ref,out,mode='joint-imputation',fixture=False):
    c,y,h,m,Z,files=read_inputs(d,fixture,allow_single_run=True);meta=json.loads((ref/'reference.json').read_text());p=ref/'reference.npz'
    if meta['schema']!=SCHEMA or _sha(p)!=meta['reference_sha256']:raise ValueError('Invalid reference schema or checksum')
    if not m.role.eq('study').all() or m.material_id.duplicated().any():raise ValueError('Frozen inference expects independent study singleton runs')
    if set(m.index)&set(meta['training_run_ids']) or set(m.material_id)&set(meta['training_study_ids']):raise ValueError('Inference overlaps reference training samples or runs')
    if meta['features']['help_ids'] and c.get('help_spike_mode')!=meta.get('help_spike_mode'):raise ValueError('HELP spike mode differs from training reference')
    if c.get('detection_mode','mar')!='mar' or c.get('feature_file'):raise ValueError('Frozen inference supports MAR without feature covariates only')
    if set(y.columns)!=set(meta['proteins']):raise ValueError('Protein IDs must match the frozen reference exactly')
    y=y[meta['proteins']];Y=y.to_numpy();a=np.load(p,allow_pickle=False);X,inside,_=_features(m,h,meta['features']);T=X@a['coef'];N=Y-T;filled=N.copy();unc=np.full_like(N,np.nan);valid=a['supported'].astype(bool);V=a['loadings'];sig=a['sigma'];mu=a['intercept'];k=V.shape[1];score_ok=[]
    for i in range(len(Y)):
        obs=np.isfinite(N[i])&valid;ok=inside[i] and obs.sum()>=max(2,k+1);score_ok.append(bool(ok))
        if not ok:continue
        L=V[obs];W=1/sig[obs]**2;G=L.T@(W[:,None]*L)+meta['penalty']/np.median(sig**2)*np.eye(k);u=np.linalg.solve(G,L.T@(W*(N[i,obs]-mu[obs]))) if k else np.zeros(0);pred=mu+V@u;missing=~np.isfinite(N[i])&valid;filled[i,missing]=pred[missing];unc[i,missing]=np.sqrt(sig[missing]**2+np.einsum('ij,jk,ik->i',V[missing],np.linalg.inv(G),V[missing])) if k else sig[missing]
    out.mkdir(parents=True,exist_ok=False);df=lambda x:pd.DataFrame(x,index=y.index,columns=y.columns);df(T).to_csv(out/'technical_offsets.csv');df(N).to_csv(out/'normalized_observed.csv');pd.DataFrame({'technical_support':inside,'prediction_support':score_ok},index=y.index).to_csv(out/'support.csv')
    if mode=='joint-imputation':df(filled).to_csv(out/'normalized_imputed.csv');df(unc).to_csv(out/'conditional_prediction_sd.csv')
    result=dict(status='complete',reference_sha256=meta['reference_sha256'],mode=mode,inputs=files,unsupported_runs=int((~inside).sum()),imputed=int((~np.isfinite(Y)&np.isfinite(filled)).sum()) if mode=='joint-imputation' else 0,uncertainty_scope='Conditional Gaussian score uncertainty only, not calibrated full predictive intervals.')
    (out/'run_status.json').write_text(json.dumps(result,indent=2));return result
