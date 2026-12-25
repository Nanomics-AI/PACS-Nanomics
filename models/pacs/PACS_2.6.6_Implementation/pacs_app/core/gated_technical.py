"""Fixed-policy crossfit guards for anchored preprocessing; no outcomes.
Only observed training contrasts enter linear coefficients. Repeat latent scores
use other proteins of the target sample's genuine technical replicates. The
selected offsets are frozen before biological GMF; not a simultaneous T fit.
"""
import numpy as np
from repeat_latent import _center, _loadings, _predict


def _pair_metrics(Y, g, off):
    g=np.asarray(g); i,j=np.triu_indices(len(g),1)
    raw=Y[g[i]]-Y[g[j]]; ok=np.isfinite(raw)
    v=raw-(off[g[i]]-off[g[j]])
    if not ok.any():return None
    return int(ok.sum()),float(np.sqrt(np.mean(v[ok]**2)))


def _gate(records, candidate, reference='raw', minimum=3):
    a=[r for r in records if r['model']==reference]; b=[r for r in records if r['model']==candidate]
    aa={r['key']:r for r in a};bb={r['key']:r for r in b}
    if len(aa)!=len(a) or len(bb)!=len(b) or set(aa)!=set(bb) or len(aa)<minimum:
        return dict(passed=False,reason='Insufficient matched validation groups')
    if any(aa[k]['n']!=bb[k]['n'] for k in aa):return dict(passed=False,reason='Unmatched observed pair support')
    raw=np.array([aa[k]['rmse'] for k in aa]);new=np.array([bb[k]['rmse'] for k in aa]);ratio=np.divide(new,raw,out=np.where(new<=1e-12,1.,np.inf),where=raw>1e-12)
    if any(aa[k]['n']<=0 for k in aa) or not np.isfinite(ratio).all() or (raw<0).any() or (new<0).any():return dict(passed=False,reason='Invalid matched validation values')
    avg=float(ratio.mean());frac=float((ratio<1).mean());worst=float(ratio.max());excess=float((new-raw).max());passed=avg<.99 and frac>=.6 and (worst<=1.10 or excess<=.05)
    return dict(passed=bool(passed),n_groups=len(aa),mean_RMSE_ratio=avg,improved_fraction=frac,worst_ratio=worst,max_excess_log2=excess)


def validated_offsets(Y,X,groups,m,outside,seed=183,h=None):
    from unified_gmf import _screen
    Y=np.asarray(Y,float);X=np.asarray(X,float);zero=np.zeros_like(Y);n,p=Y.shape
    st=[np.asarray(g) for g in groups if m.role.iloc[g[0]]=='study' and len(g)>1]
    qc=[np.asarray(g) for g in groups if m.role.iloc[g[0]]=='calibration']
    audit={'scope':'Internal matched-pair crossfit of prespecified candidates; HELP design is frozen using cohort reference, not independent external calibration. No outcome labels. Final linear coefficients refit on supported training groups; repeat latent is cross-fitted.','technical_design_columns':int(X.shape[1]),'QC':{},'Study':{},'Repeat_latent':{}}
    rows=[]
    legacy_names=['HELP median','HELP multidimensional','HELP + plate'] if h is not None and h.shape[1] and qc else []
    def legacy(gg,name):
        import pandas as pd
        from routine import fit_response
        train=np.zeros(n,bool)
        if gg:train[np.concatenate(gg)]=True
        if train.sum()<3:return zero.copy()
        return fit_response(pd.DataFrame(Y,index=m.index),h,m,train,name)[0]
    fitrows=lambda gg:_screen(Y,np.ones((n,1)),X,gg,True)[0]
    def lin(gg):return X@fitrows(gg) if gg and X.shape[1] else zero.copy()
    def record(rec,key,g,models):
        for name,off in models.items():
            z=_pair_metrics(Y,g,off)
            if z is not None:rec.append(dict(key=str(key),model=name,n=z[0],rmse=z[1]))
    # Leave out QC injections, split per plate to avoid withholding all of a plate.
    qrows=[];qcv=[]
    if (X.shape[1] or legacy_names) and qc:
        for g in qc:
            assignment=np.empty(len(g),int)
            for plate in m.plate.iloc[g].unique():
                a=np.flatnonzero(m.plate.iloc[g].to_numpy()==plate);assignment[a]=np.arange(len(a))%3
            qcv.append(assignment)
        for f in range(3):
            train=[g[a!=f] for g,a in zip(qc,qcv) if (a!=f).sum()>=2]
            off=lin(train);legacy_fold={name:legacy(train,name) for name in legacy_names}
            for k,(g,a) in enumerate(zip(qc,qcv)):
                if (a==f).sum()>=2:record(qrows,f'QC{k}_fold{f}',g[a==f],{'raw':zero,'qc_linear':off,**legacy_fold})
    qscore={k:_gate(qrows,k) for k in ['qc_linear']+legacy_names};qgood=[k for k in qscore if qscore[k]['passed']]
    # Preserve the mature QC calibration policy if the new three-fold policy
    # has no accepted candidate. This is the same heldout-run vs training-run
    # QC selection rule used by routine.py, not a claim of external validation.
    legacy_policy='raw'; legacy_ratios={}
    if legacy_names:
        rr={k:[] for k in legacy_names}; mats=[];rng=np.random.default_rng(seed);fold=np.full(n,-1)
        for g in qc:fold[rng.permutation(g)]=np.arange(len(g))%3
        for f in range(3):
            train=[g[fold[g]!=f] for g in qc];offs={k:legacy(train,k) for k in legacy_names}
            for g in qc:
                a=g[fold[g]==f];b=g[fold[g]!=f]
                for i in a:
                    z=Y[i]-Y[b];ok=np.isfinite(z)
                    if not ok.any():continue
                    raw=float(np.sqrt(np.mean(z[ok]**2)));mats.append(str(m.material_id.iloc[i]))
                    for k,o in offs.items():
                        err=z-o[i]+o[b];v=float(np.sqrt(np.mean(err[ok]**2)));rr[k].append(1. if max(raw,v)<=1e-9 else v/max(raw,1e-9))
        for k,v in rr.items():
            if len(v)>=4:
                a=np.asarray(v);worst=max(a[np.asarray(mats)==q].mean() for q in set(mats));legacy_ratios[k]={'mean_ratio':float(a.mean()),'worst_QC_group_ratio':float(worst),'passed':bool(a.mean()<.98 and worst<=1.05)}
        good=[k for k,v in legacy_ratios.items() if v['passed']]
        if good:legacy_policy=min(good,key=lambda k:legacy_ratios[k]['mean_ratio'])
    qpolicy=legacy_policy
    # If a baseline is available, new candidate must beat it on matched QC pairs.
    qgood=[k for k in qgood if legacy_policy=='raw' or k==legacy_policy or _gate(qrows,k,legacy_policy)['passed']]
    if qgood:qpolicy=min(qgood,key=lambda k:qscore[k]['mean_RMSE_ratio'])
    audit['QC']={'passed':qpolicy!='raw','selected':qpolicy,'candidates':qscore,'legacy_QC_policy':legacy_policy,'legacy_QC_crossfit':legacy_ratios,'selection_scope':'New matched-pair gate, or original 2.0 QC crossfit fallback; neither is external validation.'}
    out=zero.copy();qc_full=lin(qc) if qpolicy=='qc_linear' else legacy(qc,qpolicy) if qpolicy in legacy_names else zero.copy()
    # QC-specific nested regularization may refine QC outputs only. Keep qc_full
    # (existing accepted baseline) unchanged for Study transfer.
    from qc_ridge_validation import qc_ridge_candidate
    qcout,qca,qcr=qc_ridge_candidate(Y,h,m,qc,qpolicy,qc_full,seed)
    audit['QC']['regularization']=qca
    for g in qc:out[g]=qcout[g]
    rows.extend(qrows);rows.extend([{**r,'key':'qc_ridge_'+r['key']} for r in qcr])
    # Study calibration: QC-only and QC+repeat fit are two predeclared policies.
    # Each test biological sample is excluded from coefficient fitting.
    sr=[];lin_cv={'qc_only':zero.copy(),'pooled':zero.copy()}
    # Pre-specified two-domain candidate: QC and Study response jointly regularized,
    # no duplicate QC observations. Only available with both sources of evidence.
    from domain_response import domain_coefficients
    has_domain=bool(qc and X.shape[1] and len(st)>=9)
    if has_domain:lin_cv['domain_adapted']=zero.copy()
    def domain(gg):return X@domain_coefficients(Y,X,qc,gg,shrink=4.,ridge=2.)[1]
    if len(st)>=6 and (X.shape[1] or legacy_names):
        for f in range(3):
            tr=[g for k,g in enumerate(st) if k%3!=f];off=lin(qc+tr);ad=domain(tr) if has_domain else zero
            for k,g in enumerate(st):
                if k%3!=f:continue
                lin_cv['qc_only'][g]=qc_full[g];lin_cv['pooled'][g]=off[g]
                models={'raw':zero,'qc_only':qc_full,'pooled':off}
                if has_domain:lin_cv['domain_adapted'][g]=ad[g];models['domain_adapted']=ad
                record(sr,k,g,models)
    scores={k:_gate(sr,k) for k in lin_cv};good=[k for k in ('qc_only','pooled') if scores[k]['passed']]
    policy=min(good,key=lambda k:scores[k]['mean_RMSE_ratio']) if good else 'raw'
    domain_gate=_gate(sr,'domain_adapted',policy) if has_domain else {'passed':False,'reason':'Requires QC and at least nine repeated study samples'}
    if has_domain and scores['domain_adapted']['passed'] and domain_gate['passed']:policy='domain_adapted'
    audit['Study']={'selected':policy,'candidates':scores,'domain_vs_existing':domain_gate,'singleton_rule':'No repeated study sample validation: withhold Study linear correction; mature legacy profile remains available.'}
    if policy!='raw':
        full=qc_full if policy=='qc_only' else domain(st) if policy=='domain_adapted' else lin(qc+st)
        ix=np.flatnonzero(m.role.eq('study'));out[ix]=full[ix]
    rows.extend(sr)
    # Nested rank selection restores the adaptive technical latent capability of 2.0.
    repgroups=[g for g in st if len(set(m.plate.iloc[g]))>=2 and (np.isfinite(Y[g]).sum(0)>=2).sum()>=40]
    from nested_repeat import nested_repeat
    ref=lin_cv[policy] if policy!='raw' else zero
    out,ra,rr=nested_repeat(Y,repgroups,m,out,ref,seed)
    rows.extend([{**r,'key':'repeat_'+r['key']} for r in rr])
    audit['Repeat_latent']=ra;audit['technical_offset_RMS']=float(np.sqrt(np.mean(out*out)));audit['nonzero_proteins']=int(np.any(abs(out)>1e-12,axis=0).sum())
    return out,audit,rows
