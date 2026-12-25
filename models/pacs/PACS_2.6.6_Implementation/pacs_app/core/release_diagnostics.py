"""Descriptive matched-observation diagnostics. These are not known biological truth."""
import itertools,json
import numpy as np
import pandas as pd
from reporting import cv

def write(y,h,m,offsets,p,heldout,technical_gate,det):
    st=m.role.eq('study'); raw=y.loc[st]; models={k:y-v for k,v in offsets.items()}; qc=m.role.eq('evaluation');scope='independent evaluation'
    if not qc.any():qc=m.role.eq('calibration');scope='calibration QC (not independent)'
    # Freeze abundance strata on raw study medians (equal-frequency bins, stable ties).
    abundance=raw.median(); rank=abundance.rank(method='average',pct=True);bins=pd.cut(rank,[0,.25,.5,.75,1],labels=['Q1 low','Q2','Q3','Q4 high'],include_lowest=True)
    rows=[]; per=[]; group=[]; sample=[]
    for name,a in models.items():
        qcv=pd.DataFrame([cv(a.loc[g.index]).rename(mat) for mat,g in m.loc[qc].groupby('material_id')],columns=y.columns).median()
        d=(a-y).loc[st];tbl=pd.DataFrame(dict(model=name,raw_median_log2=abundance,abundance_stratum=bins,qc_CV_pct=qcv,observed_study_count=raw.count(),median_abs_offset_log2=d.abs().median(),offset_rms_log2=np.sqrt((d*d).mean())));tbl.index.name='protein_id';per.append(tbl.reset_index())
        for bn,g in tbl.groupby('abundance_stratum',observed=True):rows.append(dict(model=name,stratum=str(bn),proteins=len(g),qc_CV_median_pct=g.qc_CV_pct.median(),qc_CV_proteins=int(g.qc_CV_pct.notna().sum()),median_abs_offset_log2=g.median_abs_offset_log2.median(),scope=scope))
        a1=a.loc[st];sample.append(pd.DataFrame(dict(model=name,plate=m.loc[st,'plate'],protein_median_log2=a1.median(1),raw_HELP_median_log2=h.loc[st].median(1),observed_proteins=a1.count(1),offset_rms_log2=np.sqrt((d*d).mean(1)))).rename_axis('run_id').reset_index())
        if 'biological_group' in m:
            labels=m.loc[st,'biological_group'];levels=sorted(labels.dropna().unique())
            for left,right in itertools.combinations(levels,2):
                l=a1.loc[labels.eq(left)];r=a1.loc[labels.eq(right)];ok=(l.count()>=3)&(r.count()>=3); fc=(r.mean()-l.mean()).where(ok)
                group.append(pd.DataFrame(dict(model=name,contrast=f'{right} - {left}',log2_fold_change=fc,n_left=l.count(),n_right=r.count(),scope='descriptive; not true biological recovery')).rename_axis('protein_id').reset_index())
    pd.concat(per,ignore_index=True).to_csv(p/'matched_protein_diagnostics.csv',index=False);pd.DataFrame(rows).to_csv(p/'abundance_stratified_diagnostics.csv',index=False);pd.concat(sample,ignore_index=True).to_csv(p/'matched_sample_diagnostics.csv',index=False)
    if group:pd.concat(group,ignore_index=True).to_csv(p/'group_fold_change_diagnostic.csv',index=False)
    cv_status='not assessed';ratios={};candidate_ratios={}
    for mask in ('random','low'):
        a={r['model']:r for r in heldout if r.get('mask')==mask and 'rmse' in r}
        if 'Fixed T0' in a and 'Adaptive Joint' in a:
            f,j=a['Fixed T0']['rmse'],a['Adaptive Joint']['rmse']
            if np.isfinite(f) and np.isfinite(j):candidate_ratios[mask]=float(j/f) if f>1e-12 else (1. if j<=1e-12 else None)
        if 'Fixed T0' in a and 'Selected predictor' in a:
            f,j=a['Fixed T0']['rmse'],a['Selected predictor']['rmse']
            if np.isfinite(f) and np.isfinite(j):ratios[mask]=float(j/f) if f>1e-12 else (1. if j<=1e-12 else None)
    if len(ratios)==2:cv_status='passed noninferiority (2% tolerance)' if all(r is not None and r<=1.02 for r in ratios.values()) else 'failed noninferiority'
    audit={'scientific_release':'NOT VALIDATED','independent_technical_gate':technical_gate,'adaptive_masked_prediction_gate':cv_status,'selected_predictor_to_fixed_rmse_ratio':ratios,'adaptive_to_fixed_rmse_ratio':candidate_ratios,'detection_validation':det,'biological_recovery':'not assessed: independent known biological truth required','off_target_error':'not assessed: independent known unaffected proteins required','mixed_perturbation':'not assessed: independent known technical and biological truth required','note':'No post-hoc model switching using locked evaluation. Research outputs are not approved production measurements; thresholds are predeclared research defaults.'}
    (p/'scientific_release_review.json').write_text(json.dumps(audit,indent=2,allow_nan=False));return audit
