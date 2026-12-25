"""MAR-only predictor candidate: fit corrected observations with penalized same-material deviations.
No change to technical offsets. No disease labels used in this optional anchored predictor.
"""
import numpy as np
from covariate_gmf import CovariateGMF,design
from repeat_prediction import blend

def predict(A,offset,meta,rank,Z):
    if not meta.material_id.duplicated(keep=False).any():return None
    B,T,_=design(meta,[],[])
    g=CovariateGMF(rank=max(0,int(rank)),penalty=2.).fit(A-offset,B,T,Z)
    if not g.converged:return None
    return g.predict()+offset

def choose(rows,policy):
    ratios={}
    for lab in ('random','low'):
        a=[r for r in rows if r.get('mask')==lab]
        if len(a)!=1:continue
        r=a[0];base=r.get(policy['selected']+'_repeat_scores',{}).get(str(policy.get('repeat_weight',0.)))
        plain=r.get('joint_rmse' if policy['selected']=='joint_refit' else 'fixed_rmse')
        if base is None:base=plain
        elif plain is not None and np.isfinite(plain):base=min(base,plain)
        val=r.get('material_gmf_rmse')
        if val is None or base is None or not np.isfinite(val) or not np.isfinite(base) or base<=1e-12:continue
        ratios[lab]=float(val/base)
    passed=len(ratios)==2 and max(ratios.values())<=1.02 and np.mean(list(ratios.values()))<.99
    return dict(material_gmf=bool(passed),material_inner_ratios=ratios,material_policy='MAR-only penalized same-material effects on accepted HELP-corrected observations; selected on both inner masks, no outcome labels')

def outer_gate(rows):
    ratios={}
    for lab in ('random','low'):
        a=[r for r in rows if r.get('mask')==lab and r.get('model')=='HELP-guided repeat predictor'];b=[r for r in rows if r.get('mask')==lab and r.get('model')=='Material GMF predictor']
        if len(a)!=1 or len(b)!=1:continue
        x,y=a[0].get('rmse'),b[0].get('rmse');plain=[r.get('rmse') for r in rows if r.get('mask')==lab and r.get('model')=='Selected predictor']
        if len(plain)==1 and plain[0] is not None and np.isfinite(plain[0]) and x is not None:x=min(x,plain[0])
        if x is None or y is None or not np.isfinite(x) or not np.isfinite(y) or x<=1e-12:continue
        ratios[lab]=float(y/x)
    return dict(passed=bool(len(ratios)==2 and max(ratios.values())<=1.02 and np.mean(list(ratios.values()))<.99),outer_ratios=ratios)
