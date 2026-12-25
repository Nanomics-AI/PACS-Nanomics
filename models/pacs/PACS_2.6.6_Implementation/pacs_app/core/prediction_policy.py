"""Select a prediction path using inner heldouts, never locked outer truth.
Technical correction is selected separately. Fixed predictions are transported
from raw measurement coordinates to the accepted normalized coordinate system.
"""
import numpy as np

def choose_policy(rows, tolerance=1.02, required_masks=('random','low')):
    ratios={}
    for mask in required_masks:
        a=[r for r in rows if r.get('mask')==mask]
        if len(a)!=1:continue
        r=a[0];f=r.get('fixed_rmse');j=r.get('joint_rmse')
        if f is None or j is None or not np.isfinite(f) or not np.isfinite(j):continue
        ratios[mask]=float(j/f) if f>1e-12 else (1. if j<=1e-12 else None)
    use=len(ratios)==len(required_masks) and all(v is not None and v<=tolerance for v in ratios.values()) and np.mean(list(ratios.values()))<1.
    return {'selected':'joint_refit' if use else 'fixed_transport','inner_joint_to_fixed_ratio':ratios,'reason':'All required inner masks noninferior and mean RMSE improved' if use else 'Inner prediction evidence insufficient for joint refit; retain fixed raw predictor','threshold':tolerance,'selection_scope':'Inner study holdouts only; not independent native missing truth'}

def raw_prediction(g,offset,natural):
    return g.predict(offset,natural)+offset

def normalized_prediction(policy,fixed_g,fixed_offset,joint_g,joint_offset,natural):
    if policy['selected']=='joint_refit':return joint_g.predict(joint_offset,natural)
    return raw_prediction(fixed_g,fixed_offset,natural)-joint_offset
