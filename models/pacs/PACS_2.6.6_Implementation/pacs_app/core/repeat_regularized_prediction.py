"""Disease-blind soft shared biological-score prior for the existing ModuleGMF.
Research prediction-only policy: does not change measured normalization or T0.
"""
import numpy as np
from joint_gmf import ModuleGMF
from repeat_prediction import blend, scores, WEIGHTS
PENALTIES=(.25,1.,4.,16.)

def groups_from_metadata(meta):
    # Explicit identity, not disease or batch. The routine validates metadata first.
    if 'material_id' not in meta: return []
    keys=['role','material_id'] if 'role' in meta else 'material_id'
    return [np.asarray(ix,int) for ix in meta.groupby(keys,sort=False,dropna=True).indices.values() if len(ix)>1]

def fit_model(y,t,nat,Z,sig,params,base,groups,pen):
    return ModuleGMF(base.rank,base.fp,base.av,False,1500,prior_n=base.prior_n,
                     module_penalty=base.mp,modules=base.modules,repeat_penalty=pen,
                     repeat_groups=groups).fit(y,t,nat,Z,sig,params)

def candidate_scores(y,mask,B,t,nat,Z,sig,params,base,groups,proxy):
    out={}
    if not groups:return out
    for pen in PENALTIES:
        try:
            model=fit_model(B,t,nat,Z,sig,params,base,groups,pen)
            if model.converged and np.isfinite(model.mean()).all():
                out[str(pen)]=scores(y,mask,model.predict(t,nat)+t,proxy)
        except (ValueError,RuntimeError,AssertionError,np.linalg.LinAlgError,FloatingPointError):
            continue
    return out

def choose(rows,legacy,required_masks=('random','low','sample-block')):
    """Select only on inner masks, against selected existing predictor AND blend."""
    if not rows:return {'penalty':0.,'weight':0.,'reason':'No eligible inner masks'}
    good=[]; ratios={}; b=legacy['selected']; w=float(legacy.get('repeat_weight',0.))
    for pen in PENALTIES:
        for wt in WEIGHTS:
            v=[]
            for lab in required_masks:
                z=[r for r in rows if r.get('mask')==lab]
                if len(z)!=1:break
                r=z[0]; old=r.get(b+'_repeat_scores',{}).get(str(w)); q=r.get('repeat_regularized_scores',{}).get(str(pen),{}).get(str(wt))
                if old is None or q is None or not np.isfinite(old) or not np.isfinite(q) or old<=1e-12:break
                v.append(float(q/old))
            if len(v)==len(required_masks):
                ratios[f'{pen}/{wt}']=v
                if max(v)<=1.02 and np.mean(v)<.99:good.append((float(np.mean(v)),pen,wt))
    if not good:return {'penalty':0.,'weight':0.,'inner_ratios':ratios,'reason':'No repeat-score prior beats current predictor with all masks supported'}
    _,pen,wt=min(good)
    return {'penalty':float(pen),'weight':float(wt),'inner_ratios':ratios,'reason':'Inner mask gate passed'}

def outer_gate(results,required_masks=('random','low','sample-block')):
    ratios={}; active=0
    for lab in required_masks:
        a=[r for r in results if r.get('mask')==lab and r.get('model')=='Repeat-regularized GMF']
        b=[r for r in results if r.get('mask')==lab and r.get('model') in ('Fixed T0','Selected predictor','HELP-guided repeat predictor')]
        if len(a)!=1 or len(b)!=3:continue
        values=[r.get('rmse') for r in b];q=a[0].get('rmse')
        if q is None or not np.isfinite(q) or any(v is None or not np.isfinite(v) or v<=1e-12 for v in values):continue
        ratios[lab]=float(q/min(values));active+=int(a[0].get('repeat_penalty',0.)>0)
    passed=len(ratios)==len(required_masks) and active>=2 and max(ratios.values())<=1.02 and np.mean(list(ratios.values()))<.99
    return {'passed':bool(passed),'ratios_to_best_existing':ratios,'active_masks':active,'scope':'Nested mask release screen, not external or native-missing truth'}
