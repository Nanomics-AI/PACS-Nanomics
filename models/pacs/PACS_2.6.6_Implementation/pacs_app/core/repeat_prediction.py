"""Optional same-material predictor blended with GMF on raw measurement scale.
Artificial heldouts never enter the replicate mean. No cross-patient averaging.
Weights selected only on inner masks; outer mask evaluates the selected policy.
"""
import numpy as np
WEIGHTS=(0.,.25,.5,.75,1.)

def repeat_proxy(observed,offset,meta):
    y=np.asarray(observed,float);o=np.asarray(offset,float);z=y-o;proxy=np.full_like(z,np.nan)
    for _,g in meta.groupby(['role','material_id'] if 'role' in meta else 'material_id',sort=True):
        if len(g)<2:continue
        ix=meta.index.get_indexer(g.index);v=z[ix];ok=np.isfinite(v);count=ok.sum(0);s=np.nansum(v,0);den=count[None,:]-ok
        # Leave target run out even for observed cells, independently of masking.
        est=np.divide(s[None,:]-np.where(ok,v,0.),den,out=np.full_like(v,np.nan),where=den>0)
        proxy[ix]=est+o[ix]
    return proxy

def blend(pred,proxy,w):
    if not w:return np.asarray(pred,float).copy()
    return np.where(np.isfinite(proxy)&np.isfinite(pred),(1-w)*pred+w*proxy,pred)

def scores(truth,mask,pred,proxy):
    out={}
    for w in WEIGHTS:
        q=blend(pred,proxy,w);ok=mask&np.isfinite(truth)
        out[str(w)]=float(np.sqrt(np.mean((q[ok]-truth[ok])**2))) if ok.any() and np.isfinite(q[ok]).all() else None
    return out

def choose_blend(rows,policy,required_masks=('random','low')):
    base=policy['selected'];ratios={};chosen=0.
    for w in WEIGHTS[1:]:
        v=[]
        for lab in required_masks:
            r=[r for r in rows if r.get('mask')==lab];s=r[0].get(base+'_repeat_scores',{}) if len(r)==1 else {}
            a,b=s.get('0.0'),s.get(str(w))
            if a is None or b is None or a<=1e-12:break
            v.append(b/a)
        if len(v)==len(required_masks):ratios[str(w)]=v
    valid=[(np.mean(v),float(k)) for k,v in ratios.items() if max(v)<=1.02 and np.mean(v)<.99]
    if valid:chosen=min(valid)[1]
    return dict(repeat_weight=chosen,repeat_inner_ratios=ratios,repeat_policy='Same-material leave-target-out proxy, selected on required inner masks; no effect on observed normalization or singleton prediction')

def outer_blend_gate(results,required_masks=('random','low')):
    ratios={}
    for lab in required_masks:
        a=[r for r in results if r.get('mask')==lab and r.get('model')=='Selected predictor'];b=[r for r in results if r.get('mask')==lab and r.get('model')=='HELP-guided repeat predictor']
        if len(a)!=1 or len(b)!=1:continue
        x,y=a[0].get('rmse'),b[0].get('rmse')
        if x is None or y is None or not np.isfinite(x) or not np.isfinite(y) or x<=1e-12:continue
        ratios[lab]=float(y/x)
    passed=len(ratios)==len(required_masks) and max(ratios.values())<=1.02 and np.mean(list(ratios.values()))<.99
    return dict(passed=bool(passed),outer_ratios=ratios,scope='Outer artificial-mask candidate policy screen; use as release guard, not independent evidence for final full-data weight')
