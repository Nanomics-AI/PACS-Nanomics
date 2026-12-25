"""QC-only regularization search with nested injection splits.
Do not transport a changed QC fit to Study; independent technical evidence is required there.
The fixed family is selected by the existing cohort gate, so this is conditional internal
validation of the ridge choice, not an independently chosen calibration family.
"""
import numpy as np
import pandas as pd

RIDGES=(2.,4.,8.,16.,32.)

def qc_ridge_candidate(Y,h,m,qc,family,baseline,seed=183):
    from routine import fit_response
    from gated_technical import _gate
    n,p=Y.shape;Y=np.asarray(Y,float); baseline=np.asarray(baseline,float)
    audit={'accepted':False,'ridge':8.,'scope':'Conditional on the previously selected QC family. Nested QC injection CV; compares the same valid held-out-to-training pairs. Study offsets unchanged.'}
    if family not in ('HELP median','HELP multidimensional','HELP + plate') or not qc or h is None or not h.shape[1]:
        return baseline,audit,[]
    ix=np.concatenate(qc)
    if len(ix)<12:return baseline,audit,[]
    y=pd.DataFrame(Y,index=m.index)
    def split(pool,k,sd):
        rng=np.random.default_rng(sd);f=np.full(n,-1)
        for g in qc:
            a=np.intersect1d(g,pool);a=rng.permutation(a);f[a]=np.arange(len(a))%k
        return [(pool[f[pool]!=j],pool[f[pool]==j]) for j in range(k)]
    def fits(tr,rg):
        ma=np.zeros(n,bool);ma[tr]=True
        return fit_response(y,h,m,ma,family,ridge=rg)[0]
    def records(tr,te,model,off,fold):
        rows=[]
        for i in te:
            a=tr[m.material_id.iloc[tr].eq(m.material_id.iloc[i]).to_numpy()]
            if not len(a):continue
            z=Y[i]-Y[a];ok=np.isfinite(z)
            if not ok.any():continue
            v=z-off[i]+off[a];
            if not np.isfinite(v[ok]).all():continue
            rows.append(dict(key=f'{fold}:{m.index[i]}',model=model,n=int(ok.sum()),rmse=float(np.sqrt(np.mean(v[ok]**2)))))
        return rows
    def tune(pool,sd):
        rows=[]
        for f,(tr,te) in enumerate(split(pool,3,sd)):
            if len(tr)<3:continue
            for rg in RIDGES:rows+=records(tr,te,str(rg),fits(tr,rg),f)
        scores={str(rg):_gate(rows,str(rg),'8.0',minimum=6) for rg in RIDGES if rg!=8.}
        good=[float(k) for k,v in scores.items() if v['passed']]
        return min(good,key=lambda r:scores[str(r)]['mean_RMSE_ratio']) if good else 8.,scores
    rows=[];choices=[]
    for f,(tr,te) in enumerate(split(ix,3,seed+591)):
        if len(tr)<8:continue
        rg,score=tune(tr,seed+900+f);choices.append({'fold':f,'ridge':rg,'inner':score})
        for k,o in [('raw',np.zeros_like(Y)),('fixed8',fits(tr,8.)),('selected',fits(tr,rg))]:rows+=records(tr,te,k,o,f)
    a=_gate(rows,'selected','fixed8',minimum=9);b=_gate(rows,'selected','raw',minimum=9)
    audit.update(outer_vs_fixed=a,outer_vs_raw=b,choices=choices)
    if not (a['passed'] and b['passed']):return baseline,audit,rows
    rg,score=tune(ix,seed+1700);audit['full_tuning']=score
    if rg==8.:return baseline,audit,rows
    candidate=fits(ix,rg);out=baseline.copy();out[ix]=candidate[ix]
    audit.update(accepted=True,ridge=rg);return out,audit,rows
