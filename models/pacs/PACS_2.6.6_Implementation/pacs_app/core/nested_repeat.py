"""Restore nested adaptive rank selection for repeat-only technical correction.
Outer biological samples and target-protein folds held out. No disease outcomes.
Predictions are within-sample contrasts, not a transferable singleton correction.
"""
import numpy as np
from repeat_latent import _center,_loadings,_predict


def nested_repeat(Y,groups,m,base,ref,seed=183):
    from gated_technical import _gate,_pair_metrics
    n,p=Y.shape;zero=np.zeros_like(Y);keys=list(range(len(groups)))
    audit={'passed':False,'scope':'Nested raw repeat contrasts; select rank 1/2/4/8 and weight .5/1 on inner samples, outer gate vs raw and the accepted linear policy. Failed support remains baseline; no singleton correction.'}
    if len(keys)<9 or p<40:
        audit['reason']='Requires >=9 repeated cross-plate biological samples and >=40 proteins';return base,audit,[]
    pf=np.empty(p,int);pf[np.random.default_rng(seed+1984).permutation(p)]=np.arange(p)%5
    residuals={k:_center(Y,g) for k,g in enumerate(groups)}
    # Memory bounded: predictions are made for only one rank grid per held-out sample.
    if sum(map(len,groups))*p*8*9>384*1024**2:
        audit['reason']='Repeat candidate memory guard';return base,audit,[]
    grid=[(0,0.)]+[(k,w) for k in (1,2,4,8) for w in (.5,1.)]
    def fold(pool):return [list(x) for x in np.array_split(pool,3) if len(x)]
    def calc(tr,te):
        L,elig=_loadings(residuals,groups,tr,8);out={}
        for k in te:
            g=groups[k];ok=np.isfinite(Y[g]);valid=elig&(ok.sum(0)>=2);pred={rank:_predict(residuals[k],L,elig,pf,rank) for rank in (1,2,4,8)}
            out[k]={cfg:(pred[cfg[0]],valid,cfg[1]) if cfg[0] and pred[cfg[0]] is not None else (np.zeros((len(g),p)),np.zeros(p,bool),0.) for cfg in grid}
        return out
    def replace(o,k,pred):
        g=groups[k];v,eligible,w=pred;r=o[g].copy();ok=np.isfinite(Y[g]);cnt=ok.sum(0);mu=np.divide(np.where(ok,r,0).sum(0),cnt,out=np.zeros(p),where=cnt>0)
        r[:,eligible]=((1.-w)*r+w*(mu+v))[:,eligible];return r
    def rows_for(predicts,te,cfg,baseline,model):
        rows=[]
        for k in te:
            g=groups[k];tmp=replace(baseline,k,predicts[k][cfg]);z=_pair_metrics(Y[g],np.arange(len(g)),tmp)
            if z:rows.append(dict(key=str(k),model=model,n=z[0],rmse=z[1]))
        return rows
    def choose(pool):
        rows=[]
        for te in fold(pool):
            tr=[k for k in pool if k not in te]
            if len(tr)<3:continue
            pr=calc(tr,te)
            for cfg in grid:rows+=rows_for(pr,te,cfg,zero,str(cfg))
        candidates={str(c):_gate(rows,str(c),str(grid[0]),minimum=6) for c in grid[1:]}
        accepted=[c for c in grid[1:] if candidates[str(c)]['passed']]
        return min(accepted,key=lambda c:candidates[str(c)]['mean_RMSE_ratio']) if accepted else grid[0]
    # Three outer folds, each with a separate inner rank selection.
    choices=[];rows=[];candidate=base.copy();fixed=base.copy();selected_support=0;fixed_support=0
    for te in fold(keys):
        tr=[k for k in keys if k not in te];cfg=choose(tr);pr=calc(tr,te);choices.append({'heldout':[str(m.material_id.iloc[groups[k][0]]) for k in te],'rank':cfg[0],'weight':cfg[1]})
        rows+=rows_for(pr,te,grid[0],zero,'raw')+rows_for(pr,te,grid[0],ref,'linear')+rows_for(pr,te,cfg,ref,'nested')+rows_for(pr,te,(8,1.),ref,'fixed8')
        for k in te:
            g=groups[k];candidate[g]=replace(base,k,pr[k][cfg]);fixed[g]=replace(base,k,pr[k][(8,1.)]);selected_support+=int(pr[k][cfg][1].sum());fixed_support+=int(pr[k][(8,1.)][1].sum())
    a=_gate(rows,'nested','raw');b=_gate(rows,'nested','linear');c=_gate(rows,'fixed8','raw');d=_gate(rows,'fixed8','linear');e=_gate(rows,'nested','fixed8')
    fixed_ok=c['passed'] and d['passed'] and fixed_support>0;new_ok=a['passed'] and b['passed'] and selected_support>0 and (not fixed_ok or e['passed'])
    audit.update(choices=choices,nested_vs_raw=a,nested_vs_linear=b,fixed8_vs_raw=c,fixed8_vs_linear=d,nested_vs_fixed8=e,supported_sample_proteins=selected_support,fixed8_supported_sample_proteins=fixed_support)
    if new_ok:audit.update(passed=True,selected='nested',rank='per fold');return candidate,audit,rows
    if fixed_ok:audit.update(passed=True,selected='fixed8',rank=8);return fixed,audit,rows
    audit['reason']='Neither adaptive nor fixed-rank candidate passed matched gates';return base,audit,rows
