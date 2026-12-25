"""Actual ModuleGMF imputation ablation, frozen QC-only technical offsets; nested masks.
Not the complete adaptive PACS pipeline; synthetic truth known for missing cells.
"""
from pathlib import Path
import sys,json
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'core'),str(ROOT/'tests')]
from test_guided22 import linked
from benchmark_hybrid21 import simulate
from routine import fit_response
from joint_gmf import ModuleGMF
from calibration import mask_values
from sparse_validation import repair_mask
from repeat_prediction import repeat_proxy,blend,scores,choose_blend,outer_blend_gate

def run(case,folder):
    folder.mkdir(parents=True,exist_ok=True)
    y,h,m,B,T=linked(414) if case=='linked' else simulate(20261221,'mixed');qc=m.role.eq('calibration');st=~qc;meta=m.loc[st];Y=y.loc[st].to_numpy();nat=~np.isfinite(Y);base,_=fit_response(y,h,m,qc,'HELP + plate');off=base[st];truth=B[st];Z=np.zeros((Y.shape[1],0));sig=np.full(Y.shape[1],.45)
    def fit(A,t):
        g=ModuleGMF(rank=4,iterations=1000).fit(A,t,nat,Z,sig,None)
        if not g.converged:raise RuntimeError(g.message)
        return g.predict(t,nat)+t
    def make_mask(A,seed,low):return repair_mask(A,mask_values(A,seed,low),min_train=2)
    def hide(A,ma):v=A.copy();v[ma]=np.nan;return v
    def choose(A,seed):
        rows=[]
        for j,lab in enumerate(('random','low')):
            ma=make_mask(A,seed+j,j==1);tr=hide(A,ma);pred=fit(tr,off);proxy=repeat_proxy(tr,off,meta);rows.append(dict(mask=lab,fixed_transport_repeat_scores=scores(A,ma,pred,proxy)))
        return choose_blend(rows,{'selected':'fixed_transport'})
    rows=[]
    for j,lab in enumerate(('random','low')):
        ma=make_mask(Y,193+j,j==1);A=hide(Y,ma);prior=fit(A,np.zeros_like(off));pred=fit(A,off);proxy=repeat_proxy(A,off,meta);policy=choose(A,253+j*10);new=blend(pred,proxy,policy['repeat_weight'])
        for model,v in [('No HELP fixed GMF',prior),('Selected predictor',pred),('HELP-guided repeat predictor',new)]:
            rows.append(dict(case=case,mask=lab,model=model,n=int(ma.sum()),rmse=float(np.sqrt(np.mean((v[ma]-Y[ma])**2))),repeat_weight=policy['repeat_weight'] if model=='HELP-guided repeat predictor' else 0.))
    gate=outer_blend_gate(rows);policy=choose(Y,273);w=policy['repeat_weight'] if gate['passed'] else 0.;pred=fit(Y,off);proxy=repeat_proxy(Y,off,meta);new=blend(pred,proxy,w)
    native=[]
    for model,v in [('Fixed HELP GMF',pred-off),('Selected repeat-assisted',new-off)]:
        ok=nat&np.isfinite(v);native.append(dict(case=case,model=model,n=int(ok.sum()),true_abundance_RMSE=float(np.sqrt(np.mean((v[ok]-truth[ok])**2))),repeat_weight=w if model.startswith('Selected') else 0.))
    pd.DataFrame(rows).to_csv(folder/'heldout.csv',index=False);pd.DataFrame(native).to_csv(folder/'native_synthetic_truth.csv',index=False);(folder/'policy.json').write_text(json.dumps(dict(gate=gate,final_weight=w),indent=2));print(pd.DataFrame(rows).to_string(index=False));print(pd.DataFrame(native).to_string(index=False));print(gate,flush=True)
if __name__=='__main__':run(sys.argv[1],ROOT/'QA_2_2'/('imp_'+sys.argv[1]))
