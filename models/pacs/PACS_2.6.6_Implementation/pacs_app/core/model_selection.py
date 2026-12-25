import numpy as np, pandas as pd
from calibration import mask_values,rmse
from sparse_validation import repair_mask
from joint_gmf import ModuleGMF
from donor_validation import sentinel_select
from detection_calibration import shift_fit
from probabilistic_gmf import detection_loss

def select(y,h,m,t,x,stats,Y,nat,Z,sig,par,ref,val,modules,seed,adapt_ids,gate_ids):
 st=m.role.eq('study'); G,R,count=stats; d=x.shape[1]; valid=count>=3; delta=np.linalg.solve(8*G+32*np.eye(d)[None,:,:],(8*R)[...,None])[...,0].T;delta[:,~valid]=0
 oc=t+pd.DataFrame(x@delta,index=t.index,columns=t.columns);shift=shift_fit(par,ref) if par is not None else 0.;fixed=None if par is None else (par[0],par[1]+shift,par[2]);
 def fit(train,base,kind,mp=0,rank=4):
  joint=kind in ['joint','full']; av=kind=='full'; ad=av and par is not None
  g=ModuleGMF(rank,8,av,ad,500,module_penalty=mp,modules=modules).fit(train,base.loc[st].to_numpy(),nat,Z,sig,par if ad else fixed,ref if ad else None,technical=(x[st],stats,8.,32.) if joint else None)
  off=base+pd.DataFrame(x@g.delta,index=t.index,columns=t.columns) if joint else base
  return g,off
 inner=repair_mask(Y,mask_values(Y,seed,False)|mask_values(Y,seed+1,True),min_train=2)
 if not inner.any():raise RuntimeError('Full GMF: no supported inner holdouts; cannot validate rank or technical refinement. Use normalization-only for this dataset.')
 train=Y.copy();train[inner]=np.nan
 # Inner tuning, independent sentinel selection, then final refit. Same calibration data for CalOnly and joint.
 configs={'FixedTechnical':(t,'fixed',0,4),'CalibrationRefined':(oc,'fixed',0,4),'AnchoredJoint':(t,'joint',0,4),'FullAdaptive':(t,'full',0,4),'FixedTechnicalModule':(t,'fixed',16,4),'FixedTechnicalRank8':(t,'fixed',0,8),'CalibrationRefinedModule':(oc,'fixed',16,4),'AnchoredJointModule':(t,'joint',16,4),'FullAdaptiveModule':(t,'full',16,4),'CalibrationRefinedRank8':(oc,'fixed',0,8)}
 fits={k:fit(train,*c) for k,c in configs.items()};rows=[]
 for k,(g,o) in fits.items():
  e=rmse(g.predict(o.loc[st].to_numpy(),nat)+o.loc[st].to_numpy(),Y,inner);dl=detection_loss(g.params,val);rows.append(dict(model=k,inner_rmse=e,converged=g.converged,det_loss=dl))
 rows=pd.DataFrame(rows).set_index('model'); eligible={k:o for k,(g,o) in fits.items() if k=='FixedTechnical' or (g.converged and np.isfinite(rows.loc[k,'inner_rmse']) and (not g.ad or rows.loc[k,'det_loss']<=detection_loss(fixed,val)+.001))}
 # Select base technical offset independently, allowing equal-data calibration-only and joint candidates.
 bwin,_=sentinel_select(y,m,{k:o for k,o in eligible.items() if k in ['FixedTechnical','CalibrationRefined','AnchoredJoint','FullAdaptive']},gate_ids,baseline='FixedTechnical')
 # Module choice needs out-of-mask evidence and must pass technical gate against the chosen base (or retain identical offset).
 base=rows.loc[bwin,'inner_rmse'];candidates=[k for k in eligible if k!=bwin and rows.loc[k,'inner_rmse']<.99*base]
 win=bwin
 for k in sorted(candidates,key=lambda k:rows.loc[k,'inner_rmse']):
  if np.allclose(eligible[k],eligible[bwin]): win=k;break
  w,_=sentinel_select(y,m,{bwin:eligible[bwin],k:eligible[k]},gate_ids,baseline=bwin)
  if w==k:win=k;break
 final={k:fit(Y,*configs[k]) for k in set(['FixedTechnical','CalibrationRefined','AnchoredJoint','FullAdaptive','FixedTechnicalModule','FixedTechnicalRank8','CalibrationRefinedModule','AnchoredJointModule','FullAdaptiveModule',bwin,win])}
 # Final fits must re-pass validation; otherwise fallback to frozen. Non-convergence explicitly reported.
 def gate(k,base):
  g,o=final[k];gb,ob=final[base]
  if not g.converged or (g.ad and detection_loss(g.params,val)>detection_loss(fixed,val)+.001):return False
  if np.allclose(o,ob):return True
  return sentinel_select(y,m,{base:ob,k:o},gate_ids,baseline=base)[0]==k
 if bwin!='FixedTechnical' and not gate(bwin,'FixedTechnical'):bwin='FixedTechnical'
 if win!=bwin and not gate(win,bwin):win=bwin
 if not final[win][0].converged: win=bwin if final[bwin][0].converged else 'FixedTechnical'
 final['Selected']=final[win];final['Selected_no_module']=final[bwin]
 return final,win,bwin,rows.reset_index()
