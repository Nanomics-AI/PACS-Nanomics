"""Target-domain residual adaptation on independent same-material contrasts."""
import numpy as np,pandas as pd
from matrix_signature import StableHELP
from donor_validation import sentinel_select
class TargetResponse:
 def __init__(self,penalty=16,interaction=False):self.penalty=penalty;self.interaction=interaction
 def features(self,h,m):
  x=h[self.cols].to_numpy(float)-m.spike_log2.to_numpy()[:,None]-self.center;g=np.nan_to_num(np.nanmedian(x,1));z=np.nan_to_num(np.clip((x-g[:,None])/self.scale,-6,6));z=np.c_[g,z];q=np.clip(self.encoder.transform(h,m),-3,3);return (np.c_[z,q[:,None]*z] if self.interaction else z),q
 def fit(self,y,h,m,base_offset,adapt_ids):
  ids=set(map(str,adapt_ids));assert not ids & set(m.loc[~m.role.eq('unused'),'material_id'].astype(str));ca=m.role.eq('calibration');ad=m.material_id.isin(ids);assert ad.any()
  self.cols=list(h.columns);raw=h.loc[ca].to_numpy(float)-m.loc[ca,'spike_log2'].to_numpy()[:,None];self.center=np.nanmedian(raw,0);a=raw-self.center;a-=np.nanmedian(a,1)[:,None];self.scale=np.maximum(np.nanmedian(np.abs(a),0)*1.4826,.12);self.encoder=StableHELP().fit(h,m)
  x,q=self.features(h,m);xa=x[ad];qa=q[ad];groups=m.loc[ad,'material_id'].to_numpy();r=(y-base_offset).loc[ad].to_numpy();d=x.shape[1];p=r.shape[1];G=np.zeros((p,d,d));R=np.zeros((p,d));ng=np.zeros(p);gm=[];qm=[]
  for k in np.unique(groups):
   ix=groups==k;z=r[ix].T;v=xa[ix];ok=np.isfinite(z);n=ok.sum(1);den=np.maximum(n,1);vv=v[None,:,:]-np.einsum('fn,nd->fd',ok,v)[:,None,:]/den[:,None,None];zz=np.where(ok,z-np.nansum(z,1)[:,None]/den[:,None],0);w=ok*(n[:,None]>=2)/den[:,None];G+=np.einsum('fn,fni,fnj->fij',w,vv,vv);R+=np.einsum('fn,fni,fn->fi',w,vv,zz);ng+=n>=2;gm.append(v.mean(0));qm.append(qa[ix].mean())
  G*=len(xa)/len(gm);R*=len(xa)/len(gm);self.coef=np.linalg.solve(G+self.penalty*np.eye(d),R[...,None])[...,0].T;self.coef[:,ng<3]=0;qm=np.array(qm);Z=np.c_[np.ones(len(qm)),qm];self.cond=np.linalg.solve(Z.T@Z+np.diag([.001,2.]),Z.T@np.array(gm));self.lo=min(qm)-.5;self.hi=max(qm)+.5;return self
 def offset(self,h,m,base_offset):
  x,q=self.features(h,m);delta=(x-np.c_[np.ones(len(q)),q]@self.cond)@self.coef;delta[(q<self.lo)|(q>self.hi)]=0;return base_offset+pd.DataFrame(delta,index=h.index,columns=base_offset.columns)
def adapt_select(y,h,m,offs,adapt_ids,val_ids):
 if set(adapt_ids)&set(val_ids):raise ValueError('Overlapping donor sets')
 candidates=dict(offs);models={}
 for pen in [8.,32.]:
  for inter in [False,True]:
   name=f'target_{pen:g}_{int(inter)}';mod=TargetResponse(pen,inter).fit(y,h,m,offs['SourceRobust'],adapt_ids);candidates[name]=mod.offset(h,m,offs['SourceRobust']);models[name]=mod
 win,cv=sentinel_select(y,m,candidates,val_ids);return candidates[win],win,cv,models
