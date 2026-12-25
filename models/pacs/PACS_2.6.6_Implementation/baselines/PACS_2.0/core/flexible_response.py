"""QC-anchored flexible technical response. Log2 inputs. Study protein data never enter fit.
Ablations: plate-only, HELP common, HELP full linear, quadratic, nonlinear soft hinges.
"""
import numpy as np,pandas as pd
from help_response import TechnicalResponse,paired_metrics

class FlexibleResponse:
 def __init__(self,kind='flex',pen=8,rank=2):self.kind=kind;self.pen=pen;self.rank=rank
 def _features(self,h,m):
  if self.kind=='plate':return np.column_stack([m.plate.astype(str).eq(p) for p in self.plates]).astype(float),0
  x=self.base._design(h,m);u=x[:,:self.base.nh];v=np.clip(u,self.base.lo,self.base.hi);d=u-v
  if self.kind=='median':u=u[:,:1]
  blocks=[u]
  if self.kind in ('quad','flex'):
   blocks.append(np.column_stack([v[:,i]*v[:,j]+d[:,i]*v[:,j]+v[:,i]*d[:,j] for i in range(v.shape[1]) for j in range(i,v.shape[1])]))
  if self.kind=='flex':
   # Bounded curvature, smooth saturation and interactions; linear tails for quadratic terms.
   blocks.extend([np.tanh(v),np.tanh(2*v),np.sin(v),np.cos(v)-1])
  a=np.column_stack(blocks);return np.c_[a,x[:,self.base.nh:]],a.shape[1]
 def fit(self,y,h,m,base=None):
  mm=m[m.role.eq('calibration')];mm=mm[mm.material_id.map(mm.material_id.value_counts())>=2];self.plates=sorted(mm.plate.astype(str).unique());self.proteins=y.columns
  self.base=None if self.kind=='plate' else (base or TechnicalResponse(self.rank,4,8).fit(y,h,m))
  X,k=self._features(h.loc[mm.index],mm);self.anchor=X.mean(0);g=mm.material_id.to_numpy();Y=y.loc[mm.index].to_numpy();F=Y.shape[1];n,D=X.shape
  # Vectorized observed-only within-material contrasts, separately for each protein.
  A=np.broadcast_to(X[None,:,:],(F,n,D)).copy();b=Y.T.copy();ok=np.isfinite(b);w=np.zeros_like(b)
  for gg in np.unique(g):
   j=np.flatnonzero(g==gg);mask=ok[:,j];cnt=mask.sum(1);den=np.maximum(cnt,1);a0=np.einsum('fn,nd->fd',mask,X[j])/den[:,None];b0=np.nansum(b[:,j],axis=1)/den
   A[:,j,:]-=a0[:,None,:];b[:,j]-=b0[:,None];w[:,j]=mask*(cnt[:,None]>=2)/np.maximum(cnt[:,None],1)
  w*=n/np.maximum(w.sum(1,keepdims=True),1);b=np.nan_to_num(b);A*=np.sqrt(w)[:,:,None];b*=np.sqrt(w)
  self.eligible=(w>0).sum(1)>=8
  nlin=0 if self.kind=='plate' else (1 if self.kind=='median' else self.base.nh)
  pen=np.r_[np.repeat(4.,nlin),np.repeat(float(self.pen),k-nlin),np.repeat(8.,D-k)]
  gram=np.einsum('fni,fnj->fij',A,A);rhs=np.einsum('fni,fn->fi',A,b);P=np.diag(pen)
  first=np.linalg.solve(gram+P,rhs[:,:,None])[:,:,0];prior=np.median(first[self.eligible],axis=0)
  coef=np.linalg.solve(gram+P,(rhs+pen*prior)[:,:,None])[:,:,0];coef[~self.eligible]=0;self.b=coef.T;return self
 def transform(self,y,h,m):
  X,_=self._features(h.loc[y.index],m.loc[y.index]);t=pd.DataFrame((X-self.anchor)@self.b,index=y.index,columns=self.proteins)
  if self.kind=='plate':flag=np.zeros(len(y),bool)
  else:
   u=self.base._design(h.loc[y.index],m.loc[y.index])[:,:self.base.nh];flag=((u<self.base.lo)|(u>self.base.hi)).any(1)
  return y-t,t,pd.Series(flag,index=y.index)

def select164(y,h,m):
 configs=[('linear',8),('quad',8),('quad',64),('flex',8),('flex',32),('flex',128)]
 groups=m.loc[m.role.eq('calibration'),'material_id'].unique();rows=[]
 for i,gs in enumerate(np.array_split(groups,3)):
  mm=m.copy();mm.loc[mm.role.eq('evaluation'),'role']='unused';mm.loc[mm.role.eq('calibration')&mm.material_id.isin(gs),'role']='evaluation';base=TechnicalResponse(2,4,8).fit(y,h,mm)
  for kind,pen in configs:
   mod=FlexibleResponse(kind,pen).fit(y,h,mm,base);c,_,_=mod.transform(y,h,mm);p=paired_metrics(y,c,mm).groupby(['scope','material_id']).corrected_rmse.mean().groupby('scope').mean();rows.append(dict(kind=kind,pen=pen,fold=i,score=p.mean()))
 cv=pd.DataFrame(rows);winner=cv.groupby(['kind','pen']).score.mean().idxmin();return FlexibleResponse(*winner).fit(y,h,m),winner,cv
