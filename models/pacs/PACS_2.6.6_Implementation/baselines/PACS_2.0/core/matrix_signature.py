"""HELP-only stable marker: between/within calibration donor covariance. No external marker at fit/predict."""
import numpy as np,pandas as pd
from scipy.linalg import eigh
from donor_validation import MatrixResponse
from calibration import fitted,pair_rows
from copy import deepcopy
class StableHELP:
 def fit(self,h,m):
  ca=m.role.eq('calibration');h=h.loc[ca];m=m.loc[ca];self.cols=list(h.columns);a=h.to_numpy(float)-m.spike_log2.to_numpy()[:,None];self.center=np.nanmedian(a,0);a-=self.center;a-=np.nanmedian(a,1)[:,None];a=np.nan_to_num(a);self.scale=np.maximum(np.median(np.abs(a),0)*1.4826,.1);a=np.clip(a/self.scale,-5,5);self.loc=a.mean(0);a-=self.loc;means=[];within=[]
  for _,g in m.groupby('material_id'):
   x=a[m.index.get_indexer(g.index)];means.append(x.mean(0));within.append(x-x.mean(0))
  u=np.vstack(within);v=np.array(means);W=u.T@u/max(len(u)-len(v),1);B=np.cov(v,rowvar=False);reg=.3*np.trace(W)/len(W)+.02;val,vec=eigh(B,W+reg*np.eye(len(W)));self.axis=vec[:,-1];self.eigen=float(val[-1]);p=a@self.axis;self.mu=p.mean();self.sd=max(p.std(),.05);return self
 def transform(self,h,m):
  a=h[self.cols].to_numpy(float)-m.spike_log2.to_numpy()[:,None]-self.center;a-=np.nanmedian(a,1)[:,None];a=np.clip(np.nan_to_num(a)/self.scale,-5,5)-self.loc;return (a@self.axis-self.mu)/self.sd
 def metadata(self,h,m):
  q=m.copy();q['matrix_marker']=self.transform(h,m);return q
class HELPTransfer:
 def __init__(self,base,penalty=16):self.base=deepcopy(base);self.penalty=penalty
 def fit(self,y,h,m):
  self.encoder=StableHELP().fit(h,m);self.model=MatrixResponse(self.base,self.penalty,True).fit(y,h,self.encoder.metadata(h,m));return self
 def offset(self,y,h,m):return self.model.offset(y,h,self.encoder.metadata(h,m))
 def calibrate_bridge(self,y,h,m):self.model.calibrate_bridge(y,h,self.encoder.metadata(h,m));return self
 def support(self,h,m):return self.model.support(self.encoder.metadata(h,m))
def fit178(y,h,m,base,model_class=HELPTransfer):
 robust=bool(base['v170_weight']);cfg=base['v170_config'] if robust else base['v165_config'];q0=base['b' if robust else 'a'];ca=m.role.eq('calibration');groups=np.array(sorted(m.loc[ca,'material_id'].unique()));rows=[];configs=[4.,16.,64.]
 for fold,gs in enumerate(np.array_split(groups,4)):
  mm=m.loc[ca].copy();mm.loc[mm.material_id.isin(gs),'role']='evaluation';a=y.loc[mm.index];hh=h.loc[mm.index];b=fitted(cfg,a,hh,mm,robust);mods={'SourceRobust':b};mods.update({str(p):model_class(b,p).fit(a,hh,mm) for p in configs})
  for name,mod in mods.items():
   for g,scope,e in pair_rows(a-mod.offset(a,hh,mm),mm):rows.append((fold,g,scope,name,e))
 cv=pd.DataFrame(rows,columns=['fold','material','scope','model','rmse']);w=cv.pivot(index=['fold','material','scope'],columns='model',values='rmse').dropna();s=[]
 for name in w:
  a=w[name]/w.SourceRobust.clip(lower=1e-8);sc=a.groupby(level='scope').mean();worst=a.groupby(level='material').mean().max();s.append((name,sc['within'],sc['cross'],worst,sc.mean()+.25*worst))
 ss=pd.DataFrame(s,columns=['model','within_ratio','cross_ratio','worst_material_ratio','objective']);ok=ss[(ss.model!='SourceRobust')&(ss.within_ratio<.99)&(ss.cross_ratio<.99)&(ss.worst_material_ratio<1.05)];win=ok.sort_values('objective').iloc[0].model if len(ok) else 'SourceRobust';mod=q0
 if win!='SourceRobust':mod=model_class(q0,float(win)).fit(y,h,m).calibrate_bridge(y,h,m)
 return dict(model=mod,selected=win,cv=cv,selection=ss)
