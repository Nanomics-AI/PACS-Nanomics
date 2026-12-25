import copy
import numpy as np,pandas as pd
from help_response import TechnicalResponse,within
from source_response import TransferResponse,score
class RobustHELP(TechnicalResponse):
 def _help(self,h,spike):
  a=h.to_numpy(float)-np.asarray(spike,float)[:,None]-self.href;ok=np.isfinite(a)
  if (ok.mean(1)<self.min_help_fraction).any():raise ValueError('Insufficient HELP coverage')
  D=np.column_stack([np.ones(a.shape[1]),self.axes.T]);k=D.shape[1];safe=np.nan_to_num(a);w=ok.astype(float);reg=np.diag([1e-8]+[.015]*(k-1))
  for _ in range(7):
   G=np.einsum('nh,hi,hj->nij',w,D,D)+reg;b=(w*safe)@D;u=np.linalg.solve(G,b[...,None])[...,0];e=safe-u@D.T
   scale=np.maximum(1.4826*np.nanmedian(np.where(ok,np.abs(e-np.nanmedian(np.where(ok,e,np.nan),axis=1)[:,None]),np.nan),axis=1),.075);w=ok*np.minimum(1,1.5*scale[:,None]/np.maximum(np.abs(e),1e-8))
  return u

def robust_base(y,h,m,rank):
 b=TechnicalResponse(rank,4,8).fit(y,h,m);r=copy.deepcopy(b);r.__class__=RobustHELP
 mm=m[m.role.eq('calibration')];mm=mm[mm.material_id.map(mm.material_id.value_counts())>=2];u=r._help(h.loc[mm.index,r.help_cols],mm.spike_log2);r.scale=np.maximum(np.std(within(u,mm.material_id.to_numpy()),axis=0),.05);z=u/r.scale;r.lo=z.min(0);r.hi=z.max(0);return r

def select_robust(y,h,m):
 configs=[(k,p,r) for r in [1,2,4] for k,p in [('linear',8),('quad',8),('quad',64),('flex',8),('flex',32),('flex',128)]];groups=m.loc[m.role.eq('calibration'),'material_id'].unique();rows=[]
 for fold,gs in enumerate(np.array_split(groups,3)):
  mm=m.copy();mm.loc[~mm.role.eq('calibration'),'role']='unused';mm.loc[mm.role.eq('calibration')&mm.material_id.isin(gs),'role']='evaluation'
  for rank in [1,2,4]:
   base=robust_base(y,h,mm,rank)
   for k,p,r in configs:
    if r!=rank:continue
    mod=TransferResponse(k,p,r).fit(y,h,mm,base);c,_=mod.transform(y,h,mm);s=score(y,c,mm);rows.append((k,p,r,fold,*s,np.mean(s)))
 cv=pd.DataFrame(rows,columns=['kind','pen','rank','fold','within','cross','score']);summ=cv.groupby(['kind','pen','rank']).score.agg(['mean','sem']).reset_index();best=summ.loc[summ['mean'].idxmin()];e=summ[summ['mean']<=best['mean']+.5*best['sem']].copy();e['complexity']=e.kind.map({'linear':0,'quad':1,'flex':2});win=e.sort_values(['complexity','rank','mean']).iloc[0];cfg=(win.kind,int(win.pen),int(win['rank']));return TransferResponse(*cfg).fit(y,h,m,robust_base(y,h,m,cfg[2])),cfg,cv

def choose(oc,nc,ov,nv):
 def get(cv,cfg):
  k,p,r=cfg;return cv[(cv.kind==k)&(cv.pen==p)&(cv['rank']==r)].sort_values('fold')
 a=get(ov,oc);b=get(nv,nc);d=a.score.to_numpy()-b.score.to_numpy();gain=d.mean();se=d.std(ddof=1)/np.sqrt(len(d));return bool(gain>max(.01*a.score.mean(),.5*se) and b.within.mean()<=1.02*a.within.mean() and b.cross.mean()<=1.02*a.cross.mean()),gain,se
