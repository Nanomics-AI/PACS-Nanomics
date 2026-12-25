import numpy as np, pandas as pd
from scipy.special import ndtr
from scipy.optimize import minimize
from help_response import TechnicalResponse
from source_response import TransferResponse,score
from detection_likelihood import detection_fit

class SplineResponse(TransferResponse):
    """Additive truncated cubic basis with linear extrapolation, plus optional pair interactions.
    All knot positions and coefficients fitted in calibration only."""
    def _features(self,h,m):
        if not self.kind.startswith('spline'): return super()._features(h,m)
        mm=m.copy();unseen=~mm.plate.astype(str).isin(self.plates);mm.loc[unseen,'plate']=self.plates[0]
        x=self.base._design(h,mm);u=x[:,:self.base.nh];v=np.clip(u,self.base.lo,self.base.hi);d=u-v
        blocks=[u]
        for knot in [-1.,0.,1.]:
            a=np.maximum(v-knot,0);blocks.append((a**3+3*a*a*d)/6.)
        if self.kind=='spline_inter':
            blocks.append(np.column_stack([v[:,i]*v[:,j]+d[:,i]*v[:,j]+v[:,i]*d[:,j] for i in range(v.shape[1]) for j in range(i+1,v.shape[1])]))
        a=np.column_stack(blocks);x[unseen.to_numpy(),self.base.nh:]=0
        return np.c_[a,x[:,self.base.nh:]],a.shape[1]

def select_spline(y,h,m):
    configs=[(k,p,r) for r in [1,2,4] for k,p in [('linear',8),('quad',8),('quad',64),('flex',8),('flex',32),('flex',128),('spline',16),('spline',64),('spline_inter',32)]]
    groups=m.loc[m.role.eq('calibration'),'material_id'].unique();rows=[]
    for fold,gs in enumerate(np.array_split(groups,3)):
        mm=m.copy();mm.loc[~mm.role.eq('calibration'),'role']='unused';mm.loc[mm.role.eq('calibration')&mm.material_id.isin(gs),'role']='evaluation'
        for r in [1,2,4]:
            base=TechnicalResponse(r,4,8).fit(y,h,mm)
            for k,p,rr in configs:
                if rr!=r:continue
                mod=SplineResponse(k,p,r).fit(y,h,mm,base);c,_=mod.transform(y,h,mm);s=score(y,c,mm);rows.append((k,p,r,fold,*s,np.mean(s)))
    cv=pd.DataFrame(rows,columns=['kind','pen','rank','fold','within','cross','score']);summ=cv.groupby(['kind','pen','rank']).score.agg(['mean','sem']).reset_index();best=summ.loc[summ['mean'].idxmin()];e=summ[summ['mean']<=best['mean']+.5*best['sem']].copy();e['complexity']=e.kind.map({'linear':0,'quad':1,'spline':2,'flex':2,'spline_inter':3});w=e.sort_values(['complexity','rank','mean']).iloc[0];cfg=(w.kind,int(w.pen),int(w['rank']));return SplineResponse(*cfg).fit(y,h,m),cfg,cv

def feature_detection(x,missing,shrink=12):
    """Independent measured-intensity/detection calibration. Feature thresholds shrink to pooled fit.
    x must be known even for failed detections (e.g. calibrated reference dilution experiment)."""
    q,c,t=detection_fit(x.ravel(),missing.ravel());cs=[]
    for j in range(x.shape[1]):
        a=x[:,j];m=missing[:,j]
        def loss(cc):
            p=np.clip(q+(1-q)*ndtr((cc[0]-a)/t),1e-10,1-1e-10)
            return -np.sum(np.where(m,np.log(p),np.log1p(-p)))+shrink*(cc[0]-c)**2/2
        opt=minimize(loss,[c],bounds=[(15,26)],method='L-BFGS-B');cs.append(opt.x[0] if opt.success else c)
    return q,np.array(cs),t

def post(mean,sigma,t,params):
    q,c,w=params;s=np.sqrt(sigma**2+w*w);z=(c-t-mean)/s;p=q+(1-q)*ndtr(z)
    return mean-(1-q)*np.exp(-z*z/2)/np.sqrt(2*np.pi)/np.maximum(p,1e-12)*sigma**2/s,p

def noise_profile(y,m,t):
    c=(y-t).loc[m.role.eq('calibration')];g=m.loc[c.index,'material_id'];r=c-c.groupby(g).transform('mean');v=r.var().to_numpy();v=np.where(np.isfinite(v),v,np.nanmedian(v));n=r.count().to_numpy();prior=np.median(v);return np.sqrt(np.clip((n*v+20*prior)/(n+20),.03**2,1.5**2))

class HeteroGMF:
    def __init__(self,rank,penalty,params,sigma,iterations=120,tol=2e-6): self.rank=rank;self.penalty=penalty;self.params=params;self.sigma=np.asarray(sigma);self.iterations=iterations;self.tol=tol
    def fit(self,y,t,natural):
        obs=np.isfinite(y);r=y-t;self.support=obs.any(0)[None,:]&obs.any(1)[:,None];nat=natural&self.support;assert not (nat&obs).any();active=(obs|nat if self.params is not None else obs)&self.support
        s2=np.broadcast_to(self.sigma**2,(1,y.shape[1]));w=active/s2;self.mu=np.divide(np.nansum(r,0),obs.sum(0),out=np.zeros(y.shape[1]),where=obs.sum(0)>0);u,s,v=np.linalg.svd(np.where(obs,r-self.mu,0),full_matrices=False);k=min(self.rank,len(s));self.U=u[:,:k]*np.sqrt(s[:k]);self.V=v[:k].T*np.sqrt(s[:k]);I=np.eye(k)*self.penalty/np.median(s2);self.history=[]
        for it in range(self.iterations):
            mean=self.mean();a=post(mean,self.sigma,t,self.params)[0] if self.params is not None else mean;f=np.where(obs,r,a)
            A=np.einsum('ij,jk,jl->ikl',w,self.V,self.V)+I;b=(w*(f-self.mu))@self.V;self.U=np.linalg.solve(A,b[...,None])[...,0]
            A=np.einsum('ij,ik,il->jkl',w,self.U,self.U)+I;b=(w*(f-self.mu)).T@self.U;self.V=np.linalg.solve(A,b[...,None])[...,0]
            self.mu=np.divide((w*(f-self.U@self.V.T)).sum(0),w.sum(0),out=self.mu.copy(),where=w.sum(0)>0)
            mean=self.mean();loss=np.sum(np.where(obs,(r-mean)**2/s2,0))/2+I[0,0]*(np.sum(self.U**2)+np.sum(self.V**2))/2
            if self.params is not None:loss-=np.log(np.maximum(post(mean,self.sigma,t,self.params)[1][nat],1e-12)).sum()
            self.history.append(float(loss))
            if it>4 and abs(self.history[-2]-loss)<self.tol*max(1,abs(loss)):break
        self.converged=it<self.iterations-1;return self
    def mean(self):return self.mu+self.U@self.V.T
    def predict(self,t,nat):
        mean=self.mean();p=np.where(nat,post(mean,self.sigma,t,self.params)[0],mean) if self.params is not None else mean;return np.where(self.support,p,np.nan)
