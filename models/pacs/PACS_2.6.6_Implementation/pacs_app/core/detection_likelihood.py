"""Fixed-offset Gaussian EM with external probit detection calibration."""
import numpy as np
from scipy.special import ndtr
from scipy.optimize import minimize

def detection_fit(x,m):
    def loss(p):
        q,c,t=p; a=np.clip(q+(1-q)*ndtr((c-x)/t),1e-9,1-1e-9)
        return -np.mean(np.where(m,np.log(a),np.log1p(-a)))
    fit=minimize(loss,[.05,21,.6],bounds=[(.001,.6),(15,26),(.08,4)],method='L-BFGS-B')
    if not fit.success: raise RuntimeError(fit.message)
    return fit.x

def posterior(mean,sigma,offset,params):
    q,c,t=params;s=np.sqrt(sigma**2+t*t);z=(c-offset-mean)/s;p=q+(1-q)*ndtr(z)
    return mean-(1-q)*np.exp(-z*z/2)/np.sqrt(2*np.pi)/np.maximum(p,1e-12)*sigma**2/s,p

class LoopGMF:
    def __init__(self,rank=3,penalty=3.,iterations=80,params=None,sigma=.25):
        self.rank=rank;self.penalty=penalty;self.iterations=iterations;self.params=params;self.sigma=sigma
    def fit(self,y,t,natural,x=None,info=None,anchor=np.inf):
        r=np.asarray(y,float)-t;obs=np.isfinite(r);natural=np.asarray(natural,bool)
        if (natural&obs).any() or not np.isfinite(t).all():raise ValueError('invalid masks/offset')
        self.delta=None if x is None else np.zeros((x.shape[1],r.shape[1]));joint=x is not None and np.isfinite(anchor)
        self.support=obs.any(0)[None,:]&obs.any(1)[:,None];natural=natural&self.support;active=(obs|natural if self.params is not None else obs)&self.support;w=active.astype(float)
        self.mu=np.divide(np.nansum(r,0),obs.sum(0),out=np.zeros(r.shape[1]),where=obs.sum(0)>0)
        u,s,v=np.linalg.svd(np.where(obs,r-self.mu,0),full_matrices=False);k=min(self.rank,len(s));self.U=u[:,:k]*np.sqrt(s[:k]);self.V=v[:k].T*np.sqrt(s[:k]);I=np.eye(k)*self.penalty;self.history=[]
        if joint:
            reg=anchor*info+.01*np.eye(x.shape[1])[None];xx=np.einsum("nf,ni,nj->fij",w,x,x)+reg
        for it in range(self.iterations):
            tech=t+x@self.delta if joint else t;mean=self.mean();a=posterior(mean,self.sigma,tech,self.params)[0] if self.params is not None else mean;filled=np.where(obs,y-tech,a)
            A=np.einsum('ij,jk,jl->ikl',w,self.V,self.V)+I;b=(w*(filled-self.mu))@self.V;self.U=np.linalg.solve(A,b[...,None])[...,0]
            A=np.einsum('ij,ik,il->jkl',w,self.U,self.U)+I;b=(w*(filled-self.mu)).T@self.U;self.V=np.linalg.solve(A,b[...,None])[...,0]
            self.mu=np.divide((w*(filled-self.U@self.V.T)).sum(0),w.sum(0),out=self.mu.copy(),where=w.sum(0)>0)
            if joint:
                rhs=x.T@(w*(filled+x@self.delta-self.mean()));self.delta=np.linalg.solve(xx,rhs.T[...,None])[...,0].T
            tech=t+x@self.delta if joint else t
            mean=self.mean();loss=np.sum(np.where(obs,(y-tech-mean)**2,0))/(2*self.sigma**2)+self.penalty*(np.sum(self.U**2)+np.sum(self.V**2))/(2*self.sigma**2)
            if joint:loss+=np.einsum("if,fij,jf->",self.delta,reg,self.delta)/(2*self.sigma**2)
            if self.params is not None:loss-=np.log(np.maximum(posterior(mean,self.sigma,tech,self.params)[1][natural],1e-12)).sum()
            self.history.append(float(loss))
            if it>4 and abs(self.history[-2]-loss)<1e-7*max(1,abs(loss)):break
        return self
    def mean(self):return self.mu+self.U@self.V.T
    def predict(self,t,natural=None):
        m=self.mean();p=m.copy()
        if self.params is not None and natural is not None:p=np.where(natural,posterior(m,self.sigma,t,self.params)[0],m)
        return np.where(self.support,p,np.nan)
    def impute(self,y,t,natural):return np.where(np.isfinite(y),y-t,self.predict(t,natural))
