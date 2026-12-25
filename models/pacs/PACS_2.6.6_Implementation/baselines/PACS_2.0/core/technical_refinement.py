"""Experimental joint calibration-likelihood GMF. Log2 inputs.
Study intensity may update technical coefficients ONLY in research branch.
"""
import numpy as np,pandas as pd
from scipy.special import ndtr
from scipy.optimize import minimize
from calibration import LikelihoodGMF
from gaussian_likelihood import post
from target_adaptation import TargetResponse
from donor_validation import sentinel_select

def response_design(y,h,m,t,adapt_ids):
    enc=TargetResponse(32.,True).fit(y,h,m,t,adapt_ids)
    x,q=enc.features(h,m);x=x-np.c_[np.ones(len(q)),q]@enc.cond
    x[(q<enc.lo)|(q>enc.hi)]=0
    return x,enc

def contrast_stats(y,m,t,x,adapt_ids):
    # Profile out each material's protein abundance, using observed entries only.
    mask=m.role.eq('calibration')|m.material_id.isin(set(map(str,adapt_ids)))
    r=(y-t).to_numpy();groups=m.material_id.to_numpy();p=r.shape[1];d=x.shape[1]
    G=np.zeros((p,d,d));R=np.zeros((p,d));n=np.zeros(p)
    for g in np.unique(groups[mask]):
        ix=mask.to_numpy()&(groups==g);z=r[ix].T;v=x[ix];ok=np.isfinite(z);cnt=ok.sum(1);den=np.maximum(cnt,1)
        vc=v[None,:,:]-np.einsum('fn,nd->fd',ok,v)[:,None,:]/den[:,None,None]
        rc=np.where(ok,z-np.nansum(z,1)[:,None]/den[:,None],0.)
        w=ok*(cnt[:,None]>=2)
        G+=np.einsum('fn,fni,fnj->fij',w,vc,vc);R+=np.einsum('fn,fni,fn->fi',w,vc,rc);n+=np.maximum(cnt-1,0)
    return G,R,n

class JointCalibrationGMF:
    def __init__(self,rank=4,penalty=4.,params=None,sigma=.45,weight=4.,ridge=32.,iterations=300):
        self.rank=rank;self.penalty=penalty;self.params=params;self.sigma=np.asarray(sigma);self.weight=weight;self.ridge=ridge;self.iterations=iterations
    def fit(self,y,t,natural,x,stats,warm=None):
        y=np.asarray(y,float);t=np.asarray(t,float);natural=np.asarray(natural,bool);x=np.asarray(x,float)
        obs=np.isfinite(y);assert not (obs&natural).any();self.support=obs.any(0)[None,:]&obs.any(1)[:,None];nat=natural&self.support
        if warm is None:warm=LikelihoodGMF(self.rank,self.penalty,self.params,self.sigma,150).fit(y,t,natural)
        n,p=y.shape;k=warm.U.shape[1];d=x.shape[1];s2=np.broadcast_to(self.sigma**2,(p,));lam=self.penalty/np.median(s2)
        G,R,count=stats;G=G.copy();R=R.copy();valid=count>=3;G[~valid]=0;R[~valid]=0
        reg=self.weight*G+self.ridge*np.eye(d)[None,:,:];rhs=self.weight*R
        def unpack(a):return a[:n*k].reshape(n,k),a[n*k:(n+p)*k].reshape(p,k),a[(n+p)*k:(n+p)*k+p],a[(n+p)*k+p:].reshape(d,p)
        y0=np.where(obs,y-t,0.)
        def obj(a):
            u,v,mu,b=unpack(a);b=b*valid[None,:];mu0=mu+u@v.T;delta=x@b;err=np.where(obs,mu0+delta-y0,0.);grad=err/s2;loss=.5*np.sum(err*grad)+.5*lam*(np.sum(u*u)+np.sum(v*v))
            if self.params is not None:
                q,c,s=self.params;sd=np.sqrt(s2+s*s);z=(c-t-delta-mu0)/sd;pr=q+(1-q)*ndtr(z);pp=np.maximum(pr,1e-12)
                loss-=np.log(pp[nat]).sum();g=(1-q)*np.exp(-.5*z*z)/np.sqrt(2*np.pi)/pp/sd;grad+=np.where(nat&(pr>1e-12),g,0.)
            gb=np.einsum('pij,jp->ip',reg,b)-rhs.T
            loss+=.5*np.sum((b*(gb-rhs.T))/s2)
            return float(loss),np.r_[(grad@v+lam*u).ravel(),(grad.T@u+lam*v).ravel(),grad.sum(0),((x.T@grad+gb/s2)*valid[None,:]).ravel()]
        a=np.r_[warm.U.ravel(),warm.V.ravel(),warm.mu,np.zeros(d*p)]
        # Directional derivative check at initial state (deterministic, independent of truth).
        rng=np.random.default_rng(17);v=rng.normal(size=len(a));v/=np.linalg.norm(v);eps=1e-5
        fd=(obj(a+eps*v)[0]-obj(a-eps*v)[0])/(2*eps);an=obj(a)[1]@v
        self.gradcheck=abs(fd-an)/max(1.,abs(fd),abs(an));assert self.gradcheck<1e-4,(fd,an)
        self.trace=[]
        def record(a):
            u,v,mu,b=unpack(a);mean=mu+u@v.T;offset=t+x@b;pred=post(mean,self.sigma,offset,self.params)[0] if self.params is not None else mean
            self.trace.append((obj(a)[0],np.sqrt(np.mean((x@b)**2)),np.sqrt(np.mean((u@v.T)**2)),np.mean(pred[nat]) if nat.any() else np.nan))
        record(a);fit=minimize(obj,a,jac=True,method='L-BFGS-B',callback=record,options={'maxiter':self.iterations,'ftol':1e-8,'gtol':1e-4,'maxls':30})
        self.U,self.V,self.mu,self.delta=unpack(fit.x);self.delta*=valid[None,:];self.history=[r[0] for r in self.trace];self.converged=bool(fit.success);self.message=str(fit.message);self.gradient_inf=float(np.max(np.abs(fit.jac)))
        return self
    def mean(self):return self.mu+self.U@self.V.T
    def predict(self,t,natural):
        mean=self.mean();p=np.where(natural,post(mean,self.sigma,t,self.params)[0],mean) if self.params is not None else mean
        return np.where(self.support,p,np.nan)

def fit_modes(y,m,t,x,stats,adapt_ids,gate_ids,params,sigma,rank=4,penalty=4.,mask=None,iterations=250):
    used=set(m.loc[~m.role.eq('unused'),'material_id'])|set(map(str,adapt_ids))
    if set(map(str,gate_ids))&used:raise ValueError('joint gate overlaps training/evaluation')
    st=m.role.eq('study');Y=y.loc[st].to_numpy();nat=~np.isfinite(Y);tr=Y.copy()
    if mask is not None:tr[mask]=np.nan
    tt=t.loc[st].to_numpy();xs=x[st];warm=LikelihoodGMF(rank,penalty,params,sigma,iterations).fit(tr,tt,nat)
    fits={'Frozen':warm};offsets={'Frozen':t}
    for name,weight,ridge in [('Free',0.,.01),('Anchor1',1.,32.),('Anchor8',8.,32.),('Anchor32',32.,32.)]:
        g=JointCalibrationGMF(rank,penalty,params,sigma,weight,ridge,iterations).fit(tr,tt,nat,xs,stats,warm)
        fits[name]=g;offsets[name]=t+pd.DataFrame(x@g.delta,index=t.index,columns=t.columns)
    # Same-data comparator: exact regularized least squares on independent calibration contrasts ONLY.
    G,R,count=stats;G=G.copy();R=R.copy();valid=count>=3;G[~valid]=0;R[~valid]=0
    for weight in (1.,8.,32.):
        name=f'CalOnly{int(weight)}';reg=weight*G+32.*np.eye(x.shape[1])[None,:,:]
        delta=np.linalg.solve(reg,(weight*R)[...,None])[...,0].T
        off=t+pd.DataFrame(x@delta,index=t.index,columns=t.columns);offsets[name]=off
        fits[name]=LikelihoodGMF(rank,penalty,params,sigma,iterations).fit(tr,off.loc[st].to_numpy(),nat)
    eligible={n:o for n,o in offsets.items() if n=='Frozen' or (n!='Free' and fits[n].converged)}
    jw,jcv=sentinel_select(y,m,{n:o for n,o in eligible.items() if not n.startswith('CalOnly')},gate_ids,baseline='Frozen')
    cw,ccv=sentinel_select(y,m,{n:o for n,o in eligible.items() if n=='Frozen' or n.startswith('CalOnly')},gate_ids,baseline='Frozen')
    win,cv=sentinel_select(y,m,eligible,gate_ids,baseline='Frozen')
    _,allcv=sentinel_select(y,m,offsets,gate_ids,baseline='Frozen')
    return fits,offsets,win,allcv,jw,cw
