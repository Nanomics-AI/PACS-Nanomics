"""AdaptiveLikelihood stage 2: frozen calibrated offsets, joint feature/latent/noise/detection likelihood.
All values log2. Independent detection reference denotes realized raw measurement before censoring.
"""
import numpy as np
from scipy.special import ndtr
from scipy.optimize import minimize
from calibration import LikelihoodGMF
from gaussian_likelihood import post

class ModuleGMF:
    def __init__(self, rank=4, feature_penalty=8., adapt_variance=False, adapt_detection=False, iterations=400, prior_n=30., detection_prior=20., module_penalty=0., modules=None, repeat_penalty=0., repeat_groups=None):
        self.rank=rank; self.fp=feature_penalty; self.av=adapt_variance; self.ad=adapt_detection; self.iterations=iterations; self.prior_n=prior_n; self.dp=detection_prior; self.mp=module_penalty; self.modules=modules; self.repeat_penalty=float(repeat_penalty); self.repeat_groups=repeat_groups
        if not np.isfinite(self.repeat_penalty) or self.repeat_penalty<0:raise ValueError("Invalid repeat penalty")
    def fit(self,y,t,natural,Z,sigma,params,reference=None,warm=None,technical=None):
        y,t,Z=np.asarray(y,float),np.asarray(t,float),np.asarray(Z,float); natural=np.asarray(natural,bool); obs=np.isfinite(y); n,p=y.shape; f=Z.shape[1]
        assert not (obs&natural).any() and Z.shape[0]==p
        self.support=obs.any(0)[None,:]&obs.any(1)[:,None]; nat=natural&self.support; s0=np.broadcast_to(np.asarray(sigma,float)**2,(p,)).copy(); lam=4/np.median(s0); Q=Z/np.sqrt(p); self.Z=Z
        project=lambda v:v-Q@(Q.T@v)
        # Optional soft constraint on biological row scores, not technical offsets.
        rg=[]
        if self.repeat_penalty:
            if self.repeat_groups is None:raise ValueError("Repeat penalty requires explicit groups")
            seen=set()
            for g in self.repeat_groups:
                a=np.asarray(g,int)
                if a.ndim!=1 or len(np.unique(a))!=len(a) or (a<0).any() or (a>=n).any() or seen.intersection(a.tolist()):raise ValueError("Invalid overlapping repeat groups")
                seen.update(a.tolist())
                if len(a)>1:rg.append(a)
        def repeat_residual(a):
            v=np.zeros_like(a)
            for ix in rg:v[ix]=a[ix]-a[ix].mean(0)
            return v
        groups=[] if self.modules is None else [np.flatnonzero(np.asarray(self.modules)==j) for j in np.unique(self.modules) if j!='unassigned']
        groups=[g for g in groups if len(g)>=2]
        def module_residual(l):
            res=np.zeros_like(l)
            for g in groups:res[g]=l[g]-l[g].mean(0)
            return res
        ml=self.mp/np.median(s0)
        if self.ad and (params is None or reference is None):raise ValueError('Adaptive detection requires independent target calibration')
        if warm is None:warm=LikelihoodGMF(self.rank,4,params,np.sqrt(s0),120).fit(y,t,natural)
        k=warm.U.shape[1]; r=np.where(obs,y-t,0); counts=obs.sum(0); valid=counts>=8
        if params is not None:q,c,w=params; c=np.broadcast_to(c,(p,)); q=np.broadcast_to(q,(p,))
        if self.ad:
            a,b=map(np.asarray,reference); b=b.astype(bool); ok=np.isfinite(a); a=np.where(ok,a,0.)
        N=n*k; P=p*k; F=n*f
        if technical is None:
            x=np.zeros((n,0)); G=np.zeros((p,0,0)); R=np.zeros((p,0)); eligible=np.zeros(p,bool); anchor=0.; ridge=0.
        else:
            x,(G,R,count),anchor,ridge=technical; x=np.asarray(x,float); G=np.asarray(G,float); R=np.asarray(R,float);eligible=np.asarray(count)>=3
            assert x.shape[0]==n and G.shape==(p,x.shape[1],x.shape[1]) and R.shape==(p,x.shape[1]) and anchor>0 and ridge>0
        dtech=x.shape[1]; reg=anchor*G+ridge*np.eye(dtech)[None,:,:]; rhs=anchor*R.T; end=N+P+p+F+p
        def tech(v):return v[end:end+dtech*p].reshape(dtech,p)*eligible[None,:]
        def unpack(v):return v[:N].reshape(n,k),project(v[N:N+P].reshape(p,k)),v[N+P:N+P+p],v[N+P+p:N+P+p+F].reshape(n,f),v[N+P+p+F:N+P+p+F+p],v[-1]
        def dprob(z):
            prob=q+(1-q)*ndtr(z); pdf=(1-q)*np.exp(-z*z/2)/np.sqrt(2*np.pi); return np.clip(prob,1e-12,1-1e-12),pdf
        def obj(v):
            u,l,mu,gamma,eta,shift=unpack(v); eta=eta*valid if self.av else eta*0; shift=shift if self.ad else 0.; var=s0*np.exp(eta); btech=tech(v); delta=x@btech; mean=mu+u@l.T+gamma@Z.T+delta; err=np.where(obs,mean-r,0); grad=err/var
            loss=.5*np.sum(err*grad)+.5*np.sum(counts*np.log(var))+.5*lam*(np.sum(u*u)+np.sum(l*l))+.5*self.fp/np.median(s0)*np.sum(gamma*gamma)
            mr=module_residual(l); loss+=.5*ml*np.sum(mr*mr)
            ur=repeat_residual(u) if rg else None; gr=repeat_residual(gamma) if rg else None
            if rg:loss+=.5*self.repeat_penalty*(lam*np.sum(ur*ur)+self.fp/np.median(s0)*np.sum(gr*gr))
            ge=.5*(counts-np.sum(err*grad,0)); gs=0.
            # inverse-gamma-like prior on variance, centered at QC-derived starting scale
            loss+=.5*self.prior_n*np.sum(eta+np.exp(-eta)-1); ge+=.5*self.prior_n*(1-np.exp(-eta))
            if params is not None:
                sd=np.sqrt(var+w*w); z=(c+shift-t-mean)/sd; pr,pdf=dprob(z); loss-=np.log(pr[nat]).sum(); g=pdf/pr/sd; grad+=np.where(nat,g,0); ge+=np.sum(np.where(nat,pdf/pr*z*var/(2*sd**2),0),0);gs-=np.sum(g[nat])
                if self.ad:
                    # Detection of observed measured intensities is part of likelihood when curve is trainable.
                    zo=(c+shift-np.where(obs,y,0))/w; po,fo=dprob(zo);loss-=np.log1p(-po[obs]).sum();gs+=np.sum((fo/(1-po)/w)[obs]);
                    ze=(c+shift-a)/w;pe,fe=dprob(ze);loss-=np.sum(np.where(b,np.log(pe),np.log1p(-pe))[ok]);gs+=np.sum(np.where(b,-fe/pe/w,fe/(1-pe)/w)[ok]);loss+=.5*self.dp*shift**2;gs+=self.dp*shift
            gb=np.einsum('pij,jp->ip',reg,btech)-rhs
            loss+=.5*np.sum(btech*(gb-rhs)/s0)
            return float(loss),np.r_[(grad@l+lam*u+(self.repeat_penalty*lam*ur if rg else 0.)).ravel(),project(grad.T@u+lam*l+ml*mr).ravel(),grad.sum(0),(grad@Z+self.fp/np.median(s0)*(gamma+(self.repeat_penalty*gr if rg else 0.))).ravel(),ge*valid if self.av else np.zeros(p),((x.T@grad+gb/s0)*eligible[None,:]).ravel(),gs if self.ad else 0.]
        v=np.r_[warm.U.ravel(),project(warm.V).ravel(),warm.mu,np.zeros(F+p+dtech*p+1)]; bounds=[(None,None)]*(N+P+p+F)+[(-1.3863,1.3863) if self.av and j else (0,0) for j in valid]+[(None,None) if j else (0,0) for _ in range(dtech) for j in eligible]+[(-1.5,1.5) if self.ad else (0,0)]
        rng=np.random.default_rng(182); d=rng.normal(size=len(v));d[np.array([a==b and a is not None for a,b in bounds])]=0;d/=np.linalg.norm(d);eps=1e-5;fd=(obj(v+eps*d)[0]-obj(v-eps*d)[0])/(2*eps);an=obj(v)[1]@d;self.gradcheck=abs(fd-an)/max(1,abs(fd),abs(an));assert self.gradcheck<1e-4,self.gradcheck
        # scipy usually evaluates the accepted iterate before invoking its callback.
        # Reuse that exact objective value; never approximate or reuse at a different point.
        cache_x=None;cache_loss=None;self.callback_cache_hits=0;self.callback_cache_misses=0
        def evaluated(v):
            nonlocal cache_x,cache_loss
            loss,grad=obj(v);cache_x=np.array(v,copy=True);cache_loss=loss;return loss,grad
        self.trace=[];self.technical_trace=[]
        def record(v):
            u,l,mu,gamma,eta,shift=unpack(v)
            if cache_x is not None and np.array_equal(cache_x,v):value=float(cache_loss);self.callback_cache_hits+=1
            else:value=float(obj(v)[0]);self.callback_cache_misses+=1
            self.technical_trace.append([len(self.technical_trace),value,float(np.sqrt(np.mean((x@tech(v))**2))) if dtech else 0.]);self.trace.append([value,float(np.median(np.sqrt(s0*np.exp(eta)))),float(shift),float(np.sqrt(np.mean((u@l.T)**2))),float(np.sqrt(np.mean((gamma@Z.T)**2)))])
        record(v);opt=minimize(evaluated,v,jac=True,bounds=bounds,method='L-BFGS-B',callback=record,options=dict(maxiter=self.iterations,ftol=1e-8,gtol=1e-4,maxls=40));self.U,self.V,self.mu,self.gamma,eta,self.shift=unpack(opt.x);self.delta=tech(opt.x);self.sigma=np.sqrt(s0*np.exp(eta));self.params=None if params is None else (q,c+self.shift,w);self.history=[x[0] for x in self.trace];self.converged=bool(opt.success);self.message=str(opt.message);return self
    def mean(self):return self.mu+self.U@self.V.T+self.gamma@self.Z.T
    def predict(self,t,natural):
        m=self.mean();v=np.where(natural,post(m,self.sigma,t,self.params)[0],m) if self.params is not None else m;return np.where(self.support,v,np.nan)

    def conditional_sd(self,t,natural):
        # Conditional SD of corrected noisy measurement, not posterior CI for true abundance.
        var=self.sigma**2; m=self.mean(); sd=np.broadcast_to(self.sigma,m.shape).copy()
        if self.params is not None:
            q,c,w=self.params;total=np.sqrt(var+w*w);z=(c-t-m)/total;pr=np.maximum(q+(1-q)*ndtr(z),1e-12);a=(1-q)*np.exp(-.5*z*z)/np.sqrt(2*np.pi)/pr;v=var-a*z*var**2/total**2-(a*var/total)**2;sd=np.where(natural,np.sqrt(np.maximum(v,0.)),sd)
        return np.where(self.support,sd,np.nan)

def detection_loss(params,reference):
    if params is None:return np.nan
    a,b=reference; q,c,w=params;ok=np.isfinite(a);p=np.clip(q+(1-q)*ndtr((c-a)/w),1e-12,1-1e-12);return float(-np.mean(np.where(b,np.log(p),np.log1p(-p))[ok]))
