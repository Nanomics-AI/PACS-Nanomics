"""PACS SourceBlend integrated research candidate. Log2 input. Independent technical calibration.
No cohort phenotype or endogenous study intensity enters technical fitting/selection.
"""
import numpy as np, pandas as pd
from scipy.special import ndtr
from scipy.optimize import minimize
from source_response import TransferResponse, select, score
from robust_response import robust_base, select_robust, choose
from gaussian_likelihood import HeteroGMF, noise_profile

WEIGHTS=[0,.25,.5,.75,1.]

def check_inputs(y,h,m):
    if not all(a.index.is_unique and a.columns.is_unique for a in [y,h,m]):raise ValueError('Duplicate run IDs or columns')
    if set(y.index)!=set(h.index) or set(y.index)!=set(m.index):raise ValueError('Run IDs must match exactly')
    h=h.loc[y.index].astype(float);y=y.astype(float);m=m.loc[y.index].copy()
    if not {'role','material_id','plate','spike_log2'}.issubset(m):raise ValueError('Required metadata: role, material_id, plate, spike_log2')
    if not m.role.isin(['calibration','evaluation','bridge','study','unused']).all():raise ValueError('Unknown role')
    if m[['role','material_id','plate','spike_log2']].isna().any().any() or not np.isfinite(m.spike_log2.astype(float)).all():raise ValueError('Incomplete metadata')
    if np.isinf(y.to_numpy()).any() or np.isinf(h.to_numpy()).any():raise ValueError('Use NaN rather than infinities; log2 inputs required')
    m.plate=m.plate.astype(str);m.material_id=m.material_id.astype(str);m.spike_log2=m.spike_log2.astype(float)
    cal=m[m.role.eq('calibration')];ev=m[m.role.eq('evaluation')]
    if cal.material_id.nunique()<3:raise ValueError('At least 3 distinct repeated calibration materials required; 6+ recommended')
    if (cal.material_id.value_counts()<2).any():raise ValueError('Calibration materials must have repeat measurements')
    if set(cal.material_id)&set(ev.material_id):raise ValueError('Independent evaluation material IDs must not occur in calibration')
    if set(cal.material_id)&set(m.loc[m.role.eq('study'),'material_id']):raise ValueError('Study material IDs must not overlap calibration')
    if not set(m.loc[m.role.eq('bridge'),'material_id']).issubset(set(cal.material_id)):raise ValueError('Bridge material must match calibration material')
    if not m.role.eq('study').any():raise ValueError('Study runs required')
    return y,h,m

def fitted(cfg,y,h,m,robust):
    k,p,r=cfg
    return TransferResponse(k,p,r).fit(y,h,m,robust_base(y,h,m,r) if robust else None)

def pair_rows(c,m):
    rows=[]
    for g,q in m[m.role.eq('evaluation')].groupby('material_id'):
        a=c.loc[q.index].to_numpy();p=q.plate.to_numpy();i,j=np.triu_indices(len(a),1);d=a[i]-a[j];n=np.isfinite(d).sum(1);e=np.sqrt(np.divide(np.nansum(d*d,1),n,out=np.full(len(n),np.nan),where=n>0))
        for scope,mask in [('within',p[i]==p[j]),('cross',p[i]!=p[j])]:
            if np.isfinite(e[mask]).any():rows.append((g,scope,float(np.nanmean(e[mask]))))
    return rows

def fit_technical(y,h,m):
    # SourceStandard / SourceRobust configurations selected on calibration folds only.
    a,ac,av=select(y,h,m,True);b,bc,bv=select_robust(y,h,m);use_b,_,_=choose(ac,bc,av,bv)
    # Cross-fitted ensemble weight. Model configs preselected on these same folds;
    # therefore internal blend selection is not nested. Independent evaluation stays locked.
    rows=[];groups=m.loc[m.role.eq('calibration'),'material_id'].unique()
    for fold,gs in enumerate(np.array_split(groups,3)):
        mm=m.copy();mm.loc[~mm.role.eq('calibration'),'role']='unused';mm.loc[mm.role.eq('calibration')&mm.material_id.isin(gs),'role']='evaluation'
        # Only training + validation calibration runs are needed here.
        ids=mm.index[mm.role.isin(['calibration','evaluation'])];ym=y.loc[ids];hm=h.loc[ids];mm=mm.loc[ids]
        ma=fitted(ac,ym,hm,mm,False);mb=fitted(bc,ym,hm,mm,True);ta=ma.offset(ym,hm,mm);tb=mb.offset(ym,hm,mm)
        for w in WEIGHTS:
            for g,s,e in pair_rows(ym-((1-w)*ta+w*tb),mm):rows.append((fold,g,s,w,e))
    cv=pd.DataFrame(rows,columns=['fold','material','scope','robust_weight','rmse'])
    # Require both scopes; optimize mean plus a worst-material term rather than aggregate QC only.
    wide=cv.pivot(index=['fold','material','scope'],columns='robust_weight',values='rmse').dropna()
    if set(wide.index.get_level_values('scope'))!={'within','cross'}:raise ValueError('Need both within-plate and cross-plate independent calibration contrasts')
    ratio=wide.div(wide[0].clip(lower=1e-8),axis=0);summ=[]
    for w in WEIGHTS:
        rr=ratio[w];avg=rr.groupby(level='scope').mean();worst=rr.groupby(level='material').mean().max();obj=avg.mean()+.25*worst
        summ.append((w,avg['within'],avg['cross'],worst,obj))
    ss=pd.DataFrame(summ,columns=['robust_weight','within_ratio','cross_ratio','worst_material_ratio','objective']);base=ss.iloc[0]
    eligible=ss[(ss.within_ratio<=1.0)&(ss.cross_ratio<=1.0)&(ss.objective<=base.objective-.005)]
    w=float(eligible.sort_values(['objective','robust_weight']).iloc[0].robust_weight) if len(eligible) else 0.
    for model in [a,b]:model.calibrate_bridge(y,h,m)
    return dict(a=a,b=b,weight=w,v170_weight=float(use_b),v165_config=ac,v170_config=bc,cv=cv,selection=ss,v165_cv=av,v170_cv=bv)

def apply_technical(model,y,h,m):
    a,b=model['a'],model['b'];ta=a.offset(y,h,m);tb=b.offset(y,h,m);w=model['weight'];t=(1-w)*ta+w*tb
    # Disagreement is sensitivity, NOT a calibrated uncertainty interval.
    flags=pd.DataFrame(index=y.index)
    for name,q in [('standard',a),('robust',b)]:
        x,_=q._features(h,m);z=x[:,:q.base.nh];flags[name+'_outside_support']=((z<q.base.lo)|(z>q.base.hi)).any(1)
        flags[name+'_HELP_coverage']=h[q.base.help_cols].notna().mean(1)
    flags['unseen_plate_without_bridge']=~m.plate.isin(a.plates)&~m.plate.isin(a.bridge)
    flags['offset_disagreement_rms']=np.sqrt(((ta-tb)**2).mean(1))
    return {'Raw':pd.DataFrame(0.,index=y.index,columns=y.columns),'SourceStandard':ta,'SourceRobust':(1-model['v170_weight'])*ta+model['v170_weight']*tb,'SourceBlend':t},flags

def detect_fit(x,miss,shrink=None):
    ok=np.isfinite(x);a=x[ok];m=miss[ok];lo,hi=np.quantile(a,[.005,.995]);span=max(hi-lo,.1)
    def loss(v):
        q,c,s=v;p=np.clip(q+(1-q)*ndtr((c-a)/s),1e-9,1-1e-9);return -np.mean(np.where(m,np.log(p),np.log1p(-p)))
    fit=minimize(loss,[.05,np.median(a),span/10],bounds=[(0,.95),(lo-span,hi+span),(.025,2*span)],method='L-BFGS-B')
    if not fit.success:raise RuntimeError('Detection fit failed: '+str(fit.message))
    q,c,s=fit.x
    if shrink is None:return q,c,s
    cs=[]
    for j in range(x.shape[1]):
        a=x[ok[:,j],j];m=miss[ok[:,j],j]
        def lossj(v):
            p=np.clip(q+(1-q)*ndtr((v[0]-a)/s),1e-9,1-1e-9);return -np.sum(np.where(m,np.log(p),np.log1p(-p)))+shrink*(v[0]-c)**2/2
        f=minimize(lossj,[c],bounds=[(lo-span,hi+span)],method='L-BFGS-B');cs.append(f.x[0] if f.success else c)
    return q,np.array(cs),s

def detection_select(x,miss,groups=None):
    # External calibration only; group splitting avoids replicate leakage if IDs supplied.
    x=np.asarray(x,float);miss=np.asarray(miss,bool)
    if x.shape!=miss.shape or len(x)<9:raise ValueError('Detection calibration requires paired expected intensity and missing indicator matrices, >=9 runs')
    if not np.isfinite(x).any():raise ValueError('Detection reference must contain known expected raw-scale log2 intensities')
    groups=np.arange(len(x)) if groups is None else np.asarray(groups)
    if len(np.unique(groups))<3:raise ValueError('Need 3 independent detection groups')
    rows=[]
    for fold,gs in enumerate(np.array_split(np.unique(groups),3)):
        te=np.isin(groups,gs);tr=~te;ok=np.isfinite(x[te]);base=(np.sum(miss[tr]&np.isfinite(x[tr]),0)+1)/(np.isfinite(x[tr]).sum(0)+2)
        for name,sh in [('MAR',None),('shared',None),('feature4',4),('feature20',20)]:
            if name=='MAR':p=np.broadcast_to(base,x[te].shape)
            else:
                q,c,s=detect_fit(x[tr],miss[tr],sh);p=q+(1-q)*ndtr((c-x[te])/s)
            p=np.clip(p[ok],1e-9,1-1e-9);mm=miss[te][ok];rows.append((fold,name,float(-np.mean(np.where(mm,np.log(p),np.log1p(-p))))))
    cv=pd.DataFrame(rows,columns=['fold','model','logloss']);win=cv.groupby('model').logloss.mean().idxmin();par=None if win=='MAR' else detect_fit(x,miss,{'shared':None,'feature4':4,'feature20':20}[win]);return par,win,cv

def rmse(p,y,mask):
    if not mask.any() or not np.isfinite(p[mask]).all():return np.nan
    return float(np.sqrt(np.mean((p[mask]-y[mask])**2)))

def mask_values(y,seed,low=False):
    rng=np.random.default_rng(seed);obs=np.isfinite(y);pr=np.where(y<np.nanquantile(y,.35),.23,.04) if low else .12;mask=obs&(rng.random(y.shape)<pr)
    from sparse_validation import repair_mask
    return repair_mask(y,mask)

def fit_gmf(y,t,natural,params,profile,seed=173,grid=None,iterations=120):
    # Select rank, penalty and residual scale on two inner masks; do not treat artificial masks as MNAR.
    if grid is None:grid=[(k,p,s) for k in [2,4,6] for p in [1.,4.] for s in ([.25,.45] if params is not None else [.25])]
    rows=[]
    for fold in range(2):
        mask=mask_values(y,seed+fold,fold==1);tr=y.copy();tr[mask]=np.nan
        for k,p,s in grid:
            if k>min(y.shape):continue
            g=HeteroGMF(k,p,params,s*profile,60).fit(tr,t,natural);pred=g.predict(t,natural)+t;rows.append((fold,k,p,s,rmse(pred,y,mask),mask.sum()))
    cv=pd.DataFrame(rows,columns=['fold','rank','penalty','sigma','rmse','n']);ss=cv.groupby(['rank','penalty','sigma']).rmse.mean().dropna()
    if ss.empty:raise ValueError('Insufficient supported observed values for GMF cross-validation')
    k,p,s=ss.idxmin();g=HeteroGMF(k,p,params,s*profile,iterations).fit(y,t,natural);return g,cv,dict(rank=int(k),penalty=float(p),sigma=float(s))

def profile_from_qc(y,m,t):
    v=noise_profile(y,m,t);return v/max(np.median(v),1e-8)

class LikelihoodGMF(HeteroGMF):
    """Warm-start EM, then direct penalized observed-data likelihood optimization.
    Same model/objective as HeteroGMF, analytic gradient; technical offset fixed.
    """
    def fit(self,y,t,natural):
        y=np.asarray(y,float);t=np.asarray(t,float);natural=np.asarray(natural,bool);maxit=self.iterations;self.iterations=min(30,maxit)
        super().fit(y,t,natural);self.iterations=maxit;self.em_history=list(self.history)
        obs=np.isfinite(y);nat=natural&self.support;n,f=y.shape;k=self.U.shape[1];s2=self.sigma**2;lam=self.penalty/np.median(s2);r=np.where(obs,y-t,0);shape=(n*k,f*k)
        def unpack(x):return x[:shape[0]].reshape(n,k),x[shape[0]:sum(shape)].reshape(f,k),x[sum(shape):]
        def objective(x):
            u,v,mu=unpack(x);mean=mu+u@v.T;e=np.where(obs,mean-r,0);grad=e/s2;loss=.5*np.sum(e*grad)+.5*lam*(np.sum(u*u)+np.sum(v*v))
            if self.params is not None:
                q,c,w=self.params;sd=np.sqrt(s2+w*w);z=(c-t-mean)/sd;p=q+(1-q)*ndtr(z);pp=np.maximum(p,1e-12);loss-=np.log(pp[nat]).sum();g=(1-q)*np.exp(-.5*z*z)/np.sqrt(2*np.pi)/pp/sd;grad+=np.where(nat&(p>1e-12),g,0)
            return float(loss),np.r_[(grad@v+lam*u).ravel(),(grad.T@u+lam*v).ravel(),grad.sum(0)]
        x=np.r_[self.U.ravel(),self.V.ravel(),self.mu];self.direct_history=[objective(x)[0]]
        cache_x=None;cache_loss=None;self.callback_cache_hits=0
        def evaluated(v):
            nonlocal cache_x,cache_loss
            loss,grad=objective(v);cache_x=np.array(v,copy=True);cache_loss=loss;return loss,grad
        def record(v):
            if cache_x is not None and np.array_equal(cache_x,v):
                self.direct_history.append(cache_loss);self.callback_cache_hits+=1
            else:self.direct_history.append(objective(v)[0])
        fit=minimize(evaluated,x,jac=True,method='L-BFGS-B',callback=record,options={'maxiter':maxit,'ftol':1e-8,'gtol':1e-4,'maxls':30})
        if np.isfinite(fit.fun) and fit.fun<=self.direct_history[0]+1e-8:self.U,self.V,self.mu=unpack(fit.x)
        self.history=self.em_history+self.direct_history;self.converged=bool(fit.success);self.optimizer_message=str(fit.message);self.final_grad_inf=float(np.max(np.abs(fit.jac)));return self
