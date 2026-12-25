"""Unified experimental observed Gaussian GMF with optional calibrated detection.
One observation likelihood: technical regression is profiled within biological
samples when anchors exist. No second QC residual likelihood. For unanchored
singletons use declared covariates only; HELP is not identifiable without anchors.
Research path, not a replacement for the validated-as-software 2.3 baseline.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import ndtr
from scipy.stats import f as f_dist
from scipy.linalg import qr
from covariate_gmf import basis, design
from sparse_validation import connected_support, repair_mask, mask_diagnostics
from calibration import mask_values
from repeat_prediction import repeat_proxy, blend
from prepare_detection import matrix, prepare
from feature_covariates import feature_basis


def block_mask(y,groups,seed,rate=.12):
    """Entire same biological sample/protein block, or nothing. Never repair a partial block."""
    obs=np.isfinite(y);rng=np.random.default_rng(seed);ma=np.zeros_like(obs);nr=obs.sum(1);nc=obs.sum(0)
    for g in rng.permutation(len(groups)):
        ix=np.asarray(groups[g]);eligible=np.flatnonzero(obs[ix].any(0));eligible=rng.permutation(eligible)
        for j in eligible:
            if rng.random()>=rate:continue
            ii=ix[obs[ix,j]]
            if nc[j]-len(ii)<min(2,obs[:,j].sum()) or np.any(nr[ii]-1<np.minimum(2,obs[ii].sum(1))):continue
            ma[ii,j]=True;nr[ii]-=1;nc[j]-=len(ii)
    support=connected_support(obs&~ma)
    for ix in groups:
        ix=np.asarray(ix);bad=(ma[ix]&~support[ix]).any(0);ma[np.ix_(ix,np.flatnonzero(bad))]=False
    return ma


def groups_for(m):
    return [np.asarray(a,dtype=int) for a in m.groupby(['role','material_id'],sort=False).indices.values()]


def _bh(pv):
    order=np.argsort(pv);q=np.ones(len(pv));q[order]=np.minimum.accumulate((pv[order]*len(pv)/np.arange(1,len(pv)+1))[::-1])[::-1].clip(0,1);return q


def _screen(Y,B,X,groups,anchored,alpha=.10):
    """Profile intercepts from the observed cells only; same cells, once."""
    n,p=Y.shape;d=X.shape[1];obs=np.isfinite(Y);pval=np.ones(p);co=np.zeros((d,p));ident=np.zeros(p,bool)
    if not d:return co,ident,pval
    for j in range(p):
        o=obs[:,j]
        if anchored:
            yy=[];xx=[];df=0
            for g in groups:
                ix=g[o[g]]
                if len(ix)<2:continue
                z=Y[ix,j];v=X[ix];yy.extend(z-z.mean());xx.extend(v-v.mean(0));df+=len(ix)-1
            if df<=d:continue
            a=np.asarray(xx);r=np.asarray(yy);rank=np.linalg.matrix_rank(a);df-=rank
        else:
            if o.sum()<d+2:continue
            a=X[o];r=Y[o,j];b=B[o];q=basis(b);a=a-q@(q.T@a);r=r-q@(q.T@r);rank=np.linalg.matrix_rank(a,tol=1e-8);df=int(o.sum()-q.shape[1]-rank)
        if rank!=d or df<=0:continue
        z=np.linalg.lstsq(a,r,rcond=1e-8)[0];s0=np.sum(r*r);s1=np.sum((r-a@z)**2);ident[j]=True;pval[j]=f_dist.sf(max(s0-s1,0)/d/max(s1/df,1e-12),d,df)
        co[:,j]=np.linalg.solve(a.T@a+2*np.eye(d),a.T@r)
    q=_bh(pval);sel=ident&(q<=alpha);co[:,~sel]=0
    return co,sel,q


def make_design(m,h,c):
    groups=groups_for(m);anchor_groups=[g for g in groups if len(g)>1];anchored=bool(anchor_groups)
    tech=c.get('technical_covariates',['plate'] if m.plate.nunique()>1 else []);protected=c.get('biological_covariates', ['biological_group'] if 'biological_group' in m else []);bio=[];num=c.get('numeric_covariates',[])
    from label_policy import check_technical, protection_veto
    check_technical(tech,protected)
    num=[k for k in num if k in tech]
    # QC biological covariates may be absent: explicit covariates are encoded for study rows; QC separate role baseline.
    mm=m.copy();bio=list(bio)
    if m.role.nunique()>1:
        mm['_pacs_role']=m.role;bio.append('_pacs_role')
    for k in bio:
        if k not in mm:raise ValueError('Missing biological covariate '+k)
        if k in num and mm.loc[mm.role.ne('study'),k].eq('').any():raise ValueError('Numeric biological covariates must be supplied for every row or omitted; QC-only missing not supported')
        if k not in num and k!='_pacs_role':mm.loc[mm.role.ne('study'),k]='__QC__'
    if anchored:
        gmap=np.empty(len(m),int)
        for k,g in enumerate(groups):gmap[g]=k
        for g in groups:
            if any(mm.iloc[g][k].nunique()!=1 for k in bio):raise ValueError('Biological covariate varies within the same biological sample')
        gm=mm.iloc[[g[0] for g in groups]].copy();gm['material_id']=np.arange(len(gm)).astype(str)
        B,_,_=design(gm,[],bio,num if not num else [k for k in num if k in bio]);
        # Technical categorical design independent of biological intercepts; anchor support is evaluated below.
        tmp=mm.copy();tmp['material_id']=np.arange(len(mm)).astype(str)
        _,X,da=design(tmp,tech,[],[k for k in num if k in tech]);labels=list(da['technical_columns']) if X.shape[1] else []
    else:
        gmap=np.arange(len(m));B,X,da=design(mm,tech,bio,num);labels=list(da['technical_columns']) if X.shape[1] else []
        if protection_veto(m,tech,protected,c.get('numeric_covariates',[])):
            X=X[:,:0];labels=[]
    ref=np.flatnonzero(m.role.eq('calibration'))
    if len(ref)<3:ref=np.concatenate(anchor_groups) if anchored else np.array([],int)
    reference=ref if len(ref) else np.arange(len(m));eligible_help=0;help_cols=0;outside=np.zeros(len(m),bool)
    if anchored:
        # Absolute offsets relative to observed technical reference. New plate unsupported by repeated anchor observations is withheld.
        allanch=np.concatenate(anchor_groups); outside |= ~m.plate.isin(m.plate.iloc[allanch]).to_numpy() if 'plate' in tech else False
        if h.shape[1] and c.get('use_help',True) and len(ref)>=3:
            a=h.to_numpy()-m.spike_log2.to_numpy()[:,None];use=np.isfinite(a[ref]).mean(0)>=.8;eligible_help=int(use.sum())
            if eligible_help:
                a=a[:,use];center=np.nanmedian(a[ref],axis=0);d=a-center;cover=np.isfinite(d).mean(1);med=np.array([np.nanmedian(row) if np.isfinite(row).any() else 0 for row in d]);s=np.nan_to_num(d-med[:,None]);_,_,v=np.linalg.svd(s[ref],full_matrices=False);H=np.column_stack([med,s@v[:min(2,len(v))].T]);H=(H-H[ref].mean(0))/np.maximum(.15,H[ref].std(0));help_cols=H.shape[1]
                # Do not extrapolate outside empirical anchor feature range.
                hs=(cover<.8)|((H<H[allanch].min(0)-.1)|(H>H[allanch].max(0)+.1)).any(1)
                H[hs]=0;X=np.column_stack([X,H]);labels+=['HELP_median']+[f'HELP_PC{i+1}' for i in range(help_cols-1)];outside|=hs
        if X.shape[1]:X=X-X[reference].mean(0);X[outside]=0
        # Remove redundant directions using within-anchor design, never arbitrary patient intensity.
        if X.shape[1]:
            con=np.vstack([X[g]-X[g].mean(0) for g in anchor_groups]);_,r,piv=qr(con,pivoting=True,mode='economic');rank=int(np.linalg.matrix_rank(con,tol=1e-8));keep=sorted(piv[:rank]);X=X[:,keep];labels=[labels[k] for k in keep]
    return B,X,gmap,groups,anchored,dict(disease_labels_in_predictor=False,protected_covariates_for_veto_only=protected,technical_columns=labels,HELP_available=int(h.shape[1]),HELP_features_eligible=eligible_help,HELP_in_design=any(k.startswith('HELP_') for k in labels),QC_runs=int(m.role.eq('calibration').sum()),anchored=anchored,repeat_groups=len(anchor_groups),outside_support_runs=int(outside.sum()),note='Absolute HELP response transfer is not independently identified in singletons; Technical calibration uses QC/repeated-sample contrasts; final GMF uses frozen offsets. Not causal proof.'),outside


class UnifiedGMF:
    def __init__(self,rank=4,penalty=8.,iterations=700,variance='fixed',params=None):
        self.rank=rank;self.penalty=penalty;self.iterations=iterations;self.variance=variance;self.params=params
    def fit(self,Y,B,X,gmap,groups,anchored,Z,natural,frozen_offset=None):
        Y=np.asarray(Y,float);obs=np.isfinite(Y);n,p=Y.shape;d=X.shape[1];g=len(B);b=B.shape[1];f=Z.shape[1];self.support=connected_support(obs);natural=np.asarray(natural,bool)&self.support
        if (natural&obs).any():raise ValueError('Natural missing and observed overlap')
        # No technical learning from singleton intensities in anchored regime. Profile sample intercept by centering X per protein on observed rows.
        projection_X=X.copy()
        if frozen_offset is not None:
            frozen_offset=np.asarray(frozen_offset,float)
            if frozen_offset.shape!=Y.shape or not np.isfinite(frozen_offset).all():raise ValueError('Invalid frozen technical offset')
            X=X[:,:0];d=0
        C0,eligible,q=_screen(Y,B[gmap],X,groups,anchored);self.eligible=eligible;self.qvalues=q
        xc=[]
        if anchored and d:
            for ix in groups:
                if len(ix)<2:continue
                ok=obs[ix];cnt=ok.sum(0);cen=np.divide(ok.T@X[ix],cnt[:,None],out=np.broadcast_to(X[ix].mean(0),(p,d)).copy(),where=cnt[:,None]>0)
                xc.append((ix,cen))
        def technical(C):
            absolute=X@C
            if frozen_offset is not None:return frozen_offset
            if not anchored:return absolute
            v=np.zeros_like(Y)
            for ix,cen in xc:v[ix]=absolute[ix]-np.einsum('pd,dp->p',cen,C)[None,:]
            return v
        def techgrad(e):
            if not anchored:return X.T@e
            z=np.zeros((d,p))
            for ix,cen in xc:z+=X[ix].T@e[ix]-cen.T*e[ix].sum(0)[None,:]
            return z
        tech0=technical(C0);res=np.where(obs,Y-tech0,0.);cnt=np.zeros((g,p));sums=np.zeros_like(cnt);np.add.at(cnt,gmap,obs);np.add.at(sums,gmap,res);avg=np.divide(sums,cnt,out=np.zeros_like(cnt),where=cnt>0)
        A=np.zeros((b,p));bp=np.full(b,.1);bp[0]=1e-6
        for j in range(p):
            o=cnt[:,j]>0
            if o.any():A[:,j]=np.linalg.solve(B[o].T@B[o]+np.diag(bp),B[o].T@avg[o,j])
        qB=basis(B if anchored else np.column_stack([B,projection_X]));project=lambda a:a-qB@(qB.T@a)
        k=min(self.rank,max(0,g-qB.shape[1]),max(0,p-1))
        if k:
            init=project(np.where(cnt>0,avg-B@A,0.))
            if min(init.shape)>100:
                from sklearn.utils.extmath import randomized_svd
                u,s,v=randomized_svd(init,n_components=k,n_iter=7,random_state=183)
            else:u,s,v=np.linalg.svd(init,full_matrices=False)
            U=u[:,:k]*np.sqrt(s[:k]);V=v[:k].T*np.sqrt(s[:k])
        else:U=np.zeros((g,0));V=np.zeros((p,0))
        sizes=np.cumsum([0,b*p,d*p,g*k,p*k,g*f]);self.actual_rank=k
        # Optional abundance-stratified noise estimates from independent repeat contrasts, shrunk toward a constant.
        sig=np.full(p,.45)
        if self.variance=='repeat' and anchored:
            ss=np.zeros(p);nn=np.zeros(p)
            for ix in groups:
                if len(ix)<2:continue
                r=np.where(obs[ix],Y[ix]-tech0[ix],np.nan);nobs=np.isfinite(r).sum(0);mean=np.divide(np.nansum(r,0),np.maximum(1,nobs));ss+=np.nansum((r-mean)**2,0);nn+=np.maximum(nobs-1,0)
            sig=np.sqrt(np.clip((ss+20*.45**2)/(nn+20),.15**2,1.5**2))
        self.sigma=sig;var=sig**2;lam=self.penalty/np.median(var)
        def unpack(a):
            A,C,U,V,G=np.split(a,sizes[1:-1]);return A.reshape(b,p),C.reshape(d,p)*eligible,project(U.reshape(g,k)),V.reshape(p,k),project(G.reshape(g,f))
        a0=np.r_[A.ravel(),C0.ravel(),U.ravel(),V.ravel(),np.zeros(g*f)]
        def obj(a):
            A,C,U,V,G=unpack(a);pred=(B@A+U@V.T+G@Z.T)[gmap]+technical(C);e=np.where(obs,pred-Y,0.);grad=e/var;loss=.5*np.sum(e*grad)
            if self.params is not None:
                q,c,t=self.params;sd=np.sqrt(var+t*t);zz=(c-pred)/sd;pr=np.maximum(q+(1-q)*ndtr(zz),1e-12);loss-=np.log(pr[natural]).sum();grad+=np.where(natural,(1-q)*np.exp(-zz*zz/2)/np.sqrt(2*np.pi)/sd/pr,0.)
            ge=np.zeros((g,p));np.add.at(ge,gmap,grad)
            loss+=.5*(np.sum(bp[:,None]*A*A)+2*np.sum(C*C)/np.median(var)+lam*(np.sum(U*U)+np.sum(V*V))+8*np.sum(G*G))
            derivative=np.r_[(B.T@ge+bp[:,None]*A).ravel(),((techgrad(grad)+2*C/np.median(var))*eligible).ravel(),project(ge@V+lam*U).ravel(),(ge.T@U+lam*V).ravel(),project(ge@Z+8*G).ravel()]
            return float(loss),derivative
        dr=np.random.default_rng(123).normal(size=len(a0));dr/=max(np.linalg.norm(dr),1e-12);eps=1e-5;val,grad=obj(a0);fd=(obj(a0+eps*dr)[0]-obj(a0-eps*dr)[0])/(2*eps);self.gradcheck=float(abs(fd-grad@dr)/max(1,abs(fd),abs(grad@dr)))
        if self.gradcheck>1e-4:raise RuntimeError('Unified GMF gradient check failed')
        self.history=[val];opt=minimize(obj,a0,jac=True,method='L-BFGS-B',callback=lambda x:self.history.append(obj(x)[0]),options=dict(maxiter=self.iterations,ftol=1e-8,gtol=1e-4,maxls=40));self.A,self.C,Ug,self.V,self.gamma=unpack(opt.x);self.U=Ug[gmap];self.history.append(float(opt.fun));self.converged=bool(opt.success);self.message=str(opt.message);self.offset=technical(self.C).copy();self.absolute_linear_offset=X@self.C if frozen_offset is None else frozen_offset.copy();self.fitted=(B@self.A+Ug@self.V.T+self.gamma@Z.T)[gmap]+technical(self.C)
        if not np.isfinite(self.fitted).all() or not np.isfinite(self.offset).all():raise RuntimeError('Nonfinite unified fit')
        return self
    def predict(self,natural):
        y=self.fitted.copy()
        if self.params is not None:
            q,c,t=self.params;sd=np.sqrt(self.sigma**2+t*t);z=(c-y)/sd;prob=np.maximum(q+(1-q)*ndtr(z),1e-12);post=y-(1-q)*np.exp(-z*z/2)/np.sqrt(2*np.pi)*self.sigma**2/sd/prob;y=np.where(natural,post,y)
        return np.where(self.support,y,np.nan)


def read_inputs(d,fixture=False,allow_single_run=False):
    from run_pacs import read_table,sha
    c=json.loads((d/'input_settings.json').read_text(encoding='utf-8-sig'))
    allowed={'protein_file','metadata_file','help_file','protein_scale','help_scale','protein_orientation','help_orientation','help_spike_mode','technical_covariates','biological_covariates','numeric_covariates','feature_file','seed','detection_mode','detection_design','use_help','unified_validation'}
    if set(c)-allowed:raise ValueError('Unsupported unified settings: '+str(sorted(set(c)-allowed)))
    pp=d/c.get('protein_file','protein.csv');mp=d/c.get('metadata_file','metadata.csv');y=matrix(pp,c.get('protein_orientation','protein-by-run'),c['protein_scale']);m=read_table(mp)
    if 'run_id' not in m or m.run_id.duplicated().any() or set(m.run_id)!=set(y.index):raise ValueError('Unique matched run IDs required')
    m=m.set_index('run_id').loc[y.index].copy();m['role']=m.get('role',pd.Series('study',index=m.index)).str.lower().replace({'qc':'calibration','pooled_qc':'calibration'});m['material_id']=m.get('material_id',pd.Series(m.index,index=m.index));m['plate']=m.get('plate',pd.Series('P1',index=m.index))
    if not set(m.role)<={'study','calibration'} or not m.role.eq('study').any():raise ValueError('Unified accepts study and calibration/QC only; independent evaluation must not be fitted')
    if m[['material_id','plate']].apply(lambda x:x.str.strip().eq('')).any().any() or set(m.loc[m.role.eq('study'),'material_id'])&set(m.loc[m.role.eq('calibration'),'material_id']):raise ValueError('Invalid/overlapping biological sample IDs or blank plate')
    if m.loc[m.role.eq('calibration'),'material_id'].value_counts().lt(2).any():raise ValueError('QC needs true repeated samples, never relabel different patients QC')
    if y.shape[1]<3 or y.shape[0]<(1 if allow_single_run else 3) or y.isna().all(1).any():raise ValueError('Insufficient runs/proteins or all-empty runs')
    files={'protein':sha(pp),'metadata':sha(mp),'settings':sha(d/'input_settings.json')};h=pd.DataFrame(index=y.index);m['spike_log2']=pd.to_numeric(m.get('spike_log2',pd.Series(0.,index=m.index)),errors='raise')
    if c.get('help_file','help.csv') is not None:
        hp=d/c.get('help_file','help.csv');h=matrix(hp,c.get('help_orientation','protein-by-run'),c['help_scale']);files['HELP']=sha(hp)
        if set(h.index)!=set(y.index) or set(h.columns)&set(y.columns):raise ValueError('HELP and protein run IDs must match, feature IDs must be distinct')
        h=h.loc[y.index];sp=c.get('help_spike_mode');
        if sp not in ('fixed','variable') or sp=='fixed' and (m.spike_log2!=0).any():raise ValueError('Explicit valid HELP spike mode required')
        if sp=='variable' and 'spike_log2' not in read_table(mp):raise ValueError('Variable HELP spike requires known spike_log2')
    if not np.isfinite(m.spike_log2).all():raise ValueError('Invalid spike_log2')
    if not fixture:
        root=Path(__file__).resolve().parent.parent
        known={sha(p) for folder in ('fixtures','converted','minimum_fixture','sparse_fixture','audit_fixtures') for p in (root/'tests'/folder).rglob('*.csv')}
        if set(files.values())&known:raise ValueError('Bundled synthetic input requires --self-test-fixture')
    Z=np.zeros((y.shape[1],0))
    if c.get('feature_file'):
        fp=d/c['feature_file'];Z,_=feature_basis(read_table(fp).set_index('protein_id').apply(pd.to_numeric,errors='raise'),y.columns);files['feature']=sha(fp)
    return c,y,h,m,Z,files


def technical_crossfit(Y,B,X,gmap,groups,anchored,m):
    """Independent biological-sample contrast check of screened linear component.
    QC in training; held-out study samples never enter coefficient estimation.
    Diagnostic of linear screen only, not proof of final GMF or causal singleton correction.
    """
    if not anchored or not X.shape[1]:return pd.DataFrame()
    st=[g for g in groups if len(g)>1 and m.role.iloc[g[0]]=='study']
    if len(st)<6:return pd.DataFrame()
    qc=[g for g in groups if m.role.iloc[g[0]]=='calibration'];rows=[]
    for f in range(3):
        train=[g for i,g in enumerate(st) if i%3!=f]+qc
        coef,elig,_=_screen(Y,B[gmap],X,train,True)
        for i,g in enumerate(st):
            if i%3!=f:continue
            raw=Y[g];norm=raw-X[g]@coef;ii,jj=np.triu_indices(len(g),1);r=raw[ii]-raw[jj];z=norm[ii]-norm[jj];valid=np.isfinite(r)
            if valid.any():rows.append(dict(fold=f,biological_sample=str(m.material_id.iloc[g[0]]),matched_pairs=int(valid.sum()),raw_RMSE=float(np.sqrt(np.mean(r[valid]**2))),screened_RMSE=float(np.sqrt(np.mean(z[valid]**2))),screened_proteins=int(elig.sum())))
    return pd.DataFrame(rows)


def run_unified(d,out,mode,fixture=False):
    from routine_detection import calibrate
    from release_precheck import write as precheck
    from study_material_diagnostics import write as rep_write
    from diagnostic_plots import plot_diagnostics
    from types import SimpleNamespace
    c,y,h,m,Z,files=read_inputs(d,fixture);B,X,gmap,groups,anchored,audit,outside=make_design(m,h,c);Y=y.to_numpy();nat=~np.isfinite(Y);st=m.role.eq('study').to_numpy();p=out/'primary';p.mkdir(parents=True);prep=out/'Prepared_Inputs';prep.mkdir();y.to_csv(prep/'protein.csv');h.to_csv(prep/'help-intensity.csv');m.to_csv(prep/'metadata.csv')
    params=None;det={'requested':c.get('detection_mode','mar'),'used':'MAR-only','validation':'not assessed'}
    if det['requested'] not in ('mar','calibrated'):raise ValueError('Invalid detection mode')
    if mode!='normalization-only' and det['requested']=='calibrated':
        cfg=prepare(prep/'protein.csv',d/c['detection_design'],prep/'Detection_Inputs');cfg['detection-mode']='calibrated'
        for domain in ('source','target','validation'):
            from run_pacs import read_table
            pairs=read_table(prep/'Detection_Inputs'/f'{domain}-pairs-audit.csv')
            if (set(pairs.assay_run_id)|set(pairs.reference_run_id))&set(m.index) or set(pairs.material_id)&set(m.material_id) or ('donor_id' in m and set(pairs.donor_id)&set(m.donor_id)):raise ValueError('Independent detection calibration overlaps study')
        params,det=calibrate(cfg,y,m,p)
    else:
        if mode!='normalization-only' and c.get('detection_design') and det['requested']=='mar':raise ValueError('Detection design requires detection_mode calibrated')
        (p/'detection_audit.json').write_text(json.dumps(det,indent=2))
    seed=int(c.get('seed',183));validation=c.get('unified_validation','nested');
    if validation not in ('nested','quick'):raise ValueError('unified_validation must be nested or quick')
    from gated_technical import validated_offsets
    from collections import OrderedDict
    import hashlib
    cache=OrderedDict()
    def technical(A):
        key=hashlib.sha256(np.isfinite(A).tobytes()).digest()
        if key not in cache:
            cache[key]=validated_offsets(A,X,groups,m,outside,seed,h if c.get('use_help',True) else None)
            while len(cache)>3:cache.popitem(last=False)
        return cache[key]
    base_cache=OrderedDict()
    def fit(A,rank,var,par=params):
        if anchored:
            offset=technical(A)[0]
        else:
            # Fit the observed-data technical model once, independent of missingness likelihood or rank.
            key=hashlib.sha256(np.isfinite(A).tobytes()).digest()
            if key not in base_cache:
                base=UnifiedGMF(0,variance='fixed',params=None).fit(A,B,X,gmap,groups,False,Z,nat)
                if not base.converged:raise RuntimeError('Unanchored technical fit failed')
                base_cache[key]=(base.offset.copy(),base.qvalues.copy())
                while len(base_cache)>3:base_cache.popitem(last=False)
            offset,qvalues=base_cache[key]
        fitted=UnifiedGMF(rank,variance=var,params=par).fit(A,B,X,gmap,groups,anchored,Z,nat,frozen_offset=offset)
        if not anchored:fitted.qvalues=qvalues
        return fitted
    def masks(A,sd):
        return [(lab,repair_mask(A,mask_values(A,sd+i,i==1),min_train=2)&st[:,None]) for i,lab in enumerate(('random','low'))]+[('sample-block',block_mask(A,groups,sd+2)&st[:,None])]
    def evaluate(A,ma,rank,var):
        z=A.copy();z[ma]=np.nan;g=fit(z,rank,var);pr=g.predict(nat);proxy=repeat_proxy(z,g.offset,m.drop(columns=['biological_group'],errors='ignore'));rr=[]
        for w in (0.,.5):
            pp=blend(pr,proxy,w);dg=mask_diagnostics(A,ma,pp);dg.update(mae=float(np.mean(np.abs(pp[ma]-A[ma]))) if ma.any() and np.isfinite(pp[ma]).all() else None);rr.append((w,dg))
        return g,rr
    candidates=[(k,v) for k in (0,2,4,8) if k<min(Y.shape) for v in (('fixed','repeat') if anchored else ('fixed',))];log=[]
    def choose(A,sd):
        if validation=='quick':return (min(4,min(Y.shape)-1),'fixed',0.)
        ms=[(lab,ma) for lab,ma in masks(A,sd) if ma.any()];scores=[]
        for rank,var in candidates:
            local=[]
            for lab,ma in ms:
                g,rr=evaluate(A,ma,rank,var)
                for w,dg in rr:local.append(dict(split=sd,mask=lab,rank=rank,variance=var,weight=w,converged=g.converged,**dg))
            log.extend(local)
            for w in (0.,.5):
                r=[x for x in local if x['weight']==w]
                if len(r)==len(ms) and len(r)>=2 and all(x['converged'] and np.isfinite(x['rmse']) for x in r):scores.append((float(np.mean([x['rmse'] for x in r])),rank,var,w))
        if not scores:return (0,'fixed',0.)
        base=min(x for x in scores if x[3]==0) if any(x[3]==0 for x in scores) else min(scores);best=base
        for q in sorted(scores):
            if q[0]<.99*base[0] and q[3]:
                a={x['mask']:x['rmse'] for x in log if x['split']==sd and (x['rank'],x['variance'],x['weight'])==q[1:]};b={x['mask']:x['rmse'] for x in log if x['split']==sd and (x['rank'],x['variance'],x['weight'])==base[1:]}
                if set(a)==set(b) and all(a[k]<=1.02*b[k] for k in b):best=q;break
        return best[1:]
    fixed=fit(Y,0,'fixed',params);final=fixed;rows=[];weight=0.;choice=(0,'fixed',0.);gate=False
    if mode!='normalization-only' and validation=='nested':
        for i,(lab,ma) in enumerate(masks(Y,seed+10)):
            if not ma.any():continue
            A=Y.copy();A[ma]=np.nan;cfg=choose(A,seed+100+10*i);g,rr=evaluate(Y,ma,*cfg[:2]);base,bb=evaluate(Y,ma,0,'fixed');
            for name,gg,rank,var,w,dg in [('rank0',base,0,'fixed',0.,bb[0][1]),('selected',g,cfg[0],cfg[1],cfg[2],dict(rr)[cfg[2]]),('selected_unblended',g,cfg[0],cfg[1],0.,rr[0][1])]:rows.append(dict(mask=lab,model=name,rank=rank,variance=var,weight=w,converged=gg.converged,**dg))
        choice=choose(Y,seed+300);final=fit(Y,*choice[:2]);weight=choice[2];r=pd.DataFrame(rows);r.to_csv(p/'heldout.csv',index=False);pd.DataFrame(log).to_csv(p/'tuning.csv',index=False)
        if not final.converged:gate=False
        if not r.empty:
            a=r.pivot(index='mask',columns='model',values='rmse');gate=len(a)==3 and bool((a.selected<=1.02*a.rank0).all()) and bool(r.converged.all());
            if len(a)!=3 or not (a.selected<=1.02*a.selected_unblended).all():weight=0.
        if not gate or not final.converged or validation=='quick':
            final=fixed;choice=(0,'fixed',0.);weight=0.
            gate=False
    if not fixed.converged:raise RuntimeError('Unified rank0 fit not converged: '+fixed.message)
    df=lambda x:pd.DataFrame(x,index=y.index,columns=y.columns);norm=Y-final.offset;df(norm).to_csv(p/'normalized_observed.csv');df(final.offset).to_csv(p/'technical_offsets.csv');df(fixed.offset).to_csv(p/'fixed_technical_offsets.csv');df(Y-fixed.offset).to_csv(p/'fixed_normalized_observed.csv');pd.DataFrame({'BH_q':final.qvalues,'technical_selected':np.any(abs(final.offset)>1e-12,axis=0),'observation_sigma':final.sigma},index=y.columns).to_csv(p/'technical_protein_support.csv');pd.DataFrame({'outside_support':outside},index=y.index).to_csv(p/'technical_support_flags.csv')
    if mode=='joint-imputation':
        pred=blend(final.predict(nat),repeat_proxy(Y,final.offset,m.drop(columns=['biological_group'],errors='ignore')),weight)-final.offset;filled=np.where(nat,pred,norm);df(filled).to_csv(p/'normalized_imputed.csv');df(filled).loc[st].to_csv(p/'study_imputed.csv');df(nat&np.isfinite(filled)).to_csv(p/'imputation_mask.csv')
    cv=technical_crossfit(Y,B,X,gmap,groups,anchored,m)
    if not cv.empty:cv.to_csv(p/'technical_crossfit.csv',index=False)
    audit['technical_crossfit_scope']='Original screen diagnostic only; applied anchored offsets are controlled by technical_gate.json'
    if anchored:
        _,ta,tr=technical(Y);(p/'technical_gate.json').write_text(json.dumps(ta,indent=2));pd.DataFrame(tr).to_csv(p/'technical_gate_pairs.csv',index=False);audit['technical_gate']=ta
    audit['prediction_fallback']=bool(mode!='normalization-only' and not gate)
    audit.update(selected_rank=int(final.actual_rank),rank_requested=int(choice[0]),variance=choice[1],repeat_weight=weight,gradient_check=final.gradcheck,converged=final.converged,technical_proteins=int(np.any(abs(final.offset)>1e-12,axis=0).sum()),technical_offset_RMS=float(np.sqrt(np.mean(final.offset**2))),validation=validation,scientific_limitations='Anchored offsets frozen after internal QC and study gates; repeat-only rank8 correction selected on held-out same-sample contrasts; no singleton latent subtraction. Sequential calibration plus GMF, not fully simultaneous T/GMF optimization. No-anchor screen is conditional on declared covariates, not external evidence. No per-run HELP reliability weighting.')
    (p/'unified_gmf_audit.json').write_text(json.dumps(audit,indent=2));pd.DataFrame({'objective':final.history}).to_csv(p/'convergence.csv',index=False)
    offsets={'Raw':df(np.zeros_like(Y)),'Rank0':df(fixed.offset),'Unified':df(final.offset)};rep_write(y,m,offsets,p);plot_diagnostics(y,h,m,offsets,SimpleNamespace(U=final.U[st],V=final.V,history=final.history,converged=final.converged) if mode!='normalization-only' else None,None,p)
    manifest=dict(version='2.5.3rc1',profile='unified-gmf',mode=mode,requested_mode=mode,completion_status='complete',data='synthetic fixture' if fixture else 'study supplied',input_sha256=files,scientific_review={'adaptive_masked_prediction_gate':'passed noninferiority (2% tolerance)' if gate and validation=='nested' else 'fallback rank0; adaptive gate not passed' if mode!='normalization-only' else 'not assessed','detection_validation':det},unified_gmf=audit);(out/'release_manifest.json').write_text(json.dumps(manifest,indent=2));(prep/'input_manifest.json').write_text(json.dumps({'input_sha256':files,'runs':len(y),'proteins':y.shape[1]},indent=2));precheck(out,manifest);return manifest
