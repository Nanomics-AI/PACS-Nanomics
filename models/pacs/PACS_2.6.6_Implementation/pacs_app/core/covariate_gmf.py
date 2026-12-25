"""Optional-anchor Gaussian covariate GMF (MAR). No fabricated HELP or QC.
Technical X is distinct from protected biology X and repeated-material intercepts.
Fit one observed likelihood; subtract only identifiable technical covariates.
Research mode; technical identifiability from metadata is not causal validation.
"""
import json, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import f as f_dist
from sparse_validation import repair_mask, mask_diagnostics, connected_support
from calibration import mask_values
from feature_covariates import feature_basis
from repeat_prediction import repeat_proxy, blend
from prepare_detection import matrix


def basis(A):
    u,s,_=np.linalg.svd(A,full_matrices=False)
    return u[:,s>max(1e-9,s[0]*1e-9)] if len(s) else u[:,:0]


def design(m,tech,bio,numeric=()):
    if not isinstance(tech,list) or not isinstance(bio,list) or not isinstance(numeric,list) and not isinstance(numeric,tuple):raise ValueError('Covariate lists required')
    if len(set(tech))!=len(tech) or len(set(bio))!=len(bio) or set(tech)&set(bio):raise ValueError('Technical and biological covariates must be distinct and unique')
    if set(numeric)-set(tech+bio):raise ValueError('numeric_covariates must be declared technical or biological covariates')
    if set(tech+bio)&{'run_id','role','material_id'}:raise ValueError('IDs/role cannot be specified as covariates')
    def encode(names):
        arr=[]; labels=[]
        for k in names:
            if k not in m or m[k].isna().any() or m[k].astype(str).str.strip().eq('').any():raise ValueError('Missing covariate: '+k)
            if k in numeric:
                x=pd.to_numeric(m[k],errors='raise').to_numpy(float)
                if not np.isfinite(x).all():raise ValueError('Nonfinite covariate '+k)
                if x.std()>1e-10:arr.append((x-x.mean())/x.std());labels.append(k)
            else:
                for v in sorted(m[k].astype(str).unique())[1:]:
                    x=m[k].astype(str).eq(v).to_numpy(float);arr.append(x-x.mean());labels.append(k+'='+v)
        return np.column_stack(arr) if arr else np.zeros((len(m),0)),labels
    T,labels=encode(tech);B,bl=encode(bio)
    repeat=[]
    for material,g in m.groupby('material_id'):
        if len(g)>1:
            for k in bio:
                if g[k].nunique()!=1:raise ValueError('Biological covariate differs within repeated material '+str(material))
            repeat.append(m.material_id.eq(material).to_numpy(float))
    B=basis(B-B.mean(0))*np.sqrt(len(m)) if B.shape[1] else B
    bio_rank=1+B.shape[1]
    B=np.column_stack([np.ones(len(m)),B,*repeat]);br=np.linalg.matrix_rank(B)
    # A fully/partially confounded block must not be subtracted. Conservative all-or-none.
    identified=T.shape[1]==np.linalg.matrix_rank(np.column_stack([B,T]))-br
    reason='identified conditional on declared covariates; not causal proof' if identified else 'technical block confounded with protected biology/material; not subtracted'
    if not identified:T=np.zeros((len(m),0))
    return B,T,dict(technical_covariates=tech,biological_covariates=bio,technical_columns=labels,technical_identified=bool(identified),reason=reason,protected_design_rank=int(br),protected_biology_rank=int(bio_rank),repeated_materials=len(repeat))


class CovariateGMF:
    def __init__(self,rank=4,penalty=2.,iterations=350):self.rank=rank;self.penalty=penalty;self.iterations=iterations
    def fit(self,y,B,T,Z=None):
        y=np.asarray(y,float);n,p=y.shape;obs=np.isfinite(y);self.obs=obs;self.support=connected_support(obs);self.B=B;self.T=T
        Z=np.zeros((p,0)) if Z is None else np.asarray(Z,float);f=Z.shape[1];self.Z=Z
        b,t=B.shape[1],T.shape[1];bp=np.full(b,.10);bp[0]=1e-6
        # Repeated material intercepts shrink toward global/biological baseline;
        # an unobserved material/protein gets zero deviation, not zero abundance.
        for k in range(1,b):
            if np.all((B[:,k]==0)|(B[:,k]==1)):bp[k]=1.5
        self.bio_penalty=bp;D=np.column_stack([B,T]);Q=basis(D);k=max(0,min(self.rank,n-Q.shape[1],p-1));self.actual_rank=k
        project=lambda u:u-Q@(Q.T@u)
        # Missingness may create protein-specific confounding even with a full-rank global design.
        elig=np.zeros(p,bool)
        for j in range(p):
            o=obs[:,j]
            if t and o.sum()>0:elig[j]=np.linalg.matrix_rank(D[o])-np.linalg.matrix_rank(B[o])==t and o.sum()>np.linalg.matrix_rank(D[o])
        # Partial F screen on observed cells; BH threshold is a research guard, not causal proof.
        pv=np.ones(p);coef=np.zeros((b+t,p));identifiable=elig.copy()
        for j in range(p):
            o=obs[:,j]
            if not o.any():continue
            a=np.linalg.lstsq(B[o],y[o,j],rcond=1e-8)[0];coef[:b,j]=np.linalg.solve(B[o].T@B[o]+np.diag(bp),B[o].T@y[o,j])
            if not elig[j]:continue
            z=np.linalg.lstsq(D[o],y[o,j],rcond=1e-8)[0];s0=np.sum((y[o,j]-B[o]@a)**2);s1=np.sum((y[o,j]-D[o]@z)**2);df=int(o.sum()-np.linalg.matrix_rank(D[o]));v=max(s0-s1,0)/t/max(s1/df,1e-12);pv[j]=f_dist.sf(v,t,df)
        qv=np.ones(p);ix=np.flatnonzero(identifiable)
        if len(ix):
            ix=ix[np.argsort(pv[ix])];qv[ix]=np.minimum.accumulate((pv[ix]*len(ix)/np.arange(1,len(ix)+1))[::-1])[::-1].clip(0,1)
        elig &= qv<=.10
        self.eligible=elig;self.identifiable=identifiable;self.pvalues=pv;self.qvalues=qv
        for j in np.flatnonzero(elig):
            o=obs[:,j];coef[:,j]=np.linalg.solve(D[o].T@D[o]+np.diag(np.r_[bp,np.full(t,.05)]),D[o].T@y[o,j])
        residual=np.where(obs,y-D@coef,0.);u,s,v=np.linalg.svd(project(residual),full_matrices=False);U=u[:,:k]*np.sqrt(s[:k]);V=v[:k].T*np.sqrt(s[:k]);sizes=np.cumsum([0,b*p,t*p,n*k,p*k,n*f])
        def unpack(v):
            a,c,u,l,g=np.split(v,sizes[1:-1]);return a.reshape(b,p),c.reshape(t,p)*elig[None,:],project(u.reshape(n,k)),l.reshape(p,k),project(g.reshape(n,f))
        # Ridge on biological coefficients only tiny numerical stabilizer, technical ridge weak;
        # latent scores projected away from known covariates to avoid reassigning the same effects.
        a0=np.r_[coef[:b].ravel(),coef[b:].ravel(),U.ravel(),V.ravel(),np.zeros(n*f)]
        def obj(v):
            a,c,u,l,g=unpack(v);e=np.where(obs,B@a+T@c+u@l.T+g@Z.T-y,0.)
            loss=.5*(np.sum(e*e)+np.sum(bp[:,None]*a*a)+.05*np.sum(c*c)+self.penalty*(np.sum(u*u)+np.sum(l*l))+8*np.sum(g*g))
            grad=np.r_[(B.T@e+bp[:,None]*a).ravel(),((T.T@e+.05*c)*elig[None,:]).ravel(),project(e@l+self.penalty*u).ravel(),(e.T@u+self.penalty*l).ravel(),project(e@Z+8*g).ravel()]
            return loss,grad
        d=np.random.default_rng(8).normal(size=len(a0));d/=np.linalg.norm(d);eps=1e-5;fd=(obj(a0+eps*d)[0]-obj(a0-eps*d)[0])/(2*eps);an=obj(a0)[1]@d;self.gradcheck=float(abs(fd-an)/max(1,abs(fd),abs(an)))
        if self.gradcheck>1e-4:raise RuntimeError('Covariate GMF gradient check failed')
        self.history=[float(obj(a0)[0])];opt=minimize(obj,a0,jac=True,method='L-BFGS-B',callback=lambda x:self.history.append(float(obj(x)[0])),options=dict(maxiter=self.iterations,ftol=1e-8,gtol=1e-4,maxls=40))
        self.A,self.C,self.U,self.V,self.gamma=unpack(opt.x);self.converged=bool(opt.success);self.message=str(opt.message);self.offset=T@self.C;self.fitted=B@self.A+self.offset+self.U@self.V.T+self.gamma@Z.T
        if not np.isfinite(self.fitted).all():raise RuntimeError('Nonfinite model')
        return self
    def predict(self):return np.where(self.support,self.fitted,np.nan)


def evaluate(y,B,T,Z,mask,rank,penalty,meta,weight=0):
    A=y.copy();A[mask]=np.nan;g=CovariateGMF(rank,penalty).fit(A,B,T,Z);pred=g.predict();proxy=repeat_proxy(A,g.offset,meta);return g,mask_diagnostics(y,mask,blend(pred,proxy,weight))


def choose(A,B,T,Z,meta,seed,configs):
    rows=[];ms=[repair_mask(A,mask_values(A,seed+i,i==1),min_train=2) for i in range(2)]
    for r,l in configs:
        for i,ma in enumerate(ms):
            if not ma.any():continue
            g,_=evaluate(A,B,T,Z,ma,r,l,meta);b=A.copy();b[ma]=np.nan;proxy=repeat_proxy(b,g.offset,meta)
            for w in (0.,.25,.5,.75):
                s=mask_diagnostics(A,ma,blend(g.predict(),proxy,w));rows.append(dict(rank=r,penalty=l,weight=w,mask=['random','low'][i],converged=g.converged,**s))
    tab=pd.DataFrame(rows);good=[]
    if not tab.empty:
        for (r,l,w),g in tab.groupby(['rank','penalty','weight']):
            if len(g)==2 and g.converged.all() and np.isfinite(g.rmse).all():good.append((g.rmse.mean(),int(r),float(l),float(w)))
    if not good:return (0,2.,0.),tab
    base=min(x for x in good if x[3]==0);best=base
    for x in sorted(good):
        if not x[3]:continue
        _,r,l,w=x;candidate=tab[(tab['rank']==r)&(tab.penalty==l)&(tab.weight==w)].set_index('mask').rmse;ref=tab[(tab['rank']==base[1])&(tab.penalty==base[2])&(tab.weight==0)].set_index('mask').rmse
        if (candidate/ref<=1.02).all() and x[0]<.99*base[0]:best=x;break
    return best[1:],tab


def run_noanchor(d,out,mode,fixture=False):
    from release_precheck import write as precheck
    from study_material_diagnostics import write as repeat_write
    from diagnostic_plots import plot_diagnostics
    from run_pacs import read_table,sha
    c=json.loads((d/'input_settings.json').read_text(encoding='utf-8-sig'))
    allowed={'protein_file','help_file','metadata_file','protein_scale','protein_orientation','technical_covariates','biological_covariates','numeric_covariates','feature_file','seed','detection_mode'}
    if set(c)-allowed:raise ValueError('Unsupported covariate-GMF settings: '+str(sorted(set(c)-allowed)))
    if c.get('help_file','not declared') is not None:raise ValueError('Covariate GMF requires explicit help_file:null. No silent fallback when HELP file is missing.')
    if c.get('detection_mode','mar')!='mar':raise ValueError('Covariate GMF currently supports MAR only; independent MNAR calibration not integrated.')
    if not fixture and (d.resolve().is_relative_to((Path(__file__).resolve().parents[1]/'QA_2_3'/'fixtures').resolve())):raise ValueError('Bundled synthetic fixtures require --self-test-fixture')
    if c.get('protein_scale') not in ('linear','log2'):raise ValueError('Declare protein_scale')
    pp=d/c.get('protein_file','protein.csv');mp=d/c.get('metadata_file','metadata.csv');y=matrix(pp,c.get('protein_orientation','protein-by-run'),c['protein_scale']);m=read_table(mp)
    if 'run_id' not in m or m.run_id.duplicated().any() or set(y.index)!=set(m.run_id):raise ValueError('Unique matching metadata run IDs required')
    m=m.set_index('run_id').loc[y.index].copy()
    if 'role' in m and not m.role.str.lower().eq('study').all():raise ValueError('No-anchor profile accepts only study rows. Use anchored profile for QC; no silent exclusion.')
    m['role']='study'
    if 'material_id' not in m:m['material_id']=m.index
    if m.material_id.str.strip().eq('').any():raise ValueError('Blank material_id')
    if 'plate' not in m:m['plate']='not specified'
    if y.isna().all(1).any() or min(y.shape)<3:raise ValueError('Need >=3 runs/proteins and observed protein in every run')
    tech=c.get('technical_covariates',['plate'] if m.plate.nunique()>1 else []);bio=c.get('biological_covariates',['biological_group'] if 'biological_group' in m else [])
    from label_policy import check_technical, protection_veto
    check_technical(tech,bio)
    B,T,audit=design(m,tech,[],[k for k in c.get('numeric_covariates',[]) if k in tech]);Z=np.zeros((y.shape[1],0))
    if protection_veto(m,tech,bio,c.get('numeric_covariates',[])):
        T=T[:,:0];audit['reason']='Technical design vetoed due to protected-covariate confounding';audit['technical_identified']=False
    audit['disease_labels_in_predictor']=False; audit['protected_covariates_for_veto_only']=bio
    if c.get('feature_file'):Z,_=feature_basis(read_table(d/c['feature_file']).set_index('protein_id').apply(pd.to_numeric,errors='raise'),y.columns)
    Y=y.to_numpy();p=out/'primary';p.mkdir(parents=True);prep=out/'Prepared_Inputs';prep.mkdir();y.to_csv(prep/'protein.csv');m.to_csv(prep/'metadata.csv')
    def df(x):return pd.DataFrame(x,index=y.index,columns=y.columns)
    fixed=CovariateGMF(0).fit(Y,B,T,Z);final=fixed;w=0.;rows=[];seed=int(c.get('seed',183));gate=None
    if not fixed.converged:raise RuntimeError('Covariate-only fit did not converge: '+fixed.message)
    if mode!='normalization-only':
        configs=[(0,2.),(2,2.),(4,2.),(8,2.),(4,5.)];outer=[]
        for i,lab in enumerate(('random','low')):
            ma=repair_mask(Y,mask_values(Y,seed+10+i,i==1),min_train=2)
            if not ma.any():continue
            A=Y.copy();A[ma]=np.nan;cfg,tab=choose(A,B,T,Z,m,seed+70+10*i,configs);tab.to_csv(p/f'inner_{lab}.csv',index=False)
            g,base=evaluate(Y,B,T,Z,ma,0,2.,m);ag,s=evaluate(Y,B,T,Z,ma,*cfg[:2],m,cfg[2]);_,unblended=evaluate(Y,B,T,Z,ma,*cfg[:2],m,0.)
            for name,gg,z in [('Covariate-only',g,base),('Joint GMF',ag,unblended),('Selected predictor',ag,s)]:rows.append(dict(mask=lab,model=name,rank=gg.actual_rank,weight=cfg[2] if name=='Selected predictor' else 0,converged=gg.converged,**z))
            outer.append((base['rmse'],s['rmse'],ag.converged,unblended['rmse']))
        cfg,tab=choose(Y,B,T,Z,m,seed+200,configs);tab.to_csv(p/'tuning.csv',index=False);final=CovariateGMF(*cfg[:2]).fit(Y,B,T,Z);w=cfg[2]
        if not final.converged:w=0.
        # Gate applies to repeat fusion only, never to observed offsets. Outer metrics are not an external cohort.
        if len(outer)!=2 or not all(q[2] and np.isfinite(q[1]) and np.isfinite(q[3]) and q[1]<=1.02*q[3] for q in outer):w=0.
        gate=len(outer)==2 and all(q[2] and np.isfinite(q[1]) and np.isfinite(q[0]) and q[1]<=1.02*q[0] for q in outer)
        pd.DataFrame(rows).to_csv(p/'heldout.csv',index=False)
        if not gate or not final.converged:final=fixed;w=0.
    normalized=Y-final.offset;df(fixed.offset).to_csv(p/'fixed_technical_offsets.csv');df(final.offset).to_csv(p/'technical_offsets.csv');df(normalized).to_csv(p/'normalized_observed.csv');df(Y-fixed.offset).to_csv(p/'fixed_normalized_observed.csv')
    if mode=='joint-imputation':
        pred=blend(final.predict(),repeat_proxy(Y,final.offset,m),w)-final.offset;filled=np.where(np.isfinite(Y),normalized,pred);df(filled).to_csv(p/'normalized_imputed.csv');df(filled).to_csv(p/'study_imputed.csv');df(~np.isfinite(Y)&np.isfinite(filled)).to_csv(p/'imputation_mask.csv')
    pd.DataFrame({'identifiable':final.identifiable,'partial_F_p':final.pvalues,'BH_q':final.qvalues,'technical_selected':final.eligible},index=y.columns).to_csv(p/'technical_protein_support.csv')
    audit.update(material_effect='Penalized material deviations shrink toward protected biological baseline; unobserved material-protein has zero deviation',technical_screen='Partial F conditional on declared biology/material; BH q<=0.10; training screen, not external causation evidence',proteins_identifiable=int(final.identifiable.sum()),proteins_eligible_for_technical=int(final.eligible.sum()),technical_offset_rms=float(np.sqrt(np.mean(final.offset**2))),selected_rank=final.actual_rank,repeat_weight=w,converged=final.converged,gradient_check=final.gradcheck,HELP_used=False,QC_used=False,identifiability_warning='Unmeasured biological/technical confounding cannot be resolved without anchors; latent and feature terms retained, not subtracted.',mode=mode)
    (p/'covariate_gmf_audit.json').write_text(json.dumps(audit,indent=2));pd.DataFrame({'objective':final.history}).to_csv(p/'convergence.csv',index=False)
    offsets={'Raw':df(np.zeros_like(Y)),'Covariate-only':df(fixed.offset),'Joint':df(final.offset)};repeat_write(y,m,offsets,p)
    plot_diagnostics(y,pd.DataFrame(index=y.index),m,offsets,final if mode!='normalization-only' else None,None,p)
    manifest=dict(version='2.3-covariate-gmf-RC',profile='covariate-gmf',requested_mode=mode,mode=mode,completion_status='complete',data='synthetic fixture' if fixture else 'study supplied',input_sha256={'protein':sha(pp),'metadata':sha(mp),'settings':sha(d/'input_settings.json')},scientific_review={'adaptive_masked_prediction_gate':'passed noninferiority (2% tolerance)' if gate else 'not assessed' if gate is None else 'failed noninferiority'},covariate_gmf=audit)
    if c.get('feature_file'):manifest['input_sha256']['feature_covariates']=sha(d/c['feature_file'])
    (prep/'input_manifest.json').write_text(json.dumps({'profile':'covariate-gmf','input_sha256':manifest['input_sha256'],'runs':len(y),'proteins':y.shape[1],'HELP_features':0},indent=2))
    (out/'release_manifest.json').write_text(json.dumps(manifest,indent=2));precheck(out,manifest);return manifest
