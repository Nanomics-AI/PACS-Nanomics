"""Study-informed joint candidate, guarded by repeated-QC cross-fit.
Research use: same-material QC is not independent patient-matrix validation.
"""
import json,itertools
import numpy as np
import pandas as pd
from joint_gmf import ModuleGMF
from calibration import mask_values
from sparse_validation import repair_mask,mask_diagnostics


def stats_for(y,m,b,x,train,st):
    p,d=y.shape[1],x.shape[1]; G=np.zeros((p,d,d)); R=np.zeros((p,d)); count=np.zeros(p)
    groups=[m.index.get_indexer(q.index) for _,q in m.loc[train].groupby('material_id')]
    Y=y.to_numpy()
    for lo in range(0,p,512):
        hi=min(p,lo+512)
        for ix in groups:
            z=(Y[ix,lo:hi]-b[ix,lo:hi]).T; v=x[ix]; ok=np.isfinite(z); cnt=ok.sum(1); den=np.maximum(cnt,1)
            vc=v[None,:,:]-np.einsum('pn,nd->pd',ok,v)[:,None,:]/den[:,None,None]
            rc=np.where(ok,z-np.nansum(z,1)[:,None]/den[:,None],0.)
            w=ok*(cnt[:,None]>=2)
            G[lo:hi]+=np.einsum('pn,pni,pnj->pij',w,vc,vc);R[lo:hi]+=np.einsum('pn,pni,pn->pi',w,vc,rc);count[lo:hi]+=np.maximum(cnt-1,0)
    count[(np.trace(G,axis1=1,axis2=2)<=1e-8)|(np.isfinite(y.to_numpy()[st]).sum(0)<3)]=0
    return G,R,count


def group_guard(Y,m,st,d):
    dif=[]
    if 'biological_group' in m:
        group=m.loc[st,'biological_group']; levels=list(group.dropna().unique())
        for a,b in itertools.combinations(levels,2):
            i=group.eq(a).to_numpy();j=group.eq(b).to_numpy();oa=np.isfinite(Y[i]);ob=np.isfinite(Y[j]);ok=(oa.sum(0)>=3)&(ob.sum(0)>=3)
            if ok.any():
                da=np.sum(np.where(oa,d[i],0),0)/np.maximum(oa.sum(0),1);db=np.sum(np.where(ob,d[j],0),0)/np.maximum(ob.sum(0),1);dif.extend((da-db)[ok])
    if not dif:return dict(assessed=False,passed=True,reason='No sufficiently observed known group contrast')
    rms=float(np.sqrt(np.mean(np.square(dif))));mx=float(np.max(np.abs(dif)))
    return dict(assessed=True,passed=bool(rms<=.10 and mx<=.25),rms_log2=rms,max_abs_log2=mx,n=len(dif))


def paired_errors(y,m,tr,te,offs,fold):
    rows=[]; Y=y.to_numpy(); plates=m.plate.to_numpy(); mats=m.material_id.to_numpy()
    for i in np.flatnonzero(te):
        for j in np.flatnonzero(tr&(mats==mats[i])):
            if i==j:continue
            valid=np.isfinite(Y[i])&np.isfinite(Y[j]);n=int(valid.sum())
            if not n:continue
            for name,o in offs.items():
                d=(Y[i,valid]-o[i,valid])-(Y[j,valid]-o[j,valid]);rows.append(dict(fold=fold,material_id=mats[i],scope='within' if plates[i]==plates[j] else 'cross',model=name,sse=float(d@d),n=n))
    return rows


def gate(rows,multi):
    if not rows:return False,{}
    df=pd.DataFrame(rows);agg=df.groupby(['scope','model'])[['sse','n']].sum();e=np.sqrt(agg.sse/agg.n).unstack();need=['within','cross'] if multi else ['within']
    if not set(need)<=set(e.index):return False,{}
    e=e.loc[need];f=e.fixed.to_numpy();c=e.qc_residual.to_numpy();j=e.joint.to_numpy();ratio=np.divide(j,f,out=np.ones_like(j),where=f>1e-9)
    per=df.groupby(['material_id','model'])[['sse','n']].sum();q=np.sqrt(per.sse/per.n).unstack()
    ok=bool(np.all(j<=f+1e-9) and np.mean(ratio)<.99 and np.all(j<=1.01*c+1e-9) and np.all(q.joint<=1.05*q.fixed+1e-9))
    return ok,{str(i):{str(k):float(v) for k,v in r.items()} for i,r in e.iterrows()}


# Prespecified mixtures of QC residual and study-driven increments.
MIXES=np.array([(0,0),(.5,0),(1,0),(1,.5),(1,1)])
def mixtures(c,d):return [a*c+b*(d-c) for a,b in MIXES]

def protein_errors(y,m,tr,te,b,incs):
    Y=y.to_numpy();plates=m.plate.to_numpy();mats=m.material_id.to_numpy();p=Y.shape[1];out={}
    for i in np.flatnonzero(te):
        for j in np.flatnonzero(tr&(mats==mats[i])):
            if i==j:continue
            key=(str(mats[i]),'within' if plates[i]==plates[j] else 'cross')
            if key not in out:out[key]=(np.zeros((len(MIXES),p)),np.zeros(p,int))
            e,n=out[key];v=Y[i]-Y[j]-(b[i]-b[j]);ok=np.isfinite(v);n+=ok
            for k,d in enumerate(incs):e[k]+=np.where(ok,(v-d[i]+d[j])**2,0.)
    return out

def select_proteins(folds,p,multi,joint_available=True):
    s=np.zeros((len(MIXES),p));n=np.zeros(p,int);valid=np.ones_like(s,bool);support=np.zeros(p,int)
    for f in folds:support+=sum((v[1] for v in f.values()),np.zeros(p,int))>=2
    for scope in (['within','cross'] if multi else ['within']):
        parts=[v for f in folds for k,v in f.items() if k[1]==scope]
        es=sum((v[0] for v in parts),np.zeros_like(s));ns=sum((v[1] for v in parts),np.zeros_like(n));s+=es;n+=ns
        valid[1:] &= (ns>=4)[None,:] & (es[1:]<=es[0]+1e-12)
    for mat in {k[0] for f in folds for k in f}:
        parts=[v for f in folds for k,v in f.items() if k[0]==mat];es=sum((v[0] for v in parts),np.zeros_like(s));ns=sum((v[1] for v in parts),np.zeros_like(n))
        valid[1:] &= (ns<4)[None,:] | (es[1:]<=1.05**2*es[0]+1e-12)
    valid[1:] &= (support>=2)[None,:] & (s[1:]<.99**2*s[0]) & (s[0]>1e-12)
    if not joint_available:valid[3:]=False
    scores=np.where(valid,s,np.inf);q=np.argmin(scores[:3],axis=0);j=np.argmin(scores[3:],axis=0)+3;idx=np.arange(p)
    pick=np.where(scores[j,idx]<.995**2*scores[q,idx],j,q)
    return pick,np.sqrt(np.divide(s,n[None,:],out=np.full_like(s,np.nan),where=n[None,:]>0)),support,n

def _refine_qc(y,h,m,qc,folds,st,selected,rank,Z,mods,sig,fixed_g,base,fit_response,p,seed,natural=None,params=None):
    Y=y.loc[st].to_numpy();nat=~np.isfinite(Y) if natural is None else natural;st=st.to_numpy();anchor=16.;ridge=32.;rows=[];logs=[];trace=[];errors=[]
    audit=dict(attempted=True,accepted=False,applied_proteins=0,applied_joint_proteins=0,scope='Same-material QC cross-fit selection, not independent donor or biological truth validation',anchor=anchor,ridge=ridge,rank=int(rank),selection_policy='protein-specific QC-supported mixtures; group contrast diagnostic only')
    def design(tr):
        b,flag,x=fit_response(y,h,m,tr,selected,return_design=True);tr=tr&~flag
        if not x.shape[1] or not tr.any():raise RuntimeError('No supported technical design')
        stats=stats_for(y,m,b,x,tr,st);G,R,count=stats
        if not (count>=3).any():raise RuntimeError('No proteins with sufficient QC contrast and study observations')
        beta=np.linalg.solve(anchor*G+ridge*np.eye(x.shape[1])[None,:,:],(anchor*R)[...,None])[...,0].T;beta[:,count<3]=0
        return b,x,stats,x@beta
    def fit(b,x,stats,c,label):
        g=ModuleGMF(rank,8,fixed_g.av,False,1500,module_penalty=fixed_g.mp,modules=mods).fit(Y,b[st],nat,Z,sig,params,technical=(x[st],stats,anchor,ridge))
        logs.append(dict(stage=label,converged=bool(g.converged),message=g.message,gradient_check=float(g.gradcheck)))
        if not g.converged or not np.isfinite(g.delta).all() or not np.isfinite(g.mean()).all():raise RuntimeError('Joint candidate failed: '+label)
        # Remove unidentifiable directions and cap study increment to half QC residual RMS.
        G,R,count=stats;ev,V=np.linalg.eigh(G);keep=ev>np.maximum(ev[:,-1:]*1e-6,1e-8)
        beta=np.einsum('pij,pj->pi',V,np.einsum('pji,pj->pi',V,g.delta.T)*keep).T
        d=x@beta;cr=np.sqrt(np.mean(c[st]**2,axis=0));dr=np.sqrt(np.mean((d[st]-c[st])**2,axis=0));w=np.minimum(1.,.5*cr/np.maximum(dr,1e-12));return g,c+(d-c)*w
    try:
        available=True
        for f in range(3):
            tr=qc&(folds!=f);te=qc&(folds==f)
            if tr.sum()<3 or not te.any():raise RuntimeError('Too few effective QC runs for cross-fit')
            b,x,stats,c=design(tr)
            try:_,d=fit(b,x,stats,c,'QC_fold_'+str(f))
            except (ValueError,RuntimeError,AssertionError,np.linalg.LinAlgError,FloatingPointError) as ex:
                available=False;d=c.copy();logs.append(dict(stage='QC_fold_'+str(f),converged=False,message=str(ex)))
            rows.extend(paired_errors(y,m,tr,te,{'fixed':b,'qc_residual':b+c,'joint':b+d},f));errors.append(protein_errors(y,m,tr,te,b,mixtures(c,d)))
        b,x,stats,c=design(qc);assert np.allclose(b,base,rtol=0,atol=1e-12)
        try:g,d=fit(b,x,stats,c,'final_refit');trace=g.technical_trace
        except (ValueError,RuntimeError,AssertionError,np.linalg.LinAlgError,FloatingPointError) as ex:
            available=False;d=c.copy();logs.append(dict(stage='final_refit',converged=False,message=str(ex)))
        multi=m.loc[qc,'plate'].nunique()>1;pick,rmse,support,counts=select_proteins(errors,Y.shape[1],multi,available);pick[stats[2]<3]=0
        w=MIXES[pick];inc=c*w[:,0]+(d-c)*w[:,1]
        audit['group_guard']=group_guard(Y,m,st,inc[st]);audit['group_guard']['used_for_acceptance']=False
        audit['candidate_delta_rms_log2']=float(np.sqrt(np.mean(d[st]**2)));audit['study_increment_vs_qc_residual_rms_log2']=float(np.sqrt(np.mean((d[st]-c[st])**2)))
        for fn,arr in [('joint_candidate_increment.csv',d),('qc_only_candidate_increment.csv',c),('selected_candidate_increment.csv',inc)]:pd.DataFrame(arr,index=y.index,columns=y.columns).to_csv(p/fn)
        pd.DataFrame({'candidate':pick,'qc_weight':w[:,0],'study_weight':w[:,1],'qc_folds_supported':support,'qc_pair_cells':counts,'fixed_rmse':rmse[0],'selected_rmse':rmse[pick,np.arange(len(pick))],'qc_contrast_count':stats[2]},index=y.columns).to_csv(p/'protein_update_selection.csv',index_label='protein_id')
        audit.update(joint_available=available,protein_candidates={str(k):int((pick==k).sum()) for k in range(len(MIXES))},qc_only_proteins=int(((pick>0)&(w[:,1]==0)).sum()),joint_proteins=int((w[:,1]>0).sum()),accepted_delta_rms_log2=float(np.sqrt(np.mean(inc[st]**2))),accepted_study_increment_rms_log2=float(np.sqrt(np.mean(((d-c)*w[:,1])[st]**2))))
        if audit['accepted_delta_rms_log2']<=1e-6:audit['reason']='No additional QC-supported correction selected';return fixed_g,base,audit
        gg=ModuleGMF(rank,8,fixed_g.av,False,1500,module_penalty=fixed_g.mp,modules=mods).fit(Y,(b+inc)[st],nat,Z,sig,params)
        if not gg.converged or not np.isfinite(gg.mean()).all():raise RuntimeError('Selected-offset GMF refit failed; fixed model retained')
        audit.update(applied_proteins=int((pick>0).sum()),applied_joint_proteins=int((w[:,1]>0).sum()),accepted=True,reason='QC-supported protein-specific correction selected; group change reported, not gated',selected_gmf_converged=True)
        return gg,b+inc,audit
    except (ValueError,RuntimeError,AssertionError,np.linalg.LinAlgError,FloatingPointError) as ex:
        audit.update(accepted=False,reason=str(ex),accepted_delta_rms_log2=0.,accepted_study_increment_rms_log2=0.)
    finally:
        pd.DataFrame(rows).to_csv(p/'joint_QC_crossfit.csv',index=False);pd.DataFrame(logs).to_csv(p/'joint_candidate_fits.csv',index=False);pd.DataFrame(trace,columns=['iteration','objective','delta_rms_log2']).to_csv(p/'joint_candidate_T0_trace.csv',index=False);(p/'joint_update_audit.json').write_text(json.dumps(audit,indent=2,allow_nan=False),encoding='utf-8')
    return fixed_g,base,audit


def refine(y,h,m,qc,folds,st,selected,rank,Z,mods,sig,fixed_g,base,fit_response,p,seed,natural=None,params=None,pooled=False):
    from study_transfer import transfer
    from repeat_latent import repeat_latent
    g,old,audit=_refine_qc(y,h,m,qc,folds,st,selected,rank,Z,mods,sig,fixed_g,base,fit_response,p,seed,natural,params)
    st_arr=st.to_numpy(); Y=y.loc[st].to_numpy(); nat=~np.isfinite(Y) if natural is None else natural
    new,ta=transfer(y,h,m,qc,st_arr,selected,base,fit_response,seed,p,**({"pooled":True} if pooled else {}))
    previous=old.copy();previous_g=g
    combined=old.copy()
    if ta['attempted']:combined[st_arr]=new[st_arr]
    audit['study_gmf_refit_reused']=False
    combined,la=repeat_latent(y,m,base,combined,ta,p,seed)
    audit.update(study_transfer=ta,repeat_latent=la)
    if ta['attempted'] or la['accepted']:
        pd.DataFrame(old,index=y.index,columns=y.columns).to_csv(p/'legacy_qc_selected_offsets.csv')
        try:
            # Reuse an already converged model if its complete Study input and offsets
            # are identical. No approximation and no new predictor or correction.
            if np.array_equal(combined[st_arr],previous[st_arr]):
                gg=previous_g;audit['study_gmf_refit_reused']=True
            elif np.array_equal(combined[st_arr],base[st_arr]):
                gg=fixed_g;audit['study_gmf_refit_reused']=True
            else:
                gg=ModuleGMF(rank,8,fixed_g.av,False,1500,module_penalty=fixed_g.mp,modules=mods).fit(Y,combined[st_arr],nat,Z,sig,params)
                if not gg.converged or not np.isfinite(gg.mean()).all():raise RuntimeError('Study-adjusted GMF refit not converged')
            g,old=gg,combined
        except (ValueError,RuntimeError,AssertionError,np.linalg.LinAlgError,FloatingPointError) as ex:
            # Atomic rollback to the previously accepted paired model/offset state.
            old=previous;g=previous_g;ta['accepted']=False;la['accepted']=False;ta['reason']='Study GMF refit failed; prior QC policy retained: '+str(ex);la['reason']=ta['reason']
        rms=float(np.sqrt(np.mean((old[st_arr]-base[st_arr])**2)))
        audit['legacy_qc_selected_study_increment_rms_log2']=audit.get('accepted_delta_rms_log2',0.)
        audit['legacy_group_guard']=audit.get('group_guard');audit['group_guard']=group_guard(Y,m,st_arr,(old-base)[st_arr]);audit['group_guard']['used_for_acceptance']=False
        audit.update(accepted=bool(np.max(np.abs(old-base))>1e-9),accepted_delta_rms_log2=rms,accepted_study_increment_rms_log2=rms,applied_proteins=int((np.max(np.abs(old-base),axis=0)>1e-9).sum()),applied_joint_proteins=0,reason=la['reason'] if la['accepted'] else ta['reason'],scope='QC updates plus separately gated Study transport and repeat-only latent correction; GMF refit at selected offsets',final_qc_increment_rms_log2=float(np.sqrt(np.mean((old[qc]-base[qc])**2))))
        pd.DataFrame(old-base,index=y.index,columns=y.columns).to_csv(p/'selected_candidate_increment.csv')
        (p/'study_transfer_audit.json').write_text(json.dumps(ta,indent=2,allow_nan=False));(p/'repeat_latent_audit.json').write_text(json.dumps(la,indent=2,allow_nan=False))
    (p/'joint_update_audit.json').write_text(json.dumps(audit,indent=2,allow_nan=False))
    return g,old,audit


def refine_hybrid(y,h,m,qc,folds,st,selected,rank,Z,mods,sig,fixed_g,base,fit_response,p,seed,natural=None,params=None):
    """Opt-in 2.1 RC: preserve 2.0 unless the composite Study policy improves the internal gate."""
    from hybrid_repeat import hybrid_repeat
    g,old,audit=refine(y,h,m,qc,folds,st,selected,rank,Z,mods,sig,fixed_g,base,fit_response,p,seed,natural,params)
    hp=p/'hybrid';hp.mkdir(parents=True,exist_ok=True)
    try:
        new,ha=hybrid_repeat(y,h,m,qc,base,old,fit_response,seed,hp,audit.get('study_transfer'),audit.get('repeat_latent'))
        if ha['accepted']:
            s=st.to_numpy();Y=y.loc[st].to_numpy();nat=~np.isfinite(Y) if natural is None else natural
            gg=ModuleGMF(rank,8,fixed_g.av,False,1500,module_penalty=fixed_g.mp,modules=mods).fit(Y,new[s],nat,Z,sig,params)
            if not gg.converged or not np.isfinite(gg.mean()).all():raise RuntimeError('Hybrid GMF refit did not converge')
            pd.DataFrame(old,index=y.index,columns=y.columns).to_csv(p/'2_0_selected_offsets.csv')
            g,old=gg,new;inc=old-base;rms=float(np.sqrt(np.mean(inc[s]**2)))
            audit.update(accepted=bool(np.max(np.abs(inc))>1e-9),accepted_delta_rms_log2=rms,accepted_study_increment_rms_log2=rms,applied_proteins=int((np.max(np.abs(inc),axis=0)>1e-9).sum()),reason=ha['reason'],scope='Opt-in hybrid: nested repeat transport and residual latent, then GMF refit; QC and singleton offsets retained')
            pd.DataFrame(inc,index=y.index,columns=y.columns).to_csv(p/'selected_candidate_increment.csv')
    except (ValueError,RuntimeError,AssertionError,np.linalg.LinAlgError,FloatingPointError) as ex:
        ha=dict(attempted=True,accepted=False,reason='Hybrid withheld; original 2.0 path retained: '+str(ex))
    (hp/'hybrid_repeat_audit.json').write_text(json.dumps(ha,indent=2,allow_nan=False));audit['hybrid_repeat']=ha
    (p/'joint_update_audit.json').write_text(json.dumps(audit,indent=2,allow_nan=False));return g,old,audit


def refine_guided(y,h,m,qc,folds,st,selected,rank,Z,mods,sig,fixed_g,base,fit_response,p,seed,natural=None,params=None):
    """Opt-in 2.2: HELP-guided repeat scores, retain original Study transfer as comparator."""
    from help_guided_repeat import guided_repeat
    g,old,audit=refine_hybrid(y,h,m,qc,folds,st,selected,rank,Z,mods,sig,fixed_g,base,fit_response,p,seed,natural,params)
    hp=p/'help_guided';hp.mkdir(parents=True,exist_ok=True)
    try:
        new,ha=guided_repeat(y,h,m,qc,base,old,fit_response,seed,hp,audit.get('study_transfer'),audit.get('repeat_latent'),audit.get('hybrid_repeat'))
        if ha['accepted']:
            s=st.to_numpy();Y=y.loc[st].to_numpy();nat=~np.isfinite(Y) if natural is None else natural
            gg=ModuleGMF(rank,8,fixed_g.av,False,1500,module_penalty=fixed_g.mp,modules=mods).fit(Y,new[s],nat,Z,sig,params)
            if not gg.converged or not np.isfinite(gg.mean()).all():raise RuntimeError('HELP-guided GMF refit did not converge')
            pd.DataFrame(old,index=y.index,columns=y.columns).to_csv(p/'2_0_selected_offsets.csv');g,old=gg,new;inc=old-base;rms=float(np.sqrt(np.mean(inc[s]**2)))
            audit.update(accepted=bool(np.max(np.abs(inc))>1e-9),accepted_delta_rms_log2=rms,accepted_study_increment_rms_log2=rms,applied_proteins=int((np.max(np.abs(inc),axis=0)>1e-9).sum()),reason=ha['reason'],scope='HELP-guided repeat latent scores selected on nested material/protein folds; original Study transfer remains comparator; QC and singleton offsets retained')
            pd.DataFrame(inc,index=y.index,columns=y.columns).to_csv(p/'selected_candidate_increment.csv')
    except (ValueError,RuntimeError,AssertionError,np.linalg.LinAlgError,FloatingPointError) as ex:
        ha=dict(attempted=True,accepted=False,reason='HELP-guided withheld; prior 2.0/2.1 retained: '+str(ex))
    (hp/'help_guided_audit.json').write_text(json.dumps(ha,indent=2,allow_nan=False));audit['help_guided_repeat']=ha
    (p/'joint_update_audit.json').write_text(json.dumps(audit,indent=2,allow_nan=False));return g,old,audit


def refine_fingerprint(y,h,m,qc,folds,st,selected,rank,Z,mods,sig,fixed_g,base,fit_response,p,seed,natural=None,params=None):
    from help_fingerprint import fingerprint
    g,old,audit=refine_guided(y,h,m,qc,folds,st,selected,rank,Z,mods,sig,fixed_g,base,fit_response,p,seed,natural,params)
    hp=p/'fingerprint';hp.mkdir(parents=True,exist_ok=True)
    try:
        new,ha=fingerprint(y,h,m,qc,base,old,hp,seed,audit)
        if ha['accepted']:
            s=st.to_numpy();Y=y.loc[st].to_numpy();nat=~np.isfinite(Y) if natural is None else natural
            gg=ModuleGMF(rank,8,fixed_g.av,False,1500,module_penalty=fixed_g.mp,modules=mods).fit(Y,new[s],nat,Z,sig,params)
            if not gg.converged or not np.isfinite(gg.mean()).all():raise RuntimeError('Fingerprint GMF refit did not converge')
            g,old=gg,new;inc=old-base;rms=float(np.sqrt(np.mean(inc[s]**2)))
            audit.update(accepted=bool(np.max(np.abs(inc))>1e-9),accepted_delta_rms_log2=rms,accepted_study_increment_rms_log2=rms,applied_proteins=int((np.max(np.abs(inc),axis=0)>1e-9).sum()),reason=ha['reason'],scope='HELP fingerprint selected on nested material folds, prior 2.2 preserved unless matched evidence improves')
            pd.DataFrame(inc,index=y.index,columns=y.columns).to_csv(p/'selected_candidate_increment.csv')
    except (ValueError,RuntimeError,AssertionError,np.linalg.LinAlgError,FloatingPointError) as ex:
        ha=dict(attempted=True,accepted=False,reason='Fingerprint withheld; 2.2 retained: '+str(ex))
    (hp/'fingerprint_audit.json').write_text(json.dumps(ha,indent=2,allow_nan=False));audit['help_fingerprint']=ha
    (p/'joint_update_audit.json').write_text(json.dumps(audit,indent=2,allow_nan=False));return g,old,audit


def refine_pooled(*args,**kwargs):
    """Experimental pooled QC–Study contrasts, same Anchored solver and gate."""
    return refine(*args,**kwargs,pooled=True)
