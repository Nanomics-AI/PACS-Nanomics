"""Routine HELP + repeated-QC path. No invented donors or detection truth.
Technical coefficients learned only from identical-material QC contrasts.
This is a restricted, newly implemented path; not the full donor-adaptive PACS.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from calibration import pair_rows, mask_values, rmse, LikelihoodGMF
from routine_detection import calibrate
from sparse_validation import repair_mask, mask_diagnostics, connected_support
from feature_covariates import feature_basis
from joint_gmf import ModuleGMF
from diagnostic_plots import plot_diagnostics
from reporting import export_report
from pacs import verify
from io_safe import read_indexed
from prediction_policy import choose_policy, raw_prediction, normalized_prediction
from repeat_prediction import repeat_proxy, blend, scores as repeat_scores, choose_blend, outer_blend_gate

CANDIDATES=['No correction','HELP median','HELP multidimensional','HELP + plate']
def fit_response(y,h,m,train,name,return_design=False,ridge=8.,plate_ridge=None,noise_weighted=False,allow_unseen_help=False):
    if not np.isfinite(ridge) or ridge<=0:raise ValueError("Positive finite QC ridge required")
    if plate_ridge is not None and (not np.isfinite(plate_ridge) or plate_ridge<=0):raise ValueError("Positive finite plate ridge required")
    if allow_unseen_help and name not in ("HELP median","HELP multidimensional"):raise ValueError("Unseen plate extrapolation restricted to HELP-only response")
    n,p=y.shape; ix=np.flatnonzero(train); qq=m.iloc[ix]; A=h.to_numpy(float)-m.spike_log2.to_numpy(float)[:,None]
    use=np.isfinite(A[ix]).mean(0)>=.8
    if not use.any():
        res=(np.zeros((n,p)),np.ones(n,bool));return (*res,np.zeros((n,0))) if return_design else res
    A=A[:,use]; center=np.nanmedian(A[ix],axis=0); D=A-center
    cover=np.isfinite(D).mean(1); med=np.array([np.median(row[np.isfinite(row)]) if np.isfinite(row).any() else 0. for row in D]); shape=np.nan_to_num(D-med[:,None]); cols=[med]
    if name in ['HELP multidimensional','HELP + plate'] and shape.shape[1]>1:
        _,_,v=np.linalg.svd(shape[ix],full_matrices=False); cols.extend((shape@v[:min(2,len(v))].T).T)
    help_dim=len(cols)
    if name=='HELP + plate':
        # Only add plate terms when each level is linked by a repeated material to another plate.
        linked=set()
        for _,g in qq.groupby('material_id'):
            if g.plate.nunique()>1:linked.update(g.plate)
        cols.extend(m.plate.eq(k).to_numpy(float) for k in sorted(linked))
    X=np.column_stack(cols); anchor=X[ix].mean(0); scale=np.maximum(X[ix].std(0),.15); X=(X-anchor)/scale
    outside=(cover<.8)|((X<X[ix].min(0)-.1)|(X>X[ix].max(0)+.1)).any(1)|(~m.plate.isin(qq.plate).to_numpy() if not allow_unseen_help else False)
    if return_design == "transfer":
        # QC-centered coordinate basis; support can also come from repeated Study training materials.
        # Do not use this for the QC baseline or QC-only candidate.
        unsupported=(cover<.8)|~m.plate.isin(qq.plate).to_numpy()
        return np.zeros((n,p)),unsupported,np.where(unsupported[:,None],0.,X)
    if name=='No correction':
        res=(np.zeros((n,p)),outside);return (*res,np.where(outside[:,None],0.,X)) if return_design else res
    # Optional reliability-adaptive penalty. Within-plate same-material contrasts
    # estimate residual second moments, not pure instrumental variance.
    # All statistics use training QC only; default path remains bitwise unchanged.
    penalty=np.full(X.shape[1],ridge)
    if plate_ridge is not None:penalty[help_dim:]=plate_ridge
    rel=np.ones(p)
    if noise_weighted:
        ss=np.zeros(p);df=np.zeros(p)
        for _,g in qq.groupby(['material_id','plate'],sort=True):
            z=y.loc[g.index].to_numpy(float);ok=np.isfinite(z);nn=ok.sum(0)
            mu=np.divide(np.nansum(z,0),nn,out=np.zeros(p),where=nn>0)
            ss+=np.sum(np.where(ok,(z-mu)**2,0.),0);df+=np.maximum(nn-1,0)
        valid=df>=2
        if valid.any():
            prior=max(1e-6,float(np.median(ss[valid]/df[valid])))
            rel=np.clip((ss+12*prior)/(df+12)/prior,.25,4.)
    beta=np.zeros((p,X.shape[1])); block_size=512
    groups=[m.index.get_indexer(g.index) for _,g in qq.groupby('material_id')]
    for lo in range(0,p,block_size):
        hi=min(p,lo+block_size); size=hi-lo
        G=np.zeros((size,X.shape[1],X.shape[1])); R=np.zeros((size,X.shape[1])); counts=np.zeros(size)
        for ids in groups:
            ids=ids[~(cover[ids]<.8)]; z=y.iloc[ids,lo:hi].to_numpy().T; ok=np.isfinite(z); cnt=ok.sum(1); den=np.maximum(cnt,1); w=ok*(cnt[:,None]>=2); v=X[ids]; vc=v[None,:,:]-np.einsum('pn,nd->pd',ok,v)[:,None,:]/den[:,None,None]; rc=np.where(ok,z-np.nansum(z,1)[:,None]/den[:,None],0.)
            G+=np.einsum('pn,pni,pnj->pij',w,vc,vc);R+=np.einsum('pn,pni,pn->pi',w,vc,rc);counts+=np.maximum(cnt-1,0)
        b=np.linalg.solve(G+(ridge*np.eye(X.shape[1])[None,:,:] if plate_ridge is None and not noise_weighted else rel[lo:hi,None,None]*np.diag(penalty)[None,:,:]),R[...,None])[...,0]; b[counts<3]=0
        beta[lo:hi]=b
    out=X@beta.T;out[outside]=0.;return (out,outside,np.where(outside[:,None],0.,X)) if return_design else (out,outside)

def run(y,h,m,c,out,mode,seed,fixture=False,joint_update="guarded"):
    learning_m=m.copy();learning_m['biological_group']=np.nan
    out=Path(out);p=out/'primary';p.mkdir(parents=True);qc_all=m.role.eq('calibration').to_numpy(); eligible_help=h.loc[qc_all].notna().mean(0)>=.8; qc=qc_all & (h.loc[:,eligible_help].notna().mean(1).to_numpy()>=.8) & y.notna().any(axis=1).to_numpy(); st=m.role.eq('study'); rng=np.random.default_rng(seed)
    # Cross-fit only QC runs. A held-out run is compared to same-material training runs;
    # no independent donor claim. No study intensity is used for technical fitting.
    folds=np.full(len(m),-1)
    for _,g in m.loc[qc].groupby('material_id'):
        ix=m.index.get_indexer(g.index);folds[rng.permutation(ix)]=np.arange(len(ix))%3
    from qc_crossfit_pair_audit import heldout_pairs, summarize as qc_pair_summary
    rows=[];independent_qc_rows=[]
    for f in range(3):
        train=qc&(folds!=f);test=qc&(folds==f)
        if train.sum()<3:continue
        for name in CANDIDATES:
            T,qflag=fit_response(y,h,m,train,name); z=y.to_numpy()-T
            independent_qc_rows.extend(heldout_pairs(z,m,test,f,name,qflag))
            for j in np.flatnonzero(test):
                k=np.flatnonzero(train & m.material_id.eq(m.material_id.iloc[j]).to_numpy());
                if not len(k):continue
                d=z[j]-z[k]; valid=np.isfinite(d); n=int(valid.sum())
                if n:rows.append((f,m.index[j],m.material_id.iloc[j],name,float(np.sqrt(np.sum(np.where(valid,d*d,0))/n)),n))
    cv=pd.DataFrame(rows,columns=['fold','run_id','material_id','model','rmse','matched_cells']);cv.to_csv(p/'QC_crossfit_selection.csv',index=False)
    wide=cv.pivot(index=['fold','run_id','material_id'],columns='model',values='rmse').dropna(); selected=CANDIDATES[0]
    if wide.empty: raise ValueError('No matched QC protein observations for technical cross-fit. Check pooled QC protein coverage and material IDs.')
    if len(wide)>=4:
        base=wide['No correction'];ratio=wide.div(base.clip(lower=1e-9),axis=0); ratio=ratio.mask(wide.le(1e-9)&base.le(1e-9).to_numpy()[:,None],1.); choices=[k for k in CANDIDATES[1:] if ratio[k].mean()<.98 and ratio[k].groupby(level='material_id').mean().max()<=1.05];
        if choices:selected=min(choices,key=lambda k:ratio[k].mean())
    pd.DataFrame(independent_qc_rows,columns=['fold','material_id','scope','model','sse','n','rmse','heldout_runs','supported_runs']).to_csv(p/'QC_crossfit_heldout_pairs.csv',index=False)
    qc_pair_audit=qc_pair_summary(independent_qc_rows,selected);(p/'QC_crossfit_pair_audit.json').write_text(json.dumps(qc_pair_audit,indent=2,allow_nan=False))
    T,flag=fit_response(y,h,m,qc,selected);t=pd.DataFrame(T,index=y.index,columns=y.columns);norm=y-t
    flags=pd.DataFrame({'standard_outside_support':flag,'robust_outside_support':False,'unseen_plate_without_bridge':~m.plate.isin(m.loc[qc,'plate']),'HELP_coverage':h.notna().mean(1),'correction_withheld':flag| (selected=='No correction')},index=y.index);flags.to_csv(p/'technical_support_flags.csv')
    norm.to_csv(p/'normalized_observed.csv');t.to_csv(p/'technical_offsets.csv')
    g=None;rawgmf=None;chosen=None;requested_mode=mode;gmf_error=None;det_audit={'requested':'not used','used':'not used'};update_audit=dict(attempted=False,accepted=False,reason="Not requested");warnings=['Routine repeated-QC calibration; optional repeated-study transfer evaluated by nested material folds; no external validation.','QC cross-fit selects a candidate using held-out runs from the same materials, not held-out donors.','Out-of-support rows receive zero correction; zero correction does not certify measurement accuracy.','Known biological recovery, off-target error and mixed perturbation not assessed on this customer dataset.']
    if qc_pair_audit['passed'] is not True:warnings.append('Fully held-out QC-pair validation did not establish independent improvement of the selected fixed calibration family; inspect QC_crossfit_pair_audit.json. Existing calibration retained; this is not scientific release evidence.')
    if (qc_all&~qc).any():warnings.append(f'{int((qc_all&~qc).sum())} QC runs excluded from technical fitting because HELP coverage or endogenous observation support is insufficient.')
    if selected=='No correction':warnings.append('No nonzero candidate met the QC cross-fit gate; normalized matrix equals raw on observed entries.')
    if mode!='normalization-only':
        Y=y.loc[st].to_numpy();tt=t.loc[st].to_numpy();nat=~np.isfinite(Y);ft=read_indexed(c['feature-covariates']);Z,trans=feature_basis(ft,y.columns);mods=read_indexed(c['modules']).loc[y.columns,'module'].astype(str).to_numpy()
        if min(Y.shape)<3:raise ValueError('Joint mode needs at least 3 study runs and 3 proteins; choose normalization-only.')
        # Same existing GMF family; offsets frozen. Choose rank on inner masks and evaluate outer masks separately.
        ranks=[k for k in c.get('routine_rank_candidates',[1,2,4,8]) if k<=min(Y.shape)];
        if not ranks:raise ValueError('No requested rank fits Study matrix');
        anchored_prediction=c.get('routine_prediction_validation','anchored')=='anchored' and joint_update!='fixed'; required_masks=('random','low','sample-block') if anchored_prediction else ('random','low'); repeat_enabled=anchored_prediction or joint_update in ('help-guided','fingerprint');
        from repeat_regularized_prediction import groups_from_metadata, fit_model as fit_regularized, candidate_scores as regularized_scores, choose as choose_regularized, outer_gate as regularized_gate
        repeat_groups=groups_from_metadata(m.loc[st]); regularized_enabled=bool(c.get('routine_repeat_regularization',False) and anchored_prediction and repeat_groups)
        def prediction_mask(A,lab,sd):
            if lab=='sample-block':
                from unified_gmf import block_mask
                groups=[np.asarray(v,int) for v in m.loc[st].groupby('material_id',sort=False).indices.values()]
                return block_mask(A,groups,sd)
            return repair_mask(A,mask_values(A,sd,lab=='low'),min_train=2)
        sig=np.full(Y.shape[1],.45); results=[]; tuning=[]; splits=[]
        params,det_audit=calibrate(c,y,m,p)
        av=c.get('routine_adaptive_variance',False);mp=c.get('routine_module_penalty','auto');grouped=any((mods==j).sum()>=2 for j in np.unique(mods) if j!='unassigned')
        penalties=([0.,8.] if grouped else [0.]) if mp=='auto' else [float(mp)]
        if any(penalties) and not grouped:raise ValueError('Positive module penalty requires supplied protein modules with >=2 proteins per module.')
        configs=[(k,pen) for k in ranks for pen in penalties]
        def model(A,k,pen):
            gg=ModuleGMF(k,8,av,False,500,module_penalty=pen,modules=mods).fit(A,tt,nat,Z,sig,params)
            if not gg.converged and ('ITERATION' in gg.message.upper() or 'LIMIT' in gg.message.upper()):
                gg=ModuleGMF(k,8,av,False,1500,module_penalty=pen,modules=mods).fit(A,tt,nat,Z,sig,params,warm=gg)
            return gg
        def save_logs():
            (pd.DataFrame(tuning) if tuning else pd.DataFrame(columns=['split','mask','rank','converged','message','masked','finite_predictions','prediction_coverage','rmse'])).to_csv(p/'tuning.csv',index=False)
            pd.DataFrame(splits).to_csv(p/'GMF_mask_diagnostics.csv',index=False)
        def choose(A,sd):
            # Separate random and low masks: no destructive union; each protects two observations when available.
            masks=[(lab,repair_mask(A,mask_values(A,sd+j,j==1),min_train=2)) for j,lab in enumerate(['random','low'])]
            active=[(lab,ma) for lab,ma in masks if ma.any()]
            for lab,ma in masks:splits.append(dict(split=sd,mask=lab,**mask_diagnostics(A,ma)))
            save_logs()
            if not active:raise RuntimeError('No supported inner holdouts; see primary/GMF_mask_diagnostics.csv. More observed cells needed for validated GMF.')
            good=[]
            for k,pen in configs:
                scores=[]
                for lab,ma in active:
                    B=A.copy();B[ma]=np.nan
                    try:
                        gg=model(B,k,pen); diag=mask_diagnostics(A,ma,gg.predict(tt,nat)+tt)
                        tuning.append(dict(split=sd,mask=lab,rank=k,module_penalty=pen,converged=gg.converged,message=gg.message,**diag))
                        if gg.converged and np.isfinite(diag['rmse']):scores.append(diag['rmse'])
                    except (ValueError,AssertionError,RuntimeError,np.linalg.LinAlgError,FloatingPointError) as ex:
                        tuning.append(dict(split=sd,mask=lab,rank=k,module_penalty=pen,converged=False,message=repr(ex),**mask_diagnostics(A,ma)))
                    save_logs()
                if len(scores)==len(active):good.append((float(np.mean(scores)),k,pen))
            if not good:raise RuntimeError('No converged GMF candidate with complete supported holdout predictions; see primary/tuning.csv and GMF_mask_diagnostics.csv. Normalized observed output retained.')
            for _,k,pen in sorted(good):
                try:
                    gg=model(A,k,pen);tuning.append(dict(split=sd,mask='refit',rank=k,module_penalty=pen,converged=gg.converged,message=gg.message));save_logs()
                    if gg.converged and np.isfinite(gg.mean()).all():return gg,k
                except (ValueError,AssertionError,RuntimeError,np.linalg.LinAlgError,FloatingPointError) as ex:
                    tuning.append(dict(split=sd,mask='refit',rank=k,module_penalty=pen,converged=False,message=repr(ex)));save_logs()
            raise RuntimeError('No converged GMF refit; see primary/tuning.csv. Normalized observed output retained.')
        def prediction_choice(A,gg,k,where,sd):
            # Select prediction only; never modify the accepted technical correction.
            # Both predictors are fit without each inner masked value, including technical refinement.
            from routine_joint import refine, _refine_qc, refine_hybrid, refine_guided, refine_fingerprint, refine_pooled
            refine = refine_pooled if joint_update=="pooled" else _refine_qc if joint_update=="legacy-qc" else (refine_hybrid if joint_update=="hybrid" else refine_fingerprint if joint_update=="fingerprint" else refine_guided if joint_update=="help-guided" else refine)
            rr=[];where.mkdir(parents=True,exist_ok=True)
            for j,lab in enumerate(required_masks):
                ma=prediction_mask(A,lab,sd+j)
                if not ma.any():continue
                B=A.copy();B[ma]=np.nan
                try:
                    fg=model(B,k,gg.mp)
                    if not fg.converged:continue
                    masked=y.copy();masked.loc[st,:]=B;d=where/lab;d.mkdir()
                    ag,at,aa=refine(masked,h,learning_m,qc,folds,st,selected,k,Z,mods,sig,fg,T,fit_response,d,seed,natural=nat,params=params)
                    f=mask_diagnostics(A,ma,raw_prediction(fg,tt,nat))
                    a=mask_diagnostics(A,ma,raw_prediction(ag,at[st.to_numpy()],nat))
                    row=dict(mask=lab,fixed_rmse=f['rmse'],joint_rmse=a['rmse'],masked=int(ma.sum()))
                    if repeat_enabled:
                        proxy=repeat_proxy(B,at[st.to_numpy()],m.loc[st]);row['fixed_transport_repeat_scores']=repeat_scores(A,ma,raw_prediction(fg,tt,nat),proxy);row['joint_refit_repeat_scores']=repeat_scores(A,ma,raw_prediction(ag,at[st.to_numpy()],nat),proxy)
                    if regularized_enabled:row['repeat_regularized_scores']=regularized_scores(A,ma,B,tt,nat,Z,sig,params,fg,repeat_groups,proxy)
                    rr.append(row)
                except (ValueError,RuntimeError,AssertionError,np.linalg.LinAlgError,FloatingPointError) as ex:
                    rr.append(dict(mask=lab,error=str(ex)))
            policy=choose_policy(rr,required_masks=required_masks)
            if repeat_enabled:policy.update(choose_blend(rr,policy,required_masks=required_masks))
            if regularized_enabled:policy['repeat_regularized_candidate']=choose_regularized(rr,policy,required_masks)
            pd.DataFrame(rr).to_csv(where/'inner_prediction_selection.csv',index=False)
            (where/'prediction_policy.json').write_text(json.dumps(policy,indent=2,allow_nan=False))
            return policy,rr
        pd.DataFrame({'observed_study_count':np.isfinite(Y).sum(0),'missing_study_count':nat.sum(0)},index=y.columns).to_csv(p/'GMF_protein_support.csv')
        pd.DataFrame({'observed_protein_count':np.isfinite(Y).sum(1)},index=y.index[st]).to_csv(p/'GMF_sample_support.csv')
        for lab in required_masks:
            ma=prediction_mask(Y,lab,seed+10+required_masks.index(lab)); A=Y.copy();A[ma]=np.nan
            splits.append(dict(split='outer',mask=lab,**mask_diagnostics(Y,ma)));save_logs()
            if not ma.any():results.append(dict(mask=lab,model='Selected',winner='Not assessed: no supported holdouts',rmse=np.nan,converged=False,masked=0,finite_predictions=0));continue
            try:
                gg,k=choose(A,seed+30+required_masks.index(lab));diag=mask_diagnostics(Y,ma,gg.predict(tt,nat)+tt)
                results.append(dict(mask=lab,model='Fixed T0',winner=f'Frozen rank {k}',module_penalty=gg.mp,converged=gg.converged,**diag))
                if joint_update!='fixed':
                    from routine_joint import refine, _refine_qc, refine_hybrid, refine_guided, refine_fingerprint, refine_pooled
                    refine = refine_pooled if joint_update=="pooled" else _refine_qc if joint_update=="legacy-qc" else (refine_hybrid if joint_update=="hybrid" else refine_fingerprint if joint_update=="fingerprint" else refine_guided if joint_update=="help-guided" else refine)
                    qdir=p/('outer_'+lab);qdir.mkdir();masked_y=y.copy();masked_y.loc[st,:]=A
                    ag,at,aa=refine(masked_y,h,learning_m,qc,folds,st,selected,k,Z,mods,sig,gg,T,fit_response,qdir,seed,natural=nat,params=params)
                    pred=raw_prediction(ag,at[st.to_numpy()],nat)
                    results.append(dict(mask=lab,model='Adaptive Joint',winner=aa['reason'],module_penalty=ag.mp,converged=ag.converged,**mask_diagnostics(Y,ma,pred)))
                    policy,_=prediction_choice(A,gg,k,qdir/'prediction_selection',seed+70+required_masks.index(lab)*10)
                    deployed=pred if policy['selected']=='joint_refit' else raw_prediction(gg,tt,nat)
                    results.append(dict(mask=lab,model='Selected predictor',winner=policy['selected'],module_penalty=ag.mp if policy['selected']=='joint_refit' else gg.mp,converged=True,**mask_diagnostics(Y,ma,deployed)))
                    if repeat_enabled:
                        w=policy.get('repeat_weight',0.);proxy=repeat_proxy(A,at[st.to_numpy()],m.loc[st]);pp=blend(deployed,proxy,w)
                        results.append(dict(mask=lab,model='HELP-guided repeat predictor',winner=f'{policy["selected"]}; repeat_weight={w}',converged=True,**mask_diagnostics(Y,ma,pp)))
                        if regularized_enabled:
                            rc=policy['repeat_regularized_candidate']; rp=pp; penalty=rc['penalty']
                            if penalty:
                                try:
                                    rg=fit_regularized(A,tt,nat,Z,sig,params,gg,repeat_groups,penalty)
                                    if not rg.converged or not np.isfinite(rg.mean()).all():raise RuntimeError('Regularized fit not converged')
                                    rp=blend(raw_prediction(rg,tt,nat),proxy,rc['weight'])
                                except (ValueError,RuntimeError,AssertionError,np.linalg.LinAlgError,FloatingPointError):penalty=0.;rp=pp
                            results.append(dict(mask=lab,model='Repeat-regularized GMF',winner=str(rc),repeat_penalty=penalty,converged=True,**mask_diagnostics(Y,ma,rp)))
            except RuntimeError as ex:
                results.append(dict(mask=lab,model='Selected',winner='Not assessed: '+str(ex),rmse=np.nan,converged=False,masked=int(ma.sum()),finite_predictions=0))
        pd.DataFrame(results).to_csv(p/'heldout.csv',index=False)
        try:
            g,chosen=choose(Y,seed+50);save_logs()
        except RuntimeError as ex:
            gmf_error=str(ex); warnings.append('Requested GMF not completed; only normalization outputs released. '+gmf_error); mode='normalization-only'
        if g is not None:
            fixed_g=g;fixed_t=t.copy();regularized_g=None;prediction_policy={'selected':'fixed_transport','reason':'Fixed technical path'};t.to_csv(p/'fixed_T0_offsets.csv');norm.to_csv(p/'fixed_T0_normalized.csv')
            if joint_update!='fixed':
                from routine_joint import refine, _refine_qc, refine_hybrid, refine_guided, refine_fingerprint, refine_pooled
                refine = refine_pooled if joint_update=="pooled" else _refine_qc if joint_update=="legacy-qc" else (refine_hybrid if joint_update=="hybrid" else refine_fingerprint if joint_update=="fingerprint" else refine_guided if joint_update=="help-guided" else refine)
                prediction_policy,final_prediction_rows=prediction_choice(Y,g,chosen,p/'prediction_selection',seed+90)
                if repeat_enabled:
                    gate=outer_blend_gate(results,required_masks=required_masks);prediction_policy['repeat_outer_gate']=gate;prediction_policy['repeat_proposed_weight']=prediction_policy.get('repeat_weight',0.)
                    if not gate['passed']:prediction_policy['repeat_weight']=0.;warnings.append('Repeat-assisted predictor withheld: required outer masks did not support noninferiority. Original GMF predictor retained.')
                if anchored_prediction and prediction_policy['selected']=='joint_refit':
                    rr=[]
                    for lab in required_masks:
                        a=[r for r in results if r.get('mask')==lab and r.get('model')=='Fixed T0'];b=[r for r in results if r.get('mask')==lab and r.get('model')=='Adaptive Joint']
                        if len(a)==len(b)==1:rr.append(dict(mask=lab,fixed_rmse=a[0]['rmse'],joint_rmse=b[0]['rmse']))
                    gate=choose_policy(rr,required_masks=required_masks);prediction_policy['joint_outer_gate']=gate
                    if gate['selected']!='joint_refit':prediction_policy.update(selected='fixed_transport',repeat_weight=0.,reason='Joint predictor withheld by required outer masks; fixed predictor retained')
                if regularized_enabled:
                    rc=choose_regularized(final_prediction_rows,prediction_policy,required_masks);rgate=regularized_gate(results,required_masks)
                    prediction_policy['repeat_regularized_candidate']=rc;prediction_policy['repeat_regularized_gate']=rgate;prediction_policy['repeat_regularized_applied']=False
                    if rgate['passed'] and rc['penalty']:
                        try:
                            candidate=fit_regularized(Y,tt,nat,Z,sig,params,g,repeat_groups,rc['penalty'])
                            if not candidate.converged or not np.isfinite(candidate.mean()).all():raise RuntimeError('Final regularized fit not converged')
                            regularized_g=candidate;prediction_policy['repeat_regularized_applied']=True
                            warnings.append('Repeat-score regularization selected for optional prediction; technical offsets unaffected.')
                        except (ValueError,RuntimeError,AssertionError,np.linalg.LinAlgError,FloatingPointError) as ex:
                            prediction_policy['repeat_regularized_failure']=str(ex)
                g,T,update_audit=refine(y,h,learning_m,qc,folds,st,selected,chosen,Z,mods,sig,g,T,fit_response,p,seed,natural=nat,params=params)
                t=pd.DataFrame(T,index=y.index,columns=y.columns);norm=y-t;tt=t.loc[st].to_numpy()
                t.to_csv(p/'technical_offsets.csv');norm.to_csv(p/'normalized_observed.csv')
                if update_audit['accepted']:
                    flags['correction_withheld']=flag;flags.to_csv(p/'technical_support_flags.csv')
                warnings.append('Study-informed joint candidate: '+str(update_audit['reason'])+'. Study transfer gate uses nested material folds when supported; external biological validation remains required. See joint_update_audit.json.')
            else:warnings.append('Fixed technical offsets explicitly requested.')
            if regularized_enabled:
                prediction_policy['effective_predictor']='repeat_regularized_fixed_transport' if regularized_g is not None else prediction_policy['selected']
                prediction_policy['effective_repeat_weight']=float(prediction_policy['repeat_regularized_candidate']['weight'] if regularized_g is not None else prediction_policy.get('repeat_weight',0.))
                if regularized_g is not None:
                    pd.DataFrame(regularized_g.U,index=y.index[st]).to_csv(p/'prediction_latent_scores.csv')
                    pd.DataFrame(regularized_g.V,index=y.columns).to_csv(p/'prediction_latent_loadings.csv')
            (p/'prediction_policy.json').write_text(json.dumps(prediction_policy,indent=2,allow_nan=False))
            (t-fixed_t).to_csv(p/'accepted_T0_increment.csv')
            if any(not np.isfinite(r['rmse']) for r in results):warnings.append('One or more outer holdout evaluations not assessable; see heldout.csv; no independent prediction accuracy claim for those splits.')
            pd.DataFrame(g.U,index=y.index[st]).to_csv(p/'latent_scores.csv');pd.DataFrame(g.V,index=y.columns).to_csv(p/'latent_loadings.csv');pd.DataFrame(g.gamma@trans.T,index=y.index[st],columns=ft.columns).to_csv(p/'feature_coefficients.csv');pd.DataFrame(g.trace,columns=['objective','median_sigma','detection_shift','latent_rms','feature_rms']).to_csv(p/'joint_trace.csv',index=False)
            if mode=='joint-imputation':
                if (np.isfinite(Y).sum(0)<3).any() or (np.isfinite(Y).sum(1)<3).any():warnings.append('Proteins or runs with fewer than three study observations are withheld from imputation; see GMF support tables.')
                support=connected_support(~nat)&((~nat).sum(0)>=3)[None,:]&((~nat).sum(1)>=3)[:,None]
                pred=normalized_prediction(prediction_policy,fixed_g,fixed_t.loc[st].to_numpy(),g,tt,nat);w=prediction_policy.get('repeat_weight',0.)
                if regularized_g is not None:pred=raw_prediction(regularized_g,fixed_t.loc[st].to_numpy(),nat)-tt;w=prediction_policy['repeat_regularized_candidate']['weight']
                proxy=repeat_proxy(Y,tt,m.loc[st]);blended=nat&support&np.isfinite(proxy)&np.isfinite(pred)&(w>0)
                if w>0:pred=blend(pred+tt,proxy,w)-tt
                prediction_policy['material_gmf_applied']=False # retired optional anchored prediction; no-anchor hierarchy unchanged
                (p/'prediction_policy.json').write_text(json.dumps(prediction_policy,indent=2,allow_nan=False))
                imp=np.where(nat,np.where(support,pred,np.nan),Y-tt);pd.DataFrame(imp,index=y.index[st],columns=y.columns).to_csv(p/'study_imputed.csv');pg,pt=(g,tt) if prediction_policy['selected']=='joint_refit' else (fixed_g,fixed_t.loc[st].to_numpy())
                if regularized_g is not None:pg,pt=regularized_g,fixed_t.loc[st].to_numpy()
                # GMF conditional SD does not quantify uncertainty of the blend.
                pd.DataFrame(pg.conditional_sd(pt,nat),index=y.index[st],columns=y.columns).where(nat&support&~blended).to_csv(p/'conditional_measurement_sd.csv');pd.DataFrame(blended,index=y.index[st],columns=y.columns).to_csv(p/'repeat_blended_imputation_mask.csv');pd.DataFrame(np.zeros_like(blended),index=y.index[st],columns=y.columns).to_csv(p/'material_gmf_imputation_mask.csv')
                blocked=int((nat&~support&(~nat).any(0)[None,:]&(~nat).any(1)[:,None]).sum())
                if blocked:warnings.append(f'{blocked} missing cells between disconnected observation blocks left unfilled; latent transfer not identifiable.')
            try:
                rawgmf=ModuleGMF(chosen,8,g.av,False,1500,module_penalty=g.mp,modules=mods).fit(Y,np.zeros_like(tt),nat,Z,sig,params)
                if not rawgmf.converged or not np.isfinite(rawgmf.mean()).all():rawgmf=None
            except (ValueError,RuntimeError,np.linalg.LinAlgError,FloatingPointError,AssertionError) as ex:
                warnings.append('Raw GMF comparison unavailable: '+str(ex))
            if rawgmf is None:warnings.append('Raw GMF diagnostic omitted; comparison fit did not converge.')
            warnings.append(det_audit['used']+' GMF. Outer heldout.csv reruns study-dependent adaptive correction on masked study inputs; artificial masks are not native-missing truth. Native missing abundance accuracy not established.')
            pd.DataFrame({'residual_sigma_log2':g.sigma,'module':mods},index=y.columns).to_csv(p/'feature_profile.csv',index_label='protein_id')
    # Experimental QC-only replacement. The Study GMF and predictor are already fixed;
    # neither their observations nor their disease labels enter this QC decision.
    qc_plate_audit={'attempted':False,'accepted':False,'reason':'opt-in not requested'}
    if c.get('routine_qc_plate_guard',False) or c.get('routine_independent_qc_policy',False):
        from anchored_qc_plate_guard import qc_only_guard
        baseline=fit_response(y,h,m,qc,selected)[0]
        if c.get('routine_independent_qc_policy',False):
            from independent_qc_policy import independent_qc_policy
            guarded,qc_plate_audit,qc_rows=independent_qc_policy(y,h,m,qc,selected,baseline,t.to_numpy(),fit_response)
            pd.DataFrame(qc_rows,columns=['fold','material_id','scope','model','sse','n','rmse','heldout_runs','supported_runs']).to_csv(p/'QC_independent_policy_crossfit.csv',index=False)
        else:
            guarded,qc_plate_audit,qc_rows=qc_only_guard(y,h,m,qc,selected,baseline,t.to_numpy(),fit_response)
            pd.DataFrame(qc_rows,columns=['fold','model','sse','n','rmse']).to_csv(p/'QC_plate_guard_crossfit.csv',index=False)
        if qc_plate_audit['accepted']:
            t=pd.DataFrame(guarded,index=y.index,columns=y.columns);norm=y-t
            flags.loc[qc,'correction_withheld']=~np.any(np.abs(guarded[qc])>1e-12,axis=1)
            flags.to_csv(p/'technical_support_flags.csv');norm.to_csv(p/'normalized_observed.csv');t.to_csv(p/'technical_offsets.csv')
            if g is not None:(t-fixed_t).to_csv(p/'accepted_T0_increment.csv')
            warnings.append('QC-only post-calibration passed its internal fully-held-out cross-plate screen. Study offsets and predictor unchanged; no independent patient transfer claim.')
    (p/'QC_plate_guard_audit.json').write_text(json.dumps(qc_plate_audit,indent=2,allow_nan=False))
    rows=[]
    for name,off in [('Raw',t*0),*([('Fixed T0',fixed_t)] if g is not None else []),('PACS',t)]:
        for mat,scope,e in pair_rows(y-off,m):rows.append(dict(model=name,material_id=mat,scope=scope,rmse=e))
    e=pd.DataFrame(rows,columns=['model','material_id','scope','rmse']);e.to_csv(p/'independent_technical_evaluation.csv',index=False)
    sm=e.pivot(index=['material_id','scope'],columns='model',values='rmse').dropna().groupby(level='scope').mean() if len(e) else pd.DataFrame(columns=['Raw','PACS']);sm.to_csv(out/'independent_technical_summary.csv',index_label='scope')
    required=['within','cross'] if m.loc[m.role.eq('evaluation'),'plate'].nunique()>1 else ['within']
    comparator='Fixed T0' if g is not None else 'Raw'
    tech_gate=None
    if len(e):
        a=e.pivot(index=['material_id','scope'],columns='model',values='rmse').dropna()
        if set(required)<=set(a.index.get_level_values('scope')):
            tech_gate=bool((a.PACS<=1.05*a[comparator]+1e-10).all() and (a.PACS.mean()<.99*a[comparator].mean()))
    audit=dict(selected=selected if g is None else selected+f' / {"HELP fingerprint response" if update_audit.get("help_fingerprint",{}).get("accepted") else "HELP-guided repeat latent" if update_audit.get("help_guided_repeat",{}).get("accepted") else "hybrid repeated-material transfer + latent" if update_audit.get("hybrid_repeat",{}).get("accepted") else "repeat-only technical latent" if update_audit.get("repeat_latent",{}).get("accepted") else "repeated-material transfer" if update_audit.get("study_transfer",{}).get("accepted") else "QC-supported joint mixture" if update_audit.get("accepted_study_increment_rms_log2",0)>1e-6 else ("QC residual" if update_audit["accepted"] else "fixed-T0")} {det_audit["used"]} GMF rank {chosen}',base=selected,converged=None if g is None else bool(g.converged),gmf_executed=g is not None,technical_update=update_audit,qc_plate_guard=qc_plate_audit,qc_crossfit_pair_audit=qc_pair_audit,scope='QC calibration and nested repeated-Study-material transfer when supported; external validation required',variance_research=None,module_penalty=None if g is None else float(g.mp),adaptive_variance=None if g is None else bool(g.av),detection=det_audit);(p/'audit.json').write_text(json.dumps(audit,indent=2));
    # Independent evaluation plots only where truly separate evaluation materials provided.
    plot_diagnostics(y,h,m,{'Raw':t*0,**({'Fixed T0':fixed_t} if g is not None else {}),'PACS':t},g,rawgmf,p)
    from matched_technical_plots import write as matched_technical_review
    matched_technical_review(y,h,m,{'Raw':t*0,**({'Fixed T0':fixed_t} if g is not None else {}),'PACS':t},p,g,rawgmf)
    from release_diagnostics import write as release_review
    review=release_review(y,h,m,{'Raw':t*0,**({'Fixed T0':fixed_t} if g is not None else {}),'PACS':t},p,results if g is not None else [],tech_gate,det_audit)
    from study_material_diagnostics import write as material_review
    repeat_offsets={"Raw":t*0,**({"Fixed T0":fixed_t} if g is not None else {}),"PACS":t}
    if (p/"legacy_qc_selected_offsets.csv").exists():repeat_offsets["1.9 QC-selected"]=read_indexed(p/"legacy_qc_selected_offsets.csv").loc[y.index,y.columns]
    review["study_material_repeatability"]=material_review(y,m,repeat_offsets,p)
    review["study_transfer"]=update_audit.get("study_transfer",{"attempted":False});review["repeat_latent"]=update_audit.get("repeat_latent",{"attempted":False})
    review["help_guided_repeat"]=update_audit.get("help_guided_repeat",{"attempted":False})
    review["hybrid_repeat"]=update_audit.get("hybrid_repeat",{"attempted":False})
    (p/"scientific_release_review.json").write_text(json.dumps(review,indent=2,allow_nan=False))
    integrity=verify(y,m,p);manifest=dict(software_version='2.6.6rc1',version='PACS 2.3 HELP fingerprint Research Candidate' if joint_update=='fingerprint' else 'PACS 2.2 HELP-guided Research Candidate' if joint_update=='help-guided' else 'PACS 2.1 Hybrid Research Candidate' if joint_update=='hybrid' else 'PACS 2.0 Repeat-Anchored RC' ,profile='routine-qc',mode=mode,requested_mode=requested_mode,completion_status='partial' if gmf_error else 'complete',gmf_error=gmf_error,detection_mode='not used' if g is None else det_audit['used'],data='synthetic software fixture' if fixture else 'user-provided; provenance unverified',status='research use; no clinical validation',scientific_release_status='NOT VALIDATED: independent biological ground truth and real-cohort release review required',scientific_review=review,primary_audit=audit,integrity=integrity,independent_technical_gate=tech_gate,warnings=warnings,study_support_flags={'correction_withheld':int(flags.loc[st,'correction_withheld'].sum())},seed=seed)
    manifest['reporting']=export_report(y,h,m,c,out,manifest);(out/'release_manifest.json').write_text(json.dumps(manifest,indent=2));return manifest
