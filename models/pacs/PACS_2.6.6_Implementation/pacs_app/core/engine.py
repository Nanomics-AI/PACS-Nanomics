"""PACS PACS release candidate, complete research workflow on aligned log2 CSVs."""
import argparse,json
from pathlib import Path
import numpy as np,pandas as pd
from calibration import check_inputs,fit_technical,apply_technical,detection_select,profile_from_qc,mask_values,rmse,LikelihoodGMF
from sparse_validation import connected_support
from target_adaptation import adapt_select
from technical_refinement import response_design,contrast_stats
from feature_covariates import feature_basis
from model_selection import select
from diagnostic_plots import plot_diagnostics
from donor_validation import sentinel_select

def main():
 p=argparse.ArgumentParser(description=__doc__)
 for k in ['protein','help-intensity','metadata','feature-covariates','modules','output','adapt-donors','validation-donors','gate-donors']:p.add_argument('--'+k,required=True)
 for k in ['source-ref','source-missing','target-ref','target-missing','validation-ref','validation-missing']:p.add_argument('--'+k)
 for k in ['source-groups','target-groups','validation-groups']:p.add_argument('--'+k)
 p.add_argument('--detection-mode',choices=['calibrated','mar'],default='calibrated');p.add_argument('--mode',choices=['normalization-only','joint-normalization','joint-imputation'],default='joint-imputation');p.add_argument('--variance-donors',default=None);p.add_argument('--seed',type=int,default=183);a=p.parse_args();from io_safe import read_indexed as read
 y,h,m=check_inputs(read(a.protein),read(a.help_intensity),read(a.metadata));ad,va,ga=[s.split(',') for s in [a.adapt_donors,a.validation_donors,a.gate_donors]];sets=list(map(set,[ad,va,ga]));unused=set(m.loc[m.role.eq('unused'),'material_id']);
 if any(len(s)<5 or not s<=unused for s in sets) or any(sets[i]&sets[j] for i in range(3) for j in range(i)):p.error('Three disjoint donor lists of at least five unused repeated materials are required')
 if any((m.loc[m.material_id.isin(s)].groupby('material_id').size()<2).any() for s in sets):p.error('Donor replicates required')
 if a.variance_donors:
  vid=a.variance_donors.split(',');vs=set(vid)
  if len(vs)<5 or not vs<=unused or any(vs & z for z in sets):p.error('Variance donors must be disjoint unused materials (>=5)')
  if (m.loc[m.material_id.isin(vs)].groupby('material_id').size()<2).any():p.error('Variance donor replicates required')
 if a.mode=='normalization-only':
  from calibration import pair_rows
  base=fit_technical(y,h,m);offs,flags=apply_technical(base,y,h,m);t,bwin,basecv,_=adapt_select(y,h,m,{'SourceRobust':offs['SourceRobust']},ad,va)
  out=Path(a.output);out.mkdir(exist_ok=True,parents=True);flags.to_csv(out/'technical_support_flags.csv');basecv.to_csv(out/'base_donor_validation.csv',index=False)
  (y-t).to_csv(out/'normalized_observed.csv');t.to_csv(out/'technical_offsets.csv');rows_eval=[]
  for name,off in [('Raw',t*0),('SourceRobust',offs['SourceRobust']),('TargetAdaptive',t),('PACS',t)]:
   for mat,scope,e in pair_rows(y-off,m):rows_eval.append(dict(model=name,material_id=mat,scope=scope,rmse=e))
  pd.DataFrame(rows_eval,columns=['model','material_id','scope','rmse']).to_csv(out/'independent_technical_evaluation.csv',index=False)
  plot_diagnostics(y,h,m,{'Raw':t*0,'PACS':t},None,None,out)
  (out/'audit.json').write_text(json.dumps(dict(base=bwin,selected='CalibrationOnly',converged=None,gmf_executed=False,variance_research=None,scope='Calibration-only technical correction; no GMF or missing-value prediction'),indent=2));return
 ft=read(a.feature_covariates);Z,transform=feature_basis(ft,y.columns);mt=read(a.modules)
 if not mt.index.is_unique or set(mt.index)!=set(y.columns) or 'module' not in mt:p.error('Modules require exactly matched protein IDs and module column')
 modules=mt.loc[y.columns,'module'].fillna('unassigned').astype(str).to_numpy()
 def refs(x,d):
  x,d=read(x),read(d)
  if not x.index.is_unique or not d.index.is_unique or not x.columns.is_unique or not d.columns.is_unique or set(x.index)!=set(d.index) or set(x.columns)!=set(d.columns) or set(x.columns)!=set(y.columns):p.error('Detection reference IDs mismatch')
  d=d.loc[x.index,y.columns];assert d.isin([0,1]).all().all();return x.loc[:,y.columns].to_numpy(float),d.to_numpy(bool)
 if a.detection_mode=='mar':
  par=None;target=None;validation=None;det='MAR-only (explicit no-reference mode)';dcv=pd.DataFrame(columns=['fold','model','logloss'])
 else:
  source=refs(a.source_ref,a.source_missing);target=refs(a.target_ref,a.target_missing);validation=refs(a.validation_ref,a.validation_missing);groups=None if not a.source_groups else read(a.source_groups).loc[read(a.source_ref).index,'donor_id'].to_numpy();par,det,dcv=detection_select(*source,groups=groups)
 st=m.role.eq('study');Y=y.loc[st].to_numpy();nat=~np.isfinite(Y)
 base=fit_technical(y,h,m);offs,flags=apply_technical(base,y,h,m);t,bwin,basecv,_=adapt_select(y,h,m,{'SourceRobust':offs['SourceRobust']},ad,va);x,_=response_design(y,h,m,t,ad);stats=contrast_stats(y,m,t,x,ad);sig=.45*profile_from_qc(y,m,t);out=Path(a.output);out.mkdir(exist_ok=True,parents=True);rows=[];tune=[]
 flags.to_csv(out/'technical_support_flags.csv');basecv.to_csv(out/'base_donor_validation.csv',index=False);dcv.to_csv(out/'detection_cv.csv',index=False)
 for mode in ['random','low','full']:
  outer=np.zeros_like(nat) if mode=='full' else mask_values(Y,a.seed+20+(mode=='low'),mode=='low');tr=Y.copy();tr[outer]=np.nan
  fits,win,bwin2,tab=select(y,h,m,t,x,stats,tr,nat,Z,sig,par,target,validation,modules,a.seed+100+(mode=='low'),ad,ga);tune.extend(tab.assign(mask=mode).to_dict('records'))
  for k,(g,o) in fits.items():
   tt=o.loc[st].to_numpy();pr=g.predict(tt,nat);rows.append(dict(mask=mode,model=k,winner=win,rmse=rmse(pr+tt,Y,outer),converged=g.converged))
  if mode=='random':
   # Diagnostic observed-value error bands only; calibrate and evaluate on disjoint samples.
   g,o=fits['Selected'];tt=o.loc[st].to_numpy();err=np.abs(g.predict(tt,nat)+tt-Y);rng=np.random.default_rng(a.seed+333);ids=rng.permutation(len(Y));ca=ids[:len(ids)//2];ev=ids[len(ids)//2:];sc=np.nanmax(np.where(outer,err,np.nan)[ca],axis=1);sc=sc[np.isfinite(sc)];n=len(sc);k=int(np.ceil((n+1)*.9));bound=float(np.sort(sc)[k-1]) if k<=n and n else np.nan;mask=outer[ev];cover=float(np.mean(err[ev][mask]<=bound)) if np.isfinite(bound) and mask.any() else np.nan;pd.DataFrame([dict(n_calibration_samples=n,bound_log2=bound,observed_entry_coverage=cover,scope='randomly masked observed intensities only; transductive diagnostic, not formal conformal coverage or missing biological abundance CI')]).to_csv(out/'observed_prediction_band.csv',index=False)
 g,o=fits['Selected'];tt=o.loc[st].to_numpy();assert g.converged,'Selected fit did not converge; no release';norm=y-o;support=connected_support(~nat);imp=np.where(nat,np.where(support,g.predict(tt,nat),np.nan),Y-tt);assert norm.isna().equals(y.isna()) and np.array_equal(imp[~nat],(Y-tt)[~nat]);norm.to_csv(out/'normalized_observed.csv');o.to_csv(out/'technical_offsets.csv');
 if a.mode=='joint-imputation':
  pd.DataFrame(imp,index=y.index[st],columns=y.columns).to_csv(out/'study_imputed.csv');pd.DataFrame(g.conditional_sd(tt,nat),index=y.index[st],columns=y.columns).where(nat&support).to_csv(out/'conditional_measurement_sd.csv')
 pd.DataFrame(g.U,index=y.index[st]).to_csv(out/'latent_scores.csv');pd.DataFrame(g.V,index=y.columns).to_csv(out/'latent_loadings.csv');pd.DataFrame(g.gamma@transform.T,index=y.index[st],columns=ft.columns).to_csv(out/'feature_coefficients.csv');pd.DataFrame(g.gamma@Z.T,index=y.index[st],columns=y.columns).to_csv(out/'feature_effect.csv');pd.DataFrame({'sigma':g.sigma,'module':modules},index=y.columns).to_csv(out/'feature_profile.csv');pd.DataFrame(g.trace,columns=['objective','median_sigma','detection_shift','latent_rms','feature_rms']).to_csv(out/'joint_trace.csv',index=False);pd.DataFrame(rows).to_csv(out/'heldout.csv',index=False);pd.DataFrame(tune).to_csv(out/'tuning.csv',index=False)
 # Save correction decomposition and independent evaluation diagnostics.
 from calibration import pair_rows
 for name,off in [('SourceRobust',offs['SourceRobust']),('TargetAdaptive',t)]:off.to_csv(out/('baseline_'+name+'_offsets.csv'))
 (o-t).to_csv(out/'technical_refinement_offsets.csv')
 pd.DataFrame(x,index=y.index).to_csv(out/'technical_response_design.csv')
 pd.DataFrame(g.delta,index=[f'joint_axis_{j}' for j in range(g.delta.shape[0])],columns=y.columns).to_csv(out/'joint_technical_coefficients.csv')
 rows_eval=[]
 for name,off in [('Raw',t*0),('SourceRobust',offs['SourceRobust']),('TargetAdaptive',t),('PACS',o)]:
  for mat,scope,e in pair_rows(y-off,m):rows_eval.append(dict(model=name,material_id=mat,scope=scope,rmse=e))
 pd.DataFrame(rows_eval,columns=['model','material_id','scope','rmse']).to_csv(out/'independent_technical_evaluation.csv',index=False)
 # Research-only variance consistency branch, independent repeats and frozen selected offsets.
 variance_audit=None
 if a.variance_donors:
  from variance_separation import estimate_measurement_variance,split_predict
  from variance_constrained_gmf import FloorGMF
  v,df,vc=estimate_measurement_variance(y,o,m,vid,g.params);bio,bsd,frac,usable=split_predict(g,tt,nat,v,df)
  fg=FloorGMF(g.rank,g.fp,True,False,500,module_penalty=g.mp,modules=modules).fit(Y,tt,nat,Z,g.sigma,g.params,warm=g,variance_floor=np.where(usable,v,0.))
  fpred=fg.predict(tt,nat);fbio,fsd,ffrac,fu=split_predict(fg,tt,nat,v,df)
  for name,pred in [('split_abundance_candidate',bio),('floor_measurement_candidate',fpred),('floor_abundance_candidate',fbio)]:
   mat=np.where(nat,pred,Y-tt);assert np.array_equal(mat[~nat],(Y-tt)[~nat]);pd.DataFrame(mat,index=y.index[st],columns=y.columns).to_csv(out/(name+'.csv'))
  pd.DataFrame(np.where(nat,fsd,np.nan),index=y.index[st],columns=y.columns).to_csv(out/'floor_conditional_abundance_sd_research.csv')
  pd.DataFrame({'measurement_variance':v,'repeat_df':df,'supported':usable,'legacy_total_variance':g.sigma**2,'floor_total_variance':fg.sigma**2,'legacy_bio_fraction':frac,'floor_bio_fraction':ffrac,'legacy_inconsistent':v>g.sigma**2+1e-8,'floor_inconsistent':v>fg.sigma**2+1e-8},index=y.columns).to_csv(out/'variance_consistency.csv')
  pd.DataFrame(fg.trace,columns=['objective','median_sigma','detection_shift','latent_rms','feature_rms']).to_csv(out/'floor_trace.csv',index=False)
  variance_audit=dict(variance_fit_converged=bool(vc),floor_fit_converged=bool(fg.converged),scope="research-only; do not replace primary outputs")
 # Candidate disagreement, not probabilistic correction uncertainty.
 sens=np.std(np.stack([v[1].to_numpy() for k,v in fits.items() if k in ['FixedTechnical','CalibrationRefined','AnchoredJoint','FullAdaptive']]),axis=0);pd.DataFrame(sens,index=y.index,columns=y.columns).to_csv(out/'correction_model_sensitivity.csv')
 raw=LikelihoodGMF(4,4,None,np.ones(Y.shape[1])*.45,350).fit(Y,np.zeros_like(tt),nat);plot_diagnostics(y,h,m,{'Raw':t*0,'SourceRobust':offs['SourceRobust'],'TargetAdaptive':t,'PACS':o},g,raw,out)
 audit=dict(detection_model=det,gmf_executed=True,imputation_exported=a.mode=='joint-imputation',variance_research=variance_audit,release='RC1 research candidate, not clinically validated',base=bwin,selected=win,converged=g.converged,module_penalty=g.mp,gradient_check=g.gradcheck,missing_unsupported=int(np.isnan(imp).sum()),observed_unchanged=True,scope='transductive masked observed prediction, independent technical donor gate; no absolute abundance CI',reference_provenance='caller must verify independent detection references',feature_gate='module and rank selected by inner mask, technical update gated by independent target donors');(out/'audit.json').write_text(json.dumps(audit,indent=2));print(json.dumps(audit,indent=2))
if __name__=='__main__':main()
