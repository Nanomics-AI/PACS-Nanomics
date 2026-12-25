"""PredictiveCalibration optional second-stage imputation research module; frozen technical offsets."""
import argparse,json
from pathlib import Path
import numpy as np,pandas as pd
from feature_covariates import feature_basis
from calibration import detection_select,profile_from_qc
from detection_calibration import shift_fit
from predictive_calibration import fit_predictive

def main():
 p=argparse.ArgumentParser(description=__doc__)
 for k in ['protein','offset','metadata','feature-covariates','source-ref','source-missing','target-ref','target-missing','output']:p.add_argument('--'+k,required=True)
 p.add_argument('--seed',type=int,default=185);a=p.parse_args();read=lambda k:pd.read_csv(k,index_col=0,dtype={0:str,"material_id":str,"plate":str,"donor_id":str});y,o,m=map(read,[a.protein,a.offset,a.metadata]);
 if not all(x.index.is_unique and x.columns.is_unique for x in [y,o,m]):p.error('Duplicate IDs')
 if set(y.index)!=set(o.index) or set(y.columns)!=set(o.columns) or set(y.index)!=set(m.index):p.error('Exact aligned sample and protein IDs required')
 o=o.loc[y.index,y.columns].astype(float);y=y.astype(float);m=m.loc[y.index].copy();m['material_id']=m.material_id.astype(str);st=m.role.eq('study');
 if not st.any() or not np.isfinite(o.to_numpy()).all() or np.isinf(y.to_numpy()).any():p.error('Invalid study rows or offsets')
 def refs(x,d):
  x,d=read(x),read(d)
  if not all(z.index.is_unique and z.columns.is_unique for z in [x,d]) or set(x.index)!=set(d.index) or set(x.columns)!=set(y.columns) or set(d.columns)!=set(y.columns):p.error('Detection reference IDs mismatch')
  d=d.loc[x.index,y.columns];
  if not d.isin([0,1]).all().all():p.error('Reference missingness must be binary')
  return x.loc[:,y.columns].to_numpy(float),d.to_numpy(bool)
 par,_,_=detection_select(*refs(a.source_ref,a.source_missing));target=refs(a.target_ref,a.target_missing);par=None if par is None else (par[0],par[1]+shift_fit(par,target),par[2]);Z,transform=feature_basis(read(a.feature_covariates),y.columns);sigma=.45*profile_from_qc(y,m,o);Y=y.loc[st].to_numpy();T=o.loc[st].to_numpy();nat=~np.isfinite(Y)
 g,legacy,cand,var,count,scale=fit_predictive(Y,T,Z,sigma,par,a.seed);out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
 norm=y-o;norm.to_csv(out/'normalized_observed.csv');o.to_csv(out/'technical_offsets.csv');
 for name,pred in [('legacy_matched_imputed',legacy),('crossfit_candidate_imputed',cand)]:
  mat=np.where(nat,pred,Y-T);assert np.array_equal(mat[~nat],(Y-T)[~nat]);pd.DataFrame(mat,index=y.index[st],columns=y.columns).to_csv(out/(name+'.csv'))
 pd.DataFrame({'fit_sd':g.sigma,'predictive_sd':np.sqrt(var),'crossfit_count':count},index=y.columns).to_csv(out/'predictive_scale.csv');pd.DataFrame(g.U,index=y.index[st]).to_csv(out/'latent_scores.csv');pd.DataFrame(g.V,index=y.columns).to_csv(out/'latent_loadings.csv');pd.DataFrame(g.gamma@transform.T,index=y.index[st],columns=read(a.feature_covariates).columns).to_csv(out/'feature_coefficients.csv');assert norm.isna().equals(y.isna());audit={'release':'PredictiveCalibration research candidate only','converged':g.converged,'all_crossfits_converged':True,'observed_unchanged':True,'missing_mask_preserved':True,'pooled_predictive_variance_multiplier':scale,'unsupported_missing':int(np.sum(nat&~np.isfinite(cand))),'detection_model':par is not None,'normalization':'external frozen offsets; no technical coefficient update','scope':'conditional missing noisy measurement, not calibrated true abundance CI'};(out/'audit.json').write_text(json.dumps(audit,indent=2));print(json.dumps(audit,indent=2))
if __name__=='__main__':main()
