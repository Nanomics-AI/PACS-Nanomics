"""Run installed Anchored implementation and unmodified 2.0 source on identical input.
For research validation only. No dataset is automatically certified for production.
"""
from __future__ import annotations
import argparse, hashlib, json, os, shutil, subprocess, sys, warnings
from pathlib import Path
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
os.environ['MPLBACKEND']='Agg'
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
APP=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(APP/'core'))
from matched_technical_plots import write as matched_plots, raw_projection, same_sample_residual
from qc_crossfit_pair_audit import sufficient_pairs
from calibration import mask_values
from sparse_validation import repair_mask
from unified_gmf import block_mask

NEW_ONLY={'routine_rank_candidates','routine_prediction_validation','routine_qc_plate_guard','routine_repeat_regularization','routine_independent_qc_policy'}

def read_matrix(p):
    # Preserve string IDs and original NaN positions.
    x=pd.read_csv(p,dtype=str,keep_default_na=False);x=x.set_index(x.columns[0]);x.index=x.index.astype(str);x.columns=x.columns.astype(str)
    if not x.index.is_unique or not x.columns.is_unique:raise ValueError(f'Duplicate matrix IDs: {p}')
    z=x.replace({'':np.nan,'NaN':np.nan,'nan':np.nan,'NA':np.nan}).astype(float)
    if np.isinf(z.to_numpy()).any():raise ValueError(f'Infinite intensity: {p}')
    return z

def same_axes(a,b):
    if not a.index.equals(b.index) or not a.columns.equals(b.columns):raise ValueError('Matrix run/protein axes mismatch; refusing unmatched comparison')

def read_meta(p):
    x=pd.read_csv(p,dtype=str,keep_default_na=False);x=x.set_index(x.columns[0]);return x

def clone_input(src,dst,legacy=False,mask=None):
    # External files are not copied silently: all relative settings retain their
    # original resolution; absolute references are explicitly recorded.
    dst.mkdir(parents=True,exist_ok=False)
    s=json.loads((src/'input_settings.json').read_text(encoding='utf-8-sig'))
    removed={k:s.pop(k) for k in list(s) if k in NEW_ONLY}
    for key,default in [('protein_file','protein.csv'),('help_file','help.csv'),('metadata_file','metadata.csv'),('feature_file',None),('modules_file',None),('detection_design',None)]:
        if key in s or default is not None:
            v=s.get(key,default)
            if v is None:raise ValueError('Comparison to 2.0 requires HELP + QC, not a compatibility profile')
            f=(src/v).resolve()
            if not f.is_file():raise FileNotFoundError(f)
            s[key]=str(f)
    if mask is not None:
        if s.get('detection_mode','mar')!='mar':raise ValueError('External artificial-mask benchmark requires MAR: calibrated MNAR needs a separate mask-aware evaluation design')
        s['protein_file']=str((dst/'masked_protein.csv').resolve());mask.T.to_csv(s['protein_file']);s['protein_scale']='log2';s['protein_orientation']='protein-by-run'
    (dst/'input_settings.json').write_text(json.dumps(s,indent=2),encoding='utf-8')
    (dst/'comparison_policy.json').write_text(json.dumps({'version_specific_settings_removed':removed,'reason':'Common original 2.0 and current default settings; defaults differ by software version.'},indent=2),encoding='utf-8')

def run_cli(cli,inp,out,mode,policy,log,fixture=False):
    cmd=[sys.executable,str(cli),'--input',str(inp),'--output',str(out),'--profile','routine-qc','--mode',mode,'--routine-joint-update',policy]
    if fixture:cmd+=['--self-test-fixture']
    with log.open('w',encoding='utf-8') as f:
        p=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT)
    st=json.loads((out/'run_status.json').read_text()) if (out/'run_status.json').exists() else {}
    if p.returncode!=0 or st.get('status')!='complete':raise RuntimeError(f'Pipeline did not complete: {log} (exit={p.returncode}, status={st.get("status")})')
    return st

def metrics(y,meta,matrices):
    rows=[];detail=[]
    for role in ('calibration','study'):
        for mid,g in meta.loc[meta.role.eq(role)].groupby('material_id',sort=True):
            if len(g)<2:continue
            ix=meta.index.get_indexer(g.index);pp=g.plate.to_numpy();obs=np.isfinite(y.iloc[ix].to_numpy());n=obs.sum(0)
            for name,x in matrices.items():
                a=x.iloc[ix].to_numpy();same=np.isfinite(a)
                if not np.array_equal(obs,same):raise ValueError('Observed support changed')
                total,nt=sufficient_pairs(a);within,nw=0.,0
                for p in np.unique(pp):
                    z,k=sufficient_pairs(a[pp==p]);within+=z;nw+=k
                # Same observed proteins in every candidate. CV linear scale.
                cv=[]
                for j in np.flatnonzero(n>=2):
                    v=a[obs[:,j],j];v=np.exp2(v-v.max());cv.append(100*v.std(ddof=1)/v.mean())
                for scope,s,k in [('all',total,nt),('cross',max(0.,total-within),nt-nw),('within',within,nw)]:
                    if k:detail.append({'role':role,'original_biological_sample':mid,'model':name,'scope':scope,'matched_pair_cells':k,'paired_rmse_log2':np.sqrt(s/k),'median_protein_cv_pct':np.median(cv) if cv else np.nan})
    t=pd.DataFrame(detail)
    for role in ('calibration','study'):
        for name in matrices:
            for scope in ('all','cross','within'):
                a=t[(t.role==role)&(t.model==name)&(t.scope==scope)] if len(t) else t
                rows.append(dict(role=role,model=name,scope=scope,n_original_samples=len(a),matched_pair_cells=int(a.matched_pair_cells.sum()) if len(a) else 0,mean_sample_rmse_log2=a.paired_rmse_log2.mean() if len(a) else np.nan,median_sample_CV_pct=a.median_protein_cv_pct.median() if len(a) else np.nan,status='descriptive matched observed' if len(a) else 'not assessable: no verified repeated biological samples'))
    return pd.DataFrame(rows),t

def compare_outputs(old,new,out):
    out.mkdir(parents=True,exist_ok=False)
    y=read_matrix(new/'Prepared_Inputs/protein.csv');y0=read_matrix(old/'Prepared_Inputs/protein.csv');same_axes(y,y0)
    if not np.array_equal(y.to_numpy(),y0.to_numpy(),equal_nan=True):raise ValueError('Prepared protein values differ')
    h=read_matrix(new/'Prepared_Inputs/help-intensity.csv');h0=read_matrix(old/'Prepared_Inputs/help-intensity.csv');same_axes(h,h0)
    if not np.array_equal(h.to_numpy(),h0.to_numpy(),equal_nan=True):raise ValueError('Prepared HELP values differ')
    m=read_meta(new/'Prepared_Inputs/metadata.csv');m0=read_meta(old/'Prepared_Inputs/metadata.csv')
    if not m.index.equals(y.index) or not m0.index.equals(m.index) or not m[['role','material_id','plate']].equals(m0[['role','material_id','plate']]):raise ValueError('Prepared sample mapping differs')
    matrices={'Raw':y};offsets={'Raw':y*0};# replace NaN offsets with zero (only observed values used)
    offsets['Raw']=pd.DataFrame(0.,index=y.index,columns=y.columns)
    for name,d in [('PACS 2.0',old),('Implementation',new)]:
        a=read_matrix(d/'primary/normalized_observed.csv');t=read_matrix(d/'primary/technical_offsets.csv');same_axes(y,a);same_axes(y,t)
        if not np.isfinite(t.to_numpy()).all() or not np.array_equal(np.isfinite(a.to_numpy()),np.isfinite(y.to_numpy())):raise ValueError('Invalid correction or changed observed support')
        np.testing.assert_allclose((y-t).to_numpy(),a.to_numpy(),atol=1e-9,rtol=0,equal_nan=True)
        matrices[name]=a;offsets[name]=t
    summary,detail=metrics(y,m,matrices);summary.to_csv(out/'normalization_comparison.csv',index=False);detail.to_csv(out/'per_sample_repeatability.csv',index=False)
    matched_plots(y,h,m,offsets,out)
    for label,role in [('QC','calibration'),('Study','study')]:
        ii=np.flatnonzero(m.role.eq(role));
        if not len(ii):continue
        names=list(matrices);fig,axs=plt.subplots(len(names),1,figsize=(max(11,min(24,len(ii)*.2)),3*len(names)),sharex=True,sharey=True,squeeze=False)
        order=ii[np.argsort(m.plate.iloc[ii].to_numpy(),kind='stable')]
        for ax,name in zip(axs[:,0],names):
            a=matrices[name].iloc[order].to_numpy();ax.boxplot([v[np.isfinite(v)] for v in a],showfliers=False);ax.set_title(name,loc='left');ax.set_ylabel('log2 intensity')
        if len(order)<=100:axs[-1,0].set_xticks(range(1,len(order)+1),m.index[order],rotation=90,fontsize=6)
        fig.suptitle(f'{label}: same observed protein entries; ordered by plate');fig.tight_layout();fig.savefig(out/f'{label}_sample_boxplot.png',dpi=150);plt.close(fig)
        keep=y.iloc[order].notna().all(0).to_numpy()
        if keep.sum()>=2 and len(order)>=3:
            z,_=raw_projection([a.iloc[order,keep].to_numpy() for a in matrices.values()]);fig,ax=plt.subplots(1,len(names),figsize=(13,4),sharex=True,sharey=True)
            plate=m.plate.iloc[order].to_numpy()
            for q,n,zz in zip(ax,names,z):
                for pl in sorted(set(plate)):q.scatter(zz[plate==pl,0],zz[plate==pl,1],s=18,label=pl)
                q.set(title=n,xlabel='Raw-reference PC1',ylabel='Raw-reference PC2')
            if len(set(plate))<=16:ax[-1].legend(fontsize=6)
            fig.suptitle(f'{label}: common raw PCA coordinates; {keep.sum()} complete proteins');fig.tight_layout();fig.savefig(out/f'{label}_PCA.png',dpi=150);plt.close(fig)
    # Compare reconstructed latent protein-space matrices, not arbitrary U coordinates.
    latent=[];st=m.index[m.role.eq('study')]
    for d in (old,new):
        u=d/'primary/latent_scores.csv';v=d/'primary/latent_loadings.csv'
        if not u.exists() or not v.exists():break
        u,v=read_matrix(u),read_matrix(v)
        if not u.index.equals(st) or not v.index.equals(y.columns):raise ValueError('Latent axes differ')
        latent.append(u.to_numpy()@v.to_numpy().T)
    if len(latent)==2:
        z,_=raw_projection(latent);fig,ax=plt.subplots(1,2,figsize=(10,4),sharex=True,sharey=True);plate=m.loc[st,'plate'].to_numpy()
        for q,n,zz in zip(ax,['2.0','Implementation'],z):
            for pl in sorted(set(plate)):q.scatter(zz[plate==pl,0],zz[plate==pl,1],s=20,label=pl)
            q.set(title=n,xlabel='2.0-reference PC1',ylabel='2.0-reference PC2')
        fig.suptitle('GMF reconstructed latent abundance, common 2.0 PCA axes');fig.tight_layout();fig.savefig(out/'GMF_latent_comparison.png',dpi=150);plt.close(fig)
        gs=[np.asarray(ix,int) for ix in m.loc[st].groupby('material_id',sort=False).indices.values() if len(ix)>=2];lr=[]
        for name,a in zip(['PACS 2.0','Implementation'],latent):
            r=same_sample_residual(a,gs);lr.append({'model':name,'within_sample_latent_RMS':float(np.sqrt(np.nanmean(r*r))) if np.isfinite(r).any() else None})
        pd.DataFrame(lr).to_csv(out/'latent_repeatability.csv',index=False)
    return y,m

def external_mask(y,m,lab,seed):
    st=m.role.eq('study').to_numpy();a=y.to_numpy()[st];g=[np.asarray(ix,int) for ix in m.loc[st].groupby('material_id',sort=False).indices.values()]
    ma=block_mask(a,g,seed) if lab=='sample-block' else repair_mask(a,mask_values(a,seed,lab=='low'),min_train=3)
    full=np.zeros(y.shape,bool);full[st]=ma
    return full

def benchmark(inp,root,old_cli,mode,policy,masked_seeds=0,fixture=False):
    root.mkdir(parents=True,exist_ok=False);stages=root/'staged_input';clone_input(inp,stages)
    statuses={}
    for name,cli,pol in [('v20',old_cli,'guarded'),('implementation',APP/'run_pacs.py',policy)]:
        statuses[name]=run_cli(cli,stages,root/name,mode,pol,root/f'{name}.log',fixture)
    y,m=compare_outputs(root/'v20',root/'implementation',root/'comparison');rows=[]
    for s in range(masked_seeds):
        for j,lab in enumerate(['random','low','sample-block']):
            seed=90210+100*s+j;ma=external_mask(y,m,lab,seed)
            if not ma.any():raise RuntimeError(f'No evaluable external mask: {lab}')
            d=root/'external_masks'/f'{lab}_{seed}';d.mkdir(parents=True);masked=y.mask(ma);clone_input(inp,d/'input',mask=masked)
            pd.DataFrame(ma,index=y.index,columns=y.columns).to_csv(d/'mask.csv');digest=hashlib.sha256(np.packbits(ma).tobytes()).hexdigest();st=m.role.eq('study').to_numpy();true=y.to_numpy()[st];test=ma[st]
            for name,cli,pol in [('v20',old_cli,'guarded'),('implementation',APP/'run_pacs.py',policy)]:
                run_cli(cli,d/'input',d/name,'joint-imputation',pol,d/f'{name}.log',fixture)
                a=read_matrix(d/name/'primary/study_imputed.csv');t=read_matrix(d/name/'primary/technical_offsets.csv');same_axes(y,t);same_axes(y.loc[st],a)
                pred=a.to_numpy()+t.to_numpy()[st];n=int(test.sum());valid=test&np.isfinite(pred);count=int(valid.sum());rmse=float(np.sqrt(np.mean((pred[test]-true[test])**2))) if count==n else None
                rows.append(dict(seed=seed,mask=lab,model=name,mask_sha256=digest,n_masked=n,n_predicted=count,coverage=count/n,rmse_raw_log2=rmse))
            pd.DataFrame(rows).to_csv(root/'comparison/external_mask_comparison.csv',index=False)
    result={'status':'complete','mode':mode,'new_policy':policy,'pipelines':statuses,'external_mask_seeds':masked_seeds,'scientific_release_approved':False,'scope':'Same-input actual 2.0 and implementation comparison. Observed normalization metrics descriptive; optional external artificial masks compare raw log2 predictions, not native missing truth. No disease labels used for prediction.'}
    (root/'comparison_status.json').write_text(json.dumps(result,indent=2));return result

def main():
    p=argparse.ArgumentParser(description=__doc__);src=p.add_mutually_exclusive_group(required=True);src.add_argument('--input',type=Path);src.add_argument('--repo',type=Path)
    p.add_argument('--baseline',type=Path,required=True,help='Original 2.0 run_pacs.py');p.add_argument('--output',type=Path,required=True);p.add_argument('--dataset',choices=['dyf','suchuang','both'],default='both');p.add_argument('--protein-scale',choices=['linear','log2']);p.add_argument('--help-spike-mode',choices=['fixed']);p.add_argument('--exclude-protein-ids',type=Path);p.add_argument('--metadata-sheet');p.add_argument('--help-sheet');p.add_argument('--mode',choices=['normalization-only','joint-normalization','joint-imputation'],default='joint-imputation');p.add_argument('--new-policy',choices=['guarded','pooled'],default='guarded');p.add_argument('--masked-seeds',type=int,default=0);p.add_argument('--self-test-fixture',action='store_true');a=p.parse_args()
    if a.masked_seeds<0:p.error('--masked-seeds must be nonnegative')
    out=a.output.resolve();source=(a.input or a.repo).resolve();
    if out==source or out in source.parents or source in out.parents:p.error('Output must be separate from input/repository')
    if out.exists():p.error('Output already exists; use a new directory')
    if not a.baseline.is_file():p.error('Original 2.0 run_pacs.py not found')
    out.mkdir(parents=True);state={'status':'running','datasets':{}}
    def save(): (out/'validation_status.json').write_text(json.dumps(state,indent=2),encoding='utf-8')
    save()
    try:
        if a.input:items=[('provided_input',source)]
        else:
            if a.protein_scale is None or a.help_spike_mode is None:raise ValueError('Explicit --protein-scale and --help-spike-mode required for repository preparation')
            items=[]
            configs=([('dyf','QC')] if a.dataset in ('dyf','both') else [])+([('suchuang','QC'),('suchuang','LM-QC')] if a.dataset in ('suchuang','both') else [])
            for ds,ref in configs:
                name=ds+'_'+ref;inp=out/'prepared'/name
                cmd=[sys.executable,str(APP/'tools/prepare_dyf_suchuang.py'),'--repo',str(source),'--dataset',ds,'--qc-reference',ref,'--output',str(inp),'--protein-scale',a.protein_scale,'--help-spike-mode',a.help_spike_mode]
                if a.exclude_protein_ids:cmd+=['--exclude-protein-ids',str(a.exclude_protein_ids.resolve())]
                if a.metadata_sheet:cmd+=['--metadata-sheet',a.metadata_sheet]
                if a.help_sheet:cmd+=['--help-sheet',a.help_sheet]
                subprocess.run(cmd,check=True);items.append((name,inp))
        for name,inp in items:
            state['datasets'][name]=benchmark(inp,out/name,a.baseline.resolve(),a.mode,a.new_policy,a.masked_seeds,a.self_test_fixture);save()
        state['status']='complete';save();print('VALIDATION COMPLETE — scientific release not certified')
    except Exception as e:
        state.update(status='failed',error=str(e));save();raise
if __name__=='__main__':main()
