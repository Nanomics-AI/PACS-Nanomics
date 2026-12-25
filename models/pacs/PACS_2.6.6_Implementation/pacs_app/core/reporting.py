"""Customer reporting: measured/estimated provenance is explicit; no model refitting."""
from pathlib import Path
import json, html, shutil, base64, math
import numpy as np
import pandas as pd
import xlsxwriter
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.pagesizes import A4
from PIL import Image as PILImage

NAVY='#17384B'; TEAL='#007F80'; GRAY='#95A7B3'; GOLD='#D49A49'
from io_safe import read_indexed as read
def cv(a):
    # Scaling by a protein-wise maximum avoids overflow; CV is unchanged by scaling.
    z=np.exp2(a-a.max(axis=0));return (100*z.std(ddof=1)/z.mean()).where(z.count()>=3)
def export_report(y,h,m,c,out,manifest):
    out=Path(out);p=out/'primary';q=out/'Quantification';qc=out/'Quality_Control';ai=out/'AI_Ready_Data';fig=out/'Figures';audit=out/'Model_Audit'
    for d in (q,qc,ai,fig,audit):d.mkdir(exist_ok=True)
    mode=manifest.get('mode','joint-imputation');st=m.role.eq('study');ids=y.index[st];raw=y.loc[ids];normall=read(p/'normalized_observed.csv');norm=normall.loc[ids];off=read(p/'technical_offsets.csv').loc[ids];enabled=mode=='joint-imputation'
    final=read(p/'study_imputed.csv') if enabled else norm.copy();observed=raw.notna();filled=~observed & final.notna();status=pd.DataFrame(np.where(observed,0,np.where(filled,1,2 if enabled else 3)),index=ids,columns=y.columns)
    assert norm.isna().equals(raw.isna()) and np.allclose(final.to_numpy()[observed.to_numpy()],norm.to_numpy()[observed.to_numpy()],rtol=0,atol=1e-10)
    assert (not enabled and not filled.any().any()) or enabled
    n,pn=raw.shape;total=n*pn;missing=int(raw.isna().sum().sum());nf=int(filled.sum().sum());remain=missing-nf
    matrices={'Raw Intensity':raw,'Normalized Intensity':norm,'Imputation Mask':status,'Technical Offsets':off,'HELP Intensity':h.loc[ids]}
    if enabled:
        sd=read(p/'conditional_measurement_sd.csv').where(filled);matrices.update({'Imputed Intensity':final,'Imputation SD':sd})
    for k,v in matrices.items():v.T.to_csv(q/(k.replace(' ','_')+'.csv'),index_label='feature_id')
    y.to_csv(q/'All_Runs_Raw.csv');normall.to_csv(q/'All_Runs_Normalized.csv');h.to_csv(q/'All_Runs_HELP.csv');m.to_csv(q/'All_Run_Metadata.csv')
    # QC only from independent evaluation materials, not across different individuals.
    ev=m[m.role.eq('evaluation')];qc_scope='Independent evaluation' if len(ev) else 'Calibration QC (in-sample; not independent)';ev=ev if len(ev) else m[m.role.eq('calibration')];cr=[];cn=[]
    for mat,g in ev.groupby('material_id'):
        cr.append(cv(y.loc[g.index]).rename(mat));cn.append(cv(normall.loc[g.index]).rename(mat))
    rr=pd.DataFrame(cr,columns=y.columns);nn=pd.DataFrame(cn,columns=y.columns);paired=rr.notna()&nn.notna();rr=rr.where(paired);nn=nn.where(paired)
    pq=pd.DataFrame({'raw_missing_pct':100*raw.isna().mean(),'final_missing_pct':100*final.isna().mean(),'imputed_count':filled.sum(),'raw_QC_CV_pct':rr.median(),'normalized_QC_CV_pct':nn.median(),'matched_QC_materials':paired.sum(),'median_abs_offset_log2':off.abs().median()});pq['QC_scope']=qc_scope;pq['CV_change_percentage_points']=pq.normalized_QC_CV_pct-pq.raw_QC_CV_pct;pq['CV_direction']=np.where(pq.matched_QC_materials==0,'Not assessed',np.where(pq.CV_change_percentage_points<0,'Lower CV',np.where(pq.CV_change_percentage_points>0,'Higher CV','Unchanged')))
    sq=m.loc[ids].copy();sq['raw_median_log2']=raw.median(axis=1);sq['normalized_median_log2']=norm.median(axis=1);sq['raw_missing_pct']=100*raw.isna().mean(axis=1);sq['final_missing_pct']=100*final.isna().mean(axis=1);sq['imputed_count']=filled.sum(axis=1);sq['HELP_coverage_pct']=100*h.loc[ids].notna().mean(axis=1);sq['HELP_median_log2']=h.loc[ids].median(axis=1);sq=sq.join(read(p/'technical_support_flags.csv').loc[ids],rsuffix='_pacs');
    hqc=pd.DataFrame({'study_coverage_pct':100*h.loc[ids].notna().mean(),'study_median_log2':h.loc[ids].median()});hc=[cv(h.loc[g.index]) for _,g in ev.groupby('material_id')];hqc['QC_scope']=qc_scope;hqc['QC_material_median_CV_pct']=pd.DataFrame(hc,columns=h.columns).median();plates=sq.groupby('plate').agg(runs=('role','size'),raw_median_log2=('raw_median_log2','median'),normalized_median_log2=('normalized_median_log2','median'),raw_missing_pct=('raw_missing_pct','mean'),final_missing_pct=('final_missing_pct','mean'),imputed_count=('imputed_count','sum'))
    groupqc=None
    if 'biological_group' in sq:
        groupqc=sq.assign(biological_group=sq.biological_group.fillna('Unknown')).groupby('biological_group').agg(runs=('role','size'),raw_median_log2=('raw_median_log2','median'),normalized_median_log2=('normalized_median_log2','median'),raw_missing_pct=('raw_missing_pct','mean'),final_missing_pct=('final_missing_pct','mean'),imputed_count=('imputed_count','sum'));groupqc.to_csv(qc/'Biological_Group_Summary.csv')
    for name,d in [('Protein_QC',pq),('Sample_QC',sq),('HELP_QC',hqc),('Plate_QC',plates),('QC_CV_Raw_by_material',rr),('QC_CV_Normalized_by_material',nn)]:d.to_csv(qc/(name+'.csv'))
    tech=pd.read_csv(out/'independent_technical_summary.csv',index_col=0,dtype={0:str,"material_id":str,"plate":str,"donor_id":str});cvraw=float(np.nanmedian(rr.to_numpy())) if paired.any().any() else np.nan;cvnorm=float(np.nanmedian(nn.to_numpy())) if paired.any().any() else np.nan
    def fmt(v):return f'{v:.3f}' if isinstance(v,(float,np.floating)) and np.isfinite(v) else ('Not assessed' if isinstance(v,(float,np.floating)) else str(v))
    overview=[('Data source',manifest['data']),('Analysis mode',mode),('Requested mode',manifest.get('requested_mode',mode)),('Completion status',manifest.get('completion_status','complete')),('Scientific release',manifest.get('scientific_release_status','Research only; scientific validation pending')),('Detection mode',manifest.get('detection_mode','legacy calibrated')),('Study runs',n),('All runs',len(y)),('Protein features',pn),('HELP features',h.shape[1]),('Study plates',m.loc[ids,'plate'].nunique()),('Observed measurements',total-missing),('Original missing',missing),('Imputed',nf),('Remaining missing',remain),('Original missing %',100*missing/total),('Final missing %',100*remain/total),('QC median CV raw % ('+qc_scope+')',cvraw),('QC median CV normalized % ('+qc_scope+')',cvnorm),('Independent technical gate',('Not assessed' if manifest['independent_technical_gate'] is None else manifest['independent_technical_gate'])),('Selected model',manifest['primary_audit']['selected']),('Missing-value prediction policy',json.loads((p/'prediction_policy.json').read_text()).get('selected','Not assessed') if (p/'prediction_policy.json').exists() else 'Legacy / not assessed'),('Optimizer converged',str(manifest['primary_audit']['converged']) if mode!='normalization-only' else 'Not run'),('Scale','log2 intensity; technical offset subtracted'),('Mask','0=observed; 1=imputed; 2=unfilled with imputation enabled; 3=missing, imputation disabled'),('Biological ground truth','Not provided; not assessed'),('AI inference','Not fitted' if mode=='normalization-only' else 'Transductive joint fitting; not validated for frozen independent inference')]
    summary=pd.DataFrame(overview,columns=['Metric','Value']);summary.to_csv(out/'Report_Summary.csv',index=False)
    # XLSX runtime uses a standard deployable writer; no proprietary services required.
    book=out/'PACS_Protein_Quantification.xlsx';skipped=[]
    with xlsxwriter.Workbook(str(book),{'constant_memory':True,'strings_to_formulas':False,'strings_to_urls':False}) as wb:
        header=wb.add_format({'bold':True,'bg_color':NAVY,'font_color':'white','text_wrap':True,'valign':'vcenter'});num=wb.add_format({'num_format':'0.0000'});hi=wb.add_format({'num_format':'0.0000','bg_color':'#FBE6BC'});plain=wb.add_format({'text_wrap':True,'valign':'top'});integer=wb.add_format({'num_format':'0'});miss=wb.add_format({'bg_color':'#E8EDF0','num_format':'0'})
        def table(name,d,index=True,mask=None):
            if d.shape[0]+1>1048576 or d.shape[1]+int(index)>16384:skipped.append(name);return
            ws=wb.add_worksheet(name[:31]);ws.freeze_panes(1,int(index));ws.set_row(0,32);ws.set_column(0,0,25);ws.set_column(1,d.shape[1],15);cols=([d.index.name or 'ID'] if index else [])+list(map(str,d.columns));ws.write_row(0,0,cols,header)
            for j,(idx,row) in enumerate(d.iterrows(),1):
                if index:ws.write_string(j,0,str(idx))
                for k,v in enumerate(row,int(index)):
                    if pd.isna(v):continue
                    if isinstance(v,(int,float,np.number,bool,np.bool_)) and np.isfinite(v):ws.write_number(j,k,float(v),hi if mask is not None and mask.iloc[j-1,k-int(index)] else (integer if name=='Imputation Mask' else num))
                    else:ws.write_string(j,k,str(v))
            if len(d):ws.autofilter(0,0,len(d),len(cols)-1)
            if name=='Summary':ws.set_column(0,0,44);ws.set_column(1,1,100,plain);ws.set_default_row(31)
        table('Summary',summary,False);table('Sample Information',m.loc[ids]);meta=read(c['feature-covariates']).loc[y.columns].join(read(c['modules']).loc[y.columns],rsuffix='_module');table('Protein Information',meta)
        for name,d in matrices.items():table(name,d.T,mask=filled.T if name=='Imputed Intensity' else None)
        for name,d in [('Protein QC',pq),('Sample QC',sq),('HELP QC',hqc),('Plate QC',plates),('Technical Evaluation',tech)]:table(name,d)
        if groupqc is not None:table('Group Summary',groupqc)
        table('Export Notes',pd.DataFrame({'Note':['Missing cells are blank, never zero.','Amber fill = imputed in Imputed Intensity.','QC CV on linear intensity within each material, >=3 observed runs. Scope: '+qc_scope,'CV direction is descriptive, not a per-protein correction gate.','All study matrices use protein rows and run columns; AI arrays use run rows.','See CSV and NPZ for matrices exceeding Excel limits.','Feature descriptors are supplied metadata; no invented gene annotations.','Conditional SD is not a calibrated abundance confidence interval.']}),False)
    # Machine-readable arrays retain IDs and avoid pickle; optional Parquet.
    arrays={'normalized':norm.to_numpy(),'observed_mask':observed.to_numpy(),'imputation_mask':status.to_numpy(np.uint8),'run_ids':np.asarray(ids,dtype=str),'protein_ids':np.asarray(y.columns,dtype=str),'technical_offsets':off.to_numpy()}
    if enabled:arrays['imputed']=final.to_numpy();arrays['conditional_measurement_sd']=sd.to_numpy()
    np.savez_compressed(ai/'PACS_Study_Matrices.npz',**arrays);m.loc[ids].to_csv(ai/'Sample_Metadata.csv');parquet=False
    try:
        import pyarrow
        for k in ('normalized','observed_mask','imputation_mask','technical_offsets','imputed','conditional_measurement_sd'):
            if k in arrays:pd.DataFrame(arrays[k],index=ids,columns=y.columns).to_parquet(ai/(k+'.parquet'))
        parquet=True
    except ImportError:pass
    except (OSError,ValueError,TypeError,RuntimeError) as ex:
        for f in ai.glob('*.parquet'):f.unlink()
        manifest['warnings'].append('Optional Parquet export failed: '+str(ex))
    (ai/'README.txt').write_text('Rows = run_ids; columns = protein_ids. Load npz with allow_pickle=False. Masks: 0 observed, 1 imputed, 2 unfilled, 3 disabled. Do not treat imputed values as measured truth. Joint GMF is transductive; fit preprocessing within training splits and validate independent inference. Parquet: '+str(parquet))
    for f in p.glob('*.png'):shutil.copy2(f,fig/f.name)
    for f in p.glob('*.csv'):
        if f.name not in ['normalized_observed.csv','study_imputed.csv','technical_offsets.csv','conditional_measurement_sd.csv']:shutil.copy2(f,audit/f.name)
    shutil.copy2(p/'audit.json',audit/'core_audit.json')
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':150})
    def save(f,name):f.tight_layout();f.savefig(fig/name,dpi=150,bbox_inches='tight');plt.close(f)
    f,ax=plt.subplots(figsize=(8,3));ax.barh(['Original','Final'],[total-missing]*2,color=TEAL,label='Observed');ax.barh(['Original','Final'],[0,nf],left=[total-missing]*2,color=GOLD,label='Imputed');ax.barh(['Original','Final'],[missing,remain],left=[total-missing,total-missing+nf],color=GRAY,label='Missing');ax.set_xlabel('Study matrix cells');ax.legend(ncol=3,loc='upper center',bbox_to_anchor=(.5,1.22),frameon=False);save(f,'missingness_summary.png')
    f,ax=plt.subplots(figsize=(8,4));d=plates;ix=np.arange(len(d));ax.bar(ix-.18,d.raw_median_log2,.36,color=GRAY,label='Raw');ax.bar(ix+.18,d.normalized_median_log2,.36,color=TEAL,label='Normalized');ax.set_xticks(ix,d.index,rotation=45);ax.set_ylabel('Median of sample medians (log2)');ax.set_xlabel('Study plate');ax.legend(frameon=False);save(f,'plate_medians.png')
    f,ax=plt.subplots(figsize=(7,4));v=pq.dropna(subset=['raw_QC_CV_pct','normalized_QC_CV_pct']);ax.scatter(v.raw_QC_CV_pct,v.normalized_QC_CV_pct,s=15,alpha=.6,color=TEAL);mx=max(1,v[['raw_QC_CV_pct','normalized_QC_CV_pct']].max().max()) if len(v) else 1;ax.plot([0,mx],[0,mx],'--',color=GRAY);ax.set(xlabel='Raw median within-material CV (%)',ylabel='Normalized median within-material CV (%)',title='Protein-level precision (descriptive)');save(f,'protein_QC_CV.png')
    f,ax=plt.subplots(figsize=(9,4));a=status.to_numpy().T;# cap raster display for large datasets, no metric subsampling
    i=np.linspace(0,a.shape[0]-1,min(500,a.shape[0]),dtype=int);j=np.linspace(0,a.shape[1]-1,min(300,a.shape[1]),dtype=int);from matplotlib.colors import ListedColormap;im=ax.imshow(a[np.ix_(i,j)],aspect='auto',interpolation='nearest',cmap=ListedColormap([TEAL,GOLD,GRAY,'#d5dce0']),vmin=0,vmax=3);ax.set(xlabel='Study runs (display subset if large)',ylabel='Proteins (display subset if large)',title='Measurement provenance');cb=f.colorbar(im,ax=ax,ticks=[0,1,2,3]);cb.ax.set_yticklabels(['Observed','Imputed','Unfilled','Disabled']);save(f,'imputation_mask.png')
    f,ax=plt.subplots(figsize=(8,4));a=h.loc[ids];ax.plot(np.arange(n),a.median(axis=1),'.-',color=TEAL,label='HELP median');ax2=ax.twinx();ax2.plot(np.arange(n),100*a.notna().mean(axis=1),'o',ms=3,color=GOLD,label='Coverage');ax.set(xlabel='Study run (input order)',ylabel='HELP median log2');ax2.set_ylabel('HELP coverage %');ax2.set_ylim(0,105);save(f,'HELP_QC.png')
    med=raw.median()
    if med.nunique()>1:
        f,ax=plt.subplots(figsize=(7,4));bins=pd.qcut(med,4,duplicates='drop');g=pd.DataFrame({'bin':bins,'raw':raw.isna().mean(),'final':final.isna().mean()}).groupby('bin',observed=True).mean();g.plot.bar(ax=ax,color=[GRAY,TEAL]);ax.set(ylabel='Missing fraction',xlabel='Observed protein median abundance quartile');ax.tick_params(axis='x',rotation=15);save(f,'abundance_missingness.png')
    if groupqc is not None:
        f,axs=plt.subplots(1,2,figsize=(9,4));groupqc[['raw_median_log2','normalized_median_log2']].plot.bar(ax=axs[0],color=[GRAY,TEAL]);axs[0].set(ylabel='Median log2 intensity',xlabel='Biological group');groupqc[['raw_missing_pct','final_missing_pct']].plot.bar(ax=axs[1],color=[GRAY,TEAL]);axs[1].set(ylabel='Missing %',xlabel='Biological group');save(f,'biological_group_summary.png')
    if len(tech) and tech.select_dtypes(include='number').notna().any().any():
        f,ax=plt.subplots(figsize=(8,4));tech[[k for k in ['Raw','SourceRobust','TargetAdaptive','PACS'] if k in tech]].plot.bar(ax=ax,color=[GRAY,'#7291a8','#9acccc',TEAL][:len(tech.columns)]);ax.set(ylabel='Mean same-material RMSE (log2)',xlabel='Independent evaluation scope');ax.tick_params(axis='x',rotation=0);save(f,'technical_evaluation.png')
    f,ax=plt.subplots(figsize=(7,4));ax.hist(off.abs().to_numpy().ravel(),bins=30,color=TEAL);ax.set(xlabel='Absolute technical correction (log2)',ylabel='Sample-protein cells');save(f,'technical_offsets.png')
    if enabled and sd.notna().any().any():
        f,ax=plt.subplots(figsize=(7,4));ax.hist(sd.to_numpy()[np.isfinite(sd.to_numpy())],bins=30,color=GOLD);ax.set(xlabel='Conditional measurement SD (log2)',ylabel='Imputed cells with finite SD');save(f,'imputation_uncertainty.png')
    # Clear separation of evidence and unknowns. HTML is self-contained.
    warning=list(manifest['warnings'])+(['Excel omitted oversized sheets: '+', '.join(skipped)] if skipped else [])+(['Parquet unavailable; portable NPZ and CSV exported instead.'] if not parquet else [])
    sections=[('Study intensity','sample_intensity.png','Original observed matrix and accepted technical corrections; HELP median is not a protein abundance reference.'),('Plate summaries','plate_medians.png','Descriptive study medians; different patient composition can explain differences.'),('QC plate intensity','QC_plate_intensity.png',qc_scope+'; one repeated material, not all study donors.'),('QC PCA','QC_PCA.png',qc_scope+'; shared PCA basis, raw feature median fill, one repeated material.'),('Study PCA','study_PCA.png','Biological group labels where supplied. Group separation is not proof of biological recovery.'),('QC CV','QC_CV.png',qc_scope+'; within-material linear-scale CV; no across-patient CV optimization.'),('Protein precision','protein_QC_CV.png',qc_scope+'; lower CV is not sufficient proof of accuracy. No per-protein acceptance gate.'),('HELP QC','HELP_QC.png','Study HELP median and observed coverage.'),('Missingness','missingness_summary.png','Observed, estimated and remaining missing are separate.'),('Missingness provenance','imputation_mask.png','Color codes distinguish observed, imputed, unsupported and disabled.'),('Abundance-dependent missingness','abundance_missingness.png','Quartiles defined by observed medians; all-missing proteins excluded from quartiles.'),('Latent structure','GMF_latent.png','Actual matched GMF latent reconstruction; common raw-reference PCA axes when both fits converge. Diagnostic, not biological truth.'),('Convergence','convergence.png','Selected GMF penalized objective; not an accuracy guarantee.'),('Independent technical correction','technical_evaluation.png','Same-material paired error on independent evaluation materials.'),('Technical offset distribution','technical_offsets.png','Magnitude of the estimated correction; not a per-cell confidence score.'),('Biological group summaries','biological_group_summary.png','Descriptive group comparisons; no ground-truth biological fidelity inference.'),('Imputation uncertainty','imputation_uncertainty.png','Conditional measurement SD; not a calibrated abundance confidence interval.')]
    sections.extend([('QC matched medians','QC_matched_medians.png','Matched observed medians and actually removed offsets; HELP deviation has a separate QC-reference scale.'),('Study matched medians','Study_matched_medians.png','Do not equate across-patient median alignment with technical accuracy.'),('QC within-sample boxplots','QC_within_sample_boxplot.png','Centered within each confirmed QC material; not pooled across different reference materials.'),('Study within-sample boxplots','Study_within_sample_boxplot.png','Same original biological sample, observed paired support; no imputed values.'),('QC technical repeat PCA','QC_technical_repeat_PCA.png','Observed within-material contrasts; fixed raw axes; missing contrasts are zero only for display.'),('Study technical repeat PCA','Study_technical_repeat_PCA.png','Within-original-sample contrasts; fixed raw axes; missing contrasts are zero only for display.'),('GMF technical repeat PCA','GMF_technical_repeat_PCA.png','Matched raw and selected GMF reconstruction contrasts; a latent diagnostic, not proof of technical or biological truth.')])
    esc=lambda x:html.escape(str(x));rows=''.join(f'<tr><td>{esc(k)}</td><td>{esc(fmt(v))}</td></tr>' for k,v in overview);trows=tech.to_html(float_format=lambda x:f'{x:.4f}');held=pd.read_csv(p/'heldout.csv') if (p/'heldout.csv').exists() else pd.DataFrame();selected=held[held.model.isin(['Selected','Fixed T0','Adaptive Joint','Selected predictor']) & held['mask'].ne('full')] if len(held) else held
    hs='<h2>Held-out observed prediction</h2>'+ (selected.to_html(index=False) if len(selected) else '<p>Not run.</p>')+'<p>Artificially masked observed values are not natural missing ground truth.</p>'
    body=''.join(f'<section><h2>{esc(t)}</h2><p>{esc(cap)}</p><img alt="{esc(t)}" src="data:image/png;base64,{base64.b64encode((fig/fn).read_bytes()).decode()}"></section>' for t,fn,cap in sections if (fig/fn).exists());warnings='<ul>'+''.join('<li>'+esc(w)+'</li>' for w in warning)+'</ul>';intro='Research release; no clinical validation. Biological truth and off-target recovery are not assessed without independent known contrasts. Conditional measurement estimates are not measured values.'
    (out/'PACS_Analysis_Report.html').write_text(f'<!doctype html><html lang="en"><meta charset="utf-8"><title>PACS Data Quality Report</title><style>body{{font:16px system-ui;color:{NAVY};max-width:1050px;margin:36px auto;padding:0 24px}}h1{{font-size:36px}}h2{{color:{TEAL};margin-top:32px}}table{{border-collapse:collapse;width:100%;font-size:14px}}td,th{{padding:9px;border-bottom:1px solid #dbe4e9;text-align:left}}th{{background:#edf4f5}}img{{max-width:100%;height:auto}}section{{margin:30px 0}}.note{{background:#f5f3eb;padding:16px}}</style><p>NANOMICS BIOTECH / PACS</p><h1>Data Quality &amp; Normalization Report</h1><p class="note">{esc(intro)}</p><h2>Project overview</h2><table>{rows}</table><h2>Independent material evaluation</h2>{trows}<p>Matched same-material comparisons. Gate is technical noninferiority, not biological validation.</p>{hs}<h2>Warnings and limitations</h2>{warnings}{body}</html>',encoding='utf-8')
    styles=getSampleStyleSheet();styles['Heading1'].textColor=colors.HexColor(NAVY);styles['Heading2'].textColor=colors.HexColor(TEAL);doc=SimpleDocTemplate(str(out/'PACS_Analysis_Report.pdf'),pagesize=A4,rightMargin=40,leftMargin=40,topMargin=40,bottomMargin=42);story=[Paragraph('NANOMICS BIOTECH / PACS',styles['Normal']),Spacer(1,12),Paragraph('Data Quality &amp; Normalization Report',styles['Title']),Paragraph(esc(intro),styles['Normal']),Spacer(1,12),Paragraph('Project overview',styles['Heading2'])]
    def pdf_table(data,widths):
        t=Table([[Paragraph(esc(fmt(v)),styles['BodyText']) for v in row] for row in data],colWidths=widths,repeatRows=1);t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#E4F0F0')),('VALIGN',(0,0),(-1,-1),'TOP'),('LINEBELOW',(0,0),(-1,-1),.25,colors.HexColor('#D9E2E7')),('LEFTPADDING',(0,0),(-1,-1),7)]));return t
    story.append(pdf_table([['Metric','Value']]+[[k,v] for k,v in overview],[220,295]));story.extend([PageBreak(),Paragraph('Independent material evaluation',styles['Heading1']),pdf_table([['Scope']+list(tech.columns)]+[[str(i)]+list(r) for i,r in tech.iterrows()],[90]+[425/len(tech.columns)]*len(tech.columns)),Paragraph('Technical gate is not a biological guarantee.',styles['Normal']),Paragraph('Held-out observed prediction',styles['Heading2'])]);
    if len(selected):story.append(pdf_table([['Mask','Model','RMSE','Converged']]+selected[['mask','model','rmse','converged']].values.tolist(),[100,150,130,135]))
    else:story.append(Paragraph('Not run.',styles['Normal']))
    story.append(Paragraph('Warnings and interpretation',styles['Heading2']))
    for w in warning:story.append(Paragraph(esc(w),styles['BodyText']))
    story.append(Paragraph(esc(overview[-3][1]),styles['BodyText']))
    for t,fn,cap in sections:
        if not (fig/fn).exists():continue
        story.extend([PageBreak(),Paragraph(esc(t),styles['Heading1']),Paragraph(esc(cap),styles['BodyText']),Spacer(1,14)]);iw,ih=PILImage.open(fig/fn).size;scale=min(515/iw,625/ih);story.append(Image(str(fig/fn),width=iw*scale,height=ih*scale))
    def foot(canvas,doc):canvas.setFont('Helvetica',8);canvas.setFillColor(colors.HexColor(NAVY));canvas.drawString(40,22,'PACS | Research use | '+mode);canvas.drawRightString(A4[0]-40,22,str(doc.page))
    doc.build(story,onFirstPage=foot,onLaterPages=foot)
    return {'workbook':book.name,'html':'PACS_Analysis_Report.html','pdf':'PACS_Analysis_Report.pdf','observed':total-missing,'imputed':nf,'remaining_missing':remain,'parquet_exported':parquet,'excel_skipped_sheets':skipped,'warnings':warning}
