import json,subprocess,sys,tempfile
from pathlib import Path
import pandas as pd,numpy as np
ROOT=Path(__file__).resolve().parents[1]
with tempfile.TemporaryDirectory() as tmp:
 p=Path(tmp);out=p/'out';pd.DataFrame({'sample_id':['001','QC1','OTHER'],'group':['sample','QC','Internal-QC'],'Plate':['A','A','A'],'condition':['HC','','']}).to_csv(p/'meta.csv',index=False)
 pd.DataFrame({'Protein.Group':['P1','P2'],'C:/a/001.raw':[10,0],'D:\\QC1.raw':[20,30],'OTHER':[40,50]}).to_csv(p/'pg.tsv',sep='\t',index=False)
 pd.DataFrame({'Sample':['001.raw','QC1.raw','QC1.raw'],'Peptide_Key':['H1','H1','H2'],'Accurate_AUC':[100,200,1],'Peak_Detection_QC_Flag':['PASS']*3,'Peak_Scan_Points':[9,8,5],'N_Common_Transitions':[2,2,2]}).to_csv(p/'help.csv',index=False)
 (p/'map.json').write_text(json.dumps({'sample':{'role':'study'},'QC':{'role':'calibration','material_id':'SYNTHETIC_POOL'},'Internal-QC':{'role':'exclude'}}))
 cmd=[sys.executable,str(ROOT/'tools/prepare_repository_data.py'),'--protein',str(p/'pg.tsv'),'--help-report',str(p/'help.csv'),'--metadata',str(p/'meta.csv'),'--role-map',str(p/'map.json'),'--output',str(out),'--protein-scale','linear','--help-spike-mode','fixed'];subprocess.run(cmd,check=True)
 a=pd.read_csv(out/'protein.csv',index_col=0);h=pd.read_csv(out/'help.csv',index_col=0);m=pd.read_csv(out/'metadata.csv',dtype=str);assert list(a.columns)==['001','QC1'];assert pd.isna(a.loc['P2','001']);assert list(h.index)==['H1'];assert m.loc[1,'material_id']=='SYNTHETIC_POOL'
print('Repository conversion synthetic regression PASS')
