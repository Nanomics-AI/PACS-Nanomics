"""Synthetic independent evaluation pool and mixed technical/biological effects.
Never use as real calibration or a biological validation claim."""
from pathlib import Path
import numpy as np,pandas as pd,json
rng=np.random.default_rng(1717);root=Path(__file__).resolve().parent/'audit_fixtures'/'mixed_recovery';root.mkdir(exist_ok=True)
nq,ne,ns,p=15,15,54,60;n=nq+ne+ns
x=np.r_[np.tile(np.linspace(-1,1,5),6),np.linspace(-.85,.85,ns)]
plate=np.r_[np.repeat(['P1','P2','P3'],5),np.repeat(['P1','P2','P3'],5),np.tile(['P1','P2','P3'],18)]
kind=np.repeat(['technical_only','biology_only','mixed'],20);beta=np.r_[rng.uniform(1.2,2.3,20),np.zeros(20),rng.uniform(1.2,2.3,20)];mu=22+rng.normal(0,1,p);truth=np.broadcast_to(mu,(n,p)).copy();truth[nq:nq+ne]+=rng.normal(0,.3,p);g=np.where(x[nq+ne:]>=0,'A','B');truth[nq+ne:]+=rng.normal(0,.10,(ns,p));truth[nq+ne:]+= (g=='A')[:,None]*np.r_[np.zeros(20),np.full(20,.8),np.full(20,.8)];tech=x[:,None]*beta;Y=truth+tech+rng.normal(0,.06,(n,p));ids=[f'M{i:03}' for i in range(n)];cols=[f'P{i:03}' for i in range(p)]
pd.DataFrame(Y,index=ids,columns=cols).T.to_csv(root/'protein.csv',index_label='protein_id');pd.DataFrame({'HELP001':24+x},index=ids).T.to_csv(root/'help.csv',index_label='help_id');pd.DataFrame(dict(run_id=ids,role=['qc']*nq+['evaluation']*ne+['study']*ns,material_id=['POOL']*nq+['EVAL']*ne+ids[nq+ne:],plate=plate,biological_group=['']*(nq+ne)+g.tolist())).to_csv(root/'metadata.csv',index=False);(root/'input_settings.json').write_text(json.dumps(dict(protein_scale='log2',help_scale='log2',help_spike_mode='fixed',detection_mode='mar',seed=183)));pd.DataFrame(truth,index=ids,columns=cols).to_csv(root/'known_abundance_truth.csv');pd.DataFrame(tech,index=ids,columns=cols).to_csv(root/'known_technical_truth.csv');pd.DataFrame({'kind':kind},index=cols).to_csv(root/'protein_classes.csv')
