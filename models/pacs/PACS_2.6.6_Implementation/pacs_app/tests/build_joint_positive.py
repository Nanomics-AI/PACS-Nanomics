"""Synthetic positive and confounding software fixtures, never use in production."""
from pathlib import Path
import json,numpy as np,pandas as pd
root=Path(__file__).resolve().parent/'audit_fixtures';rng=np.random.default_rng(1612);nq=15;ns=54;p=60;n=nq+ns
x=np.r_[np.tile(np.linspace(-1,1,5),3),np.tile(np.linspace(-.85,.85,27),2)]; mu=22+rng.normal(0,1,p); beta=rng.uniform(1.5,2.5,p); bio=np.broadcast_to(mu,(n,p)).copy();bio[nq:]+=rng.normal(0,.10,(ns,p)); noise=rng.normal(0,.06,(n,p)); Y=bio+x[:,None]*beta+noise; H=24+x[:,None];ids=[f'J{i:03}' for i in range(n)];cols=[f'P{i:03}' for i in range(p)]
for name,confounded in [('joint_positive',False),('joint_confounded',True)]:
    d=root/name;d.mkdir(exist_ok=True);a=Y.copy();group=np.where(np.arange(ns)%2==0,'A','B') if not confounded else np.where(x[nq:]>=0,'A','B');
    if confounded:a[nq:]+=x[nq:,None]*1.4
    pd.DataFrame(a,index=ids,columns=cols).T.to_csv(d/'protein.csv',index_label='protein_id');pd.DataFrame(H,index=ids,columns=['HELP001']).T.to_csv(d/'help.csv',index_label='help_id');pd.DataFrame(dict(run_id=ids,role=['qc']*nq+['study']*ns,material_id=['POOL']*nq+ids[nq:],plate=np.r_[np.repeat(['P1','P2','P3'],5),np.tile(['P1','P2','P3'],18)],biological_group=['']*nq+group.tolist())).to_csv(d/'metadata.csv',index=False);(d/'input_settings.json').write_text(json.dumps(dict(protein_scale='log2',help_scale='log2',help_spike_mode='fixed',detection_mode='mar',seed=183)));pd.DataFrame(bio[nq:] if not confounded else bio[nq:]+x[nq:,None]*1.4,index=ids[nq:],columns=cols).to_csv(d/'known_abundance_truth.csv')
