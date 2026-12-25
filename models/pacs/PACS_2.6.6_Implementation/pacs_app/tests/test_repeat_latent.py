"""Synthetic repeat-only technical latent validation; no real study truth claimed."""
import sys,tempfile,json,unittest
from pathlib import Path
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'core'))
from repeat_latent import repeat_latent
from test_study_transfer import fixture

def latent_fixture(kind='latent',seed=823):
    y,h,m,B,T=fixture(seed=seed,kind='null',p=120);rng=np.random.default_rng(seed+81);st=m.role.eq('study').to_numpy();n,p=y.shape
    tech=np.zeros((n,p));load=rng.normal(0,.25,(3,p));load[:,:40]=0.
    if kind=='latent':
        for _,g in m.loc[st].groupby('material_id'):
            ix=m.index.get_indexer(g.index)
            if len(ix)<2:continue
            u=rng.normal(0,1,(len(ix),3));u-=u.mean(0);tech[ix]=u@load
    raw=B+tech+rng.normal(0,.06,(n,p));raw[~np.isfinite(y.to_numpy())]=np.nan;y.iloc[:,:]=raw
    return y,h,m,B,tech

def run(kind,folder):
    y,h,m,B,T=latent_fixture(kind);base=np.zeros_like(T);st=m.role.eq('study').to_numpy();out,a=repeat_latent(y,m,base,base,{},folder,183);raw=y.to_numpy();ok=np.isfinite(raw)&st[:,None];r=lambda v:float(np.sqrt(np.mean(v[ok]**2)));return dict(case=kind,accepted=a['accepted'],raw_rmse=r(raw-B),normalized_rmse=r(raw-out-B),audit=a),(y,h,m,B,T,out)

class Tests(unittest.TestCase):
    def test_latent(self):
        with tempfile.TemporaryDirectory() as d:
            r,(_,_,m,_,_,o)=run('latent',Path(d));print(r);self.assertTrue(r['accepted']);self.assertLess(r['normalized_rmse'],r['raw_rmse']);self.assertLess(r['audit']['observed_material_mean_change_max_log2'],1e-9);single=m.material_id.map(m.material_id.value_counts()).eq(1);self.assertTrue((o[single]==0).all())
    def test_null(self):
        with tempfile.TemporaryDirectory() as d:
            r,_=run('null',Path(d));print(r);self.assertFalse(r['accepted']);self.assertEqual(r['raw_rmse'],r['normalized_rmse'])
    def test_protein_fold_isolation(self):
        with tempfile.TemporaryDirectory() as d:
            d=Path(d);r,(y,h,m,B,T,o)=run('latent',d/'a');g=json.loads((d/'a'/'repeat_latent_folds.json').read_text())[0]['heldout_materials'][0];ix=m.index[m.material_id.eq(g)];p=y.columns[0];y.loc[ix,p]+=np.arange(len(ix))*10;repeat_latent(y,m,np.zeros_like(T),np.zeros_like(T),{},d/'b',183);a=pd.read_csv(d/'a'/'repeat_latent_crossfit_offsets.csv',index_col=0);b=pd.read_csv(d/'b'/'repeat_latent_crossfit_offsets.csv',index_col=0);np.testing.assert_allclose(a.loc[ix,p],b.loc[ix,p],rtol=0,atol=1e-10)
if __name__=='__main__':unittest.main(verbosity=2)
