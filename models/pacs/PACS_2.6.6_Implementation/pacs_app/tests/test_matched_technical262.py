import unittest,sys,tempfile
from pathlib import Path
from types import SimpleNamespace
import numpy as np,pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'core'))
from matched_technical_plots import same_sample_residual,raw_projection,pair_summary,write
class Tests(unittest.TestCase):
    def test_matched_residuals_preserve_observation_mask_and_sample_mean(self):
        a=np.array([[1.,3.,np.nan],[3.,np.nan,9.],[10.,11.,12.],[12.,13.,14.]])
        z=same_sample_residual(a,[np.array([0,1]),np.array([2,3])]);self.assertTrue(np.isnan(z[0,1]));self.assertTrue(np.isnan(z[1,2]));np.testing.assert_allclose(z[:,0],[-1,1,-1,1]);np.testing.assert_allclose(z[2:,1:],np.array([[-1,-1],[1,1]]))
    def test_common_PCA_not_independent_alignment(self):
        a=np.array([[1.,0.,2.],[2.,1.,0.],[0.,2.,3.],[2.,3.,0.]])
        z,en=raw_projection([a,a,a*.5]);np.testing.assert_array_equal(z[0],z[1]);np.testing.assert_allclose(z[2]-z[2].mean(0),.5*(z[0]-z[0].mean(0)),atol=1e-12);self.assertAlmostEqual(en[0],en[2])
    def test_pair_metrics_match_manual_same_cell_support(self):
        a=np.array([[1.,2.,np.nan],[3.,4.,1.],[5.,6.,7.]])
        g=[np.array([0,1])];z=pair_summary([a,a*.5],g,np.array(['1','2','3']),np.isfinite(a));self.assertEqual(z[0][1],2);np.testing.assert_allclose(z[0][2],[2,1])
        b=a.copy();b[0,0]=np.nan
        with self.assertRaises(ValueError):pair_summary([a,b],g,np.array(['1','2','3']),np.isfinite(a))
    def test_singleton_and_distinct_QC_plot(self):
        rng=np.random.default_rng(183);y=pd.DataFrame(rng.normal(15,1,(8,4)));m=pd.DataFrame(dict(role=['calibration']*4+['study']*4,material_id=['q','q','lm','lm','s1','s2','s3','s4'],plate=['1','2']*4));h=pd.DataFrame(rng.normal(20,1,(8,3)));t=pd.DataFrame(np.zeros_like(y));
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);write(y,h,m,{'Raw':t,'PACS':t},p);self.assertTrue((p/'QC_technical_repeat_PCA.png').exists());self.assertFalse((p/'Study_technical_repeat_PCA.png').exists());a=pd.read_csv(p/'matched_technical_metrics.csv');self.assertEqual(set(a.scope),{'QC'});self.assertEqual(a.query('metric=="same_sample_pair_RMSE_all"').n.tolist(),[2,2])
    def test_latent_coordinates_and_technical_RMS(self):
        rng=np.random.default_rng(183);y=pd.DataFrame(rng.normal(15,1,(8,4)));m=pd.DataFrame(dict(role=['calibration']*2+['study']*6,material_id=['q','q','s1','s1','s2','s2','s3','s3'],plate=['1','2']*4));h=pd.DataFrame(rng.normal(20,1,(8,3)));t=pd.DataFrame(np.zeros_like(y));raw=SimpleNamespace(U=rng.normal(size=(6,2)),V=rng.normal(size=(4,2)),converged=True);new=SimpleNamespace(U=.5*raw.U,V=raw.V,converged=True)
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);write(y,h,m,{'Raw':t,'PACS':t},p,new,raw);a=pd.read_csv(p/'matched_technical_metrics.csv');v=a.query('metric=="within_sample_latent_RMS"').value.to_numpy();self.assertAlmostEqual(v[1],.5*v[0]);self.assertTrue((p/'GMF_technical_repeat_PCA.png').exists())
if __name__=='__main__':unittest.main()

class TestSufficientStatistics(unittest.TestCase):
    def test_all_cross_within_against_explicit_pairs(self):
        rng=np.random.default_rng(83);a=rng.normal(25,2,(32,61));a[rng.random(a.shape)<.2]=np.nan;b=a-rng.normal(0,.1,a.shape);p=np.repeat(['1','2','3','4'],8);g=[np.arange(32)];ok=np.isfinite(a)
        res={scope:(n,v) for scope,n,v in pair_summary([a,b],g,p,ok)};i,j=np.triu_indices(len(a),1)
        for scope,sel in [('all',np.ones(len(i),bool)),('cross',p[i]!=p[j]),('within',p[i]==p[j])]:
            k,l=i[sel],j[sel];o=ok[k]&ok[l];self.assertEqual(res[scope][0],o.sum());np.testing.assert_allclose(res[scope][1],[np.sqrt(np.mean((x[k]-x[l])[o]**2)) for x in [a,b]],rtol=1e-13,atol=1e-13)
