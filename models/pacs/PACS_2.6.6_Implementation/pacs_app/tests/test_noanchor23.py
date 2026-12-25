import unittest,sys
from pathlib import Path
import numpy as np,pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'core'))
from covariate_gmf import design,CovariateGMF
from material_gmf_prediction import outer_gate,choose
class TestNoAnchor(unittest.TestCase):
    def test_confounded(self):
        m=pd.DataFrame({'plate':['A']*6+['B']*6,'group':['HC']*6+['S']*6,'material_id':list(map(str,range(12)))})
        B,T,a=design(m,['plate'],['group']);self.assertFalse(a['technical_identified']);self.assertEqual(T.shape[1],0)
    def test_missing_material_baseline(self):
        m=pd.DataFrame({'material_id':np.repeat(np.arange(6),3)})
        y=15+np.random.default_rng(4).normal(0,.3,(18,12));y[:3,0]=np.nan;y[:,11]=np.nan
        B,T,a=design(m,[],[]);g=CovariateGMF(0).fit(y,B,T);p=g.predict();self.assertTrue(g.converged);self.assertTrue(np.all(p[:3,0]>13));self.assertTrue(np.isnan(p[:,11]).all());self.assertEqual(np.max(np.abs(g.offset)),0.)
    def test_material_predictor_gate(self):
        rows=[]
        for mask in ['random','low']:
            for model,rmse in [('Selected predictor',.50),('HELP-guided repeat predictor',.60),('Material GMF predictor',.54)]:rows.append(dict(mask=mask,model=model,rmse=rmse))
        self.assertFalse(outer_gate(rows)['passed'])
        for r in rows:
            if r['model']=='Material GMF predictor':r['rmse']=.45
        self.assertTrue(outer_gate(rows)['passed'])
    def test_unsupported_protein(self):
        m=pd.DataFrame({'plate':['A']*6+['B']*6,'material_id':list(map(str,range(12)))})
        y=15+np.random.default_rng(1).normal(0,.3,(12,4));y[6:,0]=np.nan
        B,T,a=design(m,['plate'],[]);g=CovariateGMF(0).fit(y,B,T);self.assertFalse(g.identifiable[0]);self.assertTrue((g.offset[:,0]==0).all())
if __name__=='__main__':unittest.main()
