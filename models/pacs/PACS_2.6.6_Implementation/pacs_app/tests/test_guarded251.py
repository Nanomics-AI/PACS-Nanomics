import sys, unittest
from pathlib import Path
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'core'),str(ROOT)]
from unified_gmf import make_design,UnifiedGMF,read_inputs
from gated_technical import validated_offsets,_gate
from repeat_prediction import repeat_proxy
from test_repeat_latent import latent_fixture

class Tests(unittest.TestCase):
 def test_label_blind(self):
    y,h,m,B,T=latent_fixture('latent');Y=y.to_numpy();c={'technical_covariates':['plate']};d=make_design(m,h,c);mm=m.copy();mm['biological_group']='arbitrary unrelated label'
    e=make_design(mm,h,c)
    for a,b in zip(d[:3],e[:3]):np.testing.assert_array_equal(a,b)
    z=np.zeros((Y.shape[1],0));n=~np.isfinite(Y);o=np.zeros_like(Y)
    g=UnifiedGMF(2).fit(Y,*d[:5],z,n,frozen_offset=o);gg=UnifiedGMF(2).fit(Y,*e[:5],z,n,frozen_offset=o)
    np.testing.assert_array_equal(g.predict(n),gg.predict(n));np.testing.assert_array_equal(repeat_proxy(Y,o,m),repeat_proxy(Y,o,mm))
 def test_bad_alias(self):
    y,h,m,B,T=latent_fixture('latent')
    with self.assertRaises(ValueError):make_design(m,h,{'technical_covariates':['biological_group']})
 def test_gates(self):
    rows=[dict(key=str(k),model='raw',n=100,rmse=1.) for k in range(3)]+[dict(key=str(k),model='new',n=100,rmse=.8) for k in range(3)]
    self.assertTrue(_gate(rows,'new')['passed']);rows[-1]['n']=99;self.assertFalse(_gate(rows,'new')['passed'])
 def test_repeat_signal(self):
    y,h,m,B,T=latent_fixture('latent');Y=y.to_numpy();g=make_design(m,h,{'technical_covariates':[],'use_help':False});o,a,r=validated_offsets(Y,g[1],g[3],m,g[-1],183)
    print('repeat positive',a['Repeat_latent']);self.assertTrue(a['Repeat_latent']['passed']);st=m.role.eq('study').to_numpy();valid=np.isfinite(Y)&st[:,None];self.assertLess(np.mean((Y-o-B)[valid]**2),np.mean((Y-B)[valid]**2))
    for ix in g[3]:
        ok=np.isfinite(Y[ix]);self.assertLess(np.max(np.abs(np.where(ok,o[ix],0).sum(0))),1e-9)
 def test_null(self):
    y,h,m,B,T=latent_fixture('null');Y=y.to_numpy();g=make_design(m,h,{'technical_covariates':[],'use_help':False});o,a,r=validated_offsets(Y,g[1],g[3],m,g[-1],183)
    print('repeat null',a['Repeat_latent']);self.assertFalse(a['Repeat_latent']['passed']);self.assertEqual(np.max(abs(o)),0.)
 def test_frozen_offset(self):
    y,h,m,B,T=latent_fixture('latent');Y=y.to_numpy();d=make_design(m,h,{'technical_covariates':[],'use_help':False});n=~np.isfinite(Y);o=T.copy();g=UnifiedGMF(2).fit(Y,*d[:5],np.zeros((Y.shape[1],0)),n,frozen_offset=o);self.assertTrue(g.converged);np.testing.assert_array_equal(g.offset,o);self.assertLess(g.gradcheck,1e-4)
if __name__=='__main__':unittest.main()
