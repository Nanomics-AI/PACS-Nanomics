import sys,unittest
from pathlib import Path
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'core'),str(ROOT)]
from nested_repeat import nested_repeat
from qc_ridge_validation import qc_ridge_candidate
from gated_technical import _gate
from routine import fit_response
class TestRelease253(unittest.TestCase):
    def test_small_adaptive_latent(self):
        rng=np.random.default_rng(72);p=48;ng=18;n=ng*3;groups=[np.arange(i,i+3) for i in range(0,n,3)];m=pd.DataFrame({'material_id':np.repeat([str(i) for i in range(ng)],3),'plate':np.tile(['1','2','3'],ng),'role':'study'},index=[str(i) for i in range(n)]);B=np.repeat(rng.normal(16,.9,(ng,p)),3,axis=0);a=rng.normal(0,1,(n,2));a=np.vstack([a[g]-a[g].mean(0) for g in groups]);T=a@rng.normal(0,.35,(2,p));Y=B+T+rng.normal(0,.035,(n,p));zero=np.zeros_like(Y);o,audit,_=nested_repeat(Y,groups,m,zero,zero);self.assertTrue(audit['passed']);self.assertEqual(audit['selected'],'nested');self.assertLess(np.mean((Y-o-B)**2),.4*np.mean((Y-B)**2));self.assertTrue(all(c['rank']<8 for c in audit['choices']));self.assertLess(max(np.max(abs(o[g].mean(0))) for g in groups),1e-10)
    def test_qc_scope_and_zero(self):
        rng=np.random.default_rng(31);n=20;p=48;ix=np.arange(15);m=pd.DataFrame({'role':['calibration']*15+['study']*5,'plate':np.resize(['1','2','3'],n),'material_id':['qc']*15+[str(i) for i in range(5)],'spike_log2':0.});h=pd.DataFrame(rng.normal(14,.2,(n,8)),index=m.index);Y=np.broadcast_to(rng.normal(15,1,(1,p)),(n,p)).copy();base=np.zeros_like(Y);base[15:]=.2;o,a,r=qc_ridge_candidate(Y,h,m,[ix],'HELP + plate',base);self.assertFalse(a['accepted']);np.testing.assert_array_equal(o,base)
    def test_bad_gate(self):
        a=[dict(key=str(k),model='raw',n=10,rmse=1.) for k in range(3)]+[dict(key=str(k),model='new',n=10,rmse=.8) for k in range(3)];self.assertTrue(_gate(a,'new')['passed']);a[-1]['rmse']=-.8;self.assertFalse(_gate(a,'new')['passed'])
if __name__=='__main__':unittest.main()
