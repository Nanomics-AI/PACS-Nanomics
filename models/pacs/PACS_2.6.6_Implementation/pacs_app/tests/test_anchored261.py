import sys,unittest,importlib.util
from pathlib import Path
import numpy as np,pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'core'))
from routine import fit_response
from anchored_qc_plate_guard import qc_only_guard

def fixture(seed=123,p=40,signal=True,rep=3):
    r=np.random.default_rng(seed);q=6*rep;n=q+6;plate=np.r_[np.repeat(np.arange(6),rep),np.arange(6)].astype(str)
    idx=[f'r{i}' for i in range(n)];qc=np.arange(n)<q
    m=pd.DataFrame(dict(role=np.where(qc,'calibration','study'),plate=plate,material_id=['pooled']*q+[f's{i}' for i in range(6)],spike_log2=0.,biological_group='not used'),index=idx)
    h=pd.DataFrame(r.normal(20,.001,(n,12)),index=idx);base=r.normal(15,1,p);effect=np.array([-2.,-1.,0.,.2,1.,2.])[plate.astype(int),None]*r.uniform(.8,1.2,p)
    Y=base[None,:]+(effect if signal else 0)+r.normal(0,.01,(n,p));y=pd.DataFrame(Y,index=idx);zero=np.zeros_like(Y)
    return y,h,m,qc,zero

class Tests(unittest.TestCase):
    def test_positive_qc_only(self):
        y,h,m,q,b=fixture();out,a,rows=qc_only_guard(y,h,m,q,'No correction',b,b,fit_response)
        self.assertTrue(a['accepted'],a);self.assertGreater(np.abs(out[q]).sum(),0);np.testing.assert_array_equal(out[~q],b[~q]);self.assertEqual(len(rows),9)
    def test_null_rejected(self):
        y,h,m,q,b=fixture(signal=False);out,a,_=qc_only_guard(y,h,m,q,'No correction',b,b,fit_response);self.assertFalse(a['accepted']);np.testing.assert_array_equal(out,b)
    def test_one_qc_per_plate_rejected(self):
        y,h,m,q,b=fixture(rep=1);out,a,_=qc_only_guard(y,h,m,q,'No correction',b,b,fit_response);self.assertFalse(a['accepted']);np.testing.assert_array_equal(out,b)
    def test_distinct_qc_materials_not_pooled(self):
        y,h,m,q,b=fixture();m.loc[m.index[:9],'material_id']='LM-QC';out,a,_=qc_only_guard(y,h,m,q,'No correction',b,b,fit_response);self.assertFalse(a['accepted']);np.testing.assert_array_equal(out,b)
    def test_refined_qc_not_overwritten(self):
        y,h,m,q,b=fixture();o=b.copy();o[q]=.2;out,a,_=qc_only_guard(y,h,m,q,'No correction',b,o,fit_response);self.assertFalse(a['accepted']);np.testing.assert_array_equal(out,o)
    def test_study_labels_and_intensities_ignored(self):
        y,h,m,q,b=fixture();o,a,_=qc_only_guard(y,h,m,q,'No correction',b,b,fit_response);y.loc[~q]*=300;m['biological_group']='changed';v,c,_=qc_only_guard(y,h,m,q,'No correction',b,b,fit_response);np.testing.assert_array_equal(o,v);self.assertEqual(a,c)
if __name__=='__main__':unittest.main()
