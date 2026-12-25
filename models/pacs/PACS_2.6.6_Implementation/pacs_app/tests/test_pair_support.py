import unittest,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'core'))
from study_transfer import _metric,_score
class Tests(unittest.TestCase):
    def data(self):return np.array([[1.,2.,np.nan],[2.,3.,4.],[3.,4.,5.]])
    def metric(self,A,B,name='fixed',fold=0,mat='M'):
        return _metric(A,B,np.arange(len(A)),np.array(['1','2','3']),mat,name,fold)
    def test_same_cells(self):
        a=self.data();rows=[]
        for m in ['A','B','C']:rows+=self.metric(a,a,'fixed',mat=m)+self.metric(a,a*.8,'new',mat=m)
        self.assertIsNotNone(_score(rows,'new'))
    def test_different_cells_same_count(self):
        a=self.data();b=a[:,[2,1,0]];rows=[]
        for m in ['A','B','C']:rows+=self.metric(a,a,'fixed',mat=m)+self.metric(b,b*.8,'new',mat=m)
        self.assertIsNone(_score(rows,'new'))
    def test_nonfinite_candidate(self):
        a=self.data();b=a.copy();b[1,0]=np.nan
        with self.assertRaises(ValueError):self.metric(a,b)
    def test_mixed_legacy(self):
        a=self.data();rows=[]
        for m in ['A','B','C']:rows+=self.metric(a,a,'fixed',mat=m)+self.metric(a,a*.8,'new',mat=m)
        for r in rows:
            if r['model']=='new':r.pop('pair_support_sha256')
        self.assertIsNone(_score(rows,'new'))
if __name__=='__main__':unittest.main()
