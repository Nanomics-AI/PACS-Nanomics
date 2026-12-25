import unittest,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'core'))
from study_transfer import _score,_passes
class TestGate(unittest.TestCase):
    def rows(self):return [dict(model=model,material_id=f'M{i}',scope='cross',fold=i%3,n=10,rmse=1 if model=='fixed' else .8) for model in ['fixed','new'] for i in range(6)]
    def test_matched(self):self.assertTrue(_passes(_score(self.rows(),'new')))
    def test_order(self):self.assertTrue(_passes(_score(self.rows()[::-1],'new')))
    def test_drop(self):self.assertIsNone(_score(self.rows()[:-1],'new'))
    def test_dup(self):r=self.rows();self.assertIsNone(_score(r+[r[-1]],'new'))
    def test_count(self):r=self.rows();r[-1]['n']=9;self.assertIsNone(_score(r,'new'))
    def test_fold(self):r=self.rows();r[-1]['fold']=7;self.assertIsNone(_score(r,'new'))
    def test_extra(self):r=self.rows();r.append(dict(r[-1],material_id='extra'));self.assertIsNone(_score(r,'new'))
    def test_nan(self):r=self.rows();r[-1]['rmse']=float('nan');self.assertIsNone(_score(r,'new'))
if __name__=='__main__':unittest.main(verbosity=2)
