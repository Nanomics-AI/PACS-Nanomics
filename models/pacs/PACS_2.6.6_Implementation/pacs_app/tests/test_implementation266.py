import sys,tempfile,unittest,json
from pathlib import Path
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'core'),str(ROOT/'tools')]
from test_study_transfer import fixture
from routine import fit_response
from study_transfer import transfer
from validate_deployment import metrics,external_mask,clone_input
class Tests(unittest.TestCase):
    def test_pooling_retains_truth_positive_and_null(self):
        with tempfile.TemporaryDirectory() as t:
            for case in ('transfer','null'):
                y,h,m,B,T=fixture(kind=case);q=m.role.eq('calibration').to_numpy();s=~q;base,_=fit_response(y,h,m,q,'HELP + plate')
                old,a=transfer(y,h,m,q,s,'HELP + plate',base,fit_response,183,Path(t)/case/'old')
                new,b=transfer(y,h,m,q,s,'HELP + plate',base,fit_response,183,Path(t)/case/'new',pooled=True)
                self.assertEqual(a['accepted'],b['accepted']);np.testing.assert_allclose(new,old,atol=1e-12,rtol=0);np.testing.assert_array_equal(new[q],base[q])
    def test_pooled_fold_isolation(self):
        y,h,m,_,_=fixture();q=m.role.eq('calibration').to_numpy();s=~q;base,_=fit_response(y,h,m,q,'HELP + plate')
        with tempfile.TemporaryDirectory() as t:
            t=Path(t);transfer(y,h,m,q,s,'HELP + plate',base,fit_response,183,t/'a',pooled=True);f=json.loads((t/'a/study_transfer_folds.json').read_text())[0];ix=m.index[m.material_id.isin(f['heldout_materials'])];y.loc[ix]+=np.arange(len(ix))[:,None]*4.
            transfer(y,h,m,q,s,'HELP + plate',base,fit_response,183,t/'b',pooled=True);a,b=[pd.read_csv(t/p/'study_transfer_crossfit_offsets.csv',index_col=0).loc[ix] for p in ('a','b')];np.testing.assert_allclose(a,b,rtol=0,atol=1e-12)
    def test_no_fake_study_cv(self):
        m=pd.DataFrame({'role':['calibration']*3+['study']*2,'material_id':['Q']*3+['A','B'],'plate':['1','2','3','1','2']},index=list('abcde'));y=pd.DataFrame(np.arange(15).reshape(5,3),index=m.index)
        a,b=metrics(y,m,{'Raw':y});self.assertTrue(a.loc[a.role.eq('study'),'mean_sample_rmse_log2'].isna().all());self.assertEqual(a.loc[a.role.eq('calibration')&a.scope.eq('all'),'matched_pair_cells'].iloc[0],9)
    def test_external_mask_qc_untouched_and_blocks(self):
        y,h,m,_,_=fixture();ma=external_mask(y,m,'sample-block',120);self.assertTrue(ma.any());self.assertFalse(ma[m.role.eq('calibration')].any())
        for _,g in m.loc[m.role.eq('study')].groupby('material_id'):
            ix=m.index.get_indexer(g.index);obs=np.isfinite(y.iloc[ix].to_numpy());self.assertFalse((ma[ix].any(0)&(obs&~ma[ix]).any(0)).any())
    def test_clone_preserves_original(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);s=p/'source';s.mkdir();c={'protein_scale':'linear','help_scale':'linear','routine_rank_candidates':[2]}
            (s/'input_settings.json').write_text(json.dumps(c));
            for f in ['protein.csv','help.csv','metadata.csv']:(s/f).write_text('sample_id,foo\nx,1\n')
            clone_input(s,p/'target');a=json.loads((p/'target/input_settings.json').read_text());self.assertNotIn('routine_rank_candidates',a);self.assertEqual(json.loads((s/'input_settings.json').read_text()),c)
if __name__=='__main__':unittest.main()
