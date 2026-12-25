import sys,unittest
from pathlib import Path
import numpy as np,pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'core'))
from prediction_policy import choose_policy
from repeat_prediction import repeat_proxy,blend,choose_blend,outer_blend_gate
from unified_gmf import block_mask
MASKS=('random','low','sample-block')
class AnchoredPolicy(unittest.TestCase):
    def test_joint_requires_block(self):
        r=[dict(mask=k,fixed_rmse=1.,joint_rmse=.8) for k in MASKS[:2]]
        self.assertEqual(choose_policy(r,required_masks=MASKS)['selected'],'fixed_transport')
        r.append(dict(mask=MASKS[2],fixed_rmse=1.,joint_rmse=1.1))
        self.assertEqual(choose_policy(r,required_masks=MASKS)['selected'],'fixed_transport')
        r[-1]['joint_rmse']=.99
        self.assertEqual(choose_policy(r,required_masks=MASKS)['selected'],'joint_refit')
    def test_blend_requires_all_masks(self):
        r=[dict(mask=k,fixed_transport_repeat_scores={'0.0':1.,'0.5':.8 if k!='sample-block' else 1.}) for k in MASKS]
        p={'selected':'fixed_transport'}
        self.assertEqual(choose_blend(r[:2],p,required_masks=MASKS)['repeat_weight'],0.)
        self.assertEqual(choose_blend(r,p,required_masks=MASKS)['repeat_weight'],.5)
    def test_outer_veto(self):
        rows=[dict(mask=k,model=model,rmse=1. if model=='Selected predictor' else .8) for k in MASKS for model in ['Selected predictor','HELP-guided repeat predictor']]
        self.assertTrue(outer_blend_gate(rows,MASKS)['passed']);rows[-1]['rmse']=1.05
        self.assertFalse(outer_blend_gate(rows,MASKS)['passed'])
    def test_block_no_repeat_proxy_and_labels_ignored(self):
        rng=np.random.default_rng(1);y=rng.normal(size=(18,50));g=[np.arange(i,i+3) for i in range(0,18,3)];m=pd.DataFrame({'material_id':np.repeat(np.arange(6),3),'role':'study','biological_group':np.repeat(['A','B'],9)})
        ma=block_mask(y,g,183);self.assertTrue(ma.any());a=y.copy();a[ma]=np.nan
        p=repeat_proxy(a,np.zeros_like(a),m);self.assertFalse(np.isfinite(p[ma]).any());m['biological_group']='renamed';q=repeat_proxy(a,np.zeros_like(a),m);np.testing.assert_array_equal(p,q)
        pred=np.zeros_like(a);np.testing.assert_array_equal(blend(pred,p,.5)[ma],pred[ma])
    def test_legacy_unchanged(self):
        r=[dict(mask=k,fixed_rmse=1.,joint_rmse=.8) for k in MASKS[:2]]
        self.assertEqual(choose_policy(r)['selected'],'joint_refit')
if __name__=='__main__':unittest.main()
