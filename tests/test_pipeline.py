import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
import h5py
import torch
from PIL import Image
import train
import validate
import test
import external_test
from TCAMIL.Cluster import local_clustering, extract_features
from TCAMIL.utils import splits as make_splits
from TCAMIL.analysis import attention_analysis as attention, crossfold_ot, visualize
from TCAMIL.utils import experiment
from TCAMIL.utils.data import labels, splits, match_coords, sha256
from TCAMIL.models.tcamil import TCAMIL
from TCAMIL.utils.trainer import load_model


def synthetic(root,n,seed=1):
    root=Path(root); root.mkdir(); (root/'morph').mkdir(); (root/'h5').mkdir(); rng=np.random.RandomState(seed); rows=[]
    for i in range(n):
        case=f'case-{i:03d}'; slide=f'slide-{i:03d}'; y=i%2; rows.append((case,slide,y)); d=root/'morph'/slide; d.mkdir()
        N=36; x=rng.randn(N,12).astype(np.float32); x[:18,0]+=4; x[18:,0]-=4
        paths=[f'x{j*256}_y0.png' for j in range(N)]; df=pd.DataFrame(x,columns=[f'Feature_{j+1}' for j in range(12)]); df['File_Path']=paths; df.to_csv(d/'features.csv',index=False)
        with h5py.File(root/'h5'/f'{slide}.h5','w') as f:
            f['features']=rng.randn(N,16).astype(np.float32); f['coords']=np.array([(j*256,0) for j in range(N)])
    pd.DataFrame(rows,columns=['case_id','slide_id','label']).to_csv(root/'labels.csv',index=False)
    local_clustering.main(['--feature_root',str(root/'morph'),'--output_root',str(root/'local'),'--morph_dim','12','--pca_dim','4'])


class TestTCAMIL(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(1)
    def test_config_and_fold_selection(self):
        from unittest.mock import patch
        from TCAMIL import config
        with patch.dict(config.EXPERIMENT, {'all_folds': True, 'fold': 10, 'k': 0}), \
             patch.dict(config.SOURCE, {'feature_dir': 'my_features'}), \
             patch.dict(config.TRAINING, {'n_epochs': 17}):
            args = experiment.parse_args('train', [])
            self.assertTrue(args.all_folds)
            self.assertEqual(args.feature_dir, 'my_features')
            self.assertEqual(args.n_epochs, 17)
            args = experiment.parse_args('train', ['--k', '4', '--n_epochs', '2'])
            self.assertFalse(args.all_folds)
            self.assertEqual(args.k, 4)
            self.assertEqual(args.n_epochs, 2)
        with patch.dict(config.EXPERIMENT, {'all_folds': False, 'k': 3}):
            args = experiment.parse_args('test', [])
            self.assertFalse(args.all_folds)
            self.assertEqual(args.k, 3)
            self.assertTrue(experiment.parse_args('test', ['--all_folds']).all_folds)

    def test_attention_equivalence(self):
        torch.manual_seed(1)
        model=TCAMIL(I=16,num_clusters=3,slide_dropout=.3,patch_fraction=.3).eval()
        x=torch.randn(1,18,16); c=torch.arange(18)[None]%3
        with torch.no_grad():
            a=model(x,c); b,info=model(x,c,return_attn=True)
            torch.testing.assert_close(a,b,rtol=0,atol=0); torch.testing.assert_close(info[0]['patch_weights'].sum(),torch.tensor(1.))
            fused=model._fuse_cluster_embedding(x,c)[0]; cf=[]; intra=[]
            for g in torch.unique(c):
                h=fused[c[0]==g]; w=torch.softmax(model.intra_attn(h)[0],0); intra.append(w); cf.append(model.intra_fc(w.T@h))
            cf=torch.cat(cf); beta=torch.softmax(model.inter_attn(cf)[0],0)
            expected=model.classifier(model.inter_fc(beta.T@cf))
            torch.testing.assert_close(a,expected)
            for j,g in enumerate(torch.unique(c)): torch.testing.assert_close(info[0]['patch_weights'][c[0]==g],(intra[j]*beta[j]).flatten())
    def test_coordinate_and_ot(self):
        xy=np.array([[0,0],[256,0]]); maps={'a':{(0,0):0,(256,0):1},'b':{(0,0):1,(256,0):0}}
        np.testing.assert_array_equal(match_coords(maps,xy,'a',2),[0,1]); np.testing.assert_array_equal(match_coords(maps,xy,'b',2),[1,0])
        with self.assertRaises(ValueError): match_coords(maps,np.array([[1,1]]),'a',2)
        t=crossfold_ot.exact_ot(np.array([.4,.6]),np.array([.5,.5]),np.array([[0.,1.],[1.,0.]])); np.testing.assert_allclose(t.sum(0),[.5,.5]); np.testing.assert_allclose(t.sum(1),[.4,.6])
    def test_encoder_adapter(self):
        class MeanEncoder(torch.nn.Module):
            def forward(self, x):
                return x.mean(dim=(2,3))
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); tiles=root/'tiles'/'slide-001'; tiles.mkdir(parents=True)
            for j in range(2): Image.new('RGB',(16,16),(30+j*80,60,90)).save(tiles/f'x{j*16}_y0.png')
            encoder=root/'toy.ts'; torch.jit.trace(MeanEncoder(),torch.zeros(1,3,16,16)).save(str(encoder))
            common=['--patch_root',str(root/'tiles'),'--encoder',str(encoder),'--feature_dim','3','--image_size','16','--mean','0','0','0','--std','1','1','1','--interpolation','bilinear','--device','cpu']
            extract_features.main(common+['--kind','morphology','--output_root',str(root/'morph')]); extract_features.main(common+['--kind','prediction','--output_root',str(root/'pred')])
            frame=pd.read_csv(root/'morph/slide-001/features.csv')
            with h5py.File(root/'pred/slide-001.h5') as f:
                np.testing.assert_allclose(frame.drop(columns='File_Path').to_numpy(),f['features'][:],atol=1e-6)
                np.testing.assert_array_equal(f['coords'][:],[[0,0],[16,0]])
    def test_end_to_end(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); src=root/'source'; ext=root/'external'; synthetic(src,12); synthetic(ext,4,2)
            make_splits.main(['--label_csv',str(src/'labels.csv'),'--output_dir',str(src/'splits'),'--folds','3'])
            args=['--feature_dir',str(src/'h5'),'--label_csv',str(src/'labels.csv'),'--split_dir',str(src/'splits'),'--cluster_root',str(src/'local'),'--output_dir',str(root/'run'),'--fold','3','--device','cpu','--all_folds','--n_epochs','1','--feature_dim','16','--morph_dim','12','--num_clusters','2','--global_pca_dim','4','--p_landmarks','6']
            train.main(args)
            self.assertFalse((root/'run/fold-0/test_predictions.csv').exists())
            self.assertFalse((root/'run/fold-0/test_metrics.json').exists())
            eval_args=['--feature_dir',str(src/'h5'),'--label_csv',str(src/'labels.csv'),'--split_dir',str(src/'splits'),'--output_dir',str(root/'run'),'--fold','3','--device','cpu','--all_folds']
            validate.main(eval_args)
            test.main(eval_args)
            fold=root/'run/fold-0'; ck=fold/'best_val_auc.pth'; model,meta=load_model(ck,'cpu'); orig=sha256(fold/'alignment/global_cluster_model_train_only.pkl'); self.assertEqual(meta['fold'],0)
            before=pd.read_csv(fold/'test_predictions.csv'); test.main(eval_args); after=pd.read_csv(fold/'test_predictions.csv'); pd.testing.assert_frame_equal(before,after)
            external_test.main(['--feature_dir',str(ext/'h5'),'--label_csv',str(ext/'labels.csv'),'--cluster_root',str(ext/'local'),'--output_dir',str(root/'run'),'--external_output',str(root/'eval'),'--fold','3','--all_folds','--device','cpu'])
            self.assertEqual(orig,sha256(fold/'alignment/global_cluster_model_train_only.pkl'))
            attention.main(['--run_dir',str(root/'run'),'--k','0','--label_csv',str(src/'labels.csv'),'--split_dir',str(src/'splits'),'--feature_dir',str(src/'h5'),'--output_dir',str(root/'attention'),'--device','cpu'])
            att=pd.read_csv(root/'attention/patch_attention.csv'); np.testing.assert_allclose(att.groupby('slide_id').raw_attention.sum(),1.,atol=1e-5)
            visualize.main(['--attention_csv',str(root/'attention/patch_attention.csv'),'--slide_id',att.slide_id.iloc[0],'--tile_size_level0','256','--output_dir',str(root/'maps')]); self.assertTrue((root/'maps/normalized_attention.png').is_file())
            import json
            manifest=json.loads((fold/'alignment/manifest.json').read_text()); source_splits=splits(src/'splits/splits_0.csv',labels(src/'labels.csv')); expected={s for c,s,_ in labels(src/'labels.csv') if c in source_splits['train']}; self.assertEqual(set(manifest['training_slides']),expected)
            crossfold_ot.main(['--run_dir',str(root/'run'),'--output_dir',str(root/'ot'),'--folds','3','--num_clusters','2','--pca_dim','4'])
            bad=pd.DataFrame({'train':['case-000'],'val':['case-000'],'test':['case-001']}); bad.to_csv(root/'bad.csv',index=False)
            with self.assertRaises(ValueError): splits(root/'bad.csv',labels(src/'labels.csv'))
            with open(fold/'alignment/coord_to_global_cluster_test.pkl','ab') as f: f.write(b'tampered')
            with self.assertRaises(ValueError): experiment.verify_alignment(fold,meta)

if __name__=='__main__': unittest.main()
