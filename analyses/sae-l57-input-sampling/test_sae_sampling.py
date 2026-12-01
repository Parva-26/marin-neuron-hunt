import tempfile
import json
import unittest
from pathlib import Path
import numpy as np
from safetensors.numpy import save_file
from sae_sampling import (sparse, encode, decode, metrics, Weights, validate_plan,
                          load_plan, ATLAS, ATLAS_REV, MODEL, CHECKPOINT, ATLAS_FILES)

class TestSampling(unittest.TestCase):
    def test_selection(self):
        x=np.array([[5.,-4.,2.,0.]],np.float32)
        y,i=sparse(x,2,'magnitude'); np.testing.assert_array_equal(i,[[0,1]])
        y,i=sparse(x,2,'normalized',np.array([10.,1.,.1,1.])); np.testing.assert_array_equal(i,[[2,1]])
        np.testing.assert_array_equal(y,[[0,-4,2,0]])
    def test_ties(self):
        _,i=sparse(np.ones((2,4)),2,'magnitude'); np.testing.assert_array_equal(i,[[0,1],[0,1]])
    def test_random(self):
        x=np.ones((5,10)); a,i=sparse(x,3,'random'); b,j=sparse(x,3,'random')
        np.testing.assert_array_equal(i,j); self.assertTrue((a.sum(1)==3).all())
    def test_full(self):
        x=np.array([[2.,-1.,0.]]); np.testing.assert_array_equal(sparse(x,3,'random')[0],x)
    def test_encoder(self):
        rng=np.random.default_rng(5); E=rng.normal(size=(9,4)).astype('f4'); D=rng.normal(size=(9,4)).astype('f4'); b=rng.normal(size=4).astype('f4'); c=rng.normal(size=9).astype('f4'); x=rng.normal(size=(6,4)).astype('f4')
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'sae.safetensors'; save_file({'encoder.weight':E,'W_dec':D,'encoder.bias':c,'b_dec':b},str(p)); w=Weights(p)
            pre=(x-b)@E.T+c; want=np.argsort(-pre,axis=1,kind='stable')[:,:3]; v=np.maximum(np.take_along_axis(pre,want,1),0)
            i,z=encode(w,x,3,chunk=2); np.testing.assert_array_equal(i,want); np.testing.assert_allclose(z,v,atol=1e-6)
            np.testing.assert_allclose(decode(w,i,z),b+np.einsum('ij,ijk->ik',v,D[want]),atol=1e-6)
            del w
    def test_metrics(self):
        x=np.array([[1.,2.],[3.,4.]]); i=np.array([[0,1],[1,0]]); v=np.ones((2,2))
        m=metrics(x,x,x,i,v,i,v); self.assertEqual(m['dense_target_fvu'],0); self.assertEqual(m['mean_latent_jaccard'],1); self.assertEqual(m['mean_latent_cosine'],1)
    def test_empty_latents(self):
        x=np.zeros((2,2)); i=np.array([[0],[0]]); v=np.zeros((2,1)); m=metrics(x,x,x,i,v,i,v); self.assertIsNone(m['mean_latent_jaccard']); self.assertIsNone(m['dense_target_fvu'])
    def test_invalid_scale(self):
        with self.assertRaises(ValueError): sparse(np.ones((2,2)),1,'normalized',np.zeros(2))

class TestManifest(unittest.TestCase):
    def setUp(self):
        self.plan = dict(layer=57, tokens_per_doc=16, documents=[0,1,2],
                         random_seeds=[42,43,44], retention=64, latent_k=32,
                         total_bytes=500, files=[dict(repo=MODEL,type='model',revision='a'*40,
                         path=f'sae-64k/{CHECKPOINT}/sae.safetensors',bytes=100)] +
                         [dict(repo=ATLAS,type='dataset',revision=ATLAS_REV,path=p,bytes=100)
                          for p in ATLAS_FILES])
    def test_load_pinned_plan(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'manifest.json'; p.write_text(json.dumps(self.plan),encoding='utf-8')
            self.assertEqual(load_plan(p),self.plan)
    def test_unpinned_revision(self):
        self.plan['files'][0]['revision']='main'
        with self.assertRaises(ValueError): validate_plan(self.plan)
    def test_changed_atlas_path(self):
        self.plan['files'][2]['path']='other.parquet'
        with self.assertRaises(ValueError): validate_plan(self.plan)
    def test_changed_settings(self):
        self.plan['retention']=128
        with self.assertRaises(ValueError): validate_plan(self.plan)
    def test_changed_total(self):
        self.plan['total_bytes']=1
        with self.assertRaises(ValueError): validate_plan(self.plan)
    def test_excessive_download(self):
        self.plan['files'][0]['bytes']=13*1024**3
        self.plan['total_bytes']=13*1024**3+400
        with self.assertRaises(ValueError): validate_plan(self.plan)
    def test_input_only_baseline(self):
        x=np.array([[1.,2.],[3.,4.]])
        i=np.array([[0],[0]]); v=np.ones((2,1))
        m=metrics(x,np.zeros_like(x),x,i,v,i,v)
        self.assertEqual(m['input_only_fvu'],7.5)
        self.assertEqual(m['dense_target_fvu'],0)

if __name__=='__main__': unittest.main()
