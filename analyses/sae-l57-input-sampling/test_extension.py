import unittest
import tempfile
import json
from pathlib import Path
from unittest.mock import patch
import extend_sampling as ext
import numpy as np
from extend_sampling import select_positions, conditions, latent_metrics, variance_metrics, variance_groups

class ExtensionTests(unittest.TestCase):
    def test_new_positions(self):
        pos=np.tile(np.arange(1,2048),3); docs=np.repeat(np.arange(3),2047); tok=docs*2048+pos
        old=tok[::137]; ix=select_positions(tok,docs,pos,old)
        self.assertEqual(len(ix),192); self.assertFalse(np.isin(tok[ix],old).any()); np.testing.assert_array_equal(np.bincount(docs[ix]),[64,64,64])
    def test_schedule(self):
        rows=list(conditions()); self.assertEqual(len(rows),19); self.assertEqual(len({r[0] for r in rows}),19)
        self.assertEqual(rows[0][0],'dense'); self.assertEqual(rows[1][0],'zero')
    def test_exclusion(self):
        i=np.array([[0,1]]); v=np.array([[10.,1.]]); j=np.array([[0,2]])
        self.assertAlmostEqual(latent_metrics(i,v,j,v)['cosine']['mean'],100/101)
        self.assertEqual(latent_metrics(i,v,j,v,[0])['cosine']['mean'],0)
        self.assertIsNone(latent_metrics(i,v,j,v,[0,1])['cosine']['mean'])
    def test_variance(self):
        x=np.arange(40,dtype=float).reshape(4,10); y=np.zeros_like(x)
        m=variance_metrics(x,y,x,variance_groups(x)); self.assertEqual(m['1-10']['sae_fvu'],0); self.assertGreater(m['1-10']['input_only_fvu'],1)

    def test_error_totals(self):
        x=np.array([[1.,2.],[3.,4.]])
        t=ext.error_totals(x,np.zeros_like(x),x)
        self.assertEqual(t['target_energy'],30)
        self.assertEqual(t['target_centered_ss'],4)
        self.assertEqual(t['input_only_squared_error'],30)
        self.assertEqual(t['sae_squared_error'],0)
        self.assertEqual(t['retained_energy'],0)

    def test_variance_group_partition(self):
        x=np.random.default_rng(1).normal(size=(8,1100))
        groups=variance_groups(x)
        np.testing.assert_array_equal(np.sort(np.concatenate([i for _,i in groups])),np.arange(1100))
        m=variance_metrics(x,np.zeros_like(x),x,groups)
        self.assertAlmostEqual(sum(v['target_centered_ss'] for v in m.values()),ext.error_totals(x,np.zeros_like(x),x)['target_centered_ss'])

    def test_pilot_rejects_changed_bytes(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'pilot_results.json'; p.write_text('{}')
            with self.assertRaisesRegex(ValueError,'Pilot file hash'):
                ext.verify_pilot(p)

    def test_pilot_frequent_set(self):
        i=np.tile(np.arange(32),(48,1)); v=np.ones_like(i,dtype=float)
        p={'plan':{},'token_ids':list(range(48)), 'latent_codes':{'dense':{'indices':i.tolist(),'values':v.tolist()}}}
        with tempfile.TemporaryDirectory() as d:
            f=Path(d)/'pilot_results.json'; f.write_text(json.dumps(p))
            with patch.object(ext,'PILOT_SHA',ext.base.sha(f)), patch.object(ext.base,'validate_plan'):
                with self.assertRaisesRegex(ValueError,'Frequent latent set'):
                    ext.verify_pilot(f)
                with patch.object(ext,'FREQUENT',tuple(range(32))):
                    self.assertEqual(ext.verify_pilot(f),p)

if __name__=='__main__': unittest.main()
