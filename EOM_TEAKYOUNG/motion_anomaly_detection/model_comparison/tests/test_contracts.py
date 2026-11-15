"""Check masking, observed targets, public network shapes and summary semantics."""
from pathlib import Path
import sys
import unittest
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from models import core_features,hidden_inputs,masked_mse,make_usad,fit_usad_scaling,unit_values,usad_outputs


class InputContracts(unittest.TestCase):
    def test_summary_ignores_invalid_placeholders_and_gaps(self):
        x=np.zeros((1,30,13),np.float32);m=np.ones_like(x,bool)
        x[0,:,0]=np.arange(30)/30;m[0,10:12,0]=False
        expected=core_features(x,m,(0.,1.))
        changed=x.copy();changed[~m]=np.nan
        np.testing.assert_allclose(expected,core_features(changed,m,(0.,1.)))
        self.assertAlmostEqual(expected[0,4],1/30,places=6)

    def test_insufficient_motion_rejected(self):
        x=np.zeros((1,30,13),np.float32);m=np.ones_like(x,bool);m[0,:7,0]=False
        with self.assertRaises(ValueError):core_features(x,m,(0.,1.))

    def test_derived_halo_is_hidden(self):
        x=torch.ones((1,30,13));m=torch.ones_like(x,dtype=torch.bool)
        blocks=torch.zeros((1,6),dtype=torch.bool);blocks[0,2]=True
        inputs,target=hidden_inputs(x,m,blocks);visible=inputs['missing_mask'].bool()
        self.assertFalse(visible[0,10:17,1:3].any())
        self.assertFalse(visible[0,10:16,3].any())
        self.assertTrue(visible[0,17,1])
        self.assertEqual(int(target.sum()),65)

    def test_missing_targets_have_zero_gradient(self):
        prediction=torch.tensor([1.,100.],requires_grad=True)
        loss=masked_mse(prediction,torch.tensor([0.,999.]),torch.tensor([True,False]))
        loss.backward();self.assertEqual(float(loss.detach()),1.)
        self.assertEqual(float(prediction.grad[1]),0.)

    def test_usad_public_network_shape(self):
        model=make_usad(16);outputs=usad_outputs(model,torch.rand((2,390)))
        for out in outputs:
            self.assertEqual(tuple(out.shape),(2,390))
            self.assertTrue(bool(((out>=0)&(out<=1)).all()))

    def test_usad_scaling_ignores_unobserved_values(self):
        x=np.tile(np.linspace(0,1,30,dtype=np.float32)[None,:,None],(2,1,13))
        m=np.ones_like(x,bool);m[:,0]=False
        a=fit_usad_scaling(x,m);x[~m]=1e6;b=fit_usad_scaling(x,m)
        self.assertEqual(a,b)

    def test_usad_inputs_replace_missing_nan(self):
        x=torch.rand((2,30,13));m=torch.ones_like(x,dtype=torch.bool);m[:,4]=False
        s=fit_usad_scaling(x.numpy(),m.numpy())
        a=unit_values(x,m,s);x[~m]=float('nan');b=unit_values(x,m,s)
        torch.testing.assert_close(a,b)
        self.assertTrue(bool(torch.isfinite(b).all()))


if __name__=='__main__':unittest.main()
