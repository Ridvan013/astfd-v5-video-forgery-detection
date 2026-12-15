import unittest
import cv2
import numpy as np
from detection.features import haar_denoise, align, local_ssim, temporal
from detection.engine import Detector, METHODS
from detection.proposed import contextual, binary
from detection.evaluate import counts, metrics


class DetectionTests(unittest.TestCase):
    def test_haar_odd_shape_constant(self):
        x=np.full((65,81),.2,np.float32)
        np.testing.assert_allclose(haar_denoise(x),x,atol=1e-6)

    def test_identical_structure(self):
        g=np.random.default_rng(1).integers(0,256,(80,96),dtype=np.uint8)
        v=np.ones_like(g,bool)
        self.assertLess(float(local_ssim(g,g,v).max()),1e-5)
        self.assertEqual(float(temporal(g,g,v,.1).max()),0)

    def test_alignment_translation(self):
        g=np.random.default_rng(3).integers(0,256,(160,200),dtype=np.uint8)
        m=np.array([[1,0,4],[0,1,-3]],np.float32)
        c=cv2.warpAffine(g,m,(200,160))
        _,a,valid,r=align(g,c)
        self.assertGreater(r,.5)
        np.testing.assert_allclose(a[:,2],m[:,2],atol=.6)
        self.assertTrue(valid.any())

    def test_context_and_constant(self):
        x=np.zeros((100,100),np.float32); x[42:58,42:58]=1
        self.assertGreater(float(contextual(x)[50,50]),.7)
        self.assertLess(float(contextual(np.ones_like(x)).max()),1e-6)

    def test_engine(self):
        rng=np.random.default_rng(2)
        frame=rng.integers(0,256,(96,128,3),dtype=np.uint8)
        d=Detector()
        for _ in range(3):
            maps=d.step(frame,.15)
            self.assertEqual(set(maps),set(METHODS))
            for x in maps.values():
                self.assertEqual(x.shape,frame.shape[:2]); self.assertTrue(np.isfinite(x).all()); self.assertTrue(((x>=0)&(x<=1)).all())
        self.assertEqual(d.step(frame,.15)['stc'].max(),0)

    def test_metrics(self):
        c=counts(np.array([1,1,0,0]),np.array([1,0,1,0]))
        self.assertEqual(c.tolist(),[1,1,1,1]); self.assertEqual(metrics(c)['f1'],.5)
        self.assertIsNone(metrics([0,0,0,10])['f1'])

    def test_binary(self):
        x=np.zeros((60,60),np.float32);x[10:20,10:20]=1;x[40,40]=1
        p=binary(x,.5,True)
        self.assertEqual(set(np.unique(p)),{0,255}); self.assertEqual(p[40,40],0); self.assertEqual(p[15,15],255)


if __name__=='__main__': unittest.main()
