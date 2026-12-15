import unittest
import numpy as np
from detection.proposed import ASTFD


class ASTFDV4Tests(unittest.TestCase):
    def setUp(self):
        self.curr=np.zeros((96,128),np.uint8)
        self.zero=np.zeros_like(self.curr,dtype=np.float32)
        self.matrix=np.array([[1,0,0],[0,1,0]],np.float32)
        self.valid=np.ones_like(self.curr,bool)

    def test_preserve_ela_anchor(self):
        e=self.zero.copy();e[20:40,30:55]=.4
        score=ASTFD().step(self.curr,dict(ela=e,stc=self.zero,ssim=self.zero,noise=self.zero),self.matrix,self.valid,1.,.2)
        self.assertTrue(np.all(score>=.8*e-1e-6))

    def test_history_cannot_create_ghost(self):
        detector=ASTFD()
        e=self.zero.copy(); e[20:50,30:60]=.6
        detector.step(self.curr,dict(ela=e,stc=self.zero,ssim=self.zero,noise=self.zero),self.matrix,self.valid,1.,.2)
        score=detector.step(self.curr,dict(ela=self.zero,stc=self.zero,ssim=self.zero,noise=np.ones_like(e)),self.matrix,self.valid,1.,.2)
        self.assertEqual(float(score.max()),0.)

if __name__=='__main__': unittest.main()
