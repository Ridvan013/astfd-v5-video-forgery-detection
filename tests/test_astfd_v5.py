import unittest
import cv2
import numpy as np
from detection.quiet import TemporalQuietness
from detection.proposed import ASTFD

class ASTFDV5Tests(unittest.TestCase):
    def test_constant_scene_not_suspicious(self):
        q=TemporalQuietness()
        x=np.full((128,160,3),100,np.uint8)
        for _ in range(6):
            self.assertLess(float(q.step(x,.2).max()),1e-5)

    def test_stable_text_in_changing_context(self):
        q=TemporalQuietness()
        for i in range(8):
            x=np.full((160,200,3),70 if i%2 else 110,np.uint8)
            x[50:110,65:135]=180
            cv2.putText(x,'TEXT',(70,83),cv2.FONT_HERSHEY_SIMPLEX,.55,(0,0,0),2)
            s=q.step(x,.2)
        self.assertGreater(float(s[50:110,65:135].max()),.22)
        self.assertLess(float(s[:20,:20].max()),.01)

    def test_quiet_branch_and_ablation(self):
        z=np.zeros((96,128),np.float32)
        q=z.copy(); q[20:40,30:60]=.5
        maps=dict(ela=z,stc=z,ssim=z,noise=z,quiet=q)
        m=np.array([[1,0,0],[0,1,0]],np.float32)
        a=(z.astype(np.uint8),maps,m,np.ones_like(z,bool),1.,.2)
        self.assertGreater(float(ASTFD().step(*a).max()),.24)
        self.assertEqual(float(ASTFD('quiet').step(*a).max()),0.)

if __name__=='__main__': unittest.main()
