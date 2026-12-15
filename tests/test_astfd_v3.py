import unittest
import cv2
import numpy as np
from detection.proposed import ASTFD, complete_regions


class ASTFDV3Tests(unittest.TestCase):
    def test_region_completion_requires_seeds(self):
        curr=np.zeros((240,320),np.uint8)
        cv2.rectangle(curr,(60,40),(130,140),150,-1)
        e=np.zeros_like(curr,np.float32)
        self.assertEqual(float(complete_regions(curr,e,e,'none').max()),0.)
        e[50:65,70:120]=.6
        result=complete_regions(curr,e,e,'none')
        self.assertGreater(float(result[90,90]),.24)
        self.assertEqual(float(result[20,20]),0.)

    def test_noise_alone_does_not_create_positive(self):
        curr=np.zeros((96,128),np.uint8)
        z=np.zeros_like(curr,np.float32)
        maps=dict(ela=z,stc=z,ssim=z,noise=np.ones_like(z))
        matrix=np.array([[1,0,0],[0,1,0]],np.float32)
        score=ASTFD().step(curr,maps,matrix,np.ones_like(curr,bool),1.,.1)
        self.assertEqual(float(score.max()),0.)


if __name__=='__main__': unittest.main()
