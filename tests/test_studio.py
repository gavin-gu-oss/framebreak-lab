import unittest
import numpy as np
from framebreak_lab.studio import frame_surface
from framebreak_lab.compositor import composite


class StudioFrameTests(unittest.TestCase):
    def test_opaque_subject_and_open_window_are_unchanged_and_shadow_hits_frame(self):
        h, w = 480, 270
        scene = np.full((h, w, 3), 127, np.uint8)
        alpha = np.zeros((h,w),np.uint8)
        alpha[260:450,100:180] = 255
        for style in ('studio','phone'):
            with self.subTest(style=style):
                cover, surface = frame_surface(w,h,style)
                result, area = composite(scene,alpha,cover,1,frame_color=surface)
                inactive, _ = composite(scene,alpha,cover,0,frame_color=surface)
                self.assertGreater(area, 0)
                np.testing.assert_array_equal(result[cover==0],scene[cover==0])
                np.testing.assert_array_equal(result[alpha==255],scene[alpha==255])
                receiver = (alpha==0) & (cover==255)
                self.assertTrue(np.any(result[receiver].astype(int) < inactive[receiver].astype(int)-4))
