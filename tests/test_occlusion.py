"""Temporal interior/edge masking and immutable recognition under temporary coverage."""
import copy
import os
import sys
import unittest

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ar_wordsearch.pipeline import Pipeline


class OcclusionTests(unittest.TestCase):
    def setup_pipe(self):
        n, cell = 8, 48
        ref = np.full((n*cell, n*cell), 220, np.uint8)
        for r in range(n):
            for c in range(n):
                cv2.putText(ref, 'H', (c*cell+9, r*cell+35), 0, 1, 25, 2, cv2.LINE_AA)
        p = Pipeline(None, ['HHH'])
        p.size, p.k, p.state = (n,n), 0, 'TRACK'
        p.quad = np.float32([[0,0],[n*cell,0],[n*cell,n*cell],[0,n*cell]])
        p.ref_warp = ref.copy()
        p.gray = ref.copy()
        p.matrix = [['H']*n for _ in range(n)]
        p.found = {'HHH': {'doubt':False}}
        return p, ref

    def test_interior_and_edge_occlusion_and_release(self):
        for start, stop in ((2,6), (0,4)):
            p, ref = self.setup_pipe()
            p.gray[start*48:stop*48, 2*48:6*48] = 170
            old_ref = p.ref_warp.copy()
            p._frame_serial=1
            self.assertTrue(p.free_cells().all())
            self.assertTrue(p.free_cells().all())  # second render in same frame is not a vote
            p._frame_serial=2
            free=p.free_cells()
            self.assertFalse(free[start*2:stop*2,4:12].any())
            self.assertEqual(p.hidden_cells,16)
            self.assertTrue(np.array_equal(p.ref_warp,old_ref))
            p.gray=ref.copy();p._frame_serial=3
            self.assertTrue(p.free_cells().all())
            self.assertEqual(p.hidden_cells,0)

    def test_illumination_does_not_hide_preserved_letters(self):
        p, ref=self.setup_pipe()
        for factor in (.35, np.linspace(.35,1,ref.shape[1])[None,:]):
            p.gray=np.clip(ref.astype(np.float32)*factor,0,255).astype(np.uint8)
            p._frame_serial+=1;p.free_cells()
            p._frame_serial+=1
            self.assertTrue(p.free_cells().all())

    def test_occluded_candidates_do_not_trigger_paper_replacement(self):
        p,ref=self.setup_pipe()
        # Cover half the grid to ensure unmasked disagreement would exceed 30%.
        p.free=np.ones((16,16),bool);p.free[:8]=False;p._job_free=p.free.copy()
        p.result=(0,[[[('X' if r<4 else 'H',.99)] for c in range(8)] for r in range(8)])
        before=copy.deepcopy((p.matrix,p.found))
        p._finish();p._finish()
        self.assertEqual(p.state,'TRACK')
        self.assertEqual((p.matrix,p.found),before)
        self.assertTrue(np.array_equal(ref,p.ref_warp))


if __name__=='__main__':
    cv2.setNumThreads(1)
    unittest.main()
