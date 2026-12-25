"""Synthetic correspondence tests for visible support; python tests/test_tracker.py."""
import os
import sys
import unittest
from unittest.mock import patch

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import ar_wordsearch.tracker as module
from ar_wordsearch.tracker import Tracker


class SupportTests(unittest.TestCase):
    def test_failed_reference_fit_preserves_primary_inliers_and_error(self):
        rng=np.random.default_rng(92)
        gray=rng.integers(30,230,(240,240),dtype=np.uint8)
        t=Tracker();self.assertTrue(t.start(gray,np.float32([[20,20],[220,20],[220,220],[20,220]])))
        def fit(trial,p0,p1):
            trial.inliers=np.ones(len(p0),bool);trial.error=.25
            return np.eye(3)
        def correction(trial,*args):
            trial.inliers=np.zeros(1,bool);trial.error=99
            return None
        with patch.object(Tracker,'_fit',fit),patch.object(Tracker,'_correct',correction):
            self.assertIsNotNone(t._update_raw(gray))
        self.assertAlmostEqual(t.error,.25)
        self.assertEqual(len(t.inliers),len(t.pts))

    def test_successful_normalized_channel_is_retained(self):
        rng = np.random.default_rng(4)
        gray = rng.integers(0, 256, (240,240), dtype=np.uint8)
        t = Tracker()
        self.assertTrue(t.start(gray,np.float32([[20,20],[220,20],[220,220],[20,220]])))
        def attempt(trial,current):
            if current.mean() < 200:
                trial.reject_reason='raw brightness consistency failed'
                return None
            trial.misses=0
            return trial.quad
        with patch.object(Tracker,'_update_raw',attempt), patch.object(Tracker,'_normalize',
                side_effect=lambda image, roi: np.full_like(image,220)):
            self.assertIsNotNone(t.update(gray))
            self.assertEqual(t.last_path,'normalized')
            self.assertEqual(len(t.attempts),2)
            self.assertIsNotNone(t.update(gray))
            self.assertEqual(len(t.attempts),1)
            self.assertEqual(t.attempts[0]['path'],'normalized')

    def test_normalization_roi_contains_full_lk_pyramid_support(self):
        points=np.float32([[[300,250]],[[700,400]]])
        x0,y0,x1,y1=Tracker._normalization_roi(points,(720,1280))
        radius=10*2**3  # half-window radius at coarsest LK level
        self.assertLessEqual(x0,300-radius)
        self.assertLessEqual(y0,250-radius)
        self.assertGreaterEqual(x1,700+radius)
        self.assertGreaterEqual(y1,400+radius)
        # Equal illumination correction must preserve the identity pose, including ROI edges.
        rng=np.random.default_rng(44)
        gray=rng.integers(30,230,(720,1280),dtype=np.uint8)
        a=Tracker._normalize(gray,(x0,y0,x1,y1))
        b=Tracker._normalize(gray.copy(),(x0,y0,x1,y1))
        self.assertTrue(np.array_equal(a,b))

    def test_failed_attempt_cannot_install_pose_or_frame(self):
        rng = np.random.default_rng(7)
        gray = rng.integers(0, 256, (240, 240), dtype=np.uint8)
        t = Tracker()
        self.assertTrue(t.start(gray, np.float32([[20,20],[220,20],[220,220],[20,220]])))
        old = {key: getattr(t, key) for key in ('prev', 'ref', 'quad', 'H', 'alive')}
        def fail(trial, current):
            trial.prev = current.copy()
            trial.H = np.ones((3,3))
            trial.quad = np.zeros((4,2))
            trial.reject_reason = 'injected failed attempt'
            return None
        with patch.object(Tracker, '_update_raw', fail):
            self.assertIsNone(t.update(gray.copy()))
        for key, value in old.items():
            self.assertIs(getattr(t, key), value, key)
        self.assertEqual(len(t.attempts), 2)
        self.assertTrue(all('injected' in a['reason'] for a in t.attempts))

    def make_tracker(self, points):
        t = Tracker()
        t.ref_quad = np.float32([[100, 100], [500, 100], [500, 500], [100, 500]])
        t.ref_pts = np.float32(points).reshape(-1, 1, 2)
        return t

    def check_support(self, points, H=None, shape=(720, 720)):
        t = self.make_tracker(points)
        H = np.eye(3) if H is None else H
        dst = cv2.perspectiveTransform(t.ref_pts, H)
        quad = cv2.perspectiveTransform(t.ref_quad[:, None], H).reshape(4, 2)
        return t._supported_pose(shape, H, np.arange(len(points)), dst, quad), t

    @staticmethod
    def distributed():
        return [(x, y) for y in range(120, 500, 25) for x in range(120, 500, 25)]

    def test_partial_visibility_with_well_distributed_points(self):
        H = np.array([[1., 0, 330], [0, 1, 0], [0, 0, 1]])
        ok, t = self.check_support(self.distributed(), H)
        self.assertTrue(ok, (t.reject_reason, t.quality))
        self.assertGreater(t.quality['visible_inliers'], 12)

    def test_small_patch_is_not_enough_despite_many_points(self):
        ok, t = self.check_support([(x, y) for y in range(250, 280, 2) for x in range(250, 280, 2)])
        self.assertFalse(ok)
        self.assertEqual(t.reject_reason, 'insufficient spatial support')

    def test_collinear_points_are_rejected(self):
        ok, _ = self.check_support([(x, x) for x in range(120, 500, 10)])
        self.assertFalse(ok)

    def test_no_visible_support(self):
        H = np.array([[1., 0, 1000], [0, 1, 0], [0, 0, 1]])
        ok, _ = self.check_support(self.distributed(), H)
        self.assertFalse(ok)

    def test_bad_geometry(self):
        t = self.make_tracker(self.distributed())
        for quad in (t.ref_quad[::-1], t.ref_quad[[0, 2, 1, 3]], np.full((4, 2), np.nan)):
            self.assertFalse(t._valid_quad((720, 720), quad))

    def test_budget_sensitivity_is_monotone(self):
        # Inspect the same observations under alternate budgets, without retuning production.
        points = self.distributed()
        H = np.array([[1., 0, 330], [0, 1, 0], [0, 0, 1]])
        _, t = self.check_support(points, H)
        print('partial-visibility diagnostics:', t.quality)
        old = module.MAX_CORNER_UNCERTAINTY_PX
        try:
            decisions = []
            for value in (2.5, 5., 10.):
                module.MAX_CORNER_UNCERTAINTY_PX = value
                ok, _ = self.check_support(points, H)
                decisions.append(ok)
            self.assertEqual(decisions, sorted(decisions))
            print('uncertainty budgets 2.5/5/10 px:', decisions)
            sparse = [(x, y) for x in range(120, 500, 90) for y in range(120, 500, 90)]
            decisions = []
            for value in (2.5, 5., 10.):
                module.MAX_CORNER_UNCERTAINTY_PX = value
                ok, t = self.check_support(sparse, H)
                decisions.append(ok)
            self.assertEqual(decisions, [False, False, True])
            print('sparse support: uncertainty', t.quality['corner_uncertainty_px'],
                  'decisions 2.5/5/10 px:', decisions)
        finally:
            module.MAX_CORNER_UNCERTAINTY_PX = old

    def test_ransac_requires_majority_not_just_twelve_points(self):
        rng = np.random.default_rng(42)
        p0 = rng.uniform(100, 500, (50, 1, 2)).astype(np.float32)
        p1 = rng.uniform(0, 700, (50, 1, 2)).astype(np.float32)
        p1[:20] = p0[:20] + np.float32([10, 5])
        t = self.make_tracker(p0)
        self.assertIsNone(t._fit(p0, p1))
        p1[:40] = p0[:40] + np.float32([10, 5])
        self.assertIsNotNone(t._fit(p0, p1))

    def test_coverage_budget_sensitivity(self):
        patch = [(x, y) for x in range(210, 391, 5) for y in range(210, 391, 5)]
        old = module.MIN_VISIBLE_COVERAGE
        try:
            decisions = []
            for value in (.125, .25, .5):
                module.MIN_VISIBLE_COVERAGE = value
                ok, t = self.check_support(patch)
                decisions.append(ok)
            self.assertEqual(decisions, [True, False, False])
            print('patch coverage', t.quality['coverage'], 'decisions 12.5/25/50%:', decisions)
        finally:
            module.MIN_VISIBLE_COVERAGE = old


if __name__ == '__main__':
    unittest.main()
