"""Bonus B1: Fast, vectorized Two-Step Classical CV Arabic Letter Reader.

Step 1: Match normalized MAIN BODY mask against multi-font body templates (NCC cosine
        similarity) using a single BLAS matrix multiply to score Arabic letter families.
Step 2: Disambiguate letters within/across families using Connected-Components dot
        count, relative dot position (above / below / inside), body aspect ratio,
        holes, and a subtle full-glyph NCC tie-breaker.

Strictly Classical Computer Vision: NumPy + OpenCV Template Matching + Connected
Components + Geometric Features. Zero ML/DL/OCR engines.
"""
import os
import cv2
import numpy as np

from .alphabet import ARABIC_28, LETTER_INFO, FAMILIES
from .segmentation import extract_body_and_dots, normalize_binary


def _unit_vectors(images):
    v = np.asarray(images, np.float32).reshape(len(images), -1)
    v -= v.mean(axis=1, keepdims=True)
    v /= (np.linalg.norm(v, axis=1, keepdims=True) + 1e-6)
    return v


def _unit_vec_single(img):
    v = img.astype(np.float32).ravel()
    v -= v.mean()
    n = float(np.linalg.norm(v)) + 1e-6
    v /= n
    return v


class ArabicLetterReader:
    """Drop-in compatible with `ar_wordsearch.reader.LetterReader` interface:
    - `.read_cell(cell) -> [(ch, conf), ...]` (up to top-3, sorted descending)
    - `.read_grid(warped, cell_px=48) -> 2D list of top-3 lists`
    - `.read_cell_detailed(cell) -> dict` (full body/dot diagnostics)
    """

    def __init__(self, template_path=None):
        template_path = template_path or os.path.join(
            os.path.dirname(__file__), "..", "templates", "arabic_templates.npz"
        )
        if not os.path.isfile(template_path):
            raise FileNotFoundError(
                f"Arabic templates not found at {template_path}. "
                "Run: python -B bonus/arabic/make_templates.py"
            )
        data = np.load(template_path, allow_pickle=False)
        raw_body = data["body_images"]
        raw_full = data["full_images"]
        raw_labels = [str(x) for x in data["labels"]]
        raw_fams = [str(x) for x in data["families"]]
        raw_aspects = data["aspects"]
        raw_holes = data["holes"]

        # Augment templates with slight stroke-width / blur variants (pure CV)
        k = np.ones((2, 2), np.uint8)
        b_imgs, f_imgs, labels, fams = [], [], [], []
        for bi, fi, ch, fam in zip(raw_body, raw_full, raw_labels, raw_fams):
            for bv, fv in (
                (bi, fi),
                (cv2.dilate(bi, k), cv2.dilate(fi, k)),
                (cv2.erode(bi, k), cv2.erode(fi, k)),
                (cv2.GaussianBlur(bi, (5, 5), 0), cv2.GaussianBlur(fi, (5, 5), 0)),
            ):
                b_imgs.append(bv)
                f_imgs.append(fv)
                labels.append(ch)
                fams.append(fam)

        self.body_matrix = np.ascontiguousarray(_unit_vectors(b_imgs), dtype=np.float32)
        self.full_matrix = np.ascontiguousarray(_unit_vectors(f_imgs), dtype=np.float32)
        self.labels = labels
        self.families_arr = fams

        self.unique_letters = list(ARABIC_28)
        self.unique_families = list(FAMILIES)
        self.fam_index = {f: i for i, f in enumerate(self.unique_families)}
        self.tpl_fam_idx = np.array([self.fam_index[f] for f in self.families_arr], np.int32)
        self.letter_index = {ch: i for i, ch in enumerate(self.unique_letters)}
        self.tpl_letter_idx = np.array([self.letter_index[ch] for ch in self.labels], np.int32)

        # Precompute fast NumPy lookup arrays per letter (order = ARABIC_28)
        self.letter_fam_idx = np.array([self.fam_index[LETTER_INFO[ch][0]] for ch in ARABIC_28], np.int32)
        exp_asp, exp_hl = [], []
        for ch in ARABIC_28:
            sel = [float(a) for c, a in zip(raw_labels, raw_aspects) if c == ch]
            hs = [int(h) for c, h in zip(raw_labels, raw_holes) if c == ch]
            exp_asp.append(float(np.median(sel)) if sel else 1.0)
            exp_hl.append(float(np.median(hs)) if hs else 0.0)
        self.expected_aspect_arr = np.asarray(exp_asp, dtype=np.float32)
        self.expected_holes_arr = np.asarray(exp_hl, dtype=np.float32)
        self.log_expected_aspect = np.log(self.expected_aspect_arr + 1e-4)

        self.expected_aspect = {ch: exp_asp[i] for i, ch in enumerate(ARABIC_28)}
        self.expected_holes = {ch: exp_hl[i] for i, ch in enumerate(ARABIC_28)}

    @staticmethod
    def _dot_compatibility(letter, obs_count, obs_pos, obs_rel_y, merged_dots):
        """Classical rule-based dot compatibility adjustment for Step 2 disambiguation."""
        fam, exp_count, exp_pos = LETTER_INFO[letter]

        # Special case: ك often carries a detached small hamza mark inside the L-concavity.
        if letter == "ك":
            if obs_count == 0:
                return 0.08
            if obs_pos == "inside" and obs_count in (1, 2, 3):
                return 0.14
            if obs_pos == "above" and obs_rel_y >= 0.22 and obs_count in (1, 2, 3):
                return 0.12
            if obs_count == 1 and obs_pos == "above":
                return 0.05
            return -0.22

        # Special case: ج has its single dot inside the belly / below the top roof curve.
        if letter == "ج":
            if obs_count == 1 and obs_pos in ("below", "inside"):
                return 0.16
            if obs_count == 1 and obs_pos == "above" and obs_rel_y > 0.38:
                return 0.10
            if obs_count == 0:
                return -0.15
            if obs_count == 1 and obs_pos == "above":
                return -0.28
            return -0.32

        # Dotless letters
        if exp_count == 0:
            if obs_count == 0:
                return 0.13
            if obs_count == 1:
                return -0.24
            return -0.36

        # Dotted letters (exp_count >= 1)
        if obs_count == 0:
            # Moderate penalty when dot is missing due to blur/bloom: still lets dotless
            # sibling win within the SAME family while preserving strong body-family matches
            # (e.g. 'ب' stays competitive vs unrelated 'س'!)
            return -0.15 if exp_count == 1 else -0.24

        if obs_pos == exp_pos:
            pos_adj = 0.08
        elif obs_pos == "inside" and exp_pos == "below":
            pos_adj = 0.03
        elif obs_pos == "inside" and exp_pos == "above":
            pos_adj = -0.04
        elif obs_pos == "mixed":
            pos_adj = -0.12
        else:
            pos_adj = -0.30

        diff = abs(obs_count - exp_count)
        if diff == 0:
            cnt_adj = 0.10
        elif diff == 1 and merged_dots and obs_count >= 1 and exp_count >= 2:
            cnt_adj = -0.06
        elif diff == 1:
            cnt_adj = -0.11
        else:
            # Moderate penalty when dots are merged/partially lost (keeps strong body
            # matches like ش [0.974, holes=0] ahead of wrong-family ض [0.853, holes=1]).
            cnt_adj = -0.18

        return pos_adj + cnt_adj

    def _dot_adj_vector(self, obs_count, obs_pos, obs_rel_y, merged_dots):
        return np.array(
            [self._dot_compatibility(ch, obs_count, obs_pos, obs_rel_y, merged_dots)
             for ch in self.unique_letters],
            dtype=np.float32,
        )

    def _score_segmentation(self, seg, fast=False):
        bv = _unit_vec_single(normalize_binary(seg.body_mask))
        fv = _unit_vec_single(normalize_binary(seg.full_mask))

        # Single BLAS GEMV per matrix
        body_sims = self.body_matrix @ bv
        full_sims = self.full_matrix @ fv

        n_fam = len(self.unique_families)
        n_let = len(self.unique_letters)
        fam_scores = np.full(n_fam, -1.0, np.float32)
        np.maximum.at(fam_scores, self.tpl_fam_idx, body_sims)

        letter_body = np.full(n_let, -1.0, np.float32)
        letter_full = np.full(n_let, -1.0, np.float32)
        np.maximum.at(letter_body, self.tpl_letter_idx, body_sims)
        np.maximum.at(letter_full, self.tpl_letter_idx, full_sims)

        # Balanced body weighting: 0.60 letter body + 0.30 family body + 0.10 full tie-break
        fam_per_letter = fam_scores[self.letter_fam_idx]
        base = 0.60 * letter_body + 0.30 * fam_per_letter + 0.10 * letter_full
        dot_adj = self._dot_adj_vector(seg.dot_count, seg.dot_pos, seg.dot_rel_y, seg.merged_dots)

        asp_diff = np.abs(np.log(seg.body_aspect + 1e-4) - self.log_expected_aspect)
        asp_pen = -0.08 * np.maximum(0.0, asp_diff - 0.18)
        # Closed-loop hole count is a strong topological invariant (separates س/ش from ص/ض)
        hole_pen = -0.065 * np.abs(float(seg.body_holes) - self.expected_holes_arr)

        raw = base + dot_adj + asp_pen + hole_pen
        confs = np.clip((raw + 0.15) / 1.33, 0.0, 1.0)
        order = np.argsort(-raw, kind="stable")

        if fast:
            return [(self.unique_letters[int(i)], float(confs[int(i)])) for i in order[:3]]

        final_scores = [
            (
                self.unique_letters[int(i)],
                float(confs[int(i)]),
                float(raw[int(i)]),
                LETTER_INFO[self.unique_letters[int(i)]][0],
                float(letter_body[int(i)]),
                float(letter_full[int(i)]),
                float(dot_adj[int(i)]),
            )
            for i in order
        ]
        bfi = int(np.argmax(fam_scores))
        return final_scores, (self.unique_families[bfi], float(fam_scores[bfi]))

    def read_cell(self, cell):
        """Return up to top-3 `(letter, conf)` candidates sorted descending."""
        seg = extract_body_and_dots(cell)
        if seg is None:
            return []
        return self._score_segmentation(seg, fast=True)

    def read_cell_detailed(self, cell):
        """Return rich diagnostic dictionary for evaluation, diagnostics, and visualization."""
        seg = extract_body_and_dots(cell)
        if seg is None:
            return {
                "top3": [],
                "body_family": None,
                "body_family_score": 0.0,
                "dot_count": 0,
                "raw_dot_components": 0,
                "dot_pos": "none",
                "merged_dots": False,
                "recovered_faint_dots": 0,
                "body_aspect": 0.0,
                "body_holes": 0,
                "dot_boxes": [],
                "segmentation": None,
            }
        ranked, (best_fam, best_fam_sc) = self._score_segmentation(seg, fast=False)
        return {
            "top3": [(ch, conf) for ch, conf, *_ in ranked[:3]],
            "top1_detail": {
                "letter": ranked[0][0],
                "conf": ranked[0][1],
                "raw": ranked[0][2],
                "family": ranked[0][3],
                "body_ncc": ranked[0][4],
                "full_ncc": ranked[0][5],
                "dot_adj": ranked[0][6],
            },
            "body_family": best_fam,
            "body_family_score": float(best_fam_sc),
            "dot_count": seg.dot_count,
            "raw_dot_components": seg.raw_dot_components,
            "dot_pos": seg.dot_pos,
            "merged_dots": seg.merged_dots,
            "recovered_faint_dots": seg.recovered_faint_dots,
            "body_aspect": seg.body_aspect,
            "body_holes": seg.body_holes,
            "dot_area_ratio": seg.dot_area_ratio,
            "dot_boxes": seg.dot_boxes,
            "segmentation": seg,
        }

    def read_grid(self, warped, cell_px=48):
        """Read an entire warped grid image using batched BLAS GEMM (~3x faster than loop GEMV)."""
        from ar_wordsearch.reader import remove_background
        cleaned = remove_background(warped)
        rows = cleaned.shape[0] // cell_px
        cols = cleaned.shape[1] // cell_px
        out = [[[] for _ in range(cols)] for _ in range(rows)]
        coords, segs, bvs, fvs = [], [], [], []
        for r in range(rows):
            for c in range(cols):
                seg = extract_body_and_dots(cleaned[r * cell_px:(r + 1) * cell_px,
                                                    c * cell_px:(c + 1) * cell_px])
                if seg is None:
                    continue
                coords.append((r, c))
                segs.append(seg)
                bvs.append(_unit_vec_single(normalize_binary(seg.body_mask)))
                fvs.append(_unit_vec_single(normalize_binary(seg.full_mask)))
        if not segs:
            return out

        B = np.vstack(bvs)
        F = np.vstack(fvs)
        all_body = B @ self.body_matrix.T
        all_full = F @ self.full_matrix.T
        n_fam = len(self.unique_families)
        n_let = len(self.unique_letters)

        for idx, (r, c) in enumerate(coords):
            seg = segs[idx]
            body_sims = all_body[idx]
            full_sims = all_full[idx]
            fam_scores = np.full(n_fam, -1.0, np.float32)
            np.maximum.at(fam_scores, self.tpl_fam_idx, body_sims)
            letter_body = np.full(n_let, -1.0, np.float32)
            letter_full = np.full(n_let, -1.0, np.float32)
            np.maximum.at(letter_body, self.tpl_letter_idx, body_sims)
            np.maximum.at(letter_full, self.tpl_letter_idx, full_sims)
            base = 0.60 * letter_body + 0.30 * fam_scores[self.letter_fam_idx] + 0.10 * letter_full
            dot_adj = self._dot_adj_vector(seg.dot_count, seg.dot_pos, seg.dot_rel_y, seg.merged_dots)
            asp_diff = np.abs(np.log(seg.body_aspect + 1e-4) - self.log_expected_aspect)
            asp_pen = -0.08 * np.maximum(0.0, asp_diff - 0.18)
            hole_pen = -0.065 * np.abs(float(seg.body_holes) - self.expected_holes_arr)
            raw = base + dot_adj + asp_pen + hole_pen
            confs = np.clip((raw + 0.15) / 1.33, 0.0, 1.0)
            order = np.argsort(-raw, kind="stable")[:3]
            out[r][c] = [(self.unique_letters[int(i)], float(confs[int(i)])) for i in order]
        return out
