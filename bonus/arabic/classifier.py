"""Bonus B1: Two-step Classical CV Arabic Letter Reader.

Step 1: Match normalized MAIN BODY mask against multi-font body templates (NCC cosine
        similarity) to score Arabic letter families.
Step 2: Disambiguate letters within/across families using Connected-Components dot
        count, relative dot position (above / below / inside), body aspect ratio,
        and a subtle full-glyph NCC tie-breaker.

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
    v = v - v.mean(axis=1, keepdims=True)
    return v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-6)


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

        # Augment templates with slight stroke-width / blur variants (pure CV, like core reader.py)
        k = np.ones((2, 2), np.uint8)
        b_imgs, f_imgs, labels, fams, aspects, holes = [], [], [], [], [], []
        for bi, fi, ch, fam, asp, hl in zip(raw_body, raw_full, raw_labels, raw_fams, raw_aspects, raw_holes):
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
                aspects.append(float(asp))
                holes.append(int(hl))

        self.body_matrix = _unit_vectors(b_imgs)
        self.full_matrix = _unit_vectors(f_imgs)
        self.labels = labels
        self.families_arr = fams
        self.aspects = np.asarray(aspects, np.float32)
        self.holes = np.asarray(holes, np.int32)

        self.unique_letters = list(ARABIC_28)
        self.unique_families = list(FAMILIES)
        self.fam_index = {f: i for i, f in enumerate(self.unique_families)}
        self.tpl_fam_idx = np.array([self.fam_index[f] for f in self.families_arr], np.int32)
        self.letter_index = {ch: i for i, ch in enumerate(self.unique_letters)}
        self.tpl_letter_idx = np.array([self.letter_index[ch] for ch in self.labels], np.int32)

        # Typical body aspect ratio per letter (median across clean templates)
        self.expected_aspect = {}
        self.expected_holes = {}
        for ch in ARABIC_28:
            sel = [float(a) for c, a in zip(raw_labels, raw_aspects) if c == ch]
            hs = [int(h) for c, h in zip(raw_labels, raw_holes) if c == ch]
            self.expected_aspect[ch] = float(np.median(sel)) if sel else 1.0
            self.expected_holes[ch] = float(np.median(hs)) if hs else 0.0

    @staticmethod
    def _dot_compatibility(letter, obs_count, obs_pos, obs_rel_y, merged_dots):
        """Classical rule-based dot compatibility adjustment for Step 2 disambiguation.

        Handles:
        - Exact match (count + pos) -> bonus
        - Internal dot of ج (dot sits inside the open belly or below roof)
        - Detached internal hamza stroke of ك (classified as 'inside' with count 1)
        - Soft tolerance for merged 2/3-dot clusters under blur or low resolution
        - Missing dot penalty (moderate so true letter stays in top-3 for tolerant search)
        """
        fam, exp_count, exp_pos = LETTER_INFO[letter]

        # Special case: ك often has a detached small hamza-like mark inside the L-concavity.
        # Because the vertical stem of ك rises tall, column-local ink may label that mark
        # "above" at mid-height (obs_rel_y >= 0.22) and merged-dot heuristics may count it as 2-3.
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

        # Special case: ج has its single dot inside the belly / below the top horizontal roof
        if letter == "ج":
            if obs_count == 1 and obs_pos in ("below", "inside"):
                return 0.16
            if obs_count == 1 and obs_pos == "above" and obs_rel_y > 0.38:
                return 0.10
            if obs_count == 0:
                return -0.18
            if obs_count == 1 and obs_pos == "above":
                return -0.28
            return -0.32

        # Letters that expect NO dots
        if exp_count == 0:
            if obs_count == 0:
                return 0.14
            if obs_count == 1:
                return -0.24
            return -0.36

        # Dotted letters (exp_count >= 1)
        if obs_count == 0:
            # Missing dot (blur/low-res): penalize strongly vs dotless sibling,
            # but keep within top-3 candidate range when body strongly matches.
            return -0.22 if exp_count == 1 else -0.30

        # Check position compatibility
        if obs_pos == exp_pos:
            pos_adj = 0.08
        elif obs_pos == "inside" and exp_pos == "below":
            pos_adj = 0.03
        elif obs_pos == "inside" and exp_pos == "above":
            pos_adj = -0.04
        elif obs_pos == "mixed":
            pos_adj = -0.12
        else:
            # Clearly opposite side (e.g. above vs below)
            pos_adj = -0.30

        diff = abs(obs_count - exp_count)
        if diff == 0:
            cnt_adj = 0.10
        elif diff == 1 and merged_dots and obs_count >= 1 and exp_count >= 2:
            # Blur/low-res may collapse 3 dots to 2 or 2 dots to 1
            cnt_adj = -0.08
        elif diff == 1:
            cnt_adj = -0.18
        else:
            cnt_adj = -0.34

        return pos_adj + cnt_adj

    def _score_segmentation(self, seg):
        body_norm = normalize_binary(seg.body_mask)
        full_norm = normalize_binary(seg.full_mask)
        bv = _unit_vectors([body_norm])[0]
        fv = _unit_vectors([full_norm])[0]

        body_sims = self.body_matrix @ bv
        full_sims = self.full_matrix @ fv

        # Step 1: Best body similarity per family
        fam_scores = np.full(len(self.unique_families), -1.0, np.float32)
        np.maximum.at(fam_scores, self.tpl_fam_idx, body_sims)

        # Best per-letter body & full scores
        letter_body = np.full(len(self.unique_letters), -1.0, np.float32)
        letter_full = np.full(len(self.unique_letters), -1.0, np.float32)
        np.maximum.at(letter_body, self.tpl_letter_idx, body_sims)
        np.maximum.at(letter_full, self.tpl_letter_idx, full_sims)

        # Step 2: Combine body family match + dot rules + geometric aspect/hole refinement
        final_scores = []
        for idx, ch in enumerate(self.unique_letters):
            fam = LETTER_INFO[ch][0]
            f_sc = float(fam_scores[self.fam_index[fam]])
            lb_sc = float(letter_body[idx])
            lf_sc = float(letter_full[idx])

            # Blend family body score (robust to dot/font variations) with letter body & subtle full tie-break
            base = 0.55 * lb_sc + 0.30 * f_sc + 0.15 * lf_sc

            # Dot disambiguation (Step 2)
            dot_adj = self._dot_compatibility(
                ch, seg.dot_count, seg.dot_pos, seg.dot_rel_y, seg.merged_dots
            )

            # Mild aspect-ratio consistency check (helps separate ا/ل, ب/ن, ف/ق)
            asp_diff = abs(np.log((seg.body_aspect + 1e-4) / (self.expected_aspect[ch] + 1e-4)))
            asp_pen = -0.08 * max(0.0, asp_diff - 0.18)

            # Very gentle hole penalty (separates م/ه/و/ص/ط/ف/ق from open strokes)
            hole_pen = -0.025 * abs(seg.body_holes - self.expected_holes[ch])

            raw = base + dot_adj + asp_pen + hole_pen
            # Map to intuitive [0, 1] confidence range while preserving strict ranking
            conf = float(np.clip((raw + 0.15) / 1.33, 0.0, 1.0))
            final_scores.append((ch, conf, raw, fam, lb_sc, lf_sc, dot_adj))

        final_scores.sort(key=lambda t: t[2], reverse=True)
        best_fam = max(
            zip(self.unique_families, fam_scores), key=lambda t: float(t[1])
        )
        return final_scores, best_fam

    def read_cell(self, cell):
        """Return up to top-3 `(letter, conf)` candidates sorted descending."""
        seg = extract_body_and_dots(cell)
        if seg is None:
            return []
        ranked, _ = self._score_segmentation(seg)
        return [(ch, conf) for ch, conf, *_ in ranked[:3]]

    def read_cell_detailed(self, cell):
        """Return rich diagnostic dictionary for evaluation & visualization."""
        seg = extract_body_and_dots(cell)
        if seg is None:
            return {
                "top3": [],
                "body_family": None,
                "body_family_score": 0.0,
                "dot_count": 0,
                "dot_pos": "none",
                "merged_dots": False,
                "body_aspect": 0.0,
                "body_holes": 0,
                "dot_boxes": [],
                "segmentation": None,
            }
        ranked, (best_fam, best_fam_sc) = self._score_segmentation(seg)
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
            "body_aspect": seg.body_aspect,
            "body_holes": seg.body_holes,
            "dot_area_ratio": seg.dot_area_ratio,
            "dot_boxes": seg.dot_boxes,
            "segmentation": seg,
        }

    def read_grid(self, warped, cell_px=48):
        """Read an entire warped grid image (applies background normalization once)."""
        from ar_wordsearch.reader import remove_background
        cleaned = remove_background(warped)
        rows = cleaned.shape[0] // cell_px
        cols = cleaned.shape[1] // cell_px
        return [
            [
                self.read_cell(cleaned[r * cell_px:(r + 1) * cell_px,
                                       c * cell_px:(c + 1) * cell_px])
                for c in range(cols)
            ]
            for r in range(rows)
        ]
