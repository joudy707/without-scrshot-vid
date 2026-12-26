"""Independent CLI application for Bonus B1 (Arabic) and B2 (Free-Path).

P09 fixes included:
- StraightPathOverlay for B1 (independent straight capsules, no visual merging of shared
  endpoints like 'نور', uncertain dashed styling, cached low-res occlusion mask).
- Correct --mirror handling: recognition, tracking, and overlay projection ALWAYS run on
  the unmirrored frame; horizontal mirroring is applied strictly for display AFTER overlay
  projection and BEFORE readable HUD/status bar text.
- On-demand diagnostic capture via keyboard shortcut `g` (or `--save-diag` in single-image
  mode) saving raw frame, rectified grid, cells, body/dot segmentation, and voted matrix.

Usage:
    python -B -m bonus --mode free-path --source 0 --words bonus/data/words_free_path.txt
    python -B -m bonus --mode arabic --source 0 --words bonus/data/words_ar.txt
    python -B -m bonus --mode arabic-free-path --source 0 --words bonus/data/words_ar_free_path.txt
"""
import argparse
import os
import time
import cv2
import numpy as np

from ar_wordsearch.app import draw_hud, load_words, put_text
from ar_wordsearch.grid import detect_grid
from ar_wordsearch.reader import LetterReader
from ar_wordsearch.search import search_all
from ar_wordsearch.timing import FPSCounter, StageTimer
from ar_wordsearch.video_source import VideoSource

from .adapters import BonusPipeline
from .arabic import ArabicLetterReader, load_arabic_words
from .diagnostics import save_diagnostic_bundle
from .free_path import search_free_path_all
from .visualization import (
    FreePathOverlay,
    StraightPathOverlay,
    render_status_bar_unicode,
)


def _load_words_for_mode(mode, path):
    if mode in ("arabic", "arabic-free-path"):
        return load_arabic_words(path, strip_diacritics=True, normalize_variants=False)
    return load_words(path)


def _make_reader_for_mode(mode):
    if mode in ("arabic", "arabic-free-path"):
        return ArabicLetterReader()
    return LetterReader()


def _make_overlay_for_mode(mode, cell_px=None):
    kw = {"cell_px": cell_px} if cell_px is not None else {}
    if mode in ("free-path", "arabic-free-path"):
        return FreePathOverlay(**kw)
    return StraightPathOverlay(**kw)


def solve_single_image(frame, mode, words, save_out=None, cycle_n=0, mirror_display=False, save_diag_dir=None):
    """Deterministic single-image solver (recognition ALWAYS runs on unmirrored `frame`)."""
    res = detect_grid(frame)
    if not res.found:
        return {"found_grid": False, "reason": res.reason}

    reader = _make_reader_for_mode(mode)
    use_free_path = mode in ("free-path", "arabic-free-path")
    best = None
    for k in range(4):
        warped_rot = np.ascontiguousarray(np.rot90(res.warped, k))
        cands = reader.read_grid(warped_rot, res.cell_px)
        if use_free_path:
            nmap = res.neighbor_map() if k == 0 else None
            found, stats = search_free_path_all(
                cands, words, neighbor_map=nmap, tolerant=True, return_meta=True
            )
        else:
            found, stats = search_all(cands, words), None
        exact = sum(m is not None and not m["doubt"] for m in found.values())
        total = sum(m is not None for m in found.values())
        conf = float(np.mean([o[0][1] if o else 0.0 for row in cands for o in row]))
        key = (exact, total, conf)
        if best is None or key > best["key"]:
            best = dict(key=key, k=k, cands=cands, found=found, stats=stats)

    shown = frame.copy()
    ov = _make_overlay_for_mode(mode, cell_px=res.cell_px)
    if use_free_path:
        for _ in range(cycle_n):
            ov.cycle_next(words, best["found"])
        hint = "n: cycle"
    else:
        hint = "B1 AR"

    ov.build(best["found"], words, res.rows, res.cols, best["k"])
    ov.render(shown, res.quad, free=None)

    # Flip ONLY for display AFTER recognition & overlay projection!
    if mirror_display:
        shown = cv2.flip(shown, 1)

    render_status_bar_unicode(
        shown, words, best["found"],
        f"{mode.upper()} {res.rows}x{res.cols}", 0.0,
        overlay=ov if use_free_path else None, extra_hint=hint,
    )
    if save_out:
        os.makedirs(os.path.dirname(os.path.abspath(save_out)), exist_ok=True)
        cv2.imwrite(save_out, shown)

    matrix = [[o[0][0] if o else "." for o in row] for row in best["cands"]]
    diag_path = None
    if save_diag_dir:
        diag_path = save_diagnostic_bundle(
            save_diag_dir, mode, frame, res.warped, best["k"], reader, words,
            best["found"], voted_matrix=matrix, voted_cands=best["cands"], cell_px=res.cell_px,
        )

    return {
        "found_grid": True,
        "rows": res.rows,
        "cols": res.cols,
        "score": float(res.score),
        "rotation_k": int(best["k"]),
        "matrix": matrix,
        "found": best["found"],
        "stats": best["stats"],
        "annotated_image": shown,
        "diag_dir": diag_path,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="python -m bonus",
        description="Isolated Bonus Extensions for AR Word Search Solver (B1 Arabic, B2 Free-Path)",
    )
    ap.add_argument(
        "--mode",
        required=True,
        choices=["free-path", "arabic", "arabic-free-path"],
        help="Bonus mode to run",
    )
    ap.add_argument("--source", default="0", help="Camera index, video file, or image folder/file")
    ap.add_argument("--words", required=True, help="UTF-8 word list file (one word per line)")
    ap.add_argument("--mirror", action="store_true",
                    help="Display mirrored selfie view (recognition ALWAYS runs on unmirrored frame)")
    ap.add_argument("--snap-dir", default=os.path.join("results", "bonus", "snapshots"))
    ap.add_argument("--diag-dir", default=os.path.join("results", "bonus"))
    ap.add_argument("--save-diag", action="store_true",
                    help="Save diagnostic bundle (single-image mode)")
    ap.add_argument("--debug", action="store_true", help="Start with debug overlay enabled")
    ap.add_argument("--single-image", action="store_true",
                    help="Process --source as a single image file without opening a live loop")
    ap.add_argument("--save-out", default=None, help="Save annotated output image (single-image mode)")
    ap.add_argument("--cycle", type=int, default=0, help="Pre-cycle B2 alternative paths N times (single-image)")
    args = ap.parse_args(argv)

    words = _load_words_for_mode(args.mode, args.words)
    if not words:
        raise SystemExit(f"Error: no words loaded from '{args.words}'.")

    print(f"[BONUS:{args.mode}] Loaded {len(words)} words from {args.words}")

    if args.single_image:
        if not os.path.isfile(args.source):
            raise SystemExit(f"Error: image file not found: {args.source}")
        frame = cv2.imread(args.source)
        if frame is None:
            raise SystemExit(f"Error: could not read image: {args.source}")
        out = solve_single_image(
            frame, args.mode, words,
            save_out=args.save_out,
            cycle_n=args.cycle,
            mirror_display=args.mirror,
            save_diag_dir=args.diag_dir if args.save_diag else None,
        )
        if not out["found_grid"]:
            print("NO GRID:", out["reason"])
            raise SystemExit(2)
        print(f"Grid: {out['rows']}x{out['cols']}  score={out['score']:.2f}  k={out['rotation_k']}")
        if out["stats"] is not None:
            st = out["stats"]
            print(f"Free-path search: {st.elapsed_ms:.3f} ms, nodes={st.nodes_visited}, "
                  f"paths={st.total_paths_found}, mode={st.mode}, truncated={st.truncated_words}")
        for w in words:
            m = out["found"].get(w)
            if m:
                extra = f" paths={m.get('path_count', len(m.get('all', [m])))}" if "path_count" in m else ""
                doubt = " (doubt)" if m.get("doubt") else ""
                print(f"  FOUND {w}: cells={m['cells']}{extra}{doubt}")
            else:
                print(f"  MISS  {w}")
        if args.save_out:
            print(f"Saved annotated image -> {args.save_out}")
        if out["diag_dir"]:
            print(f"Saved diagnostic bundle -> {out['diag_dir']}")
        return

    use_free_path = args.mode in ("free-path", "arabic-free-path")
    reader = _make_reader_for_mode(args.mode)
    pipe = BonusPipeline(reader, words, use_free_path=use_free_path)
    src = VideoSource(args.source)
    timer, fps = StageTimer(), FPSCounter()
    overlay = _make_overlay_for_mode(args.mode)
    debug = args.debug
    paused, frame, printed = False, None, None
    os.makedirs(args.snap_dir, exist_ok=True)
    win_title = f"AR Word Search [BONUS: {args.mode}]"

    keys_msg = "Keys: q/ESC quit | space pause | s snapshot | g diag | r reset | d debug"
    if use_free_path:
        keys_msg += " | n cycle path"
    print(keys_msg)
    if args.mirror:
        print("Mirror mode: display flipped AFTER recognition & overlay projection.")

    try:
        while True:
            if not paused:
                with timer.stage("capture"):
                    ok, frame = src.read()
                if not ok:
                    break
                # ALWAYS run detection, tracking, and recognition on the UNMIRRORED frame!
                with timer.stage("pipeline"):
                    pipe.process(frame)
                fps.tick()

            shown = frame.copy()
            free = None
            if pipe.state == "TRACK":
                with timer.stage("occlusion"):
                    free = pipe.free_cells()
                with timer.stage("overlay"):
                    overlay.build(pipe.found, words, *pipe.size, pipe.k)
                    overlay.render(shown, pipe.draw_quad, free)

            if debug and pipe.quad is not None:
                color = (0, 255, 255) if pipe.tracker.misses else (0, 255, 0)
                cv2.polylines(shown, [pipe.quad.astype(np.int32)], True, color, 2)

            # Flip strictly for display AFTER overlay projection so text & letters stay uncorrupted
            if args.mirror:
                shown = cv2.flip(shown, 1)

            next_y = draw_hud(shown, fps.fps, timer, pipe.stage_ms, paused)
            if debug:
                put_text(shown, f"MODE: {args.mode} | STATE: {pipe.status()}", (10, next_y), scale=0.7)
                if free is not None:
                    info = f"match {pipe.align:.2f}  hidden {pipe.hidden_cells}  misses {pipe.tracker.misses}"
                    if pipe.search_stats is not None:
                        st = pipe.search_stats
                        info += f"  search {st.elapsed_ms:.1f}ms ({st.mode})"
                    put_text(shown, info, (10, next_y + 22), scale=0.55)

            hint = "n: cycle | g: diag" if use_free_path else "g: diag"
            render_status_bar_unicode(
                shown, words, pipe.found, pipe.status(), fps.fps,
                overlay=overlay if use_free_path else None, extra_hint=hint,
            )
            cv2.imshow(win_title, shown)

            if pipe.state == "TRACK" and pipe.matrix != printed:
                printed = pipe.matrix
                if use_free_path and pipe.search_stats is not None:
                    st = pipe.search_stats
                    print(f"[Search] {st.elapsed_ms:.2f} ms | nodes={st.nodes_visited} | "
                          f"paths={st.total_paths_found} | truncated={st.truncated_words}")
                for w in words:
                    m = pipe.found.get(w)
                    if m:
                        note = " (with doubt)" if m.get("doubt") else ""
                        pc = f" [{m.get('path_count', len(m.get('all', [m])))} paths]" if use_free_path else ""
                        print(f"  {w}: start={m['start']} end={m.get('end', m['cells'][-1])}{pc}{note}")
                    else:
                        print(f"  {w}: not found")

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key == ord(" "):
                paused = not paused
            elif key == ord("d"):
                debug = not debug
            elif key == ord("r"):
                pipe.reset()
                if use_free_path:
                    overlay.reset_indices()
                printed = None
            elif key == ord("n") and use_free_path and pipe.state == "TRACK":
                cycled = overlay.cycle_next(words, pipe.found)
                if cycled:
                    print("Cycled paths:", cycled)
                else:
                    print("No alternative paths available to cycle.")
            elif key == ord("s") and frame is not None:
                path = os.path.join(args.snap_dir, f"bonus_{args.mode}_{int(time.time() * 1000)}.png")
                cv2.imwrite(path, frame)
                print("Saved", path)
            elif key == ord("g") and frame is not None:
                d_path = save_diagnostic_bundle(
                    args.diag_dir, args.mode, frame, pipe.ref_warp, pipe.k,
                    reader, words, pipe.found,
                    voted_matrix=pipe.matrix,
                    voted_cands=pipe.final_cands,
                    stage_ms={**timer.ms, **pipe.stage_ms},
                )
                print("Saved diagnostic bundle ->", d_path)
    finally:
        print(f"Median FPS: {fps.median_fps:.1f} (target: >= 15)")
        src.release()
        cv2.destroyAllWindows()
