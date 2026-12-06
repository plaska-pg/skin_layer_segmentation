#!/usr/bin/env python3
"""
postprocess.py -- turn a raw SC/Epidermal prediction mask into a measured,
canonically-oriented region of interest, plus a side-by-side QA image.

Pipeline:
  1. rotate the full image and prediction mask in 90-degree steps using the
      trained orientation classifier (see rotate.py)
  2. detect follicles (YOLO-OBB) on the rotated image
  3. detect ROI boxes (YOLO-OBB roi_det) on the rotated image and score
      quality_sections even sections of each with the train_qual.py model
      (CSV 'quality' = mean section score, 1 worst - 3 best; 0 if no ROI detected)
  4. keep only SC/Epidermal pixels inside the union of ROI boxes (full frame
      if none detected) and outside the bottom follicle_mask_frac of each
      follicle box (cut parallel to the box's top edge)
  5. per-class elliptical opening then closing (sc_/epidermal_/gland_erod_dil_kernel_size_um),
      then drop SC/Epidermal components not within sc_epidermis_contact_gap_um of the other class
  6. measure each class - see measurement.py (perpendicular-to-tangent
      thickness on smoothed boundary curves, tortuosity)
  7. render a labeled composite: Original | Raw Prediction | Rotated
      Prediction | Follicles | ROI Boxes | Quality | ROI (masked + morph) |
      Epidermal Midline | Height Spine

Gland predictions are rotated and smoothed - never ROI/follicle masked or clipped.
"""

import os
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage.measure import label
from skimage.morphology import skeletonize

from config import CONFIG, repo_path
from measurement import (CSV_COLUMNS, SKELETON_METHOD, _bbox_slices, _distance_transform, _file_date, _layer_spine,
                         _u8, draw_gl_midline_panel, draw_spine_panel, measure_layers, overlay, skeleton_spine,
                         tissue_area_um2)

# Model code (torch, training.*) is imported where used, so this module also loads in the browser (Pyodide).

# um, not raw px: native pixel size varies with scan resolution (e.g. 0.26 vs
# 0.645 um/px), so a fixed px count means a different physical distance on
# different scans. Values come from base_config.yaml's postprocess section
# (fallback matches the codebase's existing 10px-at-0.645um/px convention).
_PP_CFG = CONFIG.get("postprocess", {})
SC_ERODE_DILATE_UM = _PP_CFG.get("sc_erod_dil_kernel_size_um", 5.0)
EPIDERMAL_ERODE_DILATE_UM = _PP_CFG.get("epidermal_erod_dil_kernel_size_um", 10.0)
GLAND_ERODE_DILATE_UM = _PP_CFG.get("gland_erod_dil_kernel_size_um", 0.0)
SC_EPIDERMIS_CONTACT_ENABLED = _PP_CFG.get("sc_epidermis_contact_enabled", True)
SC_EPIDERMIS_CONTACT_GAP_UM = _PP_CFG.get("sc_epidermis_contact_gap_um", 5.0)
LATERAL_CLIP_FRAC = _PP_CFG.get("lateral_clip_frac", 0.10)  # fraction of the tissue band's spine arc length trimmed per end
ROTATION_WEIGHTS = repo_path(_PP_CFG.get("rotation_weights", "models/rotate_model.pt"))
ROTATION_DEVICE = _PP_CFG.get("rotation_device", "auto")
FOLLICLE_ENABLED = _PP_CFG.get("follicle_enabled", True)
FOLLICLE_WEIGHTS = repo_path(_PP_CFG.get("follicle_weights", "models/follicle_det_v4.pt"))
FOLLICLE_DEVICE = _PP_CFG.get("follicle_device", "auto")
FOLLICLE_CONF = _PP_CFG.get("follicle_conf", 0.25)
FOLLICLE_MAX_SIDE = _PP_CFG.get("follicle_max_side", 1024)
FOLLICLE_IMGSZ = _PP_CFG.get("follicle_imgsz", 1024)
FOLLICLE_PADDING_UM = _PP_CFG.get("follicle_padding_um", 0.0)
FOLLICLE_MASK_FRAC = _PP_CFG.get("follicle_mask_frac", 0.8)
ROI_ENABLED = _PP_CFG.get("roi_enabled", True)
ROI_WEIGHTS = repo_path(_PP_CFG.get("roi_weights", "models/roi_det_v3.pt"))
ROI_DEVICE = _PP_CFG.get("roi_device", "auto")
ROI_CONF = _PP_CFG.get("roi_conf", 0.25)
ROI_MAX_SIDE = _PP_CFG.get("roi_max_side", 1024)
ROI_IMGSZ = _PP_CFG.get("roi_imgsz", 1024)
QUALITY_ENABLED = _PP_CFG.get("quality_enabled", True)
QUALITY_WEIGHTS = repo_path(_PP_CFG.get("quality_weights", "models/qual_v2.pt"))
QUALITY_DEVICE = _PP_CFG.get("quality_device", "auto")
QUALITY_SECTIONS = _PP_CFG.get("quality_sections", 5)
CROP_MARGIN_UM = 200  # context kept around the tissue band in the measurement/spine panels
PANEL_H = 480  # steps composite panel height
# Pyodide's OpenCV is ~5-30x slower than these exact replacements for large ellipse kernels
IN_BROWSER = sys.platform == "emscripten"


def _component_spines(mask: np.ndarray):
    """Ordered medial-axis spine (ys, xs) of each 8-connected component of mask, in image coords."""
    box = _bbox_slices(mask, pad=0)
    if box is None:
        return []
    oy, ox = box[0].start, box[1].start
    labels = label(mask[box], connectivity=2)
    spines = []
    for comp_id, sl in enumerate(ndi.find_objects(labels), start=1):
        # pad so the distance transform sees background at the crop edge
        filled = np.pad(ndi.binary_fill_holes(labels[sl] == comp_id), 1)
        _, _, (pys, pxs) = skeleton_spine(skeletonize(filled, method=SKELETON_METHOD), _distance_transform(filled))
        if len(pxs):
            spines.append((pys + sl[0].start + oy - 1, pxs + sl[1].start + ox - 1))
    return spines


def lateral_clip_keep(sc_mask: np.ndarray, gl_mask: np.ndarray, frac: float = LATERAL_CLIP_FRAC) -> np.ndarray:
    """False where SC/Epidermis tissue lies within frac of the band's total arc length of
    either end, True elsewhere. Arc length runs along the Epidermis spine (not image
    columns) so tips that curl back over the band are trimmed at their true ends; every
    pixel takes the arc length of its nearest spine pixel. Epidermis pieces split by
    follicle/ROI masking are chained left to right into one coordinate."""
    band = np.logical_or(sc_mask, gl_mask)
    if frac <= 0 or not band.any():
        return np.ones(sc_mask.shape, bool)
    spines = _component_spines(np.asarray(gl_mask, dtype=bool) if gl_mask.any() else band)
    spines.sort(key=lambda p: p[1].mean())

    all_ys, all_xs, all_s = [], [], []
    offset, chain_end = 0.0, None
    for i, (ys, xs) in enumerate(spines):
        a, b = np.array([ys[0], xs[0]], float), np.array([ys[-1], xs[-1]], float)
        if chain_end is None:
            # first piece starts at its end farther from the next piece
            nxt = np.array([spines[i + 1][0].mean(), spines[i + 1][1].mean()]) if len(spines) > 1 else a
            flip = np.linalg.norm(b - nxt) > np.linalg.norm(a - nxt)
        else:
            flip = np.linalg.norm(b - chain_end) < np.linalg.norm(a - chain_end)
        if flip:
            ys, xs, b = ys[::-1], xs[::-1], a
        steps = np.hypot(np.diff(xs.astype(float)), np.diff(ys.astype(float)))
        s = offset + np.concatenate([[0.0], np.cumsum(steps)])
        all_ys.append(ys)
        all_xs.append(xs)
        all_s.append(s)
        offset, chain_end = s[-1], b
    total = offset
    if total <= 0:
        return np.ones(sc_mask.shape, bool)
    ys, xs, s = np.concatenate(all_ys), np.concatenate(all_xs), np.concatenate(all_s)

    rows, cols = np.nonzero(band.any(axis=1))[0], np.nonzero(band.any(axis=0))[0]
    r0, r1, c0, c1 = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1
    src = np.ones((r1 - r0, c1 - c0), np.uint8)
    src[ys - r0, xs - c0] = 0
    del band
    _, lab = cv2.distanceTransformWithLabels(src, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    del src
    lut = np.zeros(int(lab.max()) + 1)
    lut[lab[ys - r0, xs - c0]] = s
    inside = ((lut >= frac * total) & (lut <= (1 - frac) * total))[lab]
    del lab
    keep = np.ones(sc_mask.shape, bool)
    sub = keep[r0:r1, c0:c1]
    np.logical_or(sc_mask[r0:r1, c0:c1], gl_mask[r0:r1, c0:c1], out=sub)
    np.logical_not(sub, out=sub)
    sub |= inside
    return keep


# ----------------------------------------------------------------------------
# morphology
# ----------------------------------------------------------------------------

def _boundary(mask: np.ndarray) -> np.ndarray:
    """Pixels of mask with an in-frame 4-neighbour outside it."""
    b = np.zeros_like(mask)
    b[1:] |= mask[1:] > mask[:-1]
    b[:-1] |= mask[:-1] > mask[1:]
    b[:, 1:] |= mask[:, 1:] > mask[:, :-1]
    b[:, :-1] |= mask[:, :-1] > mask[:, 1:]
    return b


def _stamp_dilate(mask: np.ndarray, kernel: np.ndarray, inplace: bool = False) -> np.ndarray:
    """cv2.dilate(mask, kernel) for a bool mask and a kernel with one run of ones per row,
    by stamping the kernel's row runs at boundary pixels (cost ~ boundary length, not frame area).
    Output rows are done in bands, so memory doesn't grow with boundary length x kernel height.
    inplace: mask itself receives the result."""
    h, w = mask.shape
    ay, ax = kernel.shape[0] // 2, kernel.shape[1] // 2
    qy, qx = np.nonzero(_boundary(mask))  # row-major: qy ascending
    if not qy.size:
        return mask
    # (row offset, x0 offset, x1 offset) of each kernel row's run of ones, as stamped at a boundary pixel
    runs = [(i - ay, cols[-1] - ax, cols[0] - ax - 1) for i, row in enumerate(kernel)
            if (cols := np.flatnonzero(row)).size]
    lo, hi = min(r[0] for r in runs), max(r[0] for r in runs)
    out = mask if inplace else mask.copy()
    band = 256
    for r0 in range(max(0, int(qy[0]) - hi), min(h, int(qy[-1]) - lo + 1), band):
        r1 = min(r0 + band, h)
        # boundary pixels whose stamps reach rows [r0, r1)
        i0, i1 = np.searchsorted(qy, [r0 + lo, r1 + hi])
        if i0 == i1:
            continue
        by, bx = qy[i0:i1], qx[i0:i1]
        starts, ends = [], []
        for dy, d0, d1 in runs:
            y = by - dy
            ok = (y >= r0) & (y < r1)
            row = (y[ok] - r0) * (w + 1)
            starts.append(row + np.clip(bx[ok] - d0, 0, w))
            ends.append(row + np.clip(bx[ok] - d1, 0, w))
        n = (r1 - r0) * (w + 1)
        diff = (np.bincount(np.concatenate(starts), minlength=n)
                - np.bincount(np.concatenate(ends), minlength=n)).reshape(r1 - r0, w + 1)
        out[r0:r1] |= np.cumsum(diff, axis=1, dtype=np.int32)[:, :w] > 0
    return out


def _stamp_erode(mask: np.ndarray, kernel: np.ndarray, inplace: bool = False) -> np.ndarray:
    out = np.logical_not(mask, out=mask) if inplace else ~mask
    out = _stamp_dilate(out, kernel[::-1, ::-1], inplace=True)
    return np.logical_not(out, out=out)


def kernel_px(size_um: float, um_per_px: float) -> int:
    """Kernel diameter in native px (forced odd); <= 1 means no-op."""
    size = int(round(size_um / um_per_px)) if size_um > 0 else 0
    return size + 1 if size > 1 and size % 2 == 0 else size


def erode_dilate(mask: np.ndarray, size_px: int) -> np.ndarray:
    """Elliptical opening (removes specks/jagged edges) then closing (bridges small gaps)."""
    if size_px <= 1 or not mask.any():
        return mask
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size_px, size_px))
    if IN_BROWSER:
        mask = np.asarray(mask, dtype=bool)
        out = _stamp_dilate(_stamp_erode(mask, kernel), kernel, inplace=True)
        return _stamp_erode(_stamp_dilate(out, kernel, inplace=True), kernel, inplace=True)
    out = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, kernel)
    return cv2.morphologyEx(out, cv2.MORPH_CLOSE, kernel).astype(bool)


def keep_touching_components(sc: np.ndarray, gl: np.ndarray, gap_px: int):
    """Keeps only SC components within gap_px of Epidermis, and vice versa (8-connected)."""
    if not sc.any() or not gl.any():
        return sc, gl
    size = 2 * max(int(gap_px), 0) + 3
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))

    def _filter(mask, other):
        # only mask's bbox matters: dilate `other` on that bbox + the kernel radius
        box = _bbox_slices(mask, pad=0)
        grown = _bbox_slices(mask, pad=size)
        sub = other[grown]
        near = (_stamp_dilate(np.array(sub, bool), kernel, inplace=True) if IN_BROWSER
                else cv2.dilate(_u8(sub), kernel).view(bool))
        near = near[box[0].start - grown[0].start:box[0].stop - grown[0].start,
                    box[1].start - grown[1].start:box[1].stop - grown[1].start]
        m = np.ascontiguousarray(mask[box])
        _, labels = cv2.connectedComponents(_u8(m), connectivity=8)
        hit = np.zeros(int(labels.max()) + 1, bool)
        hit[labels[near & m]] = True
        hit[0] = False
        out = np.zeros_like(mask)
        out[box] = hit[labels]
        return out

    return _filter(sc, gl), _filter(gl, sc)


# ----------------------------------------------------------------------------
# rotation
# ----------------------------------------------------------------------------

_rotation_model_cache = {}


def rotate_k(img, k):
    """Rotate img by k*90 degrees clockwise (same as training.rotation.rotate.rotate_k, which needs torch)."""
    return np.ascontiguousarray(np.rot90(img, k=-k))


def _get_rotation_model(weights_path: str = ROTATION_WEIGHTS, device_str: str = ROTATION_DEVICE):
    """Lazily loads+caches the rotate.py orientation classifier (one entry
    per distinct weights/device combo) so repeated process_image calls don't
    reload it from disk each time."""
    key = (weights_path, device_str)
    if key not in _rotation_model_cache:
        import torch
        from training.rotation.rotate import build_model, pick_device
        device = pick_device(device_str)
        ckpt = torch.load(weights_path, map_location=device)
        model = build_model(ckpt["backbone"], pretrained=False).to(device)
        model.load_state_dict(ckpt["model"])
        model.eval()
        _rotation_model_cache[key] = (model, device, ckpt.get("size", 224))
    return _rotation_model_cache[key]


def canonical_k(img: np.ndarray, k: int = None) -> int:
    """Quarter turns (clockwise) that make img upright: the rotate.py classifier's inverse of its
    predicted rotation, as rotate.py's own predict() uses; a given `k` is returned as is."""
    if k is None:
        from training.rotation.rotate import predict_orientation
        model, device, size = _get_rotation_model()
        k = (4 - predict_orientation(model, img, size, device)) % 4
    return k


def rotate_to_canonical(img: np.ndarray, sc_mask: np.ndarray, gl_mask: np.ndarray, k: int = None):
    """Uses the trained rotate.py classifier to predict how far img was
    rotated from its upright orientation, then applies the same inverse
    quarter-turn correction rotate.py's own predict() uses. A given `k`
    (the correction, e.g. predicted in the browser) skips the classifier."""
    k = canonical_k(img, k)
    return rotate_k(img, k), rotate_k(sc_mask, k), rotate_k(gl_mask, k), k


# ----------------------------------------------------------------------------
# YOLO-OBB detection (follicles, ROI)
# ----------------------------------------------------------------------------

_obb_model_cache = {}
# predict.py runs process_image in a ThreadPoolExecutor; ultralytics predict isn't thread-safe
_obb_lock = threading.Lock()


def _get_obb_model(weights_path: str, device_str: str, name: str):
    """Lazily loads+caches a YOLO-OBB detector. Returns (model, device) or
    None (warning printed once) if the weights or ultralytics are unavailable,
    so the pipeline still runs without that detector."""
    key = (weights_path, device_str)
    if key not in _obb_model_cache:
        model = None
        if not Path(weights_path).exists():
            print(f"WARNING: {name} weights not found at {weights_path}; skipping {name} detection", flush=True)
        else:
            try:
                from ultralytics import YOLO
                from training.rotation.rotate import pick_device
                model = (YOLO(weights_path), str(pick_device(device_str)))
            except ImportError:
                print(f"WARNING: ultralytics not installed; skipping {name} detection", flush=True)
        _obb_model_cache[key] = model
    return _obb_model_cache[key]


def detect_obb(img_bgr: np.ndarray, weights_path: str, device_str: str, conf: float,
               max_side: int, imgsz: int, name: str = "OBB"):
    """Returns a list of (quad, conf) with quad a 4x2 float array of OBB
    corners in img_bgr's pixel coordinates, or None if no detector is available."""
    with _obb_lock:
        loaded = _get_obb_model(weights_path, device_str, name)
        if loaded is None:
            return None
        model, device = loaded
        # same downscale as annotate_boxes.load_scaled, which built the training set
        h, w = img_bgr.shape[:2]
        f = min(1.0, max_side / max(h, w))
        small = cv2.resize(img_bgr, (round(w * f), round(h * f)), interpolation=cv2.INTER_AREA) if f < 1 else img_bgr
        r = model.predict(small, imgsz=imgsz, conf=conf, device=device, verbose=False)[0]
    quads = r.obb.xyxyxyxy.cpu().numpy() / f
    return list(zip(quads, r.obb.conf.cpu().numpy().tolist()))


def detect_follicles(img_bgr: np.ndarray, um_per_px: float, weights_path: str, device_str: str, conf: float,
                     max_side: int, imgsz: int):
    """detect_obb, except weights trained on fixed-um/px tiles run on tiles of img_bgr at that scale."""
    with _obb_lock:
        loaded = _get_obb_model(weights_path, device_str, "follicle")
        if loaded is None:
            return None
        model, device = loaded
        from training.detection.follicle_tiles import detect_tiled, tile_scale
        scale = tile_scale(model)
        if scale:
            return detect_tiled(model, img_bgr, um_per_px, scale, conf, device)
    return detect_obb(img_bgr, weights_path, device_str, conf, max_side, imgsz, name="follicle")


def roi_mask(shape, boxes) -> np.ndarray:
    """Bool mask of the union of all ROI oriented boxes."""
    mask = np.zeros(shape[:2], np.uint8)
    for quad, _ in boxes:
        cv2.fillPoly(mask, [np.round(quad).astype(np.int32).reshape(-1, 1, 2)], 1)
    return mask.astype(bool)


def pad_obb(quad: np.ndarray, padding_px: float) -> np.ndarray:
    """Expand every edge of a cyclic oriented rectangle by padding_px."""
    quad = np.asarray(quad, np.float64)
    if padding_px <= 0:
        return quad
    edges = np.roll(quad, -1, axis=0) - quad
    lengths = np.linalg.norm(edges, axis=1, keepdims=True)
    directions = np.divide(edges, lengths, out=np.zeros_like(edges), where=lengths > 0)
    return quad + padding_px * (np.roll(directions, 1, axis=0) - directions)


def follicle_mask(shape, follicles, frac: float = FOLLICLE_MASK_FRAC) -> np.ndarray:
    """Bool mask of the bottom frac of each follicle's oriented box, cut by a
    line parallel to its top edge, in the frame the quads were detected in."""
    h, w = shape[:2]
    mask = np.zeros((h, w), bool)
    if not follicles or frac <= 0:
        return mask
    frac = min(frac, 1.0)
    for quad, _ in follicles:
        quad = np.asarray(quad, np.float64)
        # OBB corners are cyclic: the top edge is the one with the highest midpoint
        i = int(np.argmin([quad[j, 1] + quad[(j + 1) % 4, 1] for j in range(4)]))
        p_a, p_b, q_b, q_a = quad[[i, (i + 1) % 4, (i + 2) % 4, (i + 3) % 4]]
        t = 1.0 - frac
        region = np.array([p_a + t * (q_a - p_a), p_b + t * (q_b - p_b), q_b, q_a])
        x0 = max(0, int(np.floor(region[:, 0].min())))
        x1 = min(w, int(np.ceil(region[:, 0].max())) + 1)
        y0 = max(0, int(np.floor(region[:, 1].min())))
        y1 = min(h, int(np.ceil(region[:, 1].max())) + 1)
        if x0 >= x1 or y0 >= y1:
            continue
        local = np.zeros((y1 - y0, x1 - x0), np.uint8)
        pts = np.round(region - [x0, y0]).astype(np.int32)
        cv2.fillPoly(local, [pts.reshape(-1, 1, 2)], 1)
        mask[y0:y1, x0:x1] |= local.astype(bool)
    return mask


def draw_obb_panel(img: np.ndarray, boxes, shaded: np.ndarray = None, color=(0, 255, 255)) -> np.ndarray:
    panel = img.copy()
    if shaded is not None and shaded.any():
        shade = np.zeros_like(panel)
        shade[shaded] = color
        panel[shaded] = cv2.addWeighted(panel, 0.6, shade, 0.4, 0)[shaded]
    # composite downsizes panels to ~480px tall, so scale strokes to survive that
    s = max(1.0, max(panel.shape[:2]) / 1000)
    thickness, font_scale = max(2, int(round(3 * s))), 0.6 * s
    for quad, c in boxes:
        pts = np.round(quad).astype(np.int32)
        cv2.polylines(panel, [pts.reshape(-1, 1, 2)], True, color, thickness, cv2.LINE_AA)
        x, y = pts[:, 0].min(), max(int(pts[:, 1].min()) - thickness, int(20 * s))
        cv2.putText(panel, f"{c:.2f}", (int(x), y), cv2.FONT_HERSHEY_SIMPLEX, font_scale, color,
                    max(1, thickness // 2), cv2.LINE_AA)
    return panel


# ----------------------------------------------------------------------------
# section quality (training/quality/train_qual.py)
# ----------------------------------------------------------------------------

_quality_model_cache = {}
_quality_lock = threading.Lock()


def _get_quality_model(weights_path: str, device_str: str):
    """Lazily loads+caches the section quality model; (model, ckpt, device) or
    None (warning printed once) if the weights are missing."""
    key = (weights_path, device_str)
    if key not in _quality_model_cache:
        loaded = None
        if not Path(weights_path).exists():
            print(f"WARNING: quality weights not found at {weights_path}; skipping quality scoring", flush=True)
        else:
            from training.quality.train_qual import load_model
            from training.rotation.rotate import pick_device
            device = pick_device(device_str)
            model, ckpt = load_model(weights_path, device)
            loaded = (model, ckpt, device)
        _quality_model_cache[key] = loaded
    return _quality_model_cache[key]


def score_sections(img_bgr: np.ndarray, rois, n_sections: int, weights_path: str, device_str: str):
    """Splits each ROI quad into n_sections even sections along its long axis and
    scores each (expected rating, 1 worst - 3 best). Returns (scores, quads) with
    quads in img_bgr's pixel coordinates, or None if no quality model is available."""
    from training.qc_sections import mode_of, section_tiles
    from training.quality.train_qual import predict_tiles
    with _quality_lock:
        loaded = _get_quality_model(weights_path, device_str)
        if loaded is None:
            return None
        model, ckpt, device = loaded
        # same downscale as annotate_boxes.load_scaled, which built the training crops
        tiles, quads = section_tiles(img_bgr, rois, n_sections, ckpt["max_side"], ckpt["imgsz"], mode_of(ckpt),
                                     ckpt.get("letterbox", True))
        scores, _, _ = predict_tiles(model, tiles, device)
    return scores, quads


def draw_quality_panel(img: np.ndarray, scores, quads) -> np.ndarray:
    """Sections filled red (1) -> yellow (2) -> green (3) by score, outlined and labelled."""
    from training.qc_sections import score_color
    fill = img.copy()
    for s, q in zip(scores, quads):
        cv2.fillPoly(fill, [np.round(q).astype(np.int32).reshape(-1, 1, 2)], score_color(s))
    panel = cv2.addWeighted(fill, 0.35, img, 0.65, 0)
    # composite downsizes panels to ~480px tall, so scale strokes to survive that
    sc = max(1.0, max(panel.shape[:2]) / 1000)
    thickness, font_scale = max(2, int(round(2 * sc))), 0.6 * sc
    for s, q in zip(scores, quads):
        pts = np.round(q).astype(np.int32)
        cv2.polylines(panel, [pts.reshape(-1, 1, 2)], True, (40, 40, 40), thickness, cv2.LINE_AA)
        label = f"{s:.1f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
        cx, cy = pts.mean(axis=0)
        org = (int(cx) - tw // 2, int(cy) + th // 2)
        cv2.putText(panel, label, org, cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
        cv2.putText(panel, label, org, cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)
    return panel


# ----------------------------------------------------------------------------
# visualisation
# ----------------------------------------------------------------------------

def _label_panel(img: np.ndarray, text: str, bar_h: int = 28) -> np.ndarray:
    bar = np.full((bar_h, img.shape[1], 3), 255, np.uint8)
    cv2.putText(bar, text, (6, bar_h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (20, 20, 20), 1, cv2.LINE_AA)
    return np.vstack([bar, img])


def _fit_height(panel: np.ndarray, target_h: int = 480) -> np.ndarray:
    h, w = panel.shape[:2]
    if h == target_h:
        return panel
    return cv2.resize(panel, (max(1, int(round(w * target_h / h))), target_h))


def _shrink(img: np.ndarray, target_h: int = PANEL_H):
    """img downscaled (INTER_AREA) to target_h rows, never upscaled; returns (img, (w, h))."""
    h, w = img.shape[:2]
    if h <= target_h:
        return img, (w, h)
    size = (max(1, round(w * target_h / h)), target_h)
    return cv2.resize(img, size, interpolation=cv2.INTER_AREA), size


def _shrink_mask(mask: np.ndarray, size, shape=None, region=None) -> np.ndarray:
    """Bool mask resized (nearest) to size=(w, h); with `region`, mask is that crop of a frame of `shape`."""
    if region is not None:
        full = np.zeros(shape[:2], bool)
        full[region] = mask
        mask = full
    if mask.shape[1::-1] == tuple(size):
        return mask
    return cv2.resize(mask.view(np.uint8), size, interpolation=cv2.INTER_NEAREST).astype(bool)


def _scale_boxes(boxes, fxy):
    return [(np.asarray(q, np.float64) * fxy, c) for q, c in boxes]


def work_size(w: int, h: int, um_per_px: float, work_um_per_px: float):
    """(w, h) a w x h image at um_per_px is postprocessed at when downscaled to work_um_per_px,
    or None if it isn't finer than that (or either is unset)."""
    if not work_um_per_px or not um_per_px or um_per_px >= work_um_per_px * 0.99:
        return None
    f = um_per_px / work_um_per_px
    return max(1, round(w * f)), max(1, round(h * f))


def _tissue_region(masks, um_per_px: float, min_pad_px: int):
    """Slices of the masks' joint bounding box plus a CROP_MARGIN_UM margin (at least min_pad_px + 16,
    so morphology / contact filter / EDJ border tests give the same result as on the whole frame)."""
    union = np.zeros(masks[0].shape[:2], bool)
    for m in masks:
        union |= m
    return _bbox_slices(union, pad=max(round(CROP_MARGIN_UM / um_per_px), int(min_pad_px) + 16))


def make_composite(panels, target_h: int = 480) -> np.ndarray:
    """panels: list of (label, image_bgr). Resized to a common height and
    stacked horizontally with a caption bar above each."""
    labeled = []
    for name, panel in panels:
        labeled.append(_label_panel(_fit_height(panel, target_h), name))
    max_h = max(p.shape[0] for p in labeled)
    labeled = [cv2.copyMakeBorder(p, 0, max_h - p.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
               for p in labeled]
    sep = np.zeros((max_h, 4, 3), np.uint8)
    parts = []
    for i, p in enumerate(labeled):
        if i:
            parts.append(sep)
        parts.append(p)
    return np.hstack(parts)


# ----------------------------------------------------------------------------
# YOLO-seg label export
# ----------------------------------------------------------------------------

def mask_to_yolo_polygons(mask: np.ndarray, min_area_px: float = 20.0, frame=None):
    """Yields one (N, 2) array of (x, y) points per external contour of mask,
    normalised to [0, 1] by the mask's own width/height - same convention as
    dataset/labels/*.txt. Contours smaller than min_area_px (specks/noise)
    are dropped; holes are not represented (RETR_EXTERNAL only).
    `frame` = (x0, y0, w, h): mask is the crop at (x0, y0) of a w x h image (all its pixels inside the crop)."""
    x0, y0, w, h = frame or (0, 0, mask.shape[1], mask.shape[0])
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE,
                                   offset=(int(x0), int(y0)))
    for c in contours:
        if len(c) < 3 or cv2.contourArea(c) < min_area_px:
            continue
        pts = c.reshape(-1, 2).astype(np.float64)
        pts[:, 0] /= w
        pts[:, 1] /= h
        yield pts


def write_yolo_labels(pred_mask: np.ndarray, class_index: dict, out_path: Path, min_area_px: float = 20.0,
                      frame=None) -> None:
    """Writes pred_mask's per-class contours as YOLO-seg polygon lines (same
    format/class-id convention as dataset/labels/*.txt): one line per polygon,
    '<class_id 0-indexed> x1 y1 x2 y2 ...' with coordinates normalised [0, 1].
    `frame`: see mask_to_yolo_polygons."""
    lines = []
    for name, idx in class_index.items():
        for pts in mask_to_yolo_polygons(pred_mask == idx, min_area_px, frame):
            coords = " ".join(f"{v:.6f}" for v in pts.flatten())
            lines.append(f"{idx - 1} {coords}")
    out_path.write_text("\n".join(lines) + ("\n" if lines else ""))


def long_path(p) -> Path:
    """Extended-length (\\\\?\\) form of p on Windows so paths over MAX_PATH (260) still open."""
    if os.name != "nt":
        return Path(p)
    s = os.path.abspath(str(p))  # not resolve(): don't follow OneDrive shortcut reparse points
    if s.startswith("\\\\?\\"):
        return Path(s)
    if s.startswith("\\\\"):
        return Path("\\\\?\\UNC\\" + s[2:])
    return Path("\\\\?\\" + s)


def encode_jpg(img: np.ndarray, quality: int) -> bytes:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("could not encode a JPEG")
    return buf.tobytes()


def imwrite_jpg(path, img: np.ndarray, quality: int) -> None:
    """cv2.imwrite can't open long or \\\\?\\ paths, so encode in memory and write via Python."""
    Path(path).write_bytes(encode_jpg(img, quality))


# ----------------------------------------------------------------------------
# orchestration
# ----------------------------------------------------------------------------

class _StageLog:
    """Prints '<stem>: <msg> (<secs since previous lap>s)'; total() = secs since creation."""

    def __init__(self, stem: str):
        self.stem = stem
        self.start = self.last = time.perf_counter()

    def __call__(self, msg: str):
        now = time.perf_counter()
        print(f"{self.stem}: {msg} ({now - self.last:.1f}s)", flush=True)
        self.last = now

    def total(self) -> float:
        return time.perf_counter() - self.start


def measure_rotated(rot_img: np.ndarray, rot_sc: np.ndarray, rot_gl: np.ndarray, rot_gland, keep: np.ndarray,
                    um_per_px: float, lateral_clip_frac: float, source_path: Path = None, log=None,
                    spine_panel: bool = True, encode_panel: bool = False):
    """Lateral clip + measure_layers on canonically rotated masks; `keep` = False where the
    tissue was cut artificially (ROI / follicles). Returns (row_extra, measurement_panel, spine_panel);
    spine_panel is None when not requested. encode_panel: measurement_panel as JPEG bytes (quality 90),
    encoded before the spine panel is drawn (two whole-slide panels at once may not fit in the browser)."""
    log = log or (lambda msg: None)
    # spines first, then clip: build each layer's medial-axis spine on the full
    # rotated mask so the lateral clip can't carve cut-edges into the skeleton,
    # then keep only the unclipped portion as the mean-height denominator.
    lat_keep = lateral_clip_keep(rot_sc, rot_gl, lateral_clip_frac)
    log(f"lateral clip ({int((~lat_keep & (rot_sc | rot_gl)).sum())} px trimmed)")
    sc_spine, sc_len = _layer_spine(np.asarray(rot_sc, dtype=bool), keep_mask=lat_keep)
    gl_spine, gl_len = _layer_spine(np.asarray(rot_gl, dtype=bool), keep_mask=lat_keep)
    log("layer spines")
    meas_sc, meas_gl = rot_sc & lat_keep, rot_gl & lat_keep
    cut_mask = ~keep | ~lat_keep
    del lat_keep
    row_extra, measurement_panel, spine_cache = measure_layers(
        rot_img, meas_sc, meas_gl, um_per_px, date=_file_date(source_path),
        spines={"SC": sc_spine, "Epidermal": gl_spine},
        lengths_px={"SC": sc_len, "Epidermal": gl_len},
        gland_mask=rot_gland, cut_mask=cut_mask)
    del cut_mask, sc_spine, gl_spine
    if encode_panel:
        measurement_panel = encode_jpg(measurement_panel, 90)
    log("measure_layers (skeleton, sides, EDJ, stats, measurement panel)")
    if not spine_panel:
        return row_extra, measurement_panel, None

    sc_stats = {"mean_height": row_extra["SC mean height"], "area": row_extra["SC area"]}
    gl_stats = {"mean_height": row_extra["Epidermal mean height"], "area": row_extra["Epidermal area"]}
    spine_panel = draw_spine_panel(rot_img, meas_sc, meas_gl, sc_stats, gl_stats, um_per_px,
                                   spines=spine_cache["spines"], lengths_px=spine_cache["lengths_px"],
                                   edj=spine_cache["edj"])
    log("spine panel")
    return row_extra, measurement_panel, spine_panel


def remeasure_labels(orig_bgr: np.ndarray, label_mask: np.ndarray, class_index: dict, um_per_px: float,
                     lateral_clip_frac: float = LATERAL_CLIP_FRAC, source_path: Path = None, k: int = None):
    """Measures user-edited segmentations as they are: no ROI / follicle masking or morphology.
    `label_mask` holds class_index values; `k` = known rotation correction (else predicted).
    `orig_bgr` / `label_mask` may be one-item lists, emptied as in process_image.
    Returns (row_extra, measurement_panel, corrected_overlay), or None if SC or Epidermis is empty."""
    orig_bgr = orig_bgr.pop() if isinstance(orig_bgr, list) else orig_bgr
    label_mask = label_mask.pop() if isinstance(label_mask, list) else label_mask
    sc_id = class_index["SC"]
    gl_id = class_index.get("Epidermis", class_index.get("Epidermal", class_index.get("Granular Layer")))
    gland_id = class_index.get("gland", class_index.get("glands"))
    sc, gl = label_mask == sc_id, label_mask == gl_id
    if not sc.any() or not gl.any():
        return None
    rot_img, rot_sc, rot_gl, k = rotate_to_canonical(orig_bgr, sc, gl, k)
    rot_gland = rotate_k(label_mask == gland_id, k) if gland_id is not None else None
    del orig_bgr, label_mask, sc, gl
    masks = {"SC": rot_sc, "Epidermal": rot_gl}
    if rot_gland is not None:
        masks["gland"] = rot_gland
    region = _tissue_region(list(masks.values()), um_per_px, 0)
    row_extra, measurement_panel, _ = measure_rotated(
        rot_img[region], rot_sc[region], rot_gl[region], None if rot_gland is None else rot_gland[region],
        np.ones(rot_sc[region].shape, bool), um_per_px, lateral_clip_frac, source_path, spine_panel=False)
    # the steps pane is shown 480 px tall, so draw it at that size instead of full resolution
    small, size = _shrink(rot_img)
    return row_extra, measurement_panel, overlay(small, {n: _shrink_mask(m, size) for n, m in masks.items()})


def process_image(stem: str, folder_name: str, orig_bgr: np.ndarray, pred_mask: np.ndarray,
                   class_index: dict, um_per_px: float, out_dir: Path, source_path: Path = None,
                   postprocess_config: dict = None, return_visuals: bool = False,
                   write_outputs: bool = True, seg_path: Path = None):
    """Runs the full rotate -> detect follicles/ROI -> mask -> morph -> measure
    pipeline for one image, writes the labeled composite QA image, and returns
    a CSV row dict (or None if SC or Epidermis is empty after masking).
    `source_path`, if given, is the original image file - its last-modified
    date is used for the CSV's 'date' column. `seg_path`, if given, receives
    the postprocessed segmentation as YOLO-seg polygons in the original frame.
    `orig_bgr` / `pred_mask` may each be passed as a one-item list, which is emptied so they are
    freed once rotated (whole slides in the browser's 4 GB memory)."""
    orig_bgr = orig_bgr.pop() if isinstance(orig_bgr, list) else orig_bgr
    pred_mask = pred_mask.pop() if isinstance(pred_mask, list) else pred_mask
    settings = postprocess_config or {}
    sc_kernel_um = settings.get("sc_erod_dil_kernel_size_um", SC_ERODE_DILATE_UM)
    gl_kernel_um = settings.get("epidermal_erod_dil_kernel_size_um", EPIDERMAL_ERODE_DILATE_UM)
    gland_kernel_um = settings.get("gland_erod_dil_kernel_size_um", GLAND_ERODE_DILATE_UM)
    lateral_clip_frac = settings.get("lateral_clip_frac", LATERAL_CLIP_FRAC)
    contact_enabled = settings.get("sc_epidermis_contact_enabled", SC_EPIDERMIS_CONTACT_ENABLED)
    contact_gap_um = settings.get("sc_epidermis_contact_gap_um", SC_EPIDERMIS_CONTACT_GAP_UM)
    follicle_enabled = settings.get("follicle_enabled", FOLLICLE_ENABLED)
    follicle_padding_um = settings.get("follicle_padding_um", FOLLICLE_PADDING_UM)
    follicle_mask_frac = settings.get("follicle_mask_frac", FOLLICLE_MASK_FRAC)
    roi_enabled = settings.get("roi_enabled", ROI_ENABLED)
    quality_enabled = settings.get("quality_enabled", QUALITY_ENABLED)

    sc_id = class_index["SC"]
    # 'Epidermal' / 'Granular Layer' are the names used by older checkpoints
    gl_id = class_index.get("Epidermis", class_index.get("Epidermal", class_index.get("Granular Layer")))
    if gl_id is None:
        raise KeyError("class_index must contain 'Epidermis' (or legacy 'Epidermal' / 'Granular Layer')")
    gland_id = class_index.get("gland", class_index.get("glands"))
    log = _StageLog(stem)
    log(f"postprocess start ({orig_bgr.shape[1]}x{orig_bgr.shape[0]} px, {um_per_px:.4g} um/px)")
    tissue_um2 = round(tissue_area_um2(orig_bgr, um_per_px), 2)
    log("total tissue area")

    # Preserve raw-frame QA, but rotate the complete prediction before any
    # ROI selection so all downstream postprocessing uses the canonical orientation.
    # One mask at a time, then the image, so few whole-slide copies exist at once.
    k = canonical_k(orig_bgr, settings.get("rotation_k"))
    rot_sc_full = rotate_k(pred_mask == sc_id, k)
    rot_gl_full = rotate_k(pred_mask == gl_id, k)
    rot_gland = (rotate_k(pred_mask == gland_id, k) if gland_id is not None
                 else np.zeros(rot_sc_full.shape, bool))
    label_dtype = pred_mask.dtype
    del pred_mask
    rot_img = rotate_k(orig_bgr, k)
    del orig_bgr
    log(f"rotated {k * 90} deg")
    # steps panels are drawn at the composite height (PANEL_H) on a downscaled copy of the rotated frame
    small, size = _shrink(rot_img)
    fxy = np.array([size[0] / rot_img.shape[1], size[1] / rot_img.shape[0]])
    small_raw = {"SC": _shrink_mask(rot_sc_full, size), "Epidermal": _shrink_mask(rot_gl_full, size),
                 "gland": _shrink_mask(rot_gland, size)}
    rotated_overlay = overlay(small, small_raw)
    raw_overlay = rotate_k(rotated_overlay, -k)
    log("raw + rotated overlays")

    follicles = None
    if follicle_enabled:
        # precomputed detections (the browser runs the detectors itself) take precedence
        follicles = settings["follicles"] if "follicles" in settings else detect_follicles(
            rot_img, um_per_px,
            weights_path=settings.get("follicle_weights", FOLLICLE_WEIGHTS),
            device_str=settings.get("follicle_device", FOLLICLE_DEVICE),
            conf=settings.get("follicle_conf", FOLLICLE_CONF),
            max_side=settings.get("follicle_max_side", FOLLICLE_MAX_SIDE),
            imgsz=settings.get("follicle_imgsz", FOLLICLE_IMGSZ))
        if follicles and follicle_padding_um > 0:
            follicles = [(pad_obb(quad, follicle_padding_um / um_per_px), confidence)
                         for quad, confidence in follicles]
    fol_removed = follicle_mask(rot_img.shape, follicles, follicle_mask_frac)
    follicle_panels = [] if follicles is None else [
        (f"Follicles ({len(follicles)})",
         draw_obb_panel(rotated_overlay, _scale_boxes(follicles, fxy), _shrink_mask(fol_removed, size)))]
    log("follicles: " + ("disabled/skipped" if follicles is None else f"{len(follicles)} detected"))

    rois = None
    if roi_enabled:
        rois = settings["rois"] if "rois" in settings else detect_obb(
            rot_img,
            weights_path=settings.get("roi_weights", ROI_WEIGHTS),
            device_str=settings.get("roi_device", ROI_DEVICE),
            conf=settings.get("roi_conf", ROI_CONF),
            max_side=settings.get("roi_max_side", ROI_MAX_SIDE),
            imgsz=settings.get("roi_imgsz", ROI_IMGSZ), name="ROI")
    roi_panels = [] if rois is None else [
        (f"ROI Boxes ({len(rois)})", draw_obb_panel(rotated_overlay, _scale_boxes(rois, fxy), color=(255, 0, 255)))]
    log("ROI: " + ("disabled/skipped" if rois is None else f"{len(rois)} boxes"))
    quality = ""
    # rois is None when detection didn't run (disabled / no weights) -> leave blank
    if rois == [] and quality_enabled:
        quality = 0
    if rois and quality_enabled:
        # precomputed (scores, quads) from the browser take precedence
        scored = settings["quality"] if "quality" in settings else score_sections(
            rot_img, rois,
            n_sections=settings.get("quality_sections", QUALITY_SECTIONS),
            weights_path=settings.get("quality_weights", QUALITY_WEIGHTS),
            device_str=settings.get("quality_device", QUALITY_DEVICE))
        if scored is not None:
            quality = round(float(np.mean(scored[0])), 3)
            roi_panels.append((f"Quality ({quality:.2f})",
                               draw_quality_panel(small, scored[0], [q * fxy for q in scored[1]])))
        log(f"quality: {quality}")
    if rois:
        keep = roi_mask(rot_img.shape, rois)
    else:
        if roi_enabled:
            print(f"WARNING {stem}: no ROI detected; using full frame", flush=True)
        keep = np.ones(rot_img.shape[:2], bool)
    keep &= ~fol_removed

    sc_kpx, gl_kpx, gland_kpx = (kernel_px(u, um_per_px) for u in (sc_kernel_um, gl_kernel_um, gland_kernel_um))
    gap_px = round(contact_gap_um / um_per_px)
    region = _tissue_region([rot_sc_full & keep, rot_gl_full & keep, rot_gland], um_per_px,
                            2 * max(sc_kpx, gl_kpx, gland_kpx) + gap_px)
    if region is None:
        print(f"SKIP {stem}: SC or Epidermis empty after ROI/follicle masking", flush=True)
        return (None, None) if return_visuals else None
    crop_keep = keep[region].copy()
    del keep
    rot_gland = erode_dilate(rot_gland[region], gland_kpx)
    # re-mask after morphology so closing can't reintroduce pixels outside ROI / inside follicles
    rot_sc = erode_dilate(rot_sc_full[region] & crop_keep, sc_kpx) & crop_keep
    rot_gl = erode_dilate(rot_gl_full[region] & crop_keep, gl_kpx) & crop_keep
    del rot_sc_full, rot_gl_full, fol_removed
    # only the crop is used from here on: keep it rather than the whole rotated slide
    frame_shape = rot_img.shape
    rot_img = rot_img[region].copy() if rot_img[region].size < rot_img.size else rot_img
    log(f"SC/Epidermis/gland morphology ({sc_kpx} / {gl_kpx} / {gland_kpx} px kernels)")
    if contact_enabled:
        rot_sc, rot_gl = keep_touching_components(rot_sc, rot_gl, gap_px)
        log("contact filter")
    if not rot_sc.any() or not rot_gl.any():
        print(f"SKIP {stem}: SC or Epidermis empty after ROI/follicle masking", flush=True)
        return (None, None) if return_visuals else None
    log(f"kept SC {int(rot_sc.sum())} px, Epidermis {int(rot_gl.sum())} px")

    small_roi = {n: _shrink_mask(m, size, frame_shape, region)
                 for n, m in (("SC", rot_sc), ("Epidermal", rot_gl), ("gland", rot_gland))}
    roi_overlay = overlay(small, small_roi)
    midline_panel = draw_gl_midline_panel(small, small_roi["SC"], small_roi["Epidermal"])
    log("ROI overlay + midline panel")

    row_extra, measurement_jpg, spine_panel = measure_rotated(
        rot_img, rot_sc, rot_gl, rot_gland if gland_id is not None else None, crop_keep, um_per_px,
        lateral_clip_frac, source_path, log=log, encode_panel=write_outputs)
    spine_panel = _fit_height(spine_panel)

    composite = make_composite([
        ("Original", rotate_k(small, -k)),
        ("Raw Prediction", raw_overlay),
        (f"Rotated Prediction ({k * 90} deg)", rotated_overlay),
        *follicle_panels,
        *roi_panels,
        ("ROI (masked + morph)", roi_overlay),
        ("Epidermal Midline", midline_panel),
        ("Height Spine", spine_panel),
    ])
    log("steps composite")
    out_dir = Path(out_dir)
    if write_outputs:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"{stem}_measurement.jpg").write_bytes(measurement_jpg)
        imwrite_jpg(out_dir / f"{stem}_steps.jpg", composite, 90)
        log(f"wrote {stem}_measurement.jpg + {stem}_steps.jpg")
    if write_outputs and seg_path is not None:
        crop_post = np.zeros(rot_sc.shape, dtype=label_dtype)
        if gland_id is not None:
            crop_post[rot_gland] = gland_id
        crop_post[rot_sc] = sc_id
        crop_post[rot_gl] = gl_id
        # where the crop lands once rotated back to the original frame
        r0, c0 = region[0].start, region[1].start
        (ch, cw), (fh, fw) = crop_post.shape, frame_shape[:2]
        for _ in range(k % 4):
            r0, c0, ch, cw, fh, fw = fw - c0 - cw, r0, cw, ch, fw, fh
        seg_path = Path(seg_path)
        seg_path.parent.mkdir(parents=True, exist_ok=True)
        write_yolo_labels(rotate_k(crop_post, -k), class_index, seg_path, frame=(c0, r0, fw, fh))
        log(f"wrote {seg_path.name}")

    row = {"folder name": folder_name, "file name": stem, **row_extra, "quality": quality,
           "total_tissue_um2": tissue_um2}
    print(f"{stem}: postprocess total {log.total():.1f}s", flush=True)
    return (row, composite) if return_visuals else row
