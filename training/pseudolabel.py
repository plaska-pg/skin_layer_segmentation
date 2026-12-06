#!/usr/bin/env python3
"""
pseudolabel.py -- fill in the missing annotations of the shared dataset (training/datasets.py) for review.

    python training/pseudolabel.py natives --dirs "<folder>;<folder>" [--apply]
    python training/pseudolabel.py align [--subjects s1,s2]
    python training/pseudolabel.py seg --name r1 [--limit N]
    python training/pseudolabel.py qc --name r1 [--limit N] [--only a.tif,b.tif]
    python training/pseudolabel.py rot --name r1 [--apply]
    python training/pseudolabel.py drop-copies --name r1 [--apply]

natives  copies the native-resolution original of every slide that only exists as a downscaled image
         (found by subject in --dirs, which are only read) into datasets/images.
align    finds the images of a subject that show the same pixels at another scale / quarter turn / crop:
         ORB at 4 um/px, rotation snapped to quarter turns and scale to the um/px ratio, shift refined by
         phase correlation at >= 0.5 um/px; pairs with NCC >= --min-ncc -> datasets/annotations/renditions.csv.
seg, qc  per rendition group the target is the image trainers use (finest um/px, Registry.primary). If it
         lacks the annotation, it is copied from another image of the group, else predicted with the
         base_config.yaml models (seg: raw model output; qc: ROI + follicle boxes, section ratings from
         the quality model). Downscaled targets (> 1 um/px) get no predicted segmentation. Accepted boxes
         without an ROI or with unrated sections are completed by the models and go back to pending. A slide
         where no ROI reaches roi_conf gets its most confident one above --min-roi-conf.
rot      rot_k for every image without one: copied from another image of its group, else from the group's
         seg pseudolabels (SC above the epidermis; run seg first), else the orientation model;
         -> runs/pseudo/<name>/rot/suggestions.csv + sheet.jpg. Check the sheet, edit / blank rows of the
         csv, then --apply writes it to the registry.
drop-copies  removes the lower-resolution copies of slides (other images of a rendition group) once their
         annotations exist on the kept image; files and rows are moved to --backup.

Nothing is added to the training annotations here; review and accept (a) everything in one window with
    python training/review_dataset.py --pseudo runs/pseudo/<name>
or per task with:
    python training/semseg/add_segmentations.py --source runs/pseudo/<name>/seg/src --preds runs/pseudo/<name>/seg
    python training/annotate_qc_boxes.py --pred-source runs/pseudo/<name>/qc/src --pending datasets/annotations/qc/pending_pseudo
"""

import argparse
import csv
import os
import re
import shutil
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
import yaml
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root, for running this file as a script
from training.datasets import (EXTS, IMAGES, QC, RENDITION_FIELDS, RENDITIONS, SEG, Registry,  # noqa: E402
                               read_renditions, rendition_transforms, seg_label, subject_key)

Image.MAX_IMAGE_PIXELS = None
cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
PENDING = QC / "pending_pseudo"
THUMB_UM, REFINE_UM = 4.0, 0.5
MAX_SEG_UM = 1.0  # coarser images (downscaled QC jpgs) get no predicted segmentation
_MPP = re.compile(r"MPP\s*=\s*([0-9.]+)")


def image_size(path: Path):
    with Image.open(path) as im:
        return im.size


def link(src: Path, folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    dst = folder / src.name
    if not dst.exists():
        try:
            os.link(src, dst)
        except OSError:
            shutil.copy2(src, dst)
    return dst


def prune(folder: Path, keep):
    """Remove the links in folder that are no longer targets, so the review tools don't list them."""
    if folder.is_dir():
        for p in folder.iterdir():
            if p.is_file() and p.name not in keep:
                p.unlink()


def write_log(path: Path, header, rows, names, preserve_existing=False):
    """pseudolabels.csv: this run's rows plus earlier rows of the other current targets."""
    old = []
    if path.exists():
        with open(path, newline="") as f:
            done = {r[0] for r in rows}
            old = [r for r in list(csv.reader(f))[1:] if r and (preserve_existing or r[0] in names) and r[0] not in done]
    path.parent.mkdir(parents=True, exist_ok=True)
    output = path.with_suffix(path.suffix + ".tmp") if preserve_existing else path
    with open(output, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(sorted(old + rows, key=lambda r: r[0].lower()))
    if output != path:
        output.replace(path)


def quarter_turns(m) -> int:
    return round(np.degrees(np.arctan2(m[1, 0], m[0, 0])) / 90) % 4


def map_pts(m, pts):
    return np.asarray(pts, np.float64) @ m[:, :2].T + m[:, 2]


def clip_rect(poly, w, h):
    """Sutherland-Hodgman clip of a polygon (N, 2) to the rectangle [0, w] x [0, h]."""
    pts = [tuple(p) for p in poly]
    for axis, limit, keep_less in ((0, 0, False), (0, w, True), (1, 0, False), (1, h, True)):
        inside = (lambda p: p[axis] <= limit) if keep_less else (lambda p: p[axis] >= limit)
        out = []
        for i, cur in enumerate(pts):
            prev = pts[i - 1]
            if inside(cur) != inside(prev):
                t = (limit - prev[axis]) / (cur[axis] - prev[axis])
                out.append(tuple(prev[k] + t * (cur[k] - prev[k]) for k in (0, 1)))
            if inside(cur):
                out.append(cur)
        pts = out
        if not pts:
            break
    return np.array(pts, np.float64).reshape(-1, 2)


def targets(reg, has, max_um=None):
    """[(target image, [other images of its rendition group that have the annotation])] for every
    group whose primary image lacks it."""
    out, seen = [], set()
    for members in reg.groups().values():
        key = tuple(members)
        if key in seen:
            continue
        seen.add(key)
        t = reg.primary([IMAGES / m for m in members])[0].name
        if has(t):
            continue
        sources = [m for m in members if m != t and has(m)]
        if max_um and (reg.um_per_px(t) or 0) > max_um and not sources:
            print(f"  {t}: {reg.um_per_px(t)} um/px, nothing to copy from; skipped", flush=True)
            continue
        out.append((t, sources))
    return sorted(out, key=lambda x: x[0].lower())


# ---------------------------------------------------------------------------- natives
def native_um(path: Path, default: float):
    try:
        with Image.open(path) as im:
            m = _MPP.search(str(im.tag_v2.get(270, "")))
    except Exception:
        m = None
    return float(m.group(1)) if m else default


def cmd_natives(a):
    reg = Registry()
    by_subject = defaultdict(list)
    for n, r in reg.rows.items():
        by_subject[r["subject"]].append(n)
    need = {s for s, ns in by_subject.items() if all((reg.um_per_px(n) or 0) > MAX_SEG_UM for n in ns)}
    print(f"{len(need)} subjects only have downscaled images: {sorted(need)}", flush=True)
    found = defaultdict(list)
    for d in a.dirs.split(";"):
        for root, _, names in os.walk(d):
            for f in names:
                if Path(f).suffix.lower() in {".tif", ".tiff", ".svs"} and subject_key(f) in need:
                    found[subject_key(f)].append(Path(root) / f)
    for s in sorted(need):
        cands = sorted(found[s], key=lambda p: (p.suffix.lower() == ".svs", "-42y5x84" in p.name.lower(),
                                                len(p.name), str(p)))
        if not cands:
            print(f"  {s}: no original found", flush=True)
            continue
        p = cands[0]
        if p.name in reg.rows:
            print(f"  {s}: {p.name} already registered", flush=True)
            continue
        # a .tif export has no MPP tag; the .svs it came from may
        um = next((u for u in (native_um(c, None) for c in cands) if u), a.um_per_px)
        print(f"  {s}: {p} ({um} um/px)" + (f"  [also: {', '.join(c.name for c in cands[1:])}]" if cands[1:] else ""),
              flush=True)
        if a.apply:
            reg.add(p, um_per_px=um, origin=f"native:{p.parent.name}")
    if not a.apply:
        print("dry run; --apply copies them into datasets/images")


# ---------------------------------------------------------------------------- align
def scaled(img, f):
    if f == 1:
        return img
    return cv2.resize(img, (max(1, round(img.shape[1] * f)), max(1, round(img.shape[0] * f))),
                      interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_LINEAR)


def ncc(a, b, mask):
    a, b = a[mask].astype(np.float64), b[mask].astype(np.float64)
    if a.size < 1000:
        return 0.0
    a, b = a - a.mean(), b - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d else 0.0


def refine(ga, ua, gb, ub, m):
    """Shift of the full-res transform m (a px -> b px) refined by phase correlation; (m, ncc)."""
    r = max(min(ua, ub), REFINE_UM)
    fa, fb = ua / r, ub / r
    ia, ib = 255 - scaled(ga, fa), (255 - scaled(gb, fb)).astype(np.float32)
    size = (ib.shape[1], ib.shape[0])
    mr = m.copy()
    mr[:, :2] *= fb / fa
    mr[:, 2] *= fb
    warped = cv2.warpAffine(ia, mr, size).astype(np.float32)
    shift, _ = cv2.phaseCorrelate(ib, warped, cv2.createHanningWindow(size, cv2.CV_32F))
    best = None
    for sign in (-1, 1, 0):
        cand = mr.copy()
        cand[:, 2] += sign * np.array(shift)
        w = cv2.warpAffine(ia, cand, size).astype(np.float32)
        valid = cv2.warpAffine(np.ones_like(ia), cand, size).astype(bool)
        score = ncc(ib, w, valid)
        if best is None or score > best[1]:
            best = (cand, score)
    cand, score = best
    out = cand.copy()
    out[:, :2] *= fa / fb
    out[:, 2] /= fb
    return out, score


def align_pair(ga, ua, gb, ub):
    """(2x3 affine a px -> b px, quarter turns, inliers, ncc) or None."""
    ta, tb = scaled(ga, ua / THUMB_UM), scaled(gb, ub / THUMB_UM)
    orb = cv2.ORB_create(5000)
    ka, da = orb.detectAndCompute(ta, None)
    kb, db = orb.detectAndCompute(tb, None)
    if da is None or db is None or len(ka) < 20 or len(kb) < 20:
        return None
    good = [x[0] for x in cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(da, db, k=2)
            if len(x) == 2 and x[0].distance < 0.75 * x[1].distance]
    if len(good) < 20:
        return None
    pa = np.float32([ka[g.queryIdx].pt for g in good])
    pb = np.float32([kb[g.trainIdx].pt for g in good])
    m, inl = cv2.estimateAffinePartial2D(pa, pb, method=cv2.RANSAC, ransacReprojThreshold=3)
    if m is None or inl.sum() < 25:
        return None
    s, deg = float(np.hypot(m[0, 0], m[1, 0])), float(np.degrees(np.arctan2(m[1, 0], m[0, 0])))
    q = round(deg / 90) % 4
    if abs(s - 1) > 0.15 or abs((deg - 90 * q + 180) % 360 - 180) > 10:
        return None
    c, sn = ((1, 0), (0, 1), (-1, 0), (0, -1))[q]
    rot = (ua / ub) * np.array([[c, -sn], [sn, c]], np.float64)
    inl = inl.ravel().astype(bool)
    full_a, full_b = pa[inl] * (THUMB_UM / ua), pb[inl] * (THUMB_UM / ub)
    t = (full_b - full_a @ rot.T).mean(0)
    m, score = refine(ga, ua, gb, ub, np.hstack([rot, t[:, None]]))
    return m, q, int(inl.sum()), score


def cmd_align(a):
    reg = Registry()
    by_subject = defaultdict(list)
    for n, r in reg.rows.items():
        by_subject[r["subject"]].append(n)
    only = set(a.subjects.split(",")) if a.subjects else None
    subjects = sorted(s for s, ns in by_subject.items() if len(ns) > 1 and (only is None or s in only))
    keep = [r for r in read_renditions() if reg.subject(r["a"]) not in subjects]
    rows = []
    for s in subjects:
        names = sorted(by_subject[s], key=str.lower)
        missing = [n for n in names if not reg.um_per_px(n)]
        if missing:
            print(f"{s}: no um/px for {missing}; skipped", flush=True)
            continue
        gray = {n: cv2.imread(str(IMAGES / n), cv2.IMREAD_GRAYSCALE) for n in names}
        for x, y in combinations(names, 2):
            res = align_pair(gray[x], reg.um_per_px(x), gray[y], reg.um_per_px(y))
            if res is None:
                print(f"{s}: {x} / {y}: no match", flush=True)
                continue
            m, q, inliers, score = res
            ok = score >= a.min_ncc
            print(f"{s}: {x} -> {y}: {q} quarter turn(s), {inliers} inliers, NCC {score:.3f}"
                  + ("" if ok else "  (below --min-ncc, not a rendition)"), flush=True)
            if ok:
                rows.append(dict(zip(RENDITION_FIELDS, [x, y, *(f"{v:.6f}" for v in m.ravel()), q, inliers,
                                                        f"{score:.4f}"])))
    RENDITIONS.parent.mkdir(parents=True, exist_ok=True)
    with open(RENDITIONS, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, RENDITION_FIELDS)
        w.writeheader()
        w.writerows(keep + rows)
    print(f"{len(rows)} rendition pairs for {len(subjects)} subjects -> {RENDITIONS}")


# ---------------------------------------------------------------------------- seg
def transfer_seg(src, tgt, m):
    """YOLO-seg lines of src mapped onto tgt."""
    sw, sh = image_size(IMAGES / src)
    tw, th = image_size(IMAGES / tgt)
    lines = []
    for line in seg_label(src).read_text().splitlines():
        v = line.split()
        if len(v) < 7:
            continue
        poly = clip_rect(map_pts(m, np.float64(v[1:]).reshape(-1, 2) * (sw, sh)), tw, th)
        if len(poly) >= 3 and cv2.contourArea(poly.astype(np.float32)) >= 20:
            lines.append(v[0] + " " + " ".join(f"{c:.6f}" for c in (poly / (tw, th)).clip(0, 1).ravel()))
    return lines


def cmd_seg(a):
    import torch
    from postprocess import write_yolo_labels
    from predict import load_model, pick_device, predict_mask_safe
    from training.semseg.add_segmentations import PRED_ALIASES

    reg = Registry()
    out = Path(a.project) / a.name / "seg"
    labels = out / "raw_segmentations"
    labels.mkdir(parents=True, exist_ok=True)
    meta = yaml.safe_load((SEG / "data.yaml").read_text())
    names = meta["names"]
    names = [names[k] for k in sorted(names)] if isinstance(names, dict) else list(names)
    transforms = rendition_transforms()
    todo = targets(reg, reg.has_seg, MAX_SEG_UM)
    selected = set(a.images) if getattr(a, "images", None) is not None else None
    if selected is not None:
        todo = [(target, sources) for target, sources in todo
            if target in selected and "seg" not in reg.tasks(target)]
    if a.limit:
        todo = todo[:a.limit]
    elif selected is None:
        prune(out / "src", {t for t, _ in todo})
    print(f"{len(todo)} images without segmentation labels", flush=True)
    model = None
    log = []
    for i, (t, sources) in enumerate(todo, 1):
        if seg_label(t).exists() and "seg" not in reg.tasks(t):
            print(f"[{i}/{len(todo)}] {t}: {seg_label(t).name} belongs to another image with the same stem; "
                  "skipped", flush=True)
            continue
        link(IMAGES / t, out / "src")
        dst = labels / f"{Path(t).stem}.txt"
        if selected is not None and dst.exists():
            print(f"[{i}/{len(todo)}] {t}: pending segmentation already exists; skipped", flush=True)
            continue
        if not sources and not reg.um_per_px(t):
            print(f"[{i}/{len(todo)}] {t}: missing image scale; skipped", flush=True)
            continue
        if sources:
            src = min(sources, key=lambda n: reg.um_per_px(n) or 9)
            lines = transfer_seg(src, t, transforms[src, t])
            output = dst.with_suffix(".txt.tmp") if selected is not None else dst
            output.write_text("".join(f"{l}\n" for l in lines))
            if output != dst:
                output.replace(dst)
            log.append([t, f"copied from {src}", len(lines)])
            print(f"[{i}/{len(todo)}] {t}: {len(lines)} polygons copied from {src}", flush=True)
            continue
        if not dst.exists():
            if model is None:
                device = pick_device(a.device)
                model, model_names, _ = load_model(a.weights, device)
                model_names = [PRED_ALIASES.get(n, n) for n in model_names]
                lut = np.zeros(len(model_names) + 1, np.uint8)
                for k, n in enumerate(model_names):
                    if n in names:
                        lut[k + 1] = names.index(n) + 1
            img = cv2.imread(str(IMAGES / t))
            mask = lut[predict_mask_safe(model, img, device, reg.um_per_px(t) / meta["reference_um_per_px"], name=t)]
            if device.type == "cuda":
                torch.cuda.empty_cache()
            output = dst.with_suffix(".txt.tmp") if selected is not None else dst
            write_yolo_labels(mask, {n: k + 1 for k, n in enumerate(names)}, output)
            if output != dst:
                output.replace(dst)
        n = sum(1 for l in dst.read_text().splitlines() if l.strip())
        log.append([t, f"predicted ({Path(a.weights).name})", n])
        print(f"[{i}/{len(todo)}] {t}: {n} polygons predicted", flush=True)
    config_path = out / "run_config.yaml"
    inputs = {t: reg.um_per_px(t) for t, _ in todo}
    if selected is not None and config_path.exists():
        previous = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
        for item in (previous.get("resolved") or {}).get("input_files") or []:
            inputs.setdefault(item["file"], item.get("um_per_px"))
    config_output = config_path.with_suffix(".yaml.tmp") if selected is not None else config_path
    config_output.write_text(yaml.safe_dump({
        "run": {"model_class_names": names},
        "resolved": {"reference_um_per_px": meta["reference_um_per_px"],
                     "input_files": [{"file": name, "um_per_px": scale} for name, scale in inputs.items()]}},
        sort_keys=False))
    if config_output != config_path:
        config_output.replace(config_path)
    write_log(out / "pseudolabels.csv", ["image", "source", "polygons"], log, {t for t, _ in todo},
              preserve_existing=selected is not None)
    print(f"\nreview: python training/semseg/add_segmentations.py --source {(out / 'src').as_posix()} "
          f"--preds {out.as_posix()}")


# ---------------------------------------------------------------------------- qc
def cmd_qc(a):
    import postprocess as pp
    from training.annotate_qc_boxes import (CSV_HEADER, SECTIONS_HEADER, load_csv, load_excluded, load_sections,
                                            write_annotations)
    from training.qc_sections import ROI_CLASS, even_sections, mode_of, prepare, section_quad, warp_section
    from training.quality.train_qual import predict_tiles

    if getattr(a, "images", None) is not None and (a.only or a.redo):
        raise SystemExit("--images cannot be combined with --only or --redo")

    def rate(img, quads):
        model, ckpt, device = pp._get_quality_model(pp.QUALITY_WEIGHTS, pp.QUALITY_DEVICE)
        f = min(1.0, ckpt["max_side"] / max(img.shape[:2]))
        src = prepare(scaled(img, f), mode_of(ckpt))
        tiles = [warp_section(src, np.float32(q) * f, ckpt["imgsz"], letterbox=ckpt.get("letterbox", True))
                 for q in quads]
        return [int(np.clip(round(float(s)), 1, 3)) for s in predict_tiles(model, tiles, device)[0]]

    def detect_rois(img):
        args = (pp.ROI_WEIGHTS, pp.ROI_DEVICE)
        rois = pp.detect_obb(img, *args, pp.ROI_CONF, pp.ROI_MAX_SIDE, pp.ROI_IMGSZ, name="roi") or []
        # every slide gets an ROI to correct: below the threshold, keep the single most confident one
        return rois or sorted(pp.detect_obb(img, *args, a.min_roi_conf, pp.ROI_MAX_SIDE, pp.ROI_IMGSZ, name="roi")
                              or [], key=lambda d: -d[1])[:1]

    reg = Registry()
    out = Path(a.project) / a.name / "qc"
    transforms = rendition_transforms()
    boxes = load_csv(QC / "boxes.csv")
    with open(QC / "sections.csv", newline="") as f:
        sections = list(csv.DictReader(f))
    stored = load_sections(QC / "sections.csv")
    excluded = load_excluded(QC / "excluded.txt")

    def complete(n):
        """Accepted boxes with at least one ROI and every section rated."""
        rois = [b for b in boxes.get(n, []) if b[0] == ROI_CLASS]
        return reg.has_qc(n) and bool(rois) and all(
            (st := stored.get(n, {}).get(ri)) and None not in st["ratings"] for ri in range(len(rois)))

    todo = [(t, s) for t, s in targets(reg, complete) if t not in excluded]
    selected = set(a.images) if getattr(a, "images", None) is not None else None
    if selected is not None:
        todo = [(t, s) for t, s in todo if t in selected and not reg.has_qc(t)]
    only = set(a.only.split(",")) if a.only else None
    if only:
        todo = [(t, s) for t, s in todo if t in only]
    if a.limit:
        todo = todo[:a.limit]
    print(f"{len(todo)} images without ROI boxes or with unrated sections", flush=True)
    names = {t for t, _ in todo}
    pending = load_csv(PENDING / "boxes.csv")
    pending_sections = []
    if (PENDING / "sections.csv").exists():
        with open(PENDING / "sections.csv", newline="") as f:
            pending_sections = list(csv.DictReader(f))
    if not a.limit and not only and selected is None:  # images that are no longer targets
        pending = {n: bs for n, bs in pending.items() if n in names}
        pending_sections = [r for r in pending_sections if r["image"] in names]
        prune(out / "src", names)
    if a.redo or only:
        pending_sections = [r for r in pending_sections if r["image"] not in names]
    log = []
    moved = set()  # accepted images whose completed boxes go back to pending for review
    for i, (t, sources) in enumerate(todo, 1):
        link(IMAGES / t, out / "src")
        if t in pending and (selected is not None or not (a.redo or only)):
            print(f"[{i}/{len(todo)}] {t}: already pending (--redo replaces it)", flush=True)
            continue
        if selected is not None and not sources and not reg.um_per_px(t):
            print(f"[{i}/{len(todo)}] {t}: missing image scale; skipped", flush=True)
            continue
        tw, th = image_size(IMAGES / t)
        new_boxes, new_sections = [], []
        if reg.has_qc(t):
            img = cv2.imread(str(IMAGES / t), cv2.IMREAD_COLOR)
            new_boxes = [list(b) for b in boxes.get(t, [])]
            states = {ri: stored.get(t, {}).get(ri) for ri in range(sum(b[0] == ROI_CLASS for b in new_boxes))}
            what = []
            if not states:
                rois = detect_rois(img)
                new_boxes = [[ROI_CLASS, *(int(round(v)) for v in np.asarray(q).ravel())] for q, _ in rois] + new_boxes
                states = {ri: None for ri in range(len(rois))}
                what.append(f"{len(rois)} predicted ROIs")
            n_rated = 0
            for ri, box in enumerate(b for b in new_boxes if b[0] == ROI_CLASS):
                st = states[ri] or even_sections(a.sections)
                cuts, ratings = st["cuts"], list(st["ratings"])
                quads = [section_quad(box, cuts[k], cuts[k + 1]) for k in range(len(ratings))]
                todo_k = [k for k, r in enumerate(ratings) if r is None]
                for k, r in zip(todo_k, rate(img, [quads[k] for k in todo_k]) if todo_k else []):
                    ratings[k] = r
                n_rated += len(todo_k)
                for k, q in enumerate(quads):
                    new_sections.append({"image": t, "roi_idx": ri, "section": k, "rating": ratings[k],
                                         "t0": f"{cuts[k]:.4f}", "t1": f"{cuts[k + 1]:.4f}",
                                         **dict(zip(CSV_HEADER[2:], (int(round(v)) for v in q.ravel())))})
            what.append(f"{n_rated} predicted ratings")
            how = f"accepted boxes completed ({', '.join(what)})"
            moved.add(t)
        elif sources:
            src = sources[0]
            m = transforms[src, t]
            rois_kept, ri_src = {}, -1
            for box in boxes[src]:
                ri_src += box[0] == ROI_CLASS
                q = map_pts(m, np.float64(box[1:9]).reshape(4, 2))
                cx, cy = q.mean(0)
                if not (0 <= cx < tw and 0 <= cy < th):
                    continue
                if box[0] == ROI_CLASS:
                    rois_kept[ri_src] = sum(b[0] == ROI_CLASS for b in new_boxes)
                new_boxes.append([box[0], *(int(round(v)) for v in q.ravel())])
            for r in sections:
                if r["image"] == src and int(r["roi_idx"]) in rois_kept:
                    q = map_pts(m, np.float64([r[k] for k in CSV_HEADER[2:]]).reshape(4, 2))
                    new_sections.append({**r, "image": t, "roi_idx": rois_kept[int(r["roi_idx"])],
                                         **dict(zip(CSV_HEADER[2:], (int(round(v)) for v in q.ravel())))})
            how = f"copied from {src}"
        else:
            img = cv2.imread(str(IMAGES / t), cv2.IMREAD_COLOR)
            rois = detect_rois(img)
            fols = pp.detect_follicles(img, reg.um_per_px(t) or 0.2577, pp.FOLLICLE_WEIGHTS, pp.FOLLICLE_DEVICE,
                                       pp.FOLLICLE_CONF, pp.FOLLICLE_MAX_SIDE, pp.FOLLICLE_IMGSZ) or []
            new_boxes = [[ROI_CLASS, *(int(round(v)) for v in np.asarray(q).ravel())] for q, _ in rois] + \
                        [["follicle", *(int(round(v)) for v in np.asarray(q).ravel())] for q, _ in fols]
            scored = pp.score_sections(img, rois, a.sections, pp.QUALITY_WEIGHTS, pp.QUALITY_DEVICE) if rois else None
            cuts = even_sections(a.sections)["cuts"]
            for ri, box in enumerate(b for b in new_boxes if b[0] == ROI_CLASS):
                for k in range(a.sections):
                    rating = int(np.clip(round(float(scored[0][ri * a.sections + k])), 1, 3)) if scored else ""
                    q = section_quad(box, cuts[k], cuts[k + 1])
                    new_sections.append({"image": t, "roi_idx": ri, "section": k, "rating": rating,
                                         "t0": f"{cuts[k]:.4f}", "t1": f"{cuts[k + 1]:.4f}",
                                         **dict(zip(CSV_HEADER[2:], (int(round(v)) for v in q.ravel())))})
            how = "predicted"
        pending[t] = new_boxes
        pending_sections += new_sections
        n_roi = sum(b[0] == ROI_CLASS for b in new_boxes)
        log.append([t, how, n_roi, len(new_boxes) - n_roi, sum(1 for s in new_sections if s["rating"] != "")])
        print(f"[{i}/{len(todo)}] {t}: {n_roi} ROIs, {len(new_boxes) - n_roi} follicles, "
              f"{len(new_sections)} sections ({how})", flush=True)
    pending_boxes = PENDING / "boxes.csv"
    pending_sections_path = PENDING / "sections.csv"
    boxes_output = pending_boxes.with_suffix(".csv.tmp") if selected is not None else pending_boxes
    sections_output = pending_sections_path.with_suffix(".csv.tmp") if selected is not None else pending_sections_path
    write_annotations(boxes_output, pending)
    with open(sections_output, "w", newline="") as f:
        w = csv.DictWriter(f, SECTIONS_HEADER)
        w.writeheader()
        w.writerows(pending_sections)
    if selected is not None:
        boxes_output.replace(pending_boxes)
        sections_output.replace(pending_sections_path)
    if moved:
        write_annotations(QC / "boxes.csv", {n: bs for n, bs in boxes.items() if n not in moved})
        with open(QC / "sections.csv", "w", newline="") as f:
            w = csv.DictWriter(f, SECTIONS_HEADER)
            w.writeheader()
            w.writerows(r for r in sections if r["image"] not in moved)
        for n in moved:
            reg.rows[n]["tasks"] = ";".join(x for x in reg.rows[n]["tasks"].split(";") if x != "qc")
        reg.save()
        print(f"moved back to pending for review (Accept again): {sorted(moved)}")
    write_log(out / "pseudolabels.csv", ["image", "source", "rois", "follicles", "rated_sections"], log, names,
              preserve_existing=selected is not None)
    print(f"\nreview: python training/annotate_qc_boxes.py --pred-source {(out / 'src').as_posix()} "
          f"--pending {Path(os.path.relpath(PENDING)).as_posix()}")


# ---------------------------------------------------------------------------- drop-copies
def cmd_drop_copies(a):
    """Remove the non-primary images of every rendition group (after checking their annotations live on the
    primary); files, registry rows and annotation rows are moved to --backup, nothing is deleted."""
    from training.annotate_qc_boxes import SECTIONS_HEADER, load_csv, write_annotations

    reg = Registry()
    main, pend = load_csv(QC / "boxes.csv"), load_csv(PENDING / "boxes.csv")
    pending_seg = Path(a.project) / a.name / "seg" / "raw_segmentations" if a.name else None
    copies, problems, seen = [], [], set()
    for members in reg.groups().values():
        if tuple(members) in seen or len(members) < 2:
            continue
        seen.add(tuple(members))
        keep = reg.primary([IMAGES / n for n in members])[0].name
        for n in members:
            if n == keep:
                continue
            copies.append((n, keep))
            if main.get(n) and len(main.get(keep) or pend.get(keep) or []) != len(main[n]):
                problems.append(f"{n}: {len(main[n])} boxes, {keep} has {len(main.get(keep) or pend.get(keep) or [])}")
            seg_kept = reg.has_seg(keep) or (pending_seg and (pending_seg / f"{Path(keep).stem}.txt").exists())
            if reg.has_seg(n) and not seg_kept:
                problems.append(f"{n}: has segmentation, {keep} has none")
    for n, keep in copies:
        print(f"{n}  (kept: {keep})")
    for p in problems:
        print("PROBLEM:", p)
    print(f"{len(copies)} copies, {len(problems)} problem(s)")
    if not a.apply or problems:
        print("dry run; --apply moves them out" if not problems else "nothing removed; fix the problems first")
        return

    drop = {n for n, _ in copies}
    back = Path(a.backup)
    (back / "images").mkdir(parents=True, exist_ok=True)
    kept_stems = {Path(n).stem for n in reg.rows if n not in drop}
    for n in drop:
        os.replace(IMAGES / n, back / "images" / n)
        lbl = seg_label(n)
        if reg.has_seg(n) and Path(n).stem not in kept_stems:
            os.replace(lbl, back / lbl.name)
    with open(back / "registry_rows.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(next(iter(reg.rows.values()))))
        w.writeheader()
        w.writerows(reg.rows[n] for n in sorted(drop))
    reg.rows = {n: r for n, r in reg.rows.items() if n not in drop}
    reg.save()
    for path, boxes in ((QC / "boxes.csv", main), (PENDING / "boxes.csv", pend)):
        write_annotations(back / f"{path.parent.name}_boxes.csv", {n: bs for n, bs in boxes.items() if n in drop})
        write_annotations(path, {n: bs for n, bs in boxes.items() if n not in drop})
        sec = path.with_name("sections.csv")
        if sec.exists():
            with open(sec, newline="") as f:
                rows = list(csv.DictReader(f))
            for dst, sel in ((back / f"{path.parent.name}_sections.csv", True), (sec, False)):
                with open(dst, "w", newline="") as f:
                    w = csv.DictWriter(f, SECTIONS_HEADER)
                    w.writeheader()
                    w.writerows(r for r in rows if (r["image"] in drop) == sel)
    rows = read_renditions()
    with open(RENDITIONS, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, RENDITION_FIELDS)
        w.writeheader()
        w.writerows(r for r in rows if r["a"] not in drop and r["b"] not in drop)
    print(f"moved {len(drop)} copies and their annotation rows to {back}")


# ---------------------------------------------------------------------------- rot
def cmd_rot(a):
    reg = Registry()
    out = Path(a.project) / a.name / "rot"
    path = out / "suggestions.csv"
    if a.apply:
        if getattr(a, "images", None) is not None:
            raise SystemExit("--images cannot be combined with --apply")
        with open(path, newline="") as f:
            rows = [r for r in csv.DictReader(f) if r["rot_k"].strip() != ""]
        for r in rows:
            reg.rows[r["file"]]["rot_k"] = str(int(r["rot_k"]) % 4)
        reg.save()
        print(f"rot_k written for {len(rows)} images")
        return

    import postprocess as pp
    from training.datasets import rot_k_from_polys
    from training.rotation.rotate import make_grid, predict_orientation, rotate_k

    transforms = rendition_transforms()
    names = yaml.safe_load((SEG / "data.yaml").read_text())["names"]
    ids = {v: k for k, v in (names.items() if isinstance(names, dict) else enumerate(names))}
    seg_preds = Path(a.project) / a.name / "seg" / "raw_segmentations"
    selected = set(a.images) if getattr(a, "images", None) is not None else None
    rows = []
    if selected is not None and path.exists():
        with open(path, newline="") as stream:
            rows = [[r["file"], r["rot_k"], r["source"]] for r in csv.DictReader(stream)]
    pending = {row[0] for row in rows}
    panels, model, seen = [], None, set()
    for members in reg.groups().values():
        if tuple(members) in seen or all(reg.rot_k(n) is not None for n in members):
            continue
        seen.add(tuple(members))
        if selected is not None and not any(n in selected and n not in pending and reg.rot_k(n) is None for n in members):
            continue
        known = [n for n in members if reg.rot_k(n) is not None]
        if known:
            ref, k_ref, how = known[0], reg.rot_k(known[0]), f"copied from {known[0]}"
        else:
            ref = reg.primary([IMAGES / n for n in members])[0].name
            img = cv2.imread(str(IMAGES / ref), cv2.IMREAD_COLOR)
            lbl = seg_preds / f"{Path(ref).stem}.txt"
            k_ref = None
            if lbl.exists():
                polys = defaultdict(list)
                for line in lbl.read_text().splitlines():
                    v = line.split()
                    if len(v) >= 7:
                        polys[int(v[0])].append(np.float32(v[1:]).reshape(-1, 2))
                k_ref = rot_k_from_polys(polys[ids["SC"]], polys[ids["Epidermis"]], img.shape[1], img.shape[0])
                how = "seg pseudolabels"
            if k_ref is None:
                if model is None:
                    model, device, size = pp._get_rotation_model()
                k_ref, how = (4 - predict_orientation(model, img, size, device)) % 4, "orientation model"
            th = rotate_k(cv2.resize(img, (300, 300), interpolation=cv2.INTER_AREA), k_ref)
            cv2.putText(th, f"k={k_ref} {how}", (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2, cv2.LINE_AA)
            cv2.putText(th, ref[:38], (5, 292), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 1, cv2.LINE_AA)
            panels.append(th)
        for n in members:
            if reg.rot_k(n) is None and (selected is None or (n in selected and n not in pending)):
                k = k_ref if n == ref else (k_ref - quarter_turns(transforms[ref, n])) % 4
                rows.append([n, k, how if n == ref else f"copied from {ref}"])
                print(f"{n}: rot_k {k} ({rows[-1][2]})", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    output = path.with_suffix(".csv.tmp") if selected is not None else path
    with open(output, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "rot_k", "source"])
        w.writerows(sorted(rows, key=lambda r: r[0].lower()))
    if output != path:
        output.replace(path)
    if panels:
        cv2.imwrite(str(out / "sheet.jpg"), make_grid(panels, cols=10), [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(f"\n{len(rows)} suggestions -> {path}; {out / 'sheet.jpg'} shows each guessed image after its correction "
          f"(epidermis should be on top; copies of known rot_k are exact and not shown). Fix or blank wrong rows "
          f"(the image and every 'copied from' it), then: python training/pseudolabel.py rot --name {a.name} --apply")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    n = sub.add_parser("natives", help="copy native originals of downscaled-only slides into the store")
    n.add_argument("--dirs", required=True, help="';'-separated folders searched recursively (read only)")
    n.add_argument("--um-per-px", type=float, default=0.2577, help="when the file has no MPP tag")
    n.add_argument("--apply", action="store_true")
    n.set_defaults(func=cmd_natives)
    al = sub.add_parser("align", help="find renditions (same pixels) among the images of each subject")
    al.add_argument("--subjects", help="comma-separated subjects to (re)align; default all")
    al.add_argument("--min-ncc", type=float, default=0.6)
    al.set_defaults(func=cmd_align)
    d = sub.add_parser("drop-copies", help="remove the lower-resolution copies of slides (annotations kept on the "
                                           "image trainers use)")
    d.add_argument("--name", help="pseudolabel run whose pending segmentation counts as present")
    d.add_argument("--project", default="runs/pseudo")
    d.add_argument("--backup", default="runs/dataset_migration/removed_copies")
    d.add_argument("--apply", action="store_true")
    d.set_defaults(func=cmd_drop_copies)
    for name, func in (("seg", cmd_seg), ("qc", cmd_qc), ("rot", cmd_rot)):
        p = sub.add_parser(name)
        p.add_argument("--name", required=True, help="output: <project>/<name>/" + name)
        p.add_argument("--project", default="runs/pseudo")
        p.add_argument("--images", nargs="+", help="only these registered image names; preserve pending labels")
        if name != "rot":
            p.add_argument("--limit", type=int)
        p.set_defaults(func=func)
        if name == "seg":
            from config import CONFIG, repo_path
            pc = CONFIG.get("predict", {})
            p.add_argument("--weights", type=repo_path, default=pc.get("weights", "models/3cls_best_v8_e.pt"))
            p.add_argument("--device", default=pc.get("device", "auto"))
        if name == "qc":
            p.add_argument("--sections", type=int, default=5, help="even sections per predicted ROI")
            p.add_argument("--redo", action="store_true", help="replace boxes already pending (discards edits)")
            p.add_argument("--only", help="comma-separated images to (re)do, replacing their pending boxes")
            p.add_argument("--min-roi-conf", type=float, default=0.05,
                           help="if no ROI reaches base_config roi_conf, keep the best one above this")
        if name == "rot":
            p.add_argument("--apply", action="store_true", help="write suggestions.csv to the registry")
    a = ap.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
