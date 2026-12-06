#!/usr/bin/env python3
"""
annotate_qc_boxes.py -- draw oriented (4-point) ROI / follicle boxes on whole-slide exports and rate ROI sections.

    python training/annotate_qc_boxes.py                 # edit the boxes of the registry's qc images
    python training/annotate_qc_boxes.py --all           # also list the other images in datasets/images
    python training/annotate_qc_boxes.py --prepare-only  # rebuild datasets/derived/{yolo_det,yolo_follicle}

Mouse: left-click 4 corners = one box (any orientation) | right-drag = pan | wheel = zoom at cursor
       left-drag a corner of a box of the selected class = move that corner
       v = Edit box mode: drag a corner to resize or drag inside a box to move it
       top-bar buttons: class buttons (multi-class) | Rate | Images v | < Prev | Undo | Next >
Keys:  n / space / Right = next image   p / Left = previous image   1-9 = choose class
       g / Images button = image list: type to filter, wheel / Up / Down / PgUp / PgDn scroll,
       click a row or Enter (top row) to jump, Esc or click outside closes
       u / Ctrl+Z = undo (last point while drawing, otherwise last add/delete/move)
       Esc = cancel the box being drawn   x = delete box of the selected class under cursor
       f = fit image to window  + / - = zoom   s = save   q = save and quit
       v / Edit mode = drag a box corner to resize or drag inside a box to move it

Section rating: every roi box is split into --sections (default 5) even sections along its long axis,
numbered from its left (or top) end. r / Rate button toggles rate mode: hover a section and press
1 (worst) - 3 (best), 0 clears; left-drag a divider to move it. Saved to sections.csv next to --csv
(image,roi_idx,section,rating,t0,t1,x1..y4).

Images come from datasets/images (training/datasets.py). Boxes are saved in original-image pixel
coordinates to --csv (image,class,x1,y1,...,x4,y4). Old 2-corner CSVs (x1,y1,x2,y2) are read and
converted to 4 corners on the next save. Re-running resumes from the CSV.

On quit, --dataset (yolo_det) is rebuilt: classes follicle=0 and roi=1, every image with at least one
box, downscaled to --max-side px, train/val from the registry split. train_det.py trains on it. So is
--follicle-dataset (yolo_follicle): follicle-only tiles cut from slides resampled to
--follicle-um-per-px (um/px from the registry), the same val slides, and --folds slide-level
cross-validation folds (fold<k>.yaml) over all of them. Test-split slides are left out of both.

Pseudolabels: review detector output on new slides instead of drawing from scratch.
    python training/detection/train_det.py predict --target roi --source <slides> --out runs/det/roi/pseudo
    python training/detection/train_det.py predict --target follicle --weights <best.pt> --source <slides> \
        --um-per-px 0.2577 --out runs/det/follicle/pseudo
    python training/annotate_qc_boxes.py --pred-source <slides> --um-per-px 0.2577 \
        --preds runs/det/roi/pseudo/detections.csv,runs/det/follicle/pseudo/detections.csv
Shows the <slides> images not yet in the dataset with their predicted boxes (>= --min-conf). Edits and ratings
are kept in --pending (pending/boxes.csv, sections.csv) until a / Accept copies the image into datasets/images,
registers it with --um-per-px and moves its boxes and ratings into --csv / sections.csv. Unaccepted images
never reach the training data. Without --preds the boxes and ratings already in --pending are reviewed, e.g.
those training/pseudolabel.py qc wrote for images of datasets/images (registered ones keep their um/px):
    python training/annotate_qc_boxes.py --pred-source runs/pseudo/<name>/qc/src --pending datasets/annotations/qc/pending_pseudo
"""

import argparse
import csv
import filecmp
import hashlib
import json
import math
import os
import random
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root, for running this file as a script
from training.datasets import DERIVED, IMAGES, QC, Registry, replace_file
from training.datasets import sha256 as sha256_file
from training.detection.follicle_tiles import TILE_OVERLAP, clip_quad, has_tissue, iter_tiles, resize
from training.qc_sections import (RATING_COLORS, ROI_CLASS, divider_seg, even_sections, quad_pts,  # noqa: F401
                                  roi_axis, section_quad)

Image.MAX_IMAGE_PIXELS = None  # slides exceed PIL's decompression-bomb limit; only headers are read
cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)  # scanner TIFF tags spam warnings

EXTS = {".tif", ".tiff", ".svs", ".png", ".jpg", ".jpeg"}  # cv2 reads an .svs's full-resolution first page
COLORS = [(0, 255, 255), (255, 0, 255), (0, 255, 0), (255, 128, 0), (0, 128, 255),
          (255, 255, 0), (128, 0, 255), (0, 0, 255), (255, 0, 0)]
WIN = "annotate_boxes"
HUD = 44
FONT = cv2.FONT_HERSHEY_SIMPLEX
BUTTONS = [("Rate", "rate"), ("Images v", "menu"), ("< Prev", "prev"), ("Undo", "undo"), ("Next >", "next")]
KEY_LEFT, KEY_RIGHT, CTRL_Z = 2424832, 2555904, 26  # cv2.waitKeyEx codes on Windows
KEY_UP, KEY_DOWN, KEY_PGUP, KEY_PGDN = 2490368, 2621440, 2162688, 2228224
MENU_W, ROW = 520, 22  # image dropdown width and row height (display px)
GRAB = 10  # display px within which a click grabs a box corner
MIN_GAP = 0.02  # smallest section length as a fraction of the ROI length


CSV_HEADER = ["image", "class", "x1", "y1", "x2", "y2", "x3", "y3", "x4", "y4"]
SECTIONS_HEADER = ["image", "roi_idx", "section", "rating", "t0", "t1", *CSV_HEADER[2:]]


def order_quad(pts):
    """Sort 4 points by angle around their centroid so the polygon never self-intersects."""
    cx, cy = sum(p[0] for p in pts) / 4, sum(p[1] for p in pts) / 4
    return sorted(pts, key=lambda p: math.atan2(p[1] - cy, p[0] - cx))


def load_csv(path: Path):
    """{image: [[class, x1, y1, x2, y2, x3, y3, x4, y4], ...]}; 2-corner rows become upright quads."""
    boxes = {}
    if path.exists():
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                if r.get("x4"):
                    q = [int(r[k]) for k in CSV_HEADER[2:]]
                else:
                    x1, y1, x2, y2 = (int(r[k]) for k in ("x1", "y1", "x2", "y2"))
                    q = [x1, y1, x2, y1, x2, y2, x1, y2]
                boxes.setdefault(r["image"], []).append([r["class"], *q])
    return boxes


def load_preds(paths: str, min_conf: float):
    """{image: [[class, x1, y1, ..., x4, y4], ...]} from comma-separated train_det.py detections.csv files."""
    boxes = defaultdict(list)
    for path in map(Path, paths.split(",")):
        if not path.exists():
            raise SystemExit(f"{path} not found")
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                if float(r["conf"]) >= min_conf:
                    boxes[r["image"]].append([r["class"], *(int(r[k]) for k in CSV_HEADER[2:])])
    return boxes


def class_list(names: str, boxes):
    """Class order fixes YOLO IDs: --classes order first, then any other CSV classes sorted."""
    classes = names.split(",")
    return classes + sorted({b[0] for bs in boxes.values() for b in bs} - set(classes))


def load_excluded(path):
    if not path or not Path(path).exists():
        return set()
    return {line.strip() for line in Path(path).read_text().splitlines() if line.strip()}


def image_size(path: Path):
    with Image.open(path) as im:
        return im.size


def write_annotations(csv_path: Path, boxes):
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = csv_path.with_name(csv_path.name + ".tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(CSV_HEADER)
        for name in sorted(boxes):
            for b in boxes[name]:
                w.writerow([name, *b])
    replace_file(tmp, csv_path)


def obb_line(box, cls_id, w, h):
    return f"{cls_id} " + " ".join(
        f"{min(max(px / w, 0), 1):.6f} {min(max(py / h, 0), 1):.6f}" for px, py in quad_pts(box)) + "\n"


def axis_t(box, ix, iy):
    """Position of an image point along the ROI's long axis (0 = start end, 1 = far end)."""
    a0, a1, b0, b1 = roi_axis(box)
    m0, d = (a0 + b0) / 2, (a1 + b1 - a0 - b0) / 2
    return float(np.dot(np.array([ix, iy], np.float32) - m0, d) / max(float(np.dot(d, d)), 1e-9))


def seg_dist(p, a, b):
    ab = b - a
    t = np.clip(np.dot(p - a, ab) / max(float(np.dot(ab, ab)), 1e-9), 0, 1)
    return float(np.linalg.norm(p - (a + t * ab)))


def load_sections(path: Path):
    """{image: {roi_idx: {"cuts": [0, ..., 1], "ratings": [int | None, ...]}}}"""
    rows = defaultdict(list)
    if path.exists():
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                rows[(r["image"], int(r["roi_idx"]))].append(r)
    out = {}
    for (name, ri), rs in rows.items():
        rs.sort(key=lambda r: int(r["section"]))
        out.setdefault(name, {})[ri] = {
            "cuts": [float(r["t0"]) for r in rs] + [float(rs[-1]["t1"])],
            "ratings": [int(r["rating"]) if r["rating"] else None for r in rs]}
    return out


def write_sections(path: Path, boxes, state_of):
    """One row per section; roi_idx is the ROI's order among the image's roi boxes in --csv."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(SECTIONS_HEADER)
        for name in sorted(boxes):
            rois = [b for b in boxes[name] if b[0] == ROI_CLASS]
            for ri, box in enumerate(rois):
                st = state_of(box)
                cuts = st["cuts"]
                for k, rating in enumerate(st["ratings"]):
                    quad = section_quad(box, cuts[k], cuts[k + 1])
                    w.writerow([name, ri, k, rating or "", f"{cuts[k]:.4f}", f"{cuts[k + 1]:.4f}",
                                *(round(float(v)) for v in quad.ravel())])
    replace_file(tmp, path)


def list_images(folder: Path):
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in EXTS)


def load_scaled(path: Path, max_side: int):
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise SystemExit(f"could not read {path}")
    h, w = img.shape[:2]
    f = min(1.0, max_side / max(h, w))
    if f < 1:
        img = cv2.resize(img, (round(w * f), round(h * f)), interpolation=cv2.INTER_AREA)
    return img, w, h, f


CACHE_VERSION = 1  # bump when the cached image processing below changes
JPEG = [cv2.IMWRITE_JPEG_QUALITY, 95]


def cache_key(reg, p: Path, max_side: int, um_per_px: float, tile: int) -> str:
    r = reg.row(p.name) or {}
    sha = r.get("sha256") or sha256_file(p)
    raw = f"{CACHE_VERSION}|{sha}|{reg.um_per_px(p.name)}|{max_side}|{um_per_px}|{tile}"
    return hashlib.sha256(raw.encode()).hexdigest()[:20]


def cached_image(cache: Path, reg, p: Path, max_side: int, um_per_px: float, tile: int):
    """(folder, meta) of p's pixel work: det.jpg (long side max_side, for yolo_det) and every follicle tile at
    um_per_px (tiles/x{x0}_y{y0}.jpg, meta tiles = [x0, y0, has_tissue]). The slide is only decoded when
    this is not cached yet; box edits never need it again."""
    folder = cache / cache_key(reg, p, max_side, um_per_px, tile)
    meta_path = folder / "meta.json"
    if meta_path.exists():
        try:
            return folder, json.loads(meta_path.read_text())
        except ValueError:
            pass
    shutil.rmtree(folder, ignore_errors=True)
    (folder / "tiles").mkdir(parents=True)
    img = cv2.imread(str(p), cv2.IMREAD_COLOR)
    if img is None:
        raise SystemExit(f"could not read {p}")
    h, w = img.shape[:2]
    f = min(1.0, max_side / max(h, w))
    det = cv2.resize(img, (round(w * f), round(h * f)), interpolation=cv2.INTER_AREA) if f < 1 else img
    cv2.imwrite(str(folder / "det.jpg"), det, JPEG)
    w, h = image_size(p)
    meta = {"image": p.name, "w": w, "h": h, "tiles": []}
    upp = reg.um_per_px(p.name)
    if upp:
        for x0, y0, crop in iter_tiles(resize(img, upp / um_per_px), tile):
            cv2.imwrite(str(folder / "tiles" / f"x{x0}_y{y0}.jpg"), crop, JPEG)
            meta["tiles"].append([x0, y0, bool(has_tissue(crop))])
    tmp = meta_path.with_name("meta.tmp")
    tmp.write_text(json.dumps(meta))
    tmp.replace(meta_path)  # written last: a folder without meta.json is an unfinished entry
    return folder, meta


def place(src: Path, dst: Path):
    """Hard link (no copy) of a cached file into a dataset folder."""
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def source_fingerprint(a):
    """Hash of everything prepare_dataset reads: boxes, exclusions, the registry's qc rows and the build options."""
    h = hashlib.sha256()
    for p in (Path(a.csv), Path(a.exclude) if a.exclude else None):
        h.update(p.read_bytes() if p and p.exists() else b"-")
    reg = Registry()
    for n in sorted(reg.rows):
        if "qc" in reg.tasks(n):
            r = reg.rows[n]
            h.update(f"{n}|{r['subject']}|{r['split']}|{r['um_per_px']}|{r['sha256']}\n".encode())
    h.update(repr((str(a.dataset), str(a.follicle_dataset), a.classes, a.max_side, a.follicle_um_per_px,
                   a.follicle_tile, a.folds, a.seed)).encode())
    return h.hexdigest()


def fingerprint_path(a) -> Path:
    return Path(a.dataset) / "sources.sha256"


def datasets_current(a, fp=None) -> bool:
    """True if the derived datasets were last built from the current data."""
    p = fingerprint_path(a)
    return p.exists() and p.read_text().strip() == (fp or source_fingerprint(a))


def prepare_dataset(a):
    fp = source_fingerprint(a)
    fingerprint_path(a).unlink(missing_ok=True)  # a stopped or failed build must not count as current
    reg = Registry()
    boxes = {k: v for k, v in load_csv(Path(a.csv)).items() if v}
    classes = class_list(a.classes, boxes)
    excluded = load_excluded(a.exclude)
    files = reg.primary([p for p in reg.files("qc") if p.name in boxes and p.name not in excluded])
    test = [p.name for p in files if reg.split(p.name) == "test"]
    files = [p for p in files if p.name not in test]
    if not files:
        print("no boxes yet; dataset not built")
        return
    cache = Path(a.dataset).parent / "cache"
    cached, todo = {}, 0
    for k, p in enumerate(files, 1):
        key = cache_key(reg, p, a.max_side, a.follicle_um_per_px, a.follicle_tile)
        if not (cache / key / "meta.json").exists():
            todo += 1
            print(f"  reading {p.name} ({k}/{len(files)}) ...", flush=True)
        cached[p.name] = cached_image(cache, reg, p, a.max_side, a.follicle_um_per_px, a.follicle_tile)
    print(f"{len(files) - todo} slides from the cache, {todo} read", flush=True)
    write_dataset(Path(a.dataset), files, reg, boxes, classes, a.max_side, cached)
    write_follicle_dataset(Path(a.follicle_dataset), files, reg, boxes, a.follicle_um_per_px, a.follicle_tile,
                           a.folds, a.seed, cached)
    used = {folder.name for folder, _ in cached.values()}
    for old in cache.iterdir():
        if old.is_dir() and old.name not in used:
            shutil.rmtree(old, ignore_errors=True)
    fingerprint_path(a).write_text(fp + "\n")
    if test:
        print(f"left out (test split): {test}")
    if excluded:
        print(f"excluded by {a.exclude}: {len(excluded)} images")


def write_dataset(out: Path, files, reg, boxes, classes, max_side: int, cached):
    if out.exists() and any(out.iterdir()) and not (out / "data.yaml").exists():
        raise SystemExit(f"{out} exists and is not a dataset made by this script; choose another --dataset")
    for d in ("images", "labels"):
        shutil.rmtree(out / d, ignore_errors=True)
    for d in ("images/train", "images/val", "labels/train", "labels/val"):
        (out / d).mkdir(parents=True)

    print(f"\nbuilding dataset in {out} ...", flush=True)
    stats = defaultdict(lambda: [0, 0])
    for p in files:
        split = reg.split(p.name)
        folder, meta = cached[p.name]
        place(folder / "det.jpg", out / "images" / split / f"{p.stem}.jpg")
        w, h = meta["w"], meta["h"]
        lines = [obb_line(b, classes.index(b[0]), w, h) for b in boxes.get(p.name, [])]
        (out / "labels" / split / f"{p.stem}.txt").write_text("".join(lines))
        stats[split][0] += 1
        stats[split][1] += len(lines)
        print(f"  {split:5s} {p.name}: {len(lines)} boxes", flush=True)

    (out / "data.yaml").write_text(yaml.safe_dump({
        "path": str(out.resolve()), "train": "images/train", "val": "images/val",
        "names": dict(enumerate(classes)), "max_side": max_side}, sort_keys=False))
    for s in ("train", "val"):
        print(f"{s}: {stats[s][0]} images, {stats[s][1]} boxes")
    print(f"val slides: {sorted({reg.subject(p.name) for p in files if reg.split(p.name) == 'val'})}")
    print(f"dataset ready: {out / 'data.yaml'}  ->  python training/detection/train_det.py train --target roi")


def write_follicle_dataset(out: Path, files, reg, boxes, um_per_px: float, tile: int, folds: int,
                           seed: int, cached, cls: str = "follicle"):
    """Follicle tiles at a fixed um/px: images/ + labels/ (flat), train.txt / val.txt (same val slides as
    yolo_det) and fold<k>_{train,val}.txt for --folds slide-level cross-validation folds."""
    if out.exists() and any(out.iterdir()) and not (out / "data.yaml").exists():
        raise SystemExit(f"{out} exists and is not a dataset made by this script")
    for d in ("images", "labels"):
        shutil.rmtree(out / d, ignore_errors=True)
        (out / d).mkdir(parents=True)
    for p in out.glob("*.txt"):
        p.unlink()
    for p in out.glob("*.yaml"):
        p.unlink()

    print(f"\nbuilding follicle tiles ({tile} px at {um_per_px} um/px) in {out} ...", flush=True)
    tiles = defaultdict(list)  # slide -> tile image paths ("./" = relative to the list file, for ultralytics)
    n_fol = defaultdict(int)
    missing = []
    for p in files:
        upp = reg.um_per_px(p.name)
        if not upp:
            missing.append(p.name)
            continue
        folder, meta = cached[p.name]
        f = upp / um_per_px
        quads = [quad_pts(b) * f for b in boxes.get(p.name, []) if b[0] == cls]
        key, kept = reg.subject(p.name), 0
        for x0, y0, tissue in meta["tiles"]:
            clipped = [q for q in (clip_quad(q - (x0, y0), tile) for q in quads) if q is not None]
            if not clipped and not tissue:
                continue
            name = f"{p.stem}__x{x0}_y{y0}"
            place(folder / "tiles" / f"x{x0}_y{y0}.jpg", out / "images" / f"{name}.jpg")
            (out / "labels" / f"{name}.txt").write_text("".join(
                "0 " + " ".join(f"{v / tile:.6f}" for v in q.ravel()) + "\n" for q in clipped))
            tiles[key].append(f"./images/{name}.jpg")
            kept += 1
        n_fol[key] += len(quads)
        print(f"  {p.name}: {upp:.3g} um/px -> {kept} tiles, {len(quads)} follicles", flush=True)
    if missing:
        print(f"WARNING: no um/px in the dataset registry, skipped: {missing}")
    val = {reg.subject(p.name) for p in files if reg.split(p.name) == "val"}

    def write_split(prefix, val_slides, yaml_name):
        for split, sel in (("train", lambda s: s not in val_slides), ("val", lambda s: s in val_slides)):
            paths = [t for s in sorted(tiles) if sel(s) for t in tiles[s]]
            (out / f"{prefix}{split}.txt").write_text("\n".join(paths) + "\n")
        (out / yaml_name).write_text(yaml.safe_dump({
            "path": str(out.resolve()), "train": f"{prefix}train.txt", "val": f"{prefix}val.txt",
            "names": {0: cls}, "um_per_px": um_per_px, "tile": tile, "overlap": TILE_OVERLAP}, sort_keys=False))

    write_split("", val, "data.yaml")
    # balance follicles across folds (most-annotated slides first, each to the emptiest fold), then slides
    slides = sorted(tiles)
    random.Random(seed).shuffle(slides)
    slides.sort(key=lambda s: -n_fol[s])
    load = [[0, 0] for _ in range(folds)]
    fold_of = {}
    for s in slides:
        k = min(range(folds), key=lambda i: tuple(load[i]) if n_fol[s] else tuple(load[i][::-1]))
        fold_of[s] = k
        load[k][0] += n_fol[s]
        load[k][1] += 1
    for k in range(folds):
        write_split(f"fold{k}_", {s for s, v in fold_of.items() if v == k}, f"fold{k}.yaml")
    (out / "folds.json").write_text(json.dumps(dict(sorted(fold_of.items())), indent=2))
    n_val = sum(len(tiles[s]) for s in tiles if s in val)
    print(f"follicle tiles: {sum(map(len, tiles.values())) - n_val} train / {n_val} val; "
          f"{folds} folds (follicles, slides): {[tuple(v) for v in load]}")
    print(f"dataset ready: {out / 'data.yaml'}  ->  python training/detection/train_det.py train --target follicle")


class Annotator:
    def __init__(self, args):
        self.args = args
        self.importing = bool(args.pred_source)
        excluded = load_excluded(args.exclude)
        if self.importing:
            reg = Registry()
            skip = excluded | set(load_csv(Path(args.csv)))
            subjects = {r["subject"] for r in reg.rows.values()}

            def wanted(p):
                if p.name in skip:
                    return False
                if (IMAGES / p.name).exists() and os.path.samefile(p, IMAGES / p.name):
                    return not reg.has_qc(p.name)
                return reg.subject(p.name) not in subjects  # another copy of a slide already in the dataset

            self.files = [p for p in list_images(Path(args.pred_source)) if wanted(p)]
            if not self.files:
                raise SystemExit(f"no images in {args.pred_source} that are not already in the dataset")
            self.csv_path = Path(args.pending) / "boxes.csv"
            self.boxes = load_csv(self.csv_path)
            names = {p.name for p in self.files}
            preds = {n: bs for n, bs in load_preds(args.preds, args.min_conf).items() if n in names} \
                if args.preds else {}
            unknown = {b[0] for bs in preds.values() for b in bs} - set(args.classes.split(","))
            if unknown:
                raise SystemExit(f"--preds classes {sorted(unknown)} not in --classes {args.classes}")
            for name, bs in preds.items():
                self.boxes.setdefault(name, bs)
            print(f"{len(self.files)} images to review, {sum(bool(self.boxes.get(n)) for n in names)} with "
                  "predicted / pending boxes", flush=True)
        else:
            self.files = [p for p in Registry().files(None if args.all else "qc") if p.name not in excluded]
            if not self.files:
                raise SystemExit("no qc images in datasets/registry.csv (--all lists every registered image)")
            self.csv_path = Path(args.csv)
            self.boxes = load_csv(self.csv_path)
        self.W, self.H = (int(v) for v in args.win.lower().split("x"))
        self.classes = class_list(args.classes, self.boxes)
        self.history = {}
        self.sections_path = self.csv_path.with_name("sections.csv")
        self.n_sections = args.sections
        # id(box) -> (box, state); holding the box keeps its id from being reused
        self.sec = {}
        stored = load_sections(self.sections_path)
        for name, bs in self.boxes.items():
            for ri, box in enumerate(b for b in bs if b[0] == ROI_CLASS):
                if st := stored.get(name, {}).get(ri):
                    self.sec[id(box)] = (box, st)
        self.rate = False
        self.cut_drag = None
        self.menu = None
        buttons = [b for b in BUTTONS if b[1] != "rate" or ROI_CLASS in self.classes]
        if self.importing:
            buttons.insert(0, ("Accept", "accept"))
        bw, gap = 90, 8
        self.buttons = [(label, action, (self.W - (len(buttons) - k) * (bw + gap), 6, bw, HUD - 12))
                        for k, (label, action) in enumerate(buttons)]
        if len(self.classes) > 1:
            x = self.buttons[0][2][0] - gap
            for k in reversed(range(min(len(self.classes), 9))):
                label = f"{k + 1} {self.classes[k]}"
                w = cv2.getTextSize(label, FONT, 0.55, 1)[0][0] + 16
                x -= w + gap
                self.buttons.insert(0, (label, k, (x, 6, w, HUD - 12)))
        self.text_w = self.buttons[0][2][0] - 16
        self.cls = 0
        self.points = []
        self.pan = None
        self.drag = None
        self.move_drag = None
        self.box_mode = "add"
        self.mouse = (0, 0)
        self.dirty = True
        need = set(self.classes)
        self.i = 0 if self.importing else next((k for k, p in enumerate(self.files)
                                                if not need <= {b[0] for b in self.boxes.get(p.name, [])}), 0)

    # ---------------------------------------------------------------- view
    def read_image(self, p: Path):
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img is None:
            raise SystemExit(f"could not read {p}")
        return img

    def to_img(self, x, y):
        return self.ox + x / self.s, self.oy + y / self.s

    def to_disp(self, ix, iy):
        return int(round((ix - self.ox) * self.s)), int(round((iy - self.oy) * self.s))

    def load(self):
        p = self.files[self.i]
        print(f"loading [{self.i + 1}/{len(self.files)}] {p.name} ...", flush=True)
        img = self.read_image(p)
        self.ih, self.iw = img.shape[:2]
        self.points = []
        self.drag = None
        self.cut_drag = None
        # pyramid so zoomed-out views don't resize the full-resolution image every frame
        self.pyr = [img]
        while max(self.pyr[-1].shape[:2]) > 1024:
            self.pyr.append(cv2.pyrDown(self.pyr[-1]))
        self.fit()

    def fit(self):
        self.s = self.fit_s = min(self.W / self.iw, (self.H - HUD) / self.ih)
        self.ox = -((self.W - self.iw * self.s) / 2) / self.s
        self.oy = -(HUD + (self.H - HUD - self.ih * self.s) / 2) / self.s
        self.dirty = True

    def zoom(self, factor, x, y):
        ix, iy = self.to_img(x, y)
        self.s = float(np.clip(self.s * factor, self.fit_s / 2, 8.0))
        self.ox, self.oy = ix - x / self.s, iy - y / self.s
        self.dirty = True

    def render(self):
        canvas = np.full((self.H, self.W, 3), 40, np.uint8)
        lvl = 0
        while lvl + 1 < len(self.pyr) and self.s * 2 ** (lvl + 1) <= 1:
            lvl += 1
        f, src = 2 ** lvl, self.pyr[lvl]
        x0, y0 = max(0.0, self.ox), max(0.0, self.oy)
        x1, y1 = min(self.iw, self.ox + self.W / self.s), min(self.ih, self.oy + self.H / self.s)
        if x1 > x0 and y1 > y0:
            crop = src[int(y0 / f):math.ceil(y1 / f), int(x0 / f):math.ceil(x1 / f)]
            dx0, dy0 = self.to_disp(x0, y0)
            dx1, dy1 = self.to_disp(x1, y1)
            dx1, dy1 = min(dx1, self.W), min(dy1, self.H)
            if dx1 > dx0 and dy1 > dy0 and crop.size:
                interp = cv2.INTER_AREA if dx1 - dx0 < crop.shape[1] else cv2.INTER_LINEAR
                canvas[dy0:dy1, dx0:dx1] = cv2.resize(crop, (dx1 - dx0, dy1 - dy0), interpolation=interp)

        rois = [b for b in self.cur() if b[0] == ROI_CLASS]
        if self.rate:
            overlay = canvas.copy()
            for box in rois:
                st = self.state(box)
                for k, rating in enumerate(st["ratings"]):
                    if rating:
                        quad = section_quad(box, st["cuts"][k], st["cuts"][k + 1])
                        cv2.fillPoly(overlay, [self.disp_poly(quad)], RATING_COLORS[rating])
            cv2.addWeighted(overlay, 0.3, canvas, 0.7, 0, canvas)

        for box in self.cur():
            col = COLORS[self.classes.index(box[0]) % len(COLORS)]
            pts = np.array([self.to_disp(px, py) for px, py in quad_pts(box)], np.int32)
            active = box[0] == self.classes[self.cls]
            cv2.polylines(canvas, [pts], True, col, 3 if active else 1, cv2.LINE_AA)
            if active and not self.points:
                for k, p in enumerate(pts):
                    held = self.drag and self.drag[0] is box and self.drag[1] == k
                    cv2.circle(canvas, tuple(int(v) for v in p), 6 if held else 4, (255, 255, 255) if held else col, -1)
            if len(self.classes) > 1:
                top = pts[pts[:, 1].argmin()]
                cv2.putText(canvas, box[0], (int(top[0]), int(top[1]) - 4), FONT, 0.5, col, 1, cv2.LINE_AA)
        for box in rois:
            st = self.state(box)
            col = COLORS[self.classes.index(ROI_CLASS) % len(COLORS)]
            for t in st["cuts"][1:-1]:
                p, q = (self.to_disp(*pt) for pt in divider_seg(box, t))
                cv2.line(canvas, p, q, col, 2 if self.rate else 1, cv2.LINE_AA)
            for k, rating in enumerate(st["ratings"]):
                if rating or self.rate:
                    c = self.disp_poly(section_quad(box, st["cuts"][k], st["cuts"][k + 1])).mean(axis=0)
                    label = str(rating) if rating else "?"
                    (tw, th), _ = cv2.getTextSize(label, FONT, 0.7, 2)
                    org = (int(c[0]) - tw // 2, int(c[1]) + th // 2)
                    cv2.putText(canvas, label, org, FONT, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
                    cv2.putText(canvas, label, org, FONT, 0.7, RATING_COLORS.get(rating, (255, 255, 255)), 2, cv2.LINE_AA)
        if self.rate and (hit := self.section_under()):
            box, k = hit
            quad = section_quad(box, self.state(box)["cuts"][k], self.state(box)["cuts"][k + 1])
            cv2.polylines(canvas, [self.disp_poly(quad)], True, (255, 255, 255), 2, cv2.LINE_AA)
        if self.points:
            pts = [self.to_disp(px, py) for px, py in self.points] + [self.mouse]
            if len(self.points) == 3:
                pts.append(pts[0])
            cv2.polylines(canvas, [np.array(pts, np.int32)], False, (255, 255, 255), 1, cv2.LINE_AA)
            for p in pts[:len(self.points)]:
                cv2.circle(canvas, p, 4, (0, 0, 255), -1)

        ix, iy = self.to_img(*self.mouse)
        cv2.rectangle(canvas, (0, 0), (self.W, HUD), (0, 0, 0), -1)
        drawing = f"   drawing: point {len(self.points) + 1}/4 (Esc cancels)" if self.points else ""
        counts = "  ".join(f"{c}: {sum(b[0] == c for b in self.cur())}" for c in self.classes)
        if ROI_CLASS in self.classes:
            ratings = [r for b in rois for r in self.state(b)["ratings"]]
            counts += f"  rated {sum(r is not None for r in ratings)}/{len(ratings)}"
        line1 = f"[{self.i + 1}/{len(self.files)}] {self.files[self.i].name}   {counts}{drawing}"
        line2 = (f"class {self.cls + 1}: {self.classes[self.cls]}   zoom {self.s:.3f}   x={int(ix)} y={int(iy)}   "
                 "| click 4 corners, drag corner to edit, R-drag pan, wheel zoom, x delete, f fit, r rate")
        if self.rate:
            line2 = ("RATE MODE (r exits) | hover a section: 1 worst - 3 best, 0 clear | drag a divider to move it "
                     "| R-drag pan, wheel zoom")
        if self.importing:
            line2 = "PSEUDOLABELS: fix boxes, then a = accept into dataset | " + line2
        for text, y, scale, col in ((line1, 17, 0.5, (255, 255, 255)), (line2, 36, 0.45, (180, 180, 180))):
            while len(text) > 4 and cv2.getTextSize(text, FONT, scale, 1)[0][0] > self.text_w:
                text = text[:-4] + "..."
            cv2.putText(canvas, text, (8, y), FONT, scale, col, 1, cv2.LINE_AA)
        for label, action, (bx, by, bw, bh) in self.buttons:
            if isinstance(action, int):
                col = COLORS[action % len(COLORS)]
                fill = tuple(c // 2 for c in col) if action == self.cls else (50, 50, 50)
                cv2.rectangle(canvas, (bx, by), (bx + bw, by + bh), fill, -1)
                cv2.rectangle(canvas, (bx, by), (bx + bw, by + bh), col, 2 if action == self.cls else 1)
            else:
                active = (action == "rate" and self.rate) or (action == "menu" and self.menu is not None)
                fill = (60, 140, 60) if action in ("next", "accept") else (0, 110, 200) if active else (90, 90, 90)
                cv2.rectangle(canvas, (bx, by), (bx + bw, by + bh), fill, -1)
            (tw, th), _ = cv2.getTextSize(label, FONT, 0.55, 1)
            cv2.putText(canvas, label, (bx + (bw - tw) // 2, by + (bh + th) // 2), FONT, 0.55,
                        (255, 255, 255), 1, cv2.LINE_AA)
        if self.menu is not None:
            self.render_menu(canvas)
        return canvas

    def render_menu(self, canvas):
        mx, my, rows = self.menu_rect()
        items = self.menu_items()
        top = self.menu["scroll"]
        shown = items[top:top + rows]
        hover = self.menu_row_under(*self.mouse)
        y1 = my + (len(shown) + 1) * ROW + 4
        cv2.rectangle(canvas, (mx, my), (mx + MENU_W, y1), (30, 30, 30), -1)
        cv2.rectangle(canvas, (mx, my), (mx + MENU_W, y1), (200, 200, 200), 1)
        head = f"filter: {self.menu['filter']}_   {len(items)}/{len(self.files)}   (type, Enter, Esc)"
        cv2.putText(canvas, head, (mx + 8, my + 16), FONT, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
        for r, k in enumerate(shown):
            ry = my + (r + 1) * ROW
            if k == hover or k == self.i:
                fill = (90, 90, 90) if k == hover else (80, 50, 0)
                cv2.rectangle(canvas, (mx + 1, ry + 2), (mx + MENU_W - 8, ry + ROW + 1), fill, -1)
            name = self.files[k].name
            status = self.menu_status(name)
            sw = cv2.getTextSize(status, FONT, 0.42, 1)[0][0]
            label = f"{k + 1:3d}  {name}"
            while len(label) > 4 and cv2.getTextSize(label, FONT, 0.45, 1)[0][0] > MENU_W - sw - 36:
                label = label[:-4] + "..."
            col = (120, 230, 120) if self.menu_done(name) else (220, 220, 220)
            cv2.putText(canvas, label, (mx + 8, ry + 16), FONT, 0.45, col, 1, cv2.LINE_AA)
            cv2.putText(canvas, status, (mx + MENU_W - sw - 14, ry + 16), FONT, 0.42, (170, 170, 170), 1, cv2.LINE_AA)
        if len(items) > rows:
            h = y1 - my - ROW
            b0 = my + ROW + h * top // len(items)
            b1 = my + ROW + h * (top + len(shown)) // len(items)
            cv2.rectangle(canvas, (mx + MENU_W - 6, b0), (mx + MENU_W - 2, b1), (200, 200, 200), -1)

    # ---------------------------------------------------------------- image menu
    def menu_status(self, name):
        bs = self.boxes.get(name, [])
        status = "  ".join(f"{c[:3]} {sum(b[0] == c for b in bs)}" for c in self.classes)
        if ROI_CLASS in self.classes:
            ratings = [x for b in bs if b[0] == ROI_CLASS for x in self.state(b)["ratings"]]
            status += f"  rated {sum(x is not None for x in ratings)}/{len(ratings)}"
        return status

    def menu_done(self, name):
        return set(self.classes) <= {b[0] for b in self.boxes.get(name, [])}

    def menu_items(self):
        f = self.menu["filter"].lower()
        return [k for k, p in enumerate(self.files) if f in f"{p.name}  {self.menu_status(p.name)}".lower()]

    def menu_rect(self):
        bx = next(r[0] for _, action, r in self.buttons if action == "menu")
        return min(bx, self.W - MENU_W - 4), HUD, max(1, (self.H - HUD - 8) // ROW - 1)

    def open_menu(self):
        self.points = []
        self.pan = None
        if self.drag:
            self.end_drag()
        if self.cut_drag:
            self.end_cut_drag()
        _, _, rows = self.menu_rect()
        self.menu = {"filter": "", "scroll": self.i - rows // 2}
        self.scroll_menu(0)

    def scroll_menu(self, d):
        _, _, rows = self.menu_rect()
        top = max(0, len(self.menu_items()) - rows)
        self.menu["scroll"] = int(np.clip(self.menu["scroll"] + d, 0, top))

    def menu_row_under(self, x, y):
        mx, my, rows = self.menu_rect()
        r = (y - my) // ROW - 1  # row 0 is the filter line
        items = self.menu_items()
        if mx <= x <= mx + MENU_W and 0 <= r < rows and self.menu["scroll"] + r < len(items):
            return items[self.menu["scroll"] + r]
        return None

    def menu_key(self, k):
        _, _, rows = self.menu_rect()
        if k == 27:
            self.menu = None
        elif k == 13:
            items = self.menu_items()[self.menu["scroll"]:]
            self.menu = None
            if items:
                self.goto(items[0])
        elif k in (KEY_UP, KEY_DOWN, KEY_PGUP, KEY_PGDN):
            self.scroll_menu({KEY_UP: -1, KEY_DOWN: 1, KEY_PGUP: -rows, KEY_PGDN: rows}[k])
        elif k == 8:
            self.menu["filter"] = self.menu["filter"][:-1]
            self.scroll_menu(-len(self.files))
        elif 32 <= k <= 126:
            self.menu["filter"] += chr(k)
            self.scroll_menu(-len(self.files))

    def menu_mouse(self, ev, x, y, flags):
        if ev == cv2.EVENT_LBUTTONDOWN:
            j = self.menu_row_under(x, y)
            mx, my, _ = self.menu_rect()
            on_filter_line = mx <= x <= mx + MENU_W and my <= y <= my + ROW
            if j is not None:
                self.menu = None
                self.goto(j)
            elif not on_filter_line:
                self.menu = None
        elif ev == cv2.EVENT_MOUSEWHEEL:
            self.scroll_menu(-3 if flags > 0 else 3)

    # ---------------------------------------------------------------- boxes
    def cur(self):
        return self.boxes.setdefault(self.files[self.i].name, [])

    def clamp(self, ix, iy):
        return min(max(ix, 0), self.iw), min(max(iy, 0), self.ih)

    def hist(self):
        return self.history.setdefault(self.files[self.i].name, [])

    def add_box(self, box):
        self.cur().append(box)
        self.hist().append(("add", box))

    def add_point(self, ix, iy):
        self.points.append((ix, iy))
        if len(self.points) == 4:
            quad = order_quad(self.points)
            self.points = []
            if cv2.contourArea(np.array(quad, np.float32)) * self.s ** 2 >= 9:
                self.add_box([self.classes[self.cls], *(round(v) for p in quad for v in p)])

    def corner_under(self, x, y):
        """(box, corner index) of the nearest selected-class corner within GRAB display px, else None."""
        best, best_d = None, GRAB
        for box in self.cur():
            if box[0] != self.classes[self.cls]:
                continue
            for k, (px, py) in enumerate(quad_pts(box)):
                dx, dy = self.to_disp(px, py)
                d = math.hypot(dx - x, dy - y)
                if d <= best_d:
                    best, best_d = (box, k), d
        return best

    def end_drag(self):
        box, _, old = self.drag
        self.drag = None
        quad = order_quad([tuple(p) for p in quad_pts(box)])
        if cv2.contourArea(np.array(quad, np.float32)) * self.s ** 2 < 9:
            box[1:9] = old
            return
        box[1:9] = [round(v) for p in quad for v in p]
        if box[1:9] != old:
            self.hist().append(("move", box, old))

    def box_under_cursor(self, ix, iy):
        """Return the selected-class box under an image-space point."""
        selected = self.classes[self.cls]
        hits = [b for b in self.cur()
                if b[0] == selected
                and cv2.pointPolygonTest(quad_pts(b), (float(ix), float(iy)), False) >= 0]
        if not hits:
            hits = [b for b in self.cur()
                    if cv2.pointPolygonTest(quad_pts(b), (float(ix), float(iy)), False) >= 0]
        return min(hits, key=lambda b: cv2.contourArea(quad_pts(b))) if hits else None

    def end_move(self):
        box, _, _, old = self.move_drag
        self.move_drag = None
        if box[1:9] != old:
            self.hist().append(("move", box, old))

    def delete_under_cursor(self):
        ix, iy = self.to_img(*self.mouse)
        hits = [b for b in self.cur() if b[0] == self.classes[self.cls]
                and cv2.pointPolygonTest(quad_pts(b), (ix, iy), False) >= 0]
        if hits:
            box = min(hits, key=lambda b: cv2.contourArea(quad_pts(b)))
            idx = next(k for k, b in enumerate(self.cur()) if b is box)
            self.hist().append(("del", self.cur().pop(idx), idx))

    # ---------------------------------------------------------------- sections
    def state(self, box):
        if id(box) not in self.sec:
            self.sec[id(box)] = (box, even_sections(self.n_sections))
        return self.sec[id(box)][1]

    def disp_poly(self, quad):
        return np.array([self.to_disp(px, py) for px, py in quad], np.int32)

    def section_under(self):
        ix, iy = self.to_img(*self.mouse)
        for box in reversed([b for b in self.cur() if b[0] == ROI_CLASS]):
            cuts = self.state(box)["cuts"]
            for k in range(len(cuts) - 1):
                if cv2.pointPolygonTest(section_quad(box, cuts[k], cuts[k + 1]), (float(ix), float(iy)), False) >= 0:
                    return box, k
        return None

    def divider_under(self, x, y):
        best, best_d = None, GRAB
        p = np.array([x, y], np.float32)
        for box in self.cur():
            if box[0] != ROI_CLASS:
                continue
            cuts = self.state(box)["cuts"]
            for k in range(1, len(cuts) - 1):
                a, b = (np.array(self.to_disp(*pt), np.float32) for pt in divider_seg(box, cuts[k]))
                d = seg_dist(p, a, b)
                if d <= best_d:
                    best, best_d = (box, k), d
        return best

    def rate_section(self, rating):
        if hit := self.section_under():
            box, k = hit
            ratings = self.state(box)["ratings"]
            if ratings[k] != rating:
                self.hist().append(("rate", box, k, ratings[k]))
                ratings[k] = rating

    def end_cut_drag(self):
        box, k, old = self.cut_drag
        self.cut_drag = None
        if self.state(box)["cuts"][k] != old:
            self.hist().append(("cut", box, k, old))

    def undo(self):
        if self.points:
            self.points.pop()
        elif self.hist():
            op, box, *rest = self.hist().pop()
            if op == "add":
                self.cur().remove(box)
            elif op == "del":
                self.cur().insert(rest[0], box)
            elif op == "move":
                box[1:9] = rest[0]
            elif op == "cut":
                self.state(box)["cuts"][rest[0]] = rest[1]
            else:
                self.state(box)["ratings"][rest[0]] = rest[1]
        elif self.cur() and not self.rate:
            # boxes loaded from a previous session have no history; fall back to removing the last one
            self.cur().pop()

    def save(self):
        write_annotations(self.csv_path, self.boxes)
        if ROI_CLASS in self.classes:
            write_sections(self.sections_path, self.boxes, self.state)
        if not self.importing:
            reg = Registry()
            for name in sorted(n for n, bs in self.boxes.items() if bs and "qc" not in reg.tasks(n)):
                reg.register(name, ["qc"])
                print(f"registered {name} for qc", flush=True)
        if self.files:
            print(f"saved {len(self.cur())} boxes for {self.files[self.i].name}", flush=True)

    def accept(self):
        """Copy the current image into the dataset with its boxes, section ratings and um/px; drop it from pending."""
        a, p = self.args, self.files[self.i]
        if not self.cur():
            print(f"NOT accepted: {p.name} has no boxes", flush=True)
            return
        dst = IMAGES / p.name
        if dst.exists() and not filecmp.cmp(p, dst, shallow=False):
            print(f"NOT accepted: {dst} exists and differs from {p}; rename one of them", flush=True)
            return
        um = a.um_per_px or Registry().um_per_px(p.name)
        if not um:
            print(f"NOT accepted: no um/px for {p.name}; pass --um-per-px", flush=True)
            return
        self.save()
        print(f"copying {p.name} into {IMAGES} ...", flush=True)
        Registry().add(p, ["qc"], um, origin="annotate_qc_boxes")

        data_csv = Path(a.csv)
        data = load_csv(data_csv)
        stored = load_sections(data_csv.with_name("sections.csv"))
        states = {}
        for name, bs in data.items():
            for ri, box in enumerate(b for b in bs if b[0] == ROI_CLASS):
                if st := stored.get(name, {}).get(ri):
                    states[id(box)] = st
        data[p.name] = self.cur()
        for box in data[p.name]:
            if box[0] == ROI_CLASS:
                states[id(box)] = self.state(box)
        write_annotations(data_csv, data)
        write_sections(data_csv.with_name("sections.csv"), data,
                       lambda b: states.get(id(b)) or even_sections(self.n_sections))

        counts = ", ".join(f"{c} {sum(b[0] == c for b in data[p.name])}" for c in self.classes)
        print(f"accepted {p.name} ({counts}) -> {data_csv}", flush=True)
        del self.boxes[p.name]
        self.history.pop(p.name, None)
        self.files.pop(self.i)
        self.i = min(self.i, len(self.files) - 1)
        self.save()
        if self.files:
            self.load()

    def go(self, step):
        j = min(max(self.i + step, 0), len(self.files) - 1)
        if j == self.i:
            print("already at the " + ("last" if step > 0 else "first") + " image", flush=True)
            return
        self.goto(j)

    def goto(self, j):
        if j == self.i:
            return
        self.save()
        self.i = j
        canvas = self.render()
        cv2.putText(canvas, f"Loading {self.files[j].name} ...", (20, HUD + 40), FONT, 0.9, (0, 255, 255), 2, cv2.LINE_AA)
        cv2.imshow(WIN, canvas)
        cv2.waitKey(1)
        self.load()

    def act(self, action):
        if isinstance(action, int):
            self.cls = action
        elif action == "next":
            self.go(1)
        elif action == "prev":
            self.go(-1)
        elif action == "undo":
            self.undo()
        elif action == "rate":
            self.rate = not self.rate and ROI_CLASS in self.classes
            self.points = []
        elif action == "menu":
            self.open_menu()
        elif action == "accept" and self.importing:
            self.points = []
            self.accept()
        self.dirty = True

    # ---------------------------------------------------------------- events
    def on_mouse(self, ev, x, y, flags, _):
        self.mouse = (x, y)
        self.dirty = True
        if self.menu is not None:
            self.menu_mouse(ev, x, y, flags)
            return
        ix, iy = self.clamp(*self.to_img(x, y))
        if ev == cv2.EVENT_LBUTTONDOWN:
            if y < HUD:
                for _, action, (bx, by, bw, bh) in self.buttons:
                    if bx <= x <= bx + bw and by <= y <= by + bh:
                        self.act(action)
            elif self.rate:
                if hit := self.divider_under(x, y):
                    box, k = hit
                    self.cut_drag = (box, k, self.state(box)["cuts"][k])
            elif not self.points and (hit := self.corner_under(x, y)):
                self.drag = (*hit, hit[0][1:9])
            elif not self.points and self.box_mode == "edit" and (box := self.box_under_cursor(ix, iy)) is not None:
                self.move_drag = (box, ix, iy, box[1:9].copy())
            else:
                if self.box_mode == "edit":
                    self.move_drag = None
                else:
                    self.add_point(ix, iy)
        elif ev == cv2.EVENT_LBUTTONUP:
            if self.drag:
                self.end_drag()
            if self.move_drag:
                self.end_move()
            if self.cut_drag:
                self.end_cut_drag()
        elif ev == cv2.EVENT_RBUTTONDOWN:
            self.pan = (x, y, self.ox, self.oy)
        elif ev == cv2.EVENT_MOUSEMOVE:
            if self.drag:
                box, k, _ = self.drag
                box[1 + 2 * k], box[2 + 2 * k] = round(ix), round(iy)
            if self.move_drag:
                box, ox, oy, old = self.move_drag
                dx, dy = ix - ox, iy - oy
                pts = np.array(old, dtype=np.float32).reshape(4, 2)
                dx = float(np.clip(dx, -pts[:, 0].min(), self.iw - pts[:, 0].max()))
                dy = float(np.clip(dy, -pts[:, 1].min(), self.ih - pts[:, 1].max()))
                shifted = pts + (dx, dy)
                box[1:9] = [round(v) for p in shifted for v in p]
            if self.cut_drag:
                box, k, _ = self.cut_drag
                cuts = self.state(box)["cuts"]
                cuts[k] = float(np.clip(axis_t(box, ix, iy), cuts[k - 1] + MIN_GAP, cuts[k + 1] - MIN_GAP))
            if self.pan:
                px, py, ox, oy = self.pan
                self.ox, self.oy = ox - (x - px) / self.s, oy - (y - py) / self.s
        elif ev == cv2.EVENT_RBUTTONUP:
            self.pan = None
        elif ev == cv2.EVENT_MOUSEWHEEL:
            self.zoom(1.25 if flags > 0 else 0.8, x, y)
        self.dirty = True

    def run(self):
        cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(WIN, self.on_mouse)
        self.load()
        while self.files:
            if self.dirty:
                cv2.imshow(WIN, self.render())
                self.dirty = False
            k = cv2.waitKeyEx(15)
            if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
                break
            if k == -1:
                continue
            if self.key(k):
                break
        self.save()
        cv2.destroyAllWindows()

    def key(self, k):
        """Handle key k (cv2.waitKeyEx code); True = quit."""
        if self.menu is not None:
            self.menu_key(k)
        elif k == 27 and self.box_mode == "edit":
            self.box_mode = "add"
            self.points = []
        elif k in (ord("q"), 27):
            return True
        elif k == ord("g"):
            self.act("menu")
        elif k in (ord("n"), 32, KEY_RIGHT):
            self.act("next")
        elif k in (ord("p"), KEY_LEFT):
            self.act("prev")
        elif k == ord("r"):
            self.act("rate")
        elif k == ord("a"):
            self.act("accept")
        elif k == ord("v"):
            self.box_mode = "edit" if self.box_mode != "edit" else "add"
            self.points = []
        elif self.rate and ord("0") <= k <= ord("9"):
            if k <= ord("3"):
                self.rate_section(k - ord("0") or None)
        elif ord("1") <= k <= ord("9") and k - ord("1") < len(self.classes):
            self.cls = k - ord("1")
        elif k in (ord("u"), CTRL_Z):
            self.act("undo")
        elif k == ord("x"):
            self.delete_under_cursor()
        elif k == ord("f"):
            self.fit()
        elif k in (ord("+"), ord("=")):
            self.zoom(1.25, self.W / 2, self.H / 2)
        elif k == ord("-"):
            self.zoom(0.8, self.W / 2, self.H / 2)
        elif k == ord("s"):
            self.save()
        self.dirty = True
        return False


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--all", action="store_true", help="list every registered image, not only the qc ones")
    ap.add_argument("--exclude", default=str(QC / "excluded.txt"), help="file listing image names to skip (one per line)")
    ap.add_argument("--classes", default="follicle,roi", help="comma-separated class names (keys 1-9)")
    ap.add_argument("--csv", default=str(QC / "boxes.csv"), help="box list in original pixel coordinates")
    ap.add_argument("--win", default="1400x850", help="window size WxH; lower it for small screens")
    ap.add_argument("--dataset", default=str(DERIVED / "yolo_det"), help="training dataset rebuilt on quit")
    ap.add_argument("--max-side", type=int, default=1024, help="dataset images are downscaled to this long side")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--prepare-only", action="store_true", help="rebuild the datasets without opening the annotator")
    ap.add_argument("--sections", type=int, default=5, help="number of even sections each new roi box is split into")
    ap.add_argument("--follicle-dataset", default=str(DERIVED / "yolo_follicle"),
                    help="follicle tile dataset rebuilt on quit")
    ap.add_argument("--follicle-um-per-px", type=float, default=2.5, help="scale of the follicle tiles")
    ap.add_argument("--follicle-tile", type=int, default=1024, help="follicle tile size in px (= training imgsz)")
    ap.add_argument("--folds", type=int, default=5, help="slide-level cross-validation folds of the follicle tiles")
    ap.add_argument("--preds", help="comma-separated detections.csv files from train_det.py predict: review them as "
                    "pseudolabels on the --pred-source images; a / Accept adds an image to the dataset")
    ap.add_argument("--pred-source", help="folder of the images the --preds detections refer to")
    ap.add_argument("--um-per-px", type=float, help="um/px of new --pred-source images (registered ones keep theirs)")
    ap.add_argument("--min-conf", type=float, default=0.25, help="drop predicted boxes below this confidence")
    ap.add_argument("--pending", default=str(QC / "pending"),
                    help="folder for reviewed but not yet accepted --preds boxes and ratings")
    return ap


def main():
    args = build_parser().parse_args()
    if args.sections < 1:
        raise SystemExit("--sections must be >= 1")
    if args.preds and not args.pred_source:
        raise SystemExit("--preds needs --pred-source")
    if not args.prepare_only:
        Annotator(args).run()
    prepare_dataset(args)


if __name__ == "__main__":
    main()
