#!/usr/bin/env python3
"""
datasets.py -- the shared training data: one image store, one registry, per-task annotations.

    datasets/images/              every training image, once
    datasets/registry.csv         file, subject, split, tasks, um_per_px, rot_k, sha256, origin
    datasets/annotations/seg/     data.yaml (class names, reference_um_per_px) + <stem>.txt YOLO-seg polygons
    datasets/annotations/qc/      boxes.csv, sections.csv, excluded.txt, pending/ (training/annotate_qc_boxes.py)
    datasets/annotations/renditions.csv   aligned image pairs showing the same pixels (training/pseudolabel.py align)
    datasets/derived/             yolo_det/, yolo_follicle/ (rebuilt by annotate_qc_boxes.py --prepare-only)

Every image of a subject (subject_key: renditions such as .jpg / .tif, _1, -42Y5X84-W10, _with_roi,
_corrected share one) has the same split in every task, so no model is validated on a slide another
task trained on. New subjects get a split from auto_split. tasks: seg = segmentation image (labels in
annotations/seg), qc = ROI / follicle boxes and section ratings. rot_k = clockwise quarter turns that
make the image upright (blank = unknown); images with a rot_k train the orientation model. Trainers use
one image per rendition group (Registry.primary: the finest um/px, then the most annotated), so a slide is
not trained on twice.

    python training/datasets.py status    # images per task and split
    python training/datasets.py check     # missing files, mixed splits per subject, duplicates, orphans
"""

import argparse
import csv
import filecmp
import hashlib
import json
import os
import re
import shutil
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / "datasets"
IMAGES = ROOT / "images"
REGISTRY = ROOT / "registry.csv"
SEG = ROOT / "annotations" / "seg"
QC = ROOT / "annotations" / "qc"
RENDITIONS = ROOT / "annotations" / "renditions.csv"
MODIFIED = ROOT / "annotations" / "modified.json"  # image -> when its annotations were last edited in review
DERIVED = ROOT / "derived"
FIELDS = ["file", "subject", "split", "tasks", "um_per_px", "rot_k", "sha256", "origin"]
RENDITION_FIELDS = ["a", "b", "m00", "m01", "m02", "m10", "m11", "m12", "quarter_turns", "inliers", "ncc"]
SPLITS = ("train", "val", "test")
TASKS = ("seg", "qc")
EXTS = {".tif", ".tiff", ".svs", ".png", ".jpg", ".jpeg"}
VAL_FRAC = 0.2
_RENDITION = re.compile(r"(-[0-9a-z]{7}-w\d+|_pred|_corrected|_with_roi\d*|_rotate90cw|_tiff|\.svs_\d+|\.svs)$")


def subject_key(name: str) -> str:
    """'mde113f.svs_1.jpg', 'MDE113F.svs.tif' -> 'mde113f'."""
    s = Path(name).name.lower()
    while Path(s).suffix in EXTS:
        s = s[:-len(Path(s).suffix)]
    while (t := _RENDITION.sub("", s)) != s:
        s = t
    return s.strip()


def auto_split(subject: str, val_frac: float = VAL_FRAC) -> str:
    return "val" if int(hashlib.md5(subject.encode()).hexdigest(), 16) % 1000 < val_frac * 1000 else "train"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def seg_label(name: str) -> Path:
    return SEG / f"{Path(name).stem}.txt"


def replace_file(tmp: Path, dst: Path, tries: int = 50):
    """os.replace, retried while another process (a reader, OneDrive) briefly holds dst open."""
    for i in range(tries):
        try:
            os.replace(tmp, dst)
            return
        except PermissionError:
            if i == tries - 1:
                raise
            time.sleep(0.1)


def modified_times() -> dict:
    """{image: ISO time its annotations were last edited in the reviewer}."""
    try:
        return json.loads(MODIFIED.read_text(encoding="utf-8")) if MODIFIED.exists() else {}
    except (OSError, ValueError):
        return {}


def _write_modified(times):
    MODIFIED.parent.mkdir(parents=True, exist_ok=True)
    tmp = MODIFIED.with_name(MODIFIED.name + ".tmp")
    tmp.write_text(json.dumps(dict(sorted(times.items())), indent=1), encoding="utf-8")
    replace_file(tmp, MODIFIED)


def mark_modified(name):
    from datetime import datetime

    times = modified_times()
    times[name] = datetime.now().isoformat(timespec="seconds")
    _write_modified(times)


def forget_modified(name):
    times = modified_times()
    if times.pop(name, None) is not None:
        _write_modified(times)


def read_renditions(path: Path = RENDITIONS):
    """renditions.csv rows; m.. = 2x3 affine mapping a's pixels onto b's."""
    if not Path(path).exists():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def rendition_transforms(path: Path = RENDITIONS):
    """{(a, b): 2x3 affine a px -> b px} for every aligned pair, in both directions."""
    import cv2
    import numpy as np

    out = {}
    for r in read_renditions(path):
        m = np.array([float(r[k]) for k in RENDITION_FIELDS[2:8]]).reshape(2, 3)
        out[r["a"], r["b"]] = m
        out[r["b"], r["a"]] = cv2.invertAffineTransform(m)
    return out


def yolo_yaml(path) -> Path:
    """A derived YOLO data yaml whose 'path' points at its own folder, so it survives moving the repo."""
    import yaml

    p = Path(path).resolve()
    meta = yaml.safe_load(p.read_text())
    if meta.get("path") != str(p.parent):
        meta["path"] = str(p.parent)
        p.write_text(yaml.safe_dump(meta, sort_keys=False))
    return p


class Registry:
    def __init__(self, path: Path = REGISTRY):
        self.path = Path(path)
        self.rows = {}
        if self.path.exists():
            with open(self.path, newline="", encoding="utf-8") as f:
                self.rows = {r["file"]: r for r in csv.DictReader(f)}

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.name + ".tmp")
        with open(tmp, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, FIELDS)
            w.writeheader()
            w.writerows(self.rows[k] for k in sorted(self.rows, key=str.lower))
        replace_file(tmp, self.path)

    def row(self, name):
        return self.rows.get(Path(name).name)

    def subject(self, name) -> str:
        r = self.row(name)
        return r["subject"] if r else subject_key(name)

    def subject_split(self, subject):
        return next((r["split"] for r in self.rows.values() if r["subject"] == subject and r["split"]), None)

    def split(self, name):
        r = self.row(name)
        return r["split"] if r else self.subject_split(subject_key(name))

    def tasks(self, name) -> set:
        r = self.row(name)
        return set(filter(None, r["tasks"].split(";"))) if r else set()

    def um_per_px(self, name):
        r = self.row(name)
        return float(r["um_per_px"]) if r and r["um_per_px"] else None

    def rot_k(self, name):
        r = self.row(name)
        return int(r["rot_k"]) if r and r["rot_k"] != "" else None

    def has_seg(self, name) -> bool:
        p = seg_label(name)
        return "seg" in self.tasks(name) and p.exists() and p.stat().st_size > 0

    def has_qc(self, name) -> bool:
        return "qc" in self.tasks(name)

    def groups(self):
        """{image: sorted list of the registered images showing the same pixels (itself included)}."""
        parent = {n: n for n in self.rows}

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for r in read_renditions():
            if r["a"] in parent and r["b"] in parent:
                parent[find(r["a"])] = find(r["b"])
        members = defaultdict(list)
        for n in self.rows:
            members[find(n)].append(n)
        return {n: sorted(members[find(n)], key=str.lower) for n in self.rows}

    def primary(self, paths):
        """One path per rendition group: the finest um/px (to 0.01), then the most annotated."""
        groups = self.groups()
        best = {}
        for p in paths:
            g = groups.get(p.name, [p.name])[0]
            n = p.name
            done = self.has_seg(n) + self.has_qc(n) + (self.rot_k(n) is not None)
            key = (round(self.um_per_px(n) or 99, 2), -done, n.lower())
            if g not in best or key < best[g][0]:
                best[g] = (key, p)
        return sorted((p for _, p in best.values()), key=lambda p: p.name.lower())

    def files(self, task=None, split=None, rot=False):
        """Image paths in the store, optionally only those of a task / split / with a known rot_k."""
        return [IMAGES / n for n, r in sorted(self.rows.items(), key=lambda kv: kv[0].lower())
                if (task is None or task in self.tasks(n)) and (split is None or r["split"] == split)
                and (not rot or r["rot_k"] != "")]

    def add(self, src: Path, tasks=(), um_per_px=None, rot_k=None, origin="", name=None, split=None) -> Path:
        """Copy src into the store as `name` (unless the same file is there) and register it.
        The split is the subject's existing one, else `split`, else auto_split."""
        src = Path(src)
        name = name or src.name
        dst = IMAGES / name
        if dst.exists():
            if src.resolve() != dst.resolve() and not filecmp.cmp(src, dst, shallow=False):
                raise SystemExit(f"{dst} exists and differs from {src}; rename one of them")
        else:
            IMAGES.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
        self.register(name, tasks, um_per_px, rot_k, origin, split)
        return dst

    def register(self, name, tasks=(), um_per_px=None, rot_k=None, origin="", split=None):
        """Add / update the registry row of an image already in the store, then save."""
        r = self.rows.get(name) or {k: "" for k in FIELDS} | {"file": name, "subject": subject_key(name)}
        have = self.subject_split(r["subject"])
        if split and have and split != have:
            raise SystemExit(f"{name}: subject {r['subject']!r} is already in {have}; cannot put it in {split}")
        r["split"] = r["split"] or have or split or auto_split(r["subject"])
        r["tasks"] = ";".join(t for t in TASKS if t in set(r["tasks"].split(";")) | set(tasks))
        if um_per_px:
            if r["um_per_px"] and abs(float(r["um_per_px"]) - um_per_px) > 1e-6:
                print(f"  kept the registered {r['um_per_px']} um/px of {name} (given {um_per_px})", flush=True)
            r["um_per_px"] = r["um_per_px"] or f"{um_per_px:g}"
        if rot_k is not None:
            r["rot_k"] = str(int(rot_k) % 4)
        r["origin"] = r["origin"] or origin
        r["sha256"] = sha256(IMAGES / name)
        self.rows[name] = r
        self.save()
        return r

    def check(self):
        """List of problems (empty = consistent)."""
        problems = []
        splits = defaultdict(set)
        for n, r in self.rows.items():
            if not (IMAGES / n).exists():
                problems.append(f"missing image: {n}")
            if r["split"] not in SPLITS:
                problems.append(f"{n}: split {r['split']!r} not in {SPLITS}")
            if not set(filter(None, r["tasks"].split(";"))) <= set(TASKS):
                problems.append(f"{n}: unknown tasks {r['tasks']!r}")
            if r["rot_k"] not in ("", "0", "1", "2", "3"):
                problems.append(f"{n}: rot_k {r['rot_k']!r} not in 0-3")
            if ("seg" in r["tasks"] or "qc" in r["tasks"]) and not r["um_per_px"]:
                problems.append(f"{n}: no um_per_px")
            splits[r["subject"]].add(r["split"])
        problems += [f"subject {s!r} is in several splits: {sorted(v)}" for s, v in splits.items() if len(v) > 1]
        dup = Counter(r["sha256"] for r in self.rows.values() if r["sha256"])
        problems += [f"identical files: {sorted(n for n, r in self.rows.items() if r['sha256'] == h)}"
                     for h, c in dup.items() if c > 1]
        for task in TASKS:
            used = self.primary([IMAGES / n for n in self.rows if task in self.tasks(n)])
            stems = Counter(p.stem for p in used)
            problems += [f"{task}: several images with stem {s!r}" for s, c in stems.items() if c > 1]
        if IMAGES.is_dir():
            problems += [f"not in the registry: {p.name}" for p in sorted(IMAGES.iterdir()) if p.name not in self.rows]
        seg_stems = {Path(n).stem for n in self.rows if "seg" in self.tasks(n)}
        if SEG.is_dir():
            problems += [f"seg label without a seg image: {p.name}" for p in sorted(SEG.glob("*.txt"))
                         if p.stem not in seg_stems]
        boxes = QC / "boxes.csv"
        if boxes.exists():
            with open(boxes, newline="") as f:
                names = {r["image"] for r in csv.DictReader(f)}
            problems += [f"boxes.csv image not registered for qc: {n}" for n in sorted(names)
                         if "qc" not in self.tasks(n)]
        return problems


def rot_k_from_polys(sc, epi, w, h, size=512, min_share=0.8):
    """Upright correction k (rotating k x 90 deg clockwise puts SC above the epidermis) from normalised
    SC / Epidermis polygons, or None if unclear. Each column holding both classes votes up / down by
    where its SC lies relative to its epidermis, each row left / right; the more unanimous axis wins."""
    import cv2
    import numpy as np

    f = size / max(w, h)
    sw, sh = max(1, round(w * f)), max(1, round(h * f))

    def raster(polys):
        m = np.zeros((sh, sw), np.uint8)
        for p in polys:
            cv2.fillPoly(m, [np.round(np.asarray(p, np.float32).reshape(-1, 2) * (sw, sh)).astype(np.int32)], 1)
        return m.astype(bool)

    ms, me = raster(sc), raster(epi)
    votes = {}
    for axis in (0, 1):  # 0: columns compare y (up/down), 1: rows compare x (left/right)
        s, e = (ms, me) if axis == 0 else (ms.T, me.T)
        idx = np.arange(s.shape[0], dtype=np.float32)[:, None]
        both = s.any(0) & e.any(0)
        if both.sum() < 5:
            votes[axis] = (0.0, 0)
            continue
        ys = (idx * s).sum(0)[both] / s.sum(0)[both]
        ye = (idx * e).sum(0)[both] / e.sum(0)[both]
        before = float((ys < ye).mean())  # SC above (axis 0) / left of (axis 1) the epidermis
        votes[axis] = (max(before, 1 - before), before)
    axis = max(votes, key=lambda k: votes[k][0])
    share, before = votes[axis]
    if share < min_share or share - votes[1 - axis][0] < 0.1:
        return None
    if axis == 0:
        return 0 if before > 0.5 else 2
    return 1 if before > 0.5 else 3  # SC on the left: a clockwise quarter turn moves it to the top


def cmd_status(_):
    reg = Registry()
    if not reg.rows:
        raise SystemExit(f"{REGISTRY} is empty or missing")
    print(f"{len(reg.rows)} images, {len({r['subject'] for r in reg.rows.values()})} subjects in {IMAGES}")
    rows = [("seg", lambda n: "seg" in reg.tasks(n)), ("seg labelled", reg.has_seg), ("qc", reg.has_qc),
            ("rot", lambda n: reg.rot_k(n) is not None)]
    print(f"{'images':14s}" + "".join(f"{s:>8s}" for s in SPLITS))
    for label, sel in rows:
        c = Counter(reg.rows[n]["split"] for n in reg.rows if sel(n))
        print(f"{label:14s}" + "".join(f"{c[s]:8d}" for s in SPLITS))

    groups = {tuple(g) for g in reg.groups().values()}
    tasks = (("seg", reg.has_seg), ("qc", reg.has_qc), ("rot", lambda n: reg.rot_k(n) is not None))
    print(f"\n{len(groups)} rendition groups (= slides); annotation on the image trainers use:")
    print(f"{'':14s}{'done':>8s}{'missing':>8s}")
    missing = {}
    for label, has in tasks:
        ms = [g for g in groups if not any(has(n) for n in g)]
        missing[label] = sorted(reg.primary([IMAGES / n for n in g])[0].name for g in ms)
        print(f"{label:14s}{len(groups) - len(ms):8d}{len(ms):8d}")
    for label, names in missing.items():
        if names:
            print(f"missing {label}: {', '.join(names)}")
    print("(fill them in for review: python training/pseudolabel.py --help)")


def cmd_check(_):
    problems = Registry().check()
    for p in problems:
        print(p)
    print(f"{len(problems)} problem(s)")
    sys.exit(1 if problems else 0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status").set_defaults(func=cmd_status)
    sub.add_parser("check").set_defaults(func=cmd_check)
    a = ap.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
