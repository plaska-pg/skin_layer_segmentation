#!/usr/bin/env python3
"""
eval_models.py -- old vs new models against the ground truth, on the dataset val images.

  1. hard-links the registry val images into <out>/src/um_<um/px> (predict.py takes one um/px per folder)
  2. predict.py with the new models (<out>/new_config.yaml = --old-config with the five models/<name>_* paths),
     then with the old ones (--old-config) -> standard predict outputs in <out>/predicted_{new,old}/um_*/
     (logs next to them; finished images are skipped on rerun)
  3. scores both runs against datasets/annotations: segmentation = raw + postprocessed labels vs
     annotations/seg, boxes = each run's ROI + follicle detectors vs annotations/qc/boxes.csv
     -> summary printed, per-image counts in <out>/gt_eval.csv

mAP is COCO-style (101-point AP at IoU .50, and mean over .50:.05:.95). Boxes are ranked by detector
confidence (detected down to conf 0.001); P/R/F1 are at IoU .50 and the pipeline's conf. Segmentation
instances are the label polygons of each class, matched by mask IoU; saved labels carry no confidence, so
their AP comes from one precision/recall point. Dice and boundary F1 (as eval_seg.py) are pooled per class.

    python eval_models.py                          # newest models/all_*_semseg_best.pt vs base_config.yaml
    python eval_models.py --name all_20261202_1405
    python eval_models.py --skip-inference         # only re-score the existing predicted_* runs
"""

import argparse
import csv
import os
import re
import subprocess
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import yaml

from config import CONFIG, repo_path
from eval_seg import class_stats, summarise
from measurement import _rasterise
from postprocess import detect_follicles, detect_obb
from training.annotate_qc_boxes import ROI_CLASS, load_csv, load_excluded
from training.datasets import Registry
from training.qc_pipeline.qc_pipeline import FOLLICLE_CLASS, quad_iou

ROOT = Path(__file__).resolve().parent
SEG = ROOT / "datasets" / "annotations" / "seg"
QC = ROOT / "datasets" / "annotations" / "qc"
PP = CONFIG.get("postprocess", {})
TAGS = ("new", "old")
NEW_MODELS = {"weights": "semseg", "roi_weights": "roi_det", "follicle_weights": "follicle_det",
              "quality_weights": "qual", "rotation_weights": "rotate"}
LABELS = (("raw", "raw_segmentations"), ("post", "postprocessed_segmentations"))
BOXES = ((ROI_CLASS, "roi_conf"), (FOLLICLE_CLASS, "follicle_conf"))
IOU_THRS = np.round(np.arange(0.5, 0.96, 0.05), 2)
MAP_CONF = 0.001
INSTANCE_UM_PER_PX = 1.0  # raster scale of the per-polygon mask IoU
BIAS_WINDOW_UM = 10.0
STATS = ("mAP50", "mAP50-95", "P@.5", "R@.5", "F1@.5", "n_gt", "n_pred")


# ---------------------------------------------------------------------------- inference
def stage(out: Path):
    """Hard-links the primary registry val images into <out>/src/um_<um/px>; returns those folders."""
    reg = Registry()
    groups = set()
    for p in reg.primary(reg.files(split="val")):
        um = reg.um_per_px(p.name)
        if um is None:
            print(f"{p.name}: no um_per_px in the registry, skipping", flush=True)
            continue
        d = out / "src" / f"um_{round(um, 4)}"
        d.mkdir(parents=True, exist_ok=True)
        if not (d / p.name).exists():
            os.link(p, d / p.name)
        groups.add(d)
    return sorted(groups)


def write_new_config(old_config: Path, name: str, out: Path) -> Path:
    text = old_config.read_text(encoding="utf-8")
    for key, model in NEW_MODELS.items():
        weights = f"models/{name}_{model}_best.pt"
        if not (ROOT / weights).exists():
            raise SystemExit(f"{weights} missing")
        text, n = re.subn(rf"(?m)^([ \t]*{key}[ \t]*:[ \t]*)\S+", rf"\g<1>{weights}", text)
        if n != 1:
            raise SystemExit(f"{old_config}: expected one '{key}:' line, found {n}")
    path = out / "new_config.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def run_predict(tag, config: Path, groups, out: Path):
    env = {**os.environ, "SKIN_SEG_CONFIG": str(config)}
    weights = Path(repo_path(yaml.safe_load(config.read_text(encoding="utf-8"))["predict"]["weights"])).resolve()
    for src in groups:
        dst = out / f"predicted_{tag}" / src.name
        prev = dst / "run_config.yaml"
        # --resume keeps finished rows, so results of other weights would silently survive
        if prev.exists() and Path(yaml.safe_load(prev.read_text())["resolved"]["weights"]).resolve() != weights:
            raise SystemExit(f"{dst} holds results of other weights; delete it or pass another --out")
        dst.mkdir(parents=True, exist_ok=True)
        n = sum(p.is_file() for p in src.iterdir())
        print(f"[{datetime.now():%H:%M}] {tag} models, {src.name} ({n} images)  (log: {dst}.log)", flush=True)
        with open(f"{dst}.log", "a") as log:
            r = subprocess.run([sys.executable, "-u", "predict.py", "--source", str(src), "--out", str(dst),
                                "--um-per-px", src.name.removeprefix("um_"), "--resume"],
                               cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        if r.returncode:
            raise SystemExit(f"predict.py failed (exit {r.returncode}); see {dst}.log")


# ---------------------------------------------------------------------------- scoring
def load_runs(out: Path):
    """{tag: {group name: (run_config, group dir)}}"""
    runs = {}
    for tag in TAGS:
        cfgs = sorted((out / f"predicted_{tag}").glob("um_*/run_config.yaml"))
        if not cfgs:
            raise SystemExit(f"no {out}/predicted_{tag}/um_*/run_config.yaml; run without --skip-inference")
        runs[tag] = {p.parent.name: (yaml.safe_load(p.read_text()), p.parent) for p in cfgs}
    if runs["old"].keys() != runs["new"].keys():
        raise SystemExit(f"old and new um groups differ: {sorted(runs['old'])} vs {sorted(runs['new'])}")
    return runs


def polygons(path: Path, w, h, f):
    """{class id: [(x0, y0, mask, area)]}: each label polygon filled in its own bounding box at f x native px."""
    out = defaultdict(list)
    if not path.exists():
        return out
    for line in path.read_text().splitlines():
        p = line.split()
        if len(p) < 7:
            continue
        pts = np.array(p[1:], np.float32).reshape(-1, 2) * [w * f, h * f]
        x0, y0 = np.floor(pts.min(0)).astype(int)
        x1, y1 = np.ceil(pts.max(0)).astype(int) + 1
        m = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.fillPoly(m, [np.round(pts - [x0, y0]).astype(np.int32)], 1)
        out[int(p[0])].append((x0, y0, m.astype(bool), int(m.sum())))
    return out


def mask_ious(preds, gts):
    ious = np.zeros((len(preds), len(gts)))
    for i, (ax, ay, a, a_area) in enumerate(preds):
        for j, (bx, by, b, b_area) in enumerate(gts):
            x0, y0 = max(ax, bx), max(ay, by)
            x1, y1 = min(ax + a.shape[1], bx + b.shape[1]), min(ay + a.shape[0], by + b.shape[0])
            if x1 <= x0 or y1 <= y0:
                continue
            inter = np.count_nonzero(a[y0 - ay:y1 - ay, x0 - ax:x1 - ax] & b[y0 - by:y1 - by, x0 - bx:x1 - bx])
            union = a_area + b_area - inter
            ious[i, j] = inter / union if union else 0.0
    return ious


def match(ious, order):
    """COCO greedy matching per IoU threshold: preds in order take their best unmatched gt -> (n_pred, n_thr)."""
    tp = np.zeros((ious.shape[0], len(IOU_THRS)), bool)
    if not ious.size:
        return tp
    for t, thr in enumerate(IOU_THRS):
        used = np.zeros(ious.shape[1], bool)
        for i in order:
            cand = np.where(used, -1.0, ious[i])
            j = int(cand.argmax())
            if cand[j] >= thr:
                used[j] = tp[i, t] = True
    return tp


class Instances:
    def __init__(self):
        self.scores, self.tp, self.n_gt = [], [], 0

    def add(self, scores, tp, n_gt):
        self.scores += list(scores)
        self.tp += list(tp)
        self.n_gt += n_gt

    def ap(self):
        """101-point AP per IoU threshold; equal scores form one precision/recall point."""
        if not self.n_gt:
            return np.full(len(IOU_THRS), np.nan)
        if not self.scores:
            return np.zeros(len(IOU_THRS))
        s = np.array(self.scores)
        order = np.argsort(-s, kind="stable")
        s, tp = s[order], np.array(self.tp)[order]
        last = np.r_[s[1:] != s[:-1], True]
        ctp = np.cumsum(tp, 0)[last]
        rec = ctp / self.n_gt
        prec = ctp / np.arange(1, len(s) + 1)[last][:, None]
        prec = np.maximum.accumulate(prec[::-1], 0)[::-1]
        out = []
        for k in range(len(IOU_THRS)):
            i = np.searchsorted(rec[:, k], np.linspace(0, 1, 101), side="left")
            out.append(np.where(i < len(rec), prec[np.minimum(i, len(rec) - 1), k], 0.0).mean())
        return np.array(out)

    def summary(self, conf):
        ap = self.ap()
        s, tp = np.array(self.scores), np.array(self.tp).reshape(-1, len(IOU_THRS))
        keep = s >= conf
        n_tp, n_pred = int(tp[keep, 0].sum()), int(keep.sum())
        p = n_tp / n_pred if n_pred else 0.0
        r = n_tp / self.n_gt if self.n_gt else 0.0
        return {"mAP50": float(ap[0]), "mAP50-95": float(ap.mean()), "P@.5": p, "R@.5": r,
                "F1@.5": 2 * p * r / (p + r) if p + r else 0.0, "n_gt": self.n_gt, "n_pred": n_pred}


def detect(img, um_per_px, resolved):
    """{class: [(4x2 quad, conf)]} down to MAP_CONF, in img's pixel frame."""
    found = {
        ROI_CLASS: detect_obb(img, resolved["roi_weights"], PP.get("roi_device", "auto"), MAP_CONF,
                              PP.get("roi_max_side", 1024), PP.get("roi_imgsz", 1024), name="ROI"),
        FOLLICLE_CLASS: detect_follicles(img, um_per_px, resolved["follicle_weights"],
                                         PP.get("follicle_device", "auto"), MAP_CONF,
                                         PP.get("follicle_max_side", 1024), PP.get("follicle_imgsz", 1024)),
    }
    for kind, dets in found.items():
        if dets is None:
            raise SystemExit(f"{kind} detector unavailable: {resolved[f'{kind}_weights']}")
    return found


def print_row(labels, cls, k, o, n):
    if isinstance(o, int):
        print(f"{labels:6s} {cls:10s} {k:9s} {o:8d} {n:8d} {n - o:+8d}")
    else:
        print(f"{labels:6s} {cls:10s} {k:9s} {o:8.3f} {n:8.3f} {n - o:+8.3f}")


def evaluate(out: Path):
    runs = load_runs(out)
    names_y = yaml.safe_load((SEG / "data.yaml").read_text())["names"]
    gt_names = [names_y[i] for i in sorted(names_y)]
    excluded = load_excluded(QC / "excluded.txt")
    boxes = load_csv(QC / "boxes.csv")

    sem = defaultdict(dict)       # (labels, class, tag) -> summed eval_seg.class_stats
    inst = defaultdict(Instances)  # (task, class, tag)
    conf = {}                     # (class, tag) -> pipeline detection conf
    rows = []
    n_seg = n_box = 0

    for group, (first_cfg, _) in runs[TAGS[0]].items():
        for item in first_cfg["resolved"]["input_files"]:
            name, um = item["file"], float(item["um_per_px"])
            stem = Path(name).stem
            img = cv2.imread(str(out / "src" / group / name))
            if img is None:
                print(f"WARNING: could not read {out / 'src' / group / name}, skipping", flush=True)
                continue
            h, w = img.shape[:2]
            f = um / INSTANCE_UM_PER_PX
            print(f"{name} ({w}x{h}, {um} um/px)", flush=True)

            gt_path = SEG / f"{stem}.txt"
            if gt_path.exists():
                n_seg += 1
                gt = _rasterise(gt_path, h, w)
                gt_inst = polygons(gt_path, w, h, f)
                for tag in TAGS:
                    cfg, d = runs[tag][group]
                    names = cfg["run"]["model_class_names"]
                    for labels, sub in LABELS:
                        label = d / sub / f"{stem}.txt"
                        if not label.exists():
                            print(f"  WARNING: {label} missing, scored as empty", flush=True)
                        pred = _rasterise(label, h, w)
                        pred_inst = polygons(label, w, h, f)
                        for ci, cls in enumerate(gt_names):
                            pi = names.index(cls) if cls in names else -1
                            p = pred == pi + 1 if pi >= 0 else np.zeros(pred.shape, bool)
                            s = class_stats(p, gt == ci + 1, um, BIAS_WINDOW_UM)
                            acc = sem[labels, cls, tag]
                            for k, v in s.items():
                                acc[k] = acc.get(k, 0) + v
                            ps, gs = pred_inst.get(pi, []), gt_inst.get(ci, [])
                            tp = match(mask_ious(ps, gs), np.argsort([-q[3] for q in ps], kind="stable"))
                            inst[f"seg {labels}", cls, tag].add(np.ones(len(ps)), tp, len(gs))
                            if s["psum"] or s["gsum"]:
                                m = summarise(s)
                                rows += [[name, tag, f"seg {labels}", cls, k, v] for k, v in (
                                    ("n_gt", len(gs)), ("n_pred", len(ps)), ("tp@.5", int(tp[:, 0].sum())),
                                    ("dice", round(m["dice"], 4)), ("bf1@2um", round(m["bf1@2um"], 4)))]
            else:
                print(f"  no segmentation ground truth ({gt_path.name})", flush=True)

            if name in boxes and name not in excluded:
                n_box += 1
                for tag in TAGS:
                    resolved = runs[tag][group][0]["resolved"]
                    found = detect(img, um, resolved)
                    for cls, conf_key in BOXES:
                        gts = [b[1:9] for b in boxes[name] if b[0] == cls]
                        scores = np.array([c for _, c in found[cls]])
                        ious = np.array([[quad_iou(q, g) for g in gts] for q, _ in found[cls]])
                        tp = match(ious.reshape(len(scores), len(gts)), np.argsort(-scores, kind="stable"))
                        inst[f"{cls} boxes", cls, tag].add(scores, tp, len(gts))
                        conf[cls, tag] = resolved[conf_key]
                        keep = scores >= resolved[conf_key]
                        rows += [[name, tag, f"{cls} boxes", cls, k, v] for k, v in (
                            ("n_gt", len(gts)), ("n_pred", int(keep.sum())), ("tp@.5", int(tp[keep, 0].sum())))]
            else:
                print("  no box ground truth", flush=True)

    csv_path = out / "gt_eval.csv"
    with open(csv_path, "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["image", "model", "task", "class", "metric", "value"])
        wr.writerows(rows)

    head = f"{'labels':6s} {'class':10s} {'metric':9s} {'old':>8s} {'new':>8s} {'new-old':>8s}"
    print(f"\n== Segmentation vs ground truth ({n_seg} images; instances = label polygons, no confidence)")
    print(head)
    for labels, _ in LABELS:
        for cls in gt_names:
            o, n = ({**inst[f"seg {labels}", cls, t].summary(0), **summarise(sem[labels, cls, t])} for t in ("old", "new"))
            for k in STATS + ("dice", "bf1@2um"):
                print_row(labels, cls, k, o[k], n[k])
    for cls, _ in BOXES:
        print(f"\n== {cls} boxes vs ground truth ({n_box} images; P/R/F1 at conf old {conf[cls, 'old']}, "
              f"new {conf[cls, 'new']})")
        print(head)
        o, n = (inst[f"{cls} boxes", cls, t].summary(conf[cls, t]) for t in ("old", "new"))
        for k in STATS:
            print_row("boxes", cls, k, o[k], n[k])
    print(f"\nPer image: {csv_path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", help="new models = models/<name>_*_best.pt (default: newest all_*_semseg_best.pt)")
    ap.add_argument("--old-config", default="base_config.yaml", help="config with the old models")
    ap.add_argument("--out", default="runs/val_infer")
    ap.add_argument("--skip-inference", action="store_true", help="only score the existing predicted_* runs")
    args = ap.parse_args()
    out = Path(args.out) if Path(args.out).is_absolute() else ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)

    if not args.skip_inference:
        name = args.name
        if not name:
            latest = max((ROOT / "models").glob("all_*_semseg_best.pt"), key=lambda p: p.stat().st_mtime,
                         default=None)
            if latest is None:
                raise SystemExit("no models/all_*_semseg_best.pt; pass --name")
            name = latest.name.removesuffix("_semseg_best.pt")
        if not re.fullmatch(r"[\w.-]+", name):
            raise SystemExit(f"invalid --name {name!r}")
        old_config = Path(repo_path(args.old_config)).resolve()
        print(f"old models: {old_config.name}   new models: {name}", flush=True)
        groups = stage(out)
        configs = {"new": write_new_config(old_config, name, out).resolve(), "old": old_config}
        for tag in TAGS:
            run_predict(tag, configs[tag], groups, out)
    evaluate(out)


if __name__ == "__main__":
    main()
