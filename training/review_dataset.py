#!/usr/bin/env python3
"""
review_dataset.py -- check and correct every annotation of the shared dataset (training/datasets.py), slide by slide.

    python training/review_dataset.py                       # pseudolabels of the newest runs/pseudo/<name>
    python training/review_dataset.py --pseudo runs/pseudo/r1 --start mde101f.svs --split val

One entry per slide (the image trainers use). The window:
  top       < >  previous / next slide, its checklist (Segmentation, Boxes & ratings, Orientation:
            done / to check / missing), Slides (g: list + filter, e.g. 'to check', 'val') and Accept (a).
  palette   what you edit: SC 1, Epidermis 2, Gland 3, Follicle 4, ROI 5, Rate 6. For SC / Epidermis / Gland
            also Draw / Edit e / Cut c / Nudge m; Undo u, Fit f, Hide others h.
  image     the selected layer is bold, the others thin; Orientation inset (top right): click it or press o
            until the skin surface is on top.
  bottom    what the mouse does right now.
Accept makes the slide's segmentation, boxes + ratings and orientation training data and opens the next
slide. Edits are saved on every slide change, s and q: accepted ones in place, the others back to their
pseudolabel files (<pseudo>/seg/raw_segmentations, datasets/annotations/qc/pending_pseudo). ? = all keys.
When the accepted boxes changed, Accept and quitting rebuild datasets/derived (ROI / follicle detector data)
in the background (log: runs/qc_prepare.log); quitting waits for it to finish.
"""

import argparse
import csv
import shutil
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root, for running this file as a script
from training import annotate_qc_boxes as qcb  # noqa: E402
from training.datasets import IMAGES, QC, REPO, SEG, Registry, mark_modified, rot_k_from_polys  # noqa: E402
from training.qc_sections import ROI_CLASS, quad_pts  # noqa: E402
from training.semseg import add_segmentations as segm  # noqa: E402

WIN = "Dataset review"
TOP, PAL, BOT = 40, 36, 26
Y0 = TOP + PAL  # window y of the image area
INSET = 170
FONT = segm.FONT
PENDING = QC / "pending_pseudo"
REBUILD_LOG = REPO / "runs" / "qc_prepare.log"
# (label, layer); keys 1-6
LAYERS = [("SC", "SC"), ("Epidermis", "Epidermis"), ("Gland", "gland"), ("Follicle", "follicle"), ("ROI", "roi"),
          ("Rate sections", "rate")]
SEG_LAYERS = {"SC", "Epidermis", "gland"}
SEG_TOOLS = [("Draw", "draw"), ("Edit (e)", "edit"), ("Cut (c)", "cut"), ("Nudge (m)", "nudge")]
BOX_TOOLS = [("Add box", "add"), ("Edit box (v)", "edit"), ("Delete box (d)", "delete")]
STATE = {"ok": ("done", (90, 200, 90)), "pending": ("to check", (0, 190, 255)), "-": ("missing", (80, 80, 230))}
HELP = [
    "SLIDES   n / Right = next   p / Left = previous   g = slide list (type to filter)   a = Accept",
    "         Delete slide (button) = remove the image and all its labels from the dataset (asks first)",
    "LAYERS   1 SC   2 Epidermis   3 Gland   4 Follicle   5 ROI   6 Rate sections",
    "OUTLINES click points or drag, close with Enter or the first point (merges with overlapping ones)",
    "         e edit points   c cut away   m nudge ([ ] brush)   x delete under cursor   h hide others",
    "BOXES    click 4 corners = new box   v = edit box   drag a corner to resize / inside to move   d = delete tool   x / Del = delete under cursor",
    "RATE     hover a section: 1 poor  2 fair  3 good  0 clear   drag a divider to move it",
    "VIEW     wheel = zoom   right-drag = pan   f = fit   + / - zoom",
    "OTHER    o = turn orientation   u / Ctrl+Z = undo   Esc = cancel   s = save   q = save and quit",
]


class SegView(segm.Annotator):
    def __init__(self, hub, args):
        self.hub = hub
        super().__init__(args, SEG)

    def read_image(self, p):
        return self.hub.image

    def go(self, step):
        self.hub.go(step)


class QCView(qcb.Annotator):
    def __init__(self, hub, args):
        self.hub = hub
        super().__init__(args)

    def load(self):
        seg = self.hub.seg
        self.pyr, self.ih, self.iw = seg.pyr, seg.ih, seg.iw
        self.points, self.drag, self.cut_drag = [], None, None
        self.fit()

    def go(self, step):
        self.hub.go(step)

    def goto(self, j):
        self.hub.goto(j)

    def save(self):
        self.hub.save_boxes()

    def menu_status(self, name):
        return self.hub.status_text(name)

    def menu_done(self, name):
        return self.hub.all_ok(name)


class Hub:
    def __init__(self, a):
        self.reg = Registry()
        excluded = qcb.load_excluded(QC / "excluded.txt")
        self.items = [p for p in self.reg.primary([IMAGES / n for n in self.reg.rows]) if p.name not in excluded]
        if a.split:
            self.items = [p for p in self.items if self.reg.split(p.name) == a.split]
        stems = [p.stem for p in self.items]
        clash = sorted({s for s in stems if stems.count(s) > 1})
        if clash:
            raise SystemExit(f"several slides share a file stem (segmentation labels are keyed by stem): {clash}")
        self.pseudo = Path(a.pseudo) if a.pseudo else None
        self.confirm_accept = getattr(a, "confirm_accept", False)
        if self.pseudo and not (self.pseudo / "seg" / "raw_segmentations").is_dir():
            raise SystemExit(f"{self.pseudo} has no seg/raw_segmentations; pass the training/pseudolabel.py run, "
                             "e.g. --pseudo runs/pseudo/r1")
        print(f"pseudolabels: {self.pseudo or 'none'}", flush=True)
        self.pending_seg = (self.pseudo / "seg" / "raw_segmentations") if self.pseudo else SEG.parent / "seg_pending"
        sugg = self.pseudo / "rot" / "suggestions.csv" if self.pseudo else None
        self.rot = {}
        if sugg and sugg.exists():
            with open(sugg, newline="") as f:
                self.rot = {r["file"]: int(r["rot_k"]) for r in csv.DictReader(f) if r["rot_k"].strip() != ""}
        for p in self.items:
            if self.reg.rot_k(p.name) is not None:
                self.rot[p.name] = self.reg.rot_k(p.name)

        self.image = None
        self.seg = SegView(self, argparse.Namespace(source=None, cls="SC", win=a.win, start=None, allow_empty=True))
        self.seg.entries = {p.stem: {"img": p, "labels": [self.seg_path(p.name)]} for p in self.items}
        self.seg.stems = stems
        self.seg.read_labels()

        self.qc = QCView(self, argparse.Namespace(
            pred_source=None, preds=None, all=True, exclude=str(QC / "excluded.txt"), classes="follicle,roi",
            csv=str(QC / "boxes.csv"), win=a.win, sections=5, pending=str(PENDING), um_per_px=None, min_conf=0.25))
        self.main_names = set(self.qc.boxes)
        pend = qcb.load_csv(PENDING / "boxes.csv")
        stored = qcb.load_sections(PENDING / "sections.csv")
        for name, bs in pend.items():
            if self.reg.has_qc(name) or self.qc.boxes.get(name):
                continue
            self.qc.boxes[name] = bs
            for ri, box in enumerate(b for b in bs if b[0] == ROI_CLASS):
                if st := stored.get(name, {}).get(ri):
                    self.qc.sec[id(box)] = (box, st)
        self.qc.files = self.items

        self.W, self.H = self.seg.W, self.seg.H
        self.dirty = True
        names = [p.name for p in self.items]
        if a.start:
            hits = [k for k, n in enumerate(names) if n == a.start or Path(n).stem == a.start]
            if not hits:
                raise SystemExit(f"--start {a.start!r} is not one of the {len(names)} slides")
            self.i = hits[0]
        else:
            self.i = next((k for k, n in enumerate(names) if not self.all_ok(n)), 0)
        self.layer = "SC"
        self.box_tool = "add"
        self.help = False
        self.toast = ("", 0.0)
        self.rotation_edited = set()
        self.finished = False  # set when the last slide was deleted
        self.prepare_args = qcb.build_parser().parse_args(["--prepare-only"])
        self.rebuild = None  # background annotate_qc_boxes.py --prepare-only
        self.rebuild_out = None
        self.rebuild_fp = None  # source fingerprint the running / last rebuild started from
        self.rebuild_again = False
        self.hits = []  # (x0, y0, x1, y1, action) of the controls drawn in the last frame

    # ---------------------------------------------------------------- status
    def seg_path(self, name):
        stem = Path(name).stem
        return SEG / f"{stem}.txt" if self.reg.has_seg(name) else self.pending_seg / f"{stem}.txt"

    def seg_status(self, name):
        if self.reg.has_seg(name):
            return "ok"
        return "pending" if any(self.seg.polys.get(Path(name).stem, {}).values()) else "-"

    def qc_status(self, name):
        if self.reg.has_qc(name):
            return "ok"
        return "pending" if self.qc.boxes.get(name) else "-"

    def rot_status(self, name):
        k, have = self.rot.get(name), self.reg.rot_k(name)
        if k is None:
            return "-"
        return f"ok {k}" if k == have else f"pending {k}"

    def status_text(self, name):
        rot = self.rot_status(name).split()[0]
        return (f"{self.reg.split(name)}  seg {STATE[self.seg_status(name)][0]}  boxes {STATE[self.qc_status(name)][0]}  "
                f"orientation {STATE[rot][0]}")

    def all_ok(self, name):
        return self.reg.has_seg(name) and self.reg.has_qc(name) and self.rot_status(name).startswith("ok")

    # ---------------------------------------------------------------- images
    def view(self):
        return self.qc if self.layer not in SEG_LAYERS or self.qc.menu is not None else self.seg

    def load(self):
        p = self.items[self.i]
        self.image = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if self.image is None:
            raise SystemExit(f"could not read {p}")
        self.seg.i = self.qc.i = self.i
        self.seg.load()
        self.qc.load()
        self.image = None  # the pyramid holds it
        if self.rot.get(p.name) is None:
            polys = self.seg.polys[p.stem]
            k = rot_k_from_polys(polys[self.seg.ids["SC"]], polys[self.seg.ids["Epidermis"]], self.seg.iw, self.seg.ih)
            if k is not None:
                self.rot[p.name] = k
        self.loaded_state = self.slide_state()
        self.dirty = True

    def slide_state(self):
        """Hashable snapshot of the current slide's outlines, boxes, ratings and orientation."""
        p = self.items[self.i]
        polys = self.seg.polys.get(p.stem, {})
        boxes = self.qc.boxes.get(p.name, [])
        return (tuple((c, tuple(poly.tobytes() for poly in ps)) for c, ps in sorted(polys.items())),
                tuple(tuple(b) for b in boxes),
                tuple(repr(self.qc.state(b)) for b in boxes if b[0] == ROI_CLASS),
                self.rot.get(p.name))

    def note_edit(self):
        """Record the current slide as modified now if anything on it changed since it was loaded."""
        if getattr(self, "loaded_state", None) is None or not self.items:
            return
        state = self.slide_state()
        if state != self.loaded_state:
            mark_modified(self.items[self.i].name)
            self.loaded_state = state

    def goto(self, j):
        j = min(max(j, 0), len(self.items) - 1)
        if j == self.i:
            return
        if not self.confirm_orientation():
            return
        self.save()
        canvas = self.render()
        self.i = j
        cv2.putText(canvas, f"Loading {self.items[j].name} ...", (20, Y0 + 40), FONT, 0.9,
                    (0, 160, 255), 2, cv2.LINE_AA)
        cv2.imshow(WIN, canvas)
        cv2.waitKey(1)
        self.load()

    def go(self, step):
        j = min(max(self.i + step, 0), len(self.items) - 1)
        if j == self.i:
            self.say("this is the " + ("last" if step > 0 else "first") + " slide")
            return
        self.goto(j)

    # ---------------------------------------------------------------- saving
    def save_boxes(self):
        qc = self.qc
        main = {n: bs for n, bs in qc.boxes.items() if n in self.main_names or self.reg.has_qc(n)}
        pend = {n: bs for n, bs in qc.boxes.items() if n not in main and bs}
        for path, boxes in ((QC / "boxes.csv", main), (PENDING / "boxes.csv", pend)):
            qcb.write_annotations(path, boxes)
            qcb.write_sections(path.with_name("sections.csv"), boxes, qc.state)

    def save(self):
        self.note_edit()
        self.seg.save()
        self.save_boxes()

    def accept_summary(self):
        p = self.items[self.i]
        name = p.name
        polys = self.seg.polys[p.stem]
        counts = ", ".join(f"{layer}: {len(polys[self.seg.ids[layer]])}" for layer in ("SC", "Epidermis", "gland"))
        boxes = self.qc.boxes.get(name, [])
        rois = [box for box in boxes if box[0] == ROI_CLASS]
        ratings = [rating for box in rois for rating in self.qc.state(box)["ratings"]]
        rated = sum(rating is not None for rating in ratings)
        lines = [f"Image already in workspace:\n{p.resolve()}",
                 f"Segmentation: {STATE[self.seg_status(name)][0]}",
                 f"  Outlines: {counts}",
                 f"  Current: {self.seg_path(name).resolve()}",
                 f"  Accepted: {(SEG / (p.stem + '.txt')).resolve()}",
                 f"Boxes and ratings: {STATE[self.qc_status(name)][0]}",
                 f"  ROI boxes: {len(rois)}; follicles: {sum(box[0] == 'follicle' for box in boxes)}; "
                 f"rated sections: {rated}/{len(ratings)}",
                 f"  Pending: {(PENDING / 'boxes.csv').resolve()}",
                 f"  Accepted: {(QC / 'boxes.csv').resolve()} and {(QC / 'sections.csv').resolve()}",
                 f"Orientation: {STATE[self.rot_status(name).split()[0]][0]}",
                 f"  Accepted tasks and orientation: {self.reg.path.resolve()}",
                 "Accept adds available annotations only. Check missing outlines, boxes and ratings.",
                 "Edits to already accepted annotations are saved in place."]
        return "\n".join(lines)

    def confirm_orientation(self, all_slides=False):
        changed = self.rotation_edited if all_slides else self.rotation_edited.intersection({self.items[self.i].name})
        if not self.confirm_accept or not changed:
            return True
        import tkinter as tk
        from tkinter import messagebox
        dialog = tk.Tk()
        dialog.withdraw()
        try:
            return messagebox.askyesno("Orientation not accepted", f"{len(changed)} slide(s) have orientation changes "
                                       "that are only kept while this reviewer is open. Accept each slide to save "
                                       "them permanently.\n\nContinue?",
                                       parent=dialog)
        finally:
            dialog.destroy()

    def accept(self):
        if self.confirm_accept:
            import tkinter as tk
            from tkinter import messagebox
            dialog = tk.Tk()
            dialog.withdraw()
            try:
                confirmed = messagebox.askyesno("Accept slide", self.accept_summary() + "\n\nAccept this slide?",
                                                parent=dialog)
            finally:
                dialog.destroy()
            if not confirmed:
                return
        p = self.items[self.i]
        name, stem = p.name, p.stem
        self.save()
        tasks, notes = [], []
        polys = self.seg.polys[stem]
        lbl = self.seg.entries[stem]["labels"][0]
        if any(polys.values()) and not self.reg.has_seg(name):
            dst = SEG / f"{stem}.txt"
            if dst.exists():
                notes.append(f"segmentation NOT accepted: {dst.name} belongs to another image")
            else:
                shutil.copyfile(lbl, dst)
                lbl.unlink()
                self.seg.other[dst] = self.seg.other.pop(lbl)
                self.seg.entries[stem]["labels"] = [dst]
                tasks.append("seg")
        if self.qc.boxes.get(name) and not self.reg.has_qc(name):
            tasks.append("qc")
        k = self.rot.get(name)
        if k is None and any(polys.values()):
            k = rot_k_from_polys(polys[self.seg.ids["SC"]], polys[self.seg.ids["Epidermis"]], self.seg.iw, self.seg.ih)
        if k is not None and k != self.reg.rot_k(name):
            tasks.append(f"rot_k {k}")
        if tasks:
            self.reg.register(name, [t for t in tasks if t in ("seg", "qc")], rot_k=k, origin="review_dataset")
            self.rot[name] = k
            self.save_boxes()
            mark_modified(name)
            self.loaded_state = self.slide_state()
        self.rotation_edited.discard(name)
        self.rebuild_qc()
        for n in notes:
            print(n, flush=True)
        done = {"seg": "segmentation", "qc": "boxes & ratings"}
        msg = ", ".join(done.get(t, "orientation") for t in tasks) or "nothing new (already done)"
        print(f"accepted {name}: {msg}", flush=True)
        if notes:
            self.say(f"{name}: {notes[0]}; {msg}")
            return
        self.go(1)
        self.say(f"Accepted {name}: {msg}" + (f"  ({notes[0]})" if notes else ""))

    # ---------------------------------------------------------------- drawing
    def delete_slide(self, confirm=True):
        """Permanently remove the current image and all its labels from the dataset (after a warning)."""
        from training.pseudolabel_workflow import delete_image

        p = self.items[self.i]
        name, stem = p.name, p.stem
        run = self.pseudo or self.pending_seg.parent / "no_run"
        planned, _ = delete_image(self.reg, run, name, dry_run=True)
        if confirm:
            import tkinter as tk
            from tkinter import messagebox
            dialog = tk.Tk()
            dialog.withdraw()
            try:
                ok = messagebox.askyesno(
                    "Delete slide", f"Permanently delete {name} and its annotations?\n\nRemoves:\n"
                    + "\n".join(f"  {action}" for action in planned)
                    + "\n\nUnsaved edits to this slide are discarded. Original files outside the dataset are not "
                    "touched. This cannot be undone.", icon="warning", default="no", parent=dialog)
            finally:
                dialog.destroy()
            if not ok:
                return
        # forget the slide first, so saving the other slides cannot write its labels back
        for box in self.qc.boxes.pop(name, []):
            self.qc.sec.pop(id(box), None)
        self.qc.history.pop(name, None)
        self.main_names.discard(name)
        for lbl in self.seg.entries.pop(stem, {}).get("labels", []):
            self.seg.other.pop(lbl, None)
        self.seg.polys.pop(stem, None)
        self.seg.history.pop(stem, None)
        self.seg.changed.discard(stem)
        self.seg.stems.remove(stem)
        self.rot.pop(name, None)
        self.rotation_edited.discard(name)
        self.loaded_state = None
        self.save()
        try:
            actions, _ = delete_image(self.reg, run, name)
        except OSError as error:
            actions = [f"stopped: {error}"]
        leftover = self.pending_seg / f"{stem}.txt"
        if leftover.is_file() and not any(Path(n).stem == stem for n in self.reg.rows):
            leftover.unlink()
            actions.append(str(leftover))
        self.items.pop(self.i)
        print(f"deleted {name}: " + "; ".join(actions), flush=True)
        self.rebuild_qc()
        if not self.items:
            self.finished = True
            return
        self.i = min(self.i, len(self.items) - 1)
        self.load()
        self.say(f"Deleted {name} from the dataset")

    def rebuild_qc(self):
        """Start rebuilding datasets/derived (ROI / follicle detector data) if the accepted box data changed."""
        if self.rebuild is not None:
            self.rebuild_again = True
            return
        fp = qcb.source_fingerprint(self.prepare_args)
        if fp == self.rebuild_fp or qcb.datasets_current(self.prepare_args, fp):
            return
        REBUILD_LOG.parent.mkdir(parents=True, exist_ok=True)
        self.rebuild_out = open(REBUILD_LOG, "w", encoding="utf-8")
        self.rebuild = subprocess.Popen(
            [sys.executable, "-u", str(REPO / "training" / "annotate_qc_boxes.py"), "--prepare-only"],
            cwd=REPO, stdout=self.rebuild_out, stderr=subprocess.STDOUT)
        self.rebuild_fp = fp
        print(f"rebuilding the QC datasets in the background (log: {REBUILD_LOG})", flush=True)

    def check_rebuild(self, wait=False):
        if self.rebuild is None:
            return
        if wait:
            print("waiting for the QC dataset rebuild to finish ...", flush=True)
            self.rebuild.wait()
        if self.rebuild.poll() is None:
            return
        self.rebuild_out.close()
        ok = self.rebuild.returncode == 0
        self.rebuild = None
        msg = "QC datasets rebuilt" if ok else f"QC dataset rebuild FAILED, see {REBUILD_LOG}"
        print(msg, flush=True)
        self.say(msg)
        if not ok:
            self.rebuild_fp, self.rebuild_again = None, False
        elif self.rebuild_again:
            self.rebuild_again = False
            self.rebuild_qc()

    def say(self, text):
        self.toast = (text, time.time() + 5)
        self.dirty = True

    def button(self, img, x, y, w, h, label, action, fill=(70, 70, 70), border=None, scale=0.5, oy=0):
        """Draw a clickable button on img (whose top is window y oy) and remember where it is."""
        cv2.rectangle(img, (x, y), (x + w, y + h), fill, -1)
        if border:
            cv2.rectangle(img, (x, y), (x + w, y + h), border, 2)
        (tw, th), _ = cv2.getTextSize(label, FONT, scale, 1)
        cv2.putText(img, label, (x + (w - tw) // 2, y + (h + th) // 2), FONT, scale, (255, 255, 255), 1, cv2.LINE_AA)
        self.hits.append((x, y + oy, x + w, y + h + oy, action))
        return x + w

    def render_top(self, name):
        bar = np.full((TOP, self.W, 3), 32, np.uint8)
        # fixed positions: < > first, then the name (shortened to fit), status dots at a fixed x
        self.button(bar, 6, 6, 30, TOP - 12, "<", "prev", scale=0.6)
        x = self.button(bar, 42, 6, 30, TOP - 12, ">", "next", scale=0.6) + 10
        rot = self.rot_status(name).split()[0]
        titles = ("Seg", "Boxes", "Orientation")
        states = list(zip(titles, (STATE[self.seg_status(name)], STATE[self.qc_status(name)], STATE[rot])))
        widest = max((word for word, _ in STATE.values()), key=lambda w: cv2.getTextSize(w, FONT, 0.5, 1)[0][0])
        states_x = self.W - 378 - sum(cv2.getTextSize(f"{t}: {widest}", FONT, 0.5, 1)[0][0] + 30 for t in titles)
        max_label = max(40, states_x - x - 12)
        short_name = name
        label = f"{self.i + 1}/{len(self.items)} {short_name} ({self.reg.split(name)})"
        while len(short_name) > 4 and cv2.getTextSize(label, FONT, 0.55, 1)[0][0] > max_label:
            short_name = short_name[:-4] + "..." if not short_name.endswith("...") else short_name[:-7] + "..."
            label = f"{self.i + 1}/{len(self.items)} {short_name} ({self.reg.split(name)})"
        cv2.putText(bar, label, (x, 26), FONT, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        x = max(states_x, x + cv2.getTextSize(label, FONT, 0.55, 1)[0][0] + 12)
        for title, (word, col) in states:
            cv2.circle(bar, (x + 6, 20), 6, col, -1, cv2.LINE_AA)
            text = f"{title}: {word}"
            cv2.putText(bar, text, (x + 18, 25), FONT, 0.5, (225, 225, 225), 1, cv2.LINE_AA)
            x += cv2.getTextSize(text, FONT, 0.5, 1)[0][0] + 30
        done = self.all_ok(name)
        ax = self.W - 150
        self.button(bar, ax, 5, 144, TOP - 10, "Accepted" if done else "Accept slide (a)", "accept",
                    fill=(60, 110, 60) if done else (40, 160, 40))
        self.button(bar, ax - 112, 5, 104, TOP - 10, "Slides (g)", "menu",
                    fill=(0, 110, 200) if self.qc.menu is not None else (70, 70, 70))
        self.button(bar, ax - 228, 5, 108, TOP - 10, "Delete slide", "delete_slide", fill=(40, 40, 160))
        return bar

    def render_palette(self):
        pal = np.full((PAL, self.W, 3), 48, np.uint8)
        x = 6
        for k, (label, layer) in enumerate(LAYERS):
            if layer in SEG_LAYERS:
                col = self.seg.color(self.seg.ids[layer])
            elif layer in self.qc.classes:
                col = qcb.COLORS[self.qc.classes.index(layer) % len(qcb.COLORS)]
            else:
                col = (200, 200, 200)
            text = f"{k + 1} {label}"
            w = cv2.getTextSize(text, FONT, 0.5, 1)[0][0] + 30
            on = layer == self.layer
            self.button(pal, x, 5, w, PAL - 10, "", ("layer", layer), fill=(95, 95, 95) if on else (62, 62, 62),
                        border=(255, 255, 255) if on else None, oy=TOP)
            cv2.circle(pal, (x + 11, PAL // 2), 5, col, -1, cv2.LINE_AA)
            cv2.putText(pal, text, (x + 21, PAL // 2 + 5), FONT, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
            x += w + 4
        x += 14
        if self.layer in SEG_LAYERS:
            tool = self.seg_tool()
            for label, t in SEG_TOOLS:
                w = cv2.getTextSize(label, FONT, 0.5, 1)[0][0] + 18
                x = self.button(pal, x, 5, w, PAL - 10, label, ("tool", t),
                                fill=(0, 110, 200) if t == tool else (62, 62, 62), oy=TOP) + 4
            x += 14
        boxes = self.layer in ("follicle", "roi")
        if boxes:
            for label, t in BOX_TOOLS:
                w = cv2.getTextSize(label, FONT, 0.5, 1)[0][0] + 18
                on = t == self.box_tool
                fill = (0, 0, 170) if on and t == "delete" else (0, 110, 200) if on else (62, 62, 62)
                x = self.button(pal, x, 5, w, PAL - 10, label, ("box", t), fill=fill, oy=TOP) + 4
        x += 14
        for label, action in (("Undo (u)", "undo"), ("Fit (f)", "fit")) + (
                (("Show others" if not self.seg.show_layers else "Hide others (h)", "others"),)
                if self.layer in SEG_LAYERS else ()):
            w = cv2.getTextSize(label, FONT, 0.5, 1)[0][0] + 18
            x = self.button(pal, x, 5, w, PAL - 10, label, action, oy=TOP) + 4
        self.button(pal, self.W - 40, 5, 34, PAL - 10, "?", "help", oy=TOP)
        return pal

    def hint(self):
        seg, qc = self.seg, self.qc
        if qc.menu is not None:
            return "Type to filter (name, 'to check', 'missing', 'val' ...), click a slide or Enter, Esc closes"
        if self.layer in SEG_LAYERS:
            name = dict((v, k) for k, v in LAYERS)[self.layer]
            if seg.points:
                return "Drawing: keep clicking / dragging; Enter or click the first point closes it, Esc cancels"
            return {"edit": "Drag a point to move it, click an edge to add one, right-click or Del removes one, "
                            "Esc = back to drawing",
                    "cut": f"Outline the part of the {name} to remove (start and end outside it), Esc = back to drawing",
                    "nudge": "Drag to push the outlines, [ and ] change the brush, Esc = back to drawing",
                    }.get(self.seg_tool(), f"Outline {name}: click points or drag, close with Enter or the first point "
                                           f"(joins overlapping {name}); x deletes the one under the cursor")
        if self.layer == "rate":
            return "Hover a section and press 1 poor, 2 fair, 3 good (0 clears); drag a divider to move it"
        if self.box_tool == "delete":
            return "DELETE: click a box to remove it (it turns red under the cursor); u = undo, d or Esc = back to adding"
        if self.box_tool == "edit":
            return "EDIT BOX: drag a corner to resize; drag inside a box to move it; u = undo; v/Esc = back to adding"
        if qc.points:
            return f"Corner {len(qc.points) + 1} of 4 (Esc cancels)"
        return (f"New {self.layer} box: click its 4 corners; drag a corner to adjust; "
                "d = delete tool, x = delete the box under the cursor")

    def render_status(self):
        bar = np.full((BOT, self.W, 3), 32, np.uint8)
        text, until = self.toast
        tip = text if time.time() < until else self.hint()
        col = (120, 230, 120) if time.time() < until else (210, 210, 210)
        right = f"zoom {self.view().s:.2f}   wheel zoom, right-drag pan   ? keys   q quit"
        if self.rebuild is not None:
            right = "rebuilding QC datasets...   " + right
        rw = cv2.getTextSize(right, FONT, 0.45, 1)[0][0]
        while len(tip) > 4 and cv2.getTextSize(tip, FONT, 0.48, 1)[0][0] > self.W - rw - 30:
            tip = tip[:-4] + "..."
        cv2.putText(bar, tip, (8, 18), FONT, 0.48, col, 1, cv2.LINE_AA)
        cv2.putText(bar, right, (self.W - rw - 8, 18), FONT, 0.45, (150, 150, 150), 1, cv2.LINE_AA)
        return bar

    def draw_inset(self, body, name):
        """Orientation preview: the slide turned by its rot_k; click it (or o) to turn it further."""
        k = self.rot.get(name)
        th = np.ascontiguousarray(np.rot90(self.seg.pyr[-1], -(k or 0)))
        f = (INSET - 12) / max(th.shape[:2])
        th = cv2.resize(th, (max(1, round(th.shape[1] * f)), max(1, round(th.shape[0] * f))), interpolation=cv2.INTER_AREA)
        h, w = th.shape[:2]
        x0, y0 = self.W - INSET - 8, 8
        st = self.rot_status(name).split()[0]
        cv2.rectangle(body, (x0, y0), (x0 + INSET, y0 + h + 52), (32, 32, 32), -1)
        cv2.rectangle(body, (x0, y0), (x0 + INSET, y0 + h + 52), STATE[st][1], 1)
        cv2.putText(body, "Orientation", (x0 + 6, y0 + 16), FONT, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
        body[y0 + 22:y0 + 22 + h, x0 + 6:x0 + 6 + w] = th
        cv2.putText(body, "skin surface on top?", (x0 + 6, y0 + h + 36), FONT, 0.4, (200, 200, 200), 1, cv2.LINE_AA)
        cv2.putText(body, "click / o to turn", (x0 + 6, y0 + h + 48), FONT, 0.4, (150, 150, 150), 1, cv2.LINE_AA)
        self.hits.append((x0, y0 + Y0, x0 + INSET, y0 + h + 52 + Y0, "rot"))

    def draw_help(self, body):
        h = 30 + 24 * len(HELP)
        x0, y0, x1 = 40, 40, self.W - 40
        over = body.copy()
        cv2.rectangle(over, (x0, y0), (x1, y0 + h), (20, 20, 20), -1)
        cv2.addWeighted(over, 0.9, body, 0.1, 0, body)
        for r, line in enumerate(HELP):
            cv2.putText(body, line, (x0 + 16, y0 + 28 + 24 * r), FONT, 0.5, (235, 235, 235), 1, cv2.LINE_AA)
        cv2.putText(body, "any key closes", (x1 - 130, y0 + h - 8), FONT, 0.45, (150, 150, 150), 1, cv2.LINE_AA)

    def render(self):
        self.hits = []
        view = self.view()
        body = view.render()[segm.HUD:].copy()  # the annotators' own toolbars are replaced by ours
        name, stem = self.items[self.i].name, self.items[self.i].stem
        if not (view is self.qc and self.qc.menu is not None):
            if view is self.seg:
                for b in self.qc.boxes.get(name, []):
                    pts = np.array([view.to_disp(x, y) for x, y in quad_pts(b)], np.int32) - (0, segm.HUD)
                    col = qcb.COLORS[self.qc.classes.index(b[0]) % len(qcb.COLORS)] if b[0] in self.qc.classes \
                        else (255, 255, 255)
                    cv2.polylines(body, [pts], True, col, 1, cv2.LINE_AA)
            elif self.seg.show_layers:
                for c, ps in self.seg.polys[stem].items():
                    for poly in ps:
                        cv2.polylines(body, [view.disp_poly(poly * (self.seg.iw, self.seg.ih)) - (0, segm.HUD)],
                                      True, self.seg.color(c), 1, cv2.LINE_AA)
            if view is self.qc and self.box_tool == "delete" and self.layer in ("follicle", "roi"):
                if (b := self.box_under()) is not None:
                    pts = np.array([view.to_disp(x, y) for x, y in quad_pts(b)], np.int32) - (0, segm.HUD)
                    cv2.polylines(body, [pts], True, (0, 0, 255), 4, cv2.LINE_AA)
            self.draw_inset(body, name)
        if self.help:
            self.draw_help(body)
        return np.vstack([self.render_top(name), self.render_palette(), body, self.render_status()])

    # ---------------------------------------------------------------- events
    def box_under(self):
        """Box under the cursor: the selected class first, then the smallest."""
        qc = self.qc
        ix, iy = qc.to_img(*qc.mouse)
        hits = [b for b in qc.cur() if cv2.pointPolygonTest(quad_pts(b), (float(ix), float(iy)), False) >= 0]
        sel = qc.classes[qc.cls]
        return min(hits, key=lambda b: (b[0] != sel, cv2.contourArea(quad_pts(b)))) if hits else None

    def delete_box(self):
        box = self.box_under()
        if box is None:
            self.say("No box under the cursor")
            return
        idx = next(k for k, b in enumerate(self.qc.cur()) if b is box)
        self.qc.hist().append(("del", self.qc.cur().pop(idx), idx))
        self.say(f"Deleted a {box[0]} box (u = undo)")

    def seg_tool(self):
        s = self.seg
        return "edit" if s.edit_mode else "cut" if s.cut_mode else "nudge" if s.nudge_mode else "draw"

    def set_layer(self, layer):
        if layer == "rate" and ROI_CLASS not in self.qc.classes:
            return
        self.seg.points, self.seg.strokes, self.seg.tracing = [], [], False
        self.qc.points = []
        self.layer = layer
        self.qc.rate = layer == "rate"
        if layer in SEG_LAYERS:
            self.seg.active = layer
        elif layer in self.qc.classes:
            self.qc.cls = self.qc.classes.index(layer)

    def set_tool(self, tool):
        s = self.seg
        current = self.seg_tool()
        s.edit_mode = s.cut_mode = s.nudge_mode = s.pan_mode = False
        s.points, s.strokes, s.tracing, s.drag = [], [], False, None
        if tool != "draw" and tool != current:
            s.act(tool)

    def act(self, action):
        name = self.items[self.i].name
        view = self.view()
        if isinstance(action, tuple):
            if action[0] == "box":
                if self.layer not in ("follicle", "roi"):
                    self.set_layer("roi")
                self.box_tool = action[1]
                self.qc.box_mode = action[1]
                self.qc.points = []
            else:
                (self.set_layer if action[0] == "layer" else self.set_tool)(action[1])
        elif action == "rot":
            self.rot[name] = ((self.rot.get(name) or 0) + 1) % 4
            self.rotation_edited.add(name)
        elif action == "accept":
            self.accept()
        elif action == "delete_slide":
            self.delete_slide()
        elif action == "menu":
            if self.qc.menu is None:
                self.qc.open_menu()
            else:
                self.qc.menu = None
        elif action in ("prev", "next"):
            self.go(-1 if action == "prev" else 1)
        elif action == "save":
            self.save()
            self.say("Saved")
        elif action == "undo":
            view.act("undo")
        elif action == "fit":
            view.fit()
            self.sync(view)
        elif action == "others":
            self.seg.show_layers = not self.seg.show_layers
        elif action == "help":
            self.help = not self.help
        self.dirty = True

    def sync(self, src):
        for dst in (self.seg, self.qc):
            if dst is not src:
                dst.ox, dst.oy, dst.s, dst.fit_s, dst.mouse = src.ox, src.oy, src.s, src.fit_s, src.mouse

    def on_mouse(self, ev, x, y, flags, _):
        self.dirty = True
        if ev == cv2.EVENT_LBUTTONDOWN:
            if self.help:
                self.help = False
                return
            for x0, y0, x1, y1, action in self.hits:
                if x0 <= x <= x1 and y0 <= y <= y1:
                    self.act(action)
                    return
        body_h = self.H - segm.HUD
        if ev in (cv2.EVENT_LBUTTONDOWN, cv2.EVENT_RBUTTONDOWN, cv2.EVENT_MBUTTONDOWN, cv2.EVENT_MOUSEWHEEL) \
                and not Y0 <= y < Y0 + body_h:
            return
        if ev == cv2.EVENT_LBUTTONDOWN and self.box_tool == "delete" and self.layer in ("follicle", "roi"):
            self.qc.mouse = (x, y - Y0 + segm.HUD)
            self.delete_box()
            return
        view = self.view()
        view.on_mouse(ev, x, max(y - Y0, 0) + segm.HUD, flags, None)
        self.sync(view)

    def key(self, k):
        """True = quit."""
        if self.help:
            self.help = False
        elif self.qc.menu is not None:
            self.qc.menu_key(k)
        elif k == ord("q"):
            return self.confirm_orientation(all_slides=True)
        elif k == ord("?") or k == 7340032:  # F1
            self.help = True
        elif self.layer == "rate" and ord("0") <= k <= ord("3"):
            self.qc.key(k)
        elif ord("1") <= k < ord("1") + len(LAYERS):
            self.set_layer(LAYERS[k - ord("1")][1])
        elif k == ord("r"):
            self.set_layer("roi" if self.layer == "rate" else "rate")
        elif k in (ord("e"), ord("c"), ord("m")) and self.layer in SEG_LAYERS and not self.seg.points:
            self.set_tool({ord("e"): "edit", ord("c"): "cut", ord("m"): "nudge"}[k])
        elif k == ord("v") and self.layer in ("follicle", "roi"):
            self.act(("box", "edit"))
        elif k == ord("d") and not self.seg.points:
            boxes = self.layer in ("follicle", "roi")
            self.act(("box", "delete" if boxes else "delete"))
        elif k in (ord("x"), segm.KEY_DEL, segm.BACKSPACE) and self.layer not in SEG_LAYERS and not self.qc.points:
            self.delete_box()
        elif k == 27 and self.box_tool in ("delete", "edit") and self.layer in ("follicle", "roi"):
            self.box_tool = "add"
            self.qc.box_mode = "add"
        elif k == 27 and self.box_tool == "delete" and self.layer in ("follicle", "roi"):
            self.box_tool = "add"
        elif k == 27 and self.layer in SEG_LAYERS and not self.seg.points and self.seg_tool() != "draw":
            self.set_tool("draw")
        elif k in (ord("o"), ord("a"), ord("g"), ord("s")):
            self.act({ord("o"): "rot", ord("a"): "accept", ord("g"): "menu", ord("s"): "save"}[k])
        elif k == 27 and not (self.seg.points or self.qc.points):
            pass  # Esc never quits here: q does
        else:
            view = self.view()
            view.key(k)
            if view is self.seg and self.seg.active != self.layer:
                self.layer = self.seg.active  # Tab cycles the seg classes
            self.sync(view)
        self.dirty = True
        return False

    def run(self):
        cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(WIN, self.on_mouse)
        self.load()
        self.say("Check the outlines, boxes, ratings and orientation, then Accept (a).  d = delete a box, ? = all keys")
        cv2.imshow(WIN, self.render())
        self.dirty = self.seg.dirty = self.qc.dirty = False
        # the window can open behind the terminal / launcher: raise it once, then let it behave normally
        cv2.setWindowProperty(WIN, cv2.WND_PROP_TOPMOST, 1)
        cv2.waitKey(1)
        cv2.setWindowProperty(WIN, cv2.WND_PROP_TOPMOST, 0)
        print(f"review window '{WIN}' is open (check the taskbar if you don't see it); q saves and quits", flush=True)
        while True:
            if self.finished:
                break
            self.check_rebuild()
            if self.dirty or self.seg.dirty or self.qc.dirty or self.toast[1] > time.time() - 1:
                cv2.imshow(WIN, self.render())
                self.dirty = self.seg.dirty = self.qc.dirty = False
            k = cv2.waitKeyEx(15)
            if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
                if self.confirm_orientation(all_slides=True):
                    break
                cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE)
                cv2.setMouseCallback(WIN, self.on_mouse)
                self.dirty = True
                continue
            if k != -1 and self.key(k):
                break
        self.save()
        cv2.destroyAllWindows()
        self.rebuild_qc()  # edits to already accepted boxes are saved without Accept
        while self.rebuild is not None:
            self.check_rebuild(wait=True)
        if qcb.datasets_current(self.prepare_args):
            print("saved; accepted annotations are training data and the QC datasets (datasets/derived) are up to date")
        else:
            print("saved; accepted annotations are training data, but the QC datasets are NOT up to date: run "
                  "python training/annotate_qc_boxes.py --prepare-only")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    runs = sorted((p for p in Path("runs/pseudo").glob("*") if (p / "seg" / "run_config.yaml").exists()),
                  key=lambda p: p.stat().st_mtime)
    ap.add_argument("--pseudo", default=str(runs[-1]) if runs else None,
                    help="training/pseudolabel.py output whose seg / rot pseudolabels to review (default: newest)")
    ap.add_argument("--split", choices=("train", "val", "test"), help="only slides of this split")
    ap.add_argument("--start", help="image name or stem to open first (default: first slide not fully accepted)")
    ap.add_argument("--win", default="1400x800", help="window size WxH (the bars add about 60 px)")
    ap.add_argument("--confirm-accept", action="store_true", help="show annotation locations before accepting")
    a = ap.parse_args()
    Hub(a).run()


if __name__ == "__main__":
    main()
