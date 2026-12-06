#!/usr/bin/env python3
"""Desktop window over the training dataset: add or generate pseudolabels, review them, delete images.

    python training/pseudolabel_workflow.py
"""

import csv
import json
import math
import os
import queue
import subprocess
import sys
import threading
from datetime import datetime
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk

import yaml
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from training import annotate_qc_boxes as qcb
from training import datasets, pseudolabel
from training.semseg import add_segmentations as segm

ROOT = datasets.REPO
RUNS = ROOT / "runs" / "pseudo"
PENDING = datasets.QC / "pending_pseudo"
REBUILD_LOG = ROOT / "runs" / "qc_prepare.log"
LABEL_KINDS = ("postprocessed", "raw")
BATCH = 40  # images per pseudolabel.py call (Windows command-line length)


def run_path(name):
    if not name or name in (".", "..") or Path(name).name != name or any(character in name for character in '<>:"/\\|?*'):
        raise ValueError("Enter a simple run name without a path.")
    return RUNS / name


def ensure_run(path):
    labels = path / "seg" / "raw_segmentations"
    labels.mkdir(parents=True, exist_ok=True)
    config = path / "seg" / "run_config.yaml"
    if not config.exists():
        meta = yaml.safe_load((datasets.SEG / "data.yaml").read_text(encoding="utf-8"))
        names = meta["names"]
        names = [names[key] for key in sorted(names)] if isinstance(names, dict) else list(names)
        config.write_text(yaml.safe_dump({"run": {"model_class_names": names},
                                         "resolved": {"reference_um_per_px": meta.get("reference_um_per_px"),
                                                      "input_files": []}}, sort_keys=False), encoding="utf-8")
    return labels


def read_sources(run):
    path = run / "sources.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def write_sources(run, sources):
    run.mkdir(parents=True, exist_ok=True)
    path = run / "sources.json"
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(sources, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def recorded_source(run, task, name):
    path = run / task / "pseudolabels.csv"
    if path.exists():
        with path.open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                if row.get("image") == name:
                    return f"{row.get('source', 'Unknown')} (recorded in {path})"
    return "Unknown (not recorded)"


def stage_image(registry, source, scale, sources, digest=None):
    source = Path(source)
    if source.suffix.lower() not in datasets.EXTS or not source.is_file():
        raise ValueError(f"Unsupported image: {source}")
    with Image.open(source) as image:
        if not image.width or not image.height:
            raise ValueError(f"Image has no dimensions: {source}")
    if source.name in registry.rows:
        raise ValueError(f"Already registered: {source.name}")
    if any(Path(name).stem == source.stem for name in registry.rows):
        raise ValueError(f"An image with the same label name already exists: {source.stem}")
    if scale is None or not math.isfinite(scale) or scale <= 0:
        raise ValueError(f"A positive image scale is required: {source.name}")
    digest = digest or datasets.sha256(source)
    duplicate = next((name for name, row in registry.rows.items() if row.get("sha256") == digest), None)
    if duplicate:
        raise ValueError(f"Image is identical to registered image: {duplicate}")
    destination = registry.add(source, tasks=(), um_per_px=scale, origin="desktop workflow")
    sources.setdefault(source.name, {})["image"] = str(source.resolve())
    return destination


def match_or_stage(registry, source, scale, sources):
    """(registry name, copied?) for an image: the registered copy if the same file is already in the dataset,
    else a new copy in datasets/images. Raises ValueError if it can't be added."""
    source = Path(source)
    digest = datasets.sha256(source)
    same = next((name for name, row in registry.rows.items() if row.get("sha256") == digest), None)
    if same:
        return same, False
    if source.name in registry.rows:
        raise ValueError(f"a different image named {source.name} is already in the dataset")
    stage_image(registry, source, scale, sources, digest)
    return source.name, True


def find_predictions(folder):
    """(image folder, prediction folder, label kinds) for a predict.py / app output folder or the image folder
    that contains one (predicted_<folder>)."""
    folder = Path(folder)

    def kinds(path):
        return [kind for kind in LABEL_KINDS if (path / f"{kind}_segmentations").is_dir()]

    if kinds(folder):
        images = folder.parent
        config = folder / "run_config.yaml"
        if config.exists():
            try:
                source = ((yaml.safe_load(config.read_text(encoding="utf-8")) or {}).get("run") or {}).get("source")
            except yaml.YAMLError:
                source = None
            if source and Path(source).is_dir():
                images = Path(source)
            elif source and Path(source).is_file():
                images = Path(source).parent
        return images, folder, kinds(folder)
    nested = [folder / f"predicted_{folder.name}"] + sorted(p for p in folder.glob("predicted_*") if p.is_dir())
    for path in nested:
        if kinds(path):
            return folder, path, kinds(path)
    raise ValueError(f"No predictions found in {folder}.\n\nChoose a predicted_<folder> made by the app or "
                     "predict.py (or the image folder that contains one), or use Generate pseudolabels.")


def folder_images(folder):
    return sorted((p for p in Path(folder).iterdir() if p.is_file() and p.suffix.lower() in datasets.EXTS),
                  key=lambda p: p.name.lower())


def seg_label_path(registry, run, name):
    stem = Path(name).stem
    return datasets.SEG / f"{stem}.txt" if registry.has_seg(name) else run / "seg" / "raw_segmentations" / f"{stem}.txt"


def seg_modified(registry, run, name, recorded=None):
    """Newest of the segmentation file's time and the reviewer's recorded edit time (outlines, boxes, ratings,
    orientation or Accept), or None."""
    path = seg_label_path(registry, run, name)
    times = [datetime.fromtimestamp(path.stat().st_mtime)] if path.exists() else []
    if recorded and name in recorded:
        try:
            times.append(datetime.fromisoformat(recorded[name]))
        except ValueError:
            pass
    return max(times) if times else None


def _read_csv(path, encoding=None):
    if not path.exists():
        return None, []
    with open(path, newline="", encoding=encoding) as stream:
        reader = csv.DictReader(stream)
        return reader.fieldnames, list(reader)


def _drop_rows(path, drop, dry_run, encoding=None):
    """Remove the rows drop(row) selects from a CSV (atomic rewrite); returns how many."""
    fields, rows = _read_csv(path, encoding)
    kept = [row for row in rows if not drop(row)]
    removed = len(rows) - len(kept)
    if removed and not dry_run:
        temporary = path.with_name(path.name + ".tmp")
        with open(temporary, "w", newline="", encoding=encoding) as stream:
            writer = csv.DictWriter(stream, fields)
            writer.writeheader()
            writer.writerows(kept)
        datasets.replace_file(temporary, path)
    return removed


def delete_image(registry, run, name, dry_run=False):
    """Permanently remove an image and its annotations from the training dataset.
    Returns (list of what was / would be removed, whether the QC detector data changed)."""
    stem = Path(name).stem
    shared_stem = any(Path(other).stem == stem for other in registry.rows if other != name)
    actions = []
    qc_changed = registry.has_qc(name)
    tables = [(datasets.QC / "boxes.csv", "image", None), (datasets.QC / "sections.csv", "image", None),
              (PENDING / "boxes.csv", "image", None), (PENDING / "sections.csv", "image", None),
              (run / "rot" / "suggestions.csv", "file", None)]
    for path, column, encoding in tables:
        if count := _drop_rows(path, lambda row: row.get(column) == name, dry_run, encoding):
            actions.append(f"{count} row(s) in {path}")
            qc_changed |= path == datasets.QC / "boxes.csv"
    if count := _drop_rows(datasets.RENDITIONS, lambda row: name in (row.get("a"), row.get("b")), dry_run, "utf-8"):
        actions.append(f"{count} row(s) in {datasets.RENDITIONS}")
    files = [] if shared_stem else [datasets.SEG / f"{stem}.txt", run / "seg" / "raw_segmentations" / f"{stem}.txt"]
    files += [run / task / "src" / name for task in ("seg", "qc")]
    for path in files:
        if path.is_file():
            actions.append(str(path))
            if not dry_run:
                path.unlink()
    sources = read_sources(run)
    if name in sources:
        actions.append(f"entry in {run / 'sources.json'}")
        if not dry_run:
            del sources[name]
            write_sources(run, sources)
    if name in datasets.modified_times():
        actions.append(f"entry in {datasets.MODIFIED}")
        if not dry_run:
            datasets.forget_modified(name)
    if name in registry.rows:
        actions.append(f"registry row in {registry.path}")
        if not dry_run:
            del registry.rows[name]
            registry.save()
    image = datasets.IMAGES / name
    if image.is_file():
        actions.insert(0, str(image))
        if not dry_run:
            image.unlink()
    return actions, qc_changed


def import_segmentations(registry, run, prediction_folder, kind, names, sources):
    folder = Path(prediction_folder) / f"{kind}_segmentations"
    if not folder.is_dir():
        raise ValueError(f"Segmentation folder not found: {folder}")
    prediction_names, _, _, _ = segm.read_run_config(Path(prediction_folder))
    _, dataset_names = segm.read_names(datasets.SEG / "data.yaml")
    ids = {name: index for index, name in dataset_names.items()}
    labels = ensure_run(run)
    results = []
    for name in names:
        source = folder / f"{Path(name).stem}.txt"
        destination = labels / source.name
        if "seg" in registry.tasks(name) or destination.exists():
            results.append(f"{name}: existing segmentation preserved")
            continue
        if not source.exists():
            results.append(f"{name}: no {kind} segmentation")
            continue
        try:
            output = []
            for line in source.read_text(encoding="utf-8").splitlines():
                values = line.split()
                if not values:
                    continue
                source_id = int(values[0])
                if source_id < 0 or source_id >= len(prediction_names) or prediction_names[source_id] not in ids:
                    raise ValueError(f"unknown class {values[0]}")
                coords = [float(value) for value in values[1:]]
                if len(coords) < 6 or len(coords) % 2 or any(not math.isfinite(value) or not 0 <= value <= 1 for value in coords):
                    raise ValueError("invalid polygon coordinates")
                output.append(" ".join([str(ids[prediction_names[source_id]]), *values[1:]]))
            if not output:
                results.append(f"{name}: segmentation is empty")
                continue
            with destination.open("x", encoding="utf-8") as stream:
                stream.write("\n".join(output) + "\n")
            sources.setdefault(name, {})["segmentation"] = str(source.resolve())
            results.append(f"{name}: imported {source} -> {destination}")
        except (OSError, ValueError, IndexError) as error:
            results.append(f"{name}: import failed: {error}")
    return results


def import_boxes(registry, paths, names, sources, min_conf=0.25):
    predictions = {}
    for path in paths:
        for name, boxes in qcb.load_preds(str(path), min_conf).items():
            if any(box[0] not in ("roi", "follicle") for box in boxes):
                raise ValueError(f"Unknown detection class in {path}")
            predictions.setdefault(name, []).extend(boxes)
    pending_path = PENDING / "boxes.csv"
    pending = qcb.load_csv(pending_path)
    accepted = qcb.load_csv(datasets.QC / "boxes.csv")
    results = []
    for name in names:
        if registry.has_qc(name) or name in pending or name in accepted:
            results.append(f"{name}: existing boxes preserved")
        elif not predictions.get(name):
            results.append(f"{name}: no matching detection boxes")
        else:
            pending[name] = predictions[name]
            sources.setdefault(name, {})["boxes"] = ", ".join(str(Path(path).resolve()) for path in paths)
            results.append(f"{name}: boxes imported to {pending_path}; section ratings still need review")
    qcb.write_annotations(pending_path, pending)
    return results


class Workflow:
    def __init__(self, root):
        self.root = root
        root.title("Training dataset")
        root.geometry("1150x760")
        root.minsize(800, 600)
        self.registry = datasets.Registry()
        self.messages = queue.Queue()
        self.busy = False
        self.reviewing = False
        self.excluded = set()
        self.focus = set()  # images from the folder chosen in this session: red, at the top
        self.process = None  # running pseudolabel.py, terminated by Stop
        self.rebuild = None  # background annotate_qc_boxes.py --prepare-only
        self.rebuild_out = None
        self.cancel = threading.Event()
        runs = sorted((path for path in RUNS.glob("*") if (path / "seg" / "run_config.yaml").exists()),
                      key=lambda path: path.stat().st_mtime, reverse=True)
        self.run_name = tk.StringVar(value=runs[0].name if runs else "review")
        self.search = tk.StringVar()
        self.status = tk.StringVar(value="Ready")
        self.summary = tk.StringVar()
        root.protocol("WM_DELETE_WINDOW", self.close)

        top = ttk.Frame(root, padding=(10, 10, 10, 6))
        top.pack(fill="x")
        for label, command in (("Add pseudolabels to dataset", self.add_pseudolabels),
                               ("Generate pseudolabels", self.generate),
                               ("Review training dataset", self.review)):
            ttk.Button(top, text=label, command=command).pack(side="left", padx=(0, 8), ipady=4)
        ttk.Label(top, textvariable=self.status).pack(side="right")
        self.stop_button = ttk.Button(top, text="Stop", command=self.stop, state="disabled")
        self.stop_button.pack(side="right", padx=8)

        options = ttk.Frame(root, padding=(10, 0, 10, 6))
        options.pack(fill="x")
        ttk.Label(options, text="Pending pseudolabels from run:").pack(side="left")
        self.run_box = ttk.Combobox(options, textvariable=self.run_name, values=[path.name for path in runs], width=14)
        self.run_box.pack(side="left", padx=6)
        self.run_box.bind("<<ComboboxSelected>>", lambda event: self.refresh())
        self.run_box.bind("<FocusOut>", lambda event: self.refresh())
        self.run_box.bind("<Return>", lambda event: self.refresh())
        ttk.Label(options, text="Filter:").pack(side="left", padx=(12, 0))
        ttk.Entry(options, textvariable=self.search, width=22).pack(side="left", padx=6)
        self.search.trace_add("write", lambda *_: self.refresh())
        ttk.Button(options, text="Refresh", command=self.refresh).pack(side="left")
        ttk.Label(options, textvariable=self.summary).pack(side="right")

        content = ttk.Panedwindow(root, orient="vertical")
        content.pack(fill="both", expand=True, padx=10, pady=(0, 10))
        list_frame = ttk.Frame(content)
        content.add(list_frame, weight=3)
        columns = (("delete", "", 34, "center"), ("index", "#", 44, "e"), ("image", "Image", 270, "w"),
                   ("split", "Split", 52, "w"), ("scale", "um/px", 62, "w"), ("seg", "Segmentation", 100, "w"),
                   ("qc", "Boxes / ratings", 108, "w"), ("rot", "Orientation", 92, "w"),
                   ("modified", "Last modified", 130, "w"))
        self.table = ttk.Treeview(list_frame, columns=[c[0] for c in columns], show="headings", selectmode="extended")
        for column, title, width, anchor in columns:
            self.table.heading(column, text=title)
            self.table.column(column, width=width, minwidth=min(width, 60) if column != "delete" else width,
                              anchor=anchor, stretch=column == "image")
        self.table.tag_configure("to_review", background="#f8d7da", foreground="#721c24")
        self.table.tag_configure("accepted", background="#e7f1ea", foreground="#0E0E0E")
        scrollbar = ttk.Scrollbar(list_frame, orient="vertical", command=self.table.yview)
        self.table.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side="right", fill="y")
        self.table.pack(fill="both", expand=True)
        self.table.bind("<<TreeviewSelect>>", lambda event: self.show_locations())
        self.table.bind("<ButtonRelease-1>", self.on_click)
        self.table.bind("<Double-1>", lambda event: self.review())
        details = ttk.Frame(content)
        content.add(details, weight=2)
        ttk.Label(details, text="Selected image: sources and destinations   (red = to review, "
                                "x = delete from the dataset, double-click = review)").pack(anchor="w")
        scroll = ttk.Scrollbar(details, orient="vertical")
        scroll.pack(side="right", fill="y")
        self.locations = tk.Text(details, height=9, wrap="word", yscrollcommand=scroll.set)
        scroll.config(command=self.locations.yview)
        self.locations.pack(fill="both", expand=True)
        self.log = tk.Text(root, height=5, wrap="word")
        self.log.pack(fill="x", padx=10, pady=(0, 10))
        self.refresh()
        root.after(100, self.poll)

    # ---------------------------------------------------------------- state
    def active_run(self):
        return run_path(self.run_name.get().strip())

    def selected(self):
        return list(self.table.selection())

    def append(self, text):
        self.log.insert("end", str(text) + "\n")
        self.log.see("end")

    def ready(self):
        print("ready")
        if self.busy:
            messagebox.showwarning("Operation running", "Wait for the current operation to finish (or press Stop).")
            return False
        return True

    def set_busy(self, text):
        self.busy = True
        self.cancel.clear()
        self.status.set(text)
        self.stop_button.configure(state="normal")

    def refresh(self):
        selected = set(self.selected())
        self.registry = datasets.Registry()
        try:
            run = self.active_run()
        except ValueError:
            return
        self.table.delete(*self.table.get_children())
        pending = qcb.load_csv(PENDING / "boxes.csv")
        self.excluded = qcb.load_excluded(datasets.QC / "excluded.txt")
        rotations = set()
        rot_path = run / "rot" / "suggestions.csv"
        if rot_path.exists():
            with rot_path.open(newline="") as stream:
                rotations = {row["file"] for row in csv.DictReader(stream) if row.get("rot_k", "").strip()}
        images = self.registry.primary([datasets.IMAGES / name for name in self.registry.rows])
        recorded = datasets.modified_times()
        rows, to_review = [], 0
        for index, image in enumerate(images, 1):
            name = image.name
            seg_path = run / "seg" / "raw_segmentations" / f"{image.stem}.txt"
            seg = "Accepted" if self.registry.has_seg(name) else "To review" if seg_path.exists() and seg_path.stat().st_size else "Missing"
            qc = "Accepted" if self.registry.has_qc(name) else "To review" if pending.get(name) else "Missing"
            rot = "Accepted" if self.registry.rot_k(name) is not None else "To review" if name in rotations else "Missing"
            if name in self.excluded:
                seg = qc = rot = "Excluded"
            statuses = (seg, qc, rot)
            red = name not in self.excluded and (name in self.focus or "To review" in statuses)
            to_review += red
            if self.search.get().lower() not in " ".join((name, self.registry.split(name) or "", *statuses)).lower():
                continue
            modified = seg_modified(self.registry, run, name, recorded)
            tags = ("to_review",) if red else ("accepted",) if all(s == "Accepted" for s in statuses) else ()
            values = ("×", index, name, self.registry.split(name), self.registry.um_per_px(name) or "Missing",
                      seg, qc, rot, modified.strftime("%Y-%m-%d %H:%M") if modified else "")
            rows.append(((not red, name not in self.focus, name.lower()), name, values, tags))
        for _, name, values, tags in sorted(rows, key=lambda row: row[0]):
            self.table.insert("", "end", iid=name, values=values, tags=tags)
            if name in selected:
                self.table.selection_add(name)
        self.summary.set(f"{len(images)} images, {to_review} to review")
        self.show_locations()

    def show_locations(self):
        self.locations.delete("1.0", "end")
        try:
            run = self.active_run()
            selected = self.selected()
            sources = read_sources(run)
            text = f"Active run: {run}\nImages in workspace: {datasets.IMAGES}\n"
            if selected:
                name = selected[0]
                info = sources.get(name, {})
                seg = seg_label_path(self.registry, run, name)
                text += (f"\nImage in workspace: {datasets.IMAGES / name}\nOriginal image: {info.get('image', 'Unknown (not recorded)')}\n"
                         f"Segmentation source: {info.get('segmentation') or recorded_source(run, 'seg', name)}\n"
                         f"Current segmentation: {seg}\nAccepted segmentation destination: {datasets.SEG / (Path(name).stem + '.txt')}\n"
                         f"Recorded box source (QC pending is shared): {info.get('boxes') or recorded_source(run, 'qc', name)}\n"
                         f"Pending boxes / ratings: {PENDING / 'boxes.csv'}; {PENDING / 'sections.csv'}\n"
                         f"Accepted boxes / ratings: {datasets.QC / 'boxes.csv'}; {datasets.QC / 'sections.csv'}\n"
                         f"Orientation suggestions: {run / 'rot' / 'suggestions.csv'}\n"
                         f"Accepted tasks / orientation: {datasets.REGISTRY}\n")
            else:
                text += "Select an image to see its locations. Original files are not changed."
            self.locations.insert("1.0", text)
        except (ValueError, OSError, json.JSONDecodeError) as error:
            self.locations.insert("1.0", str(error))

    # ---------------------------------------------------------------- choosing images
    def ask_scales(self, paths, known=None):
        """{path: um/px}: embedded MPP, else known[stem], else one value asked for; None = cancelled."""
        known = known or {}
        scales, missing = {}, []
        for path in paths:
            if path.name in self.registry.rows:
                continue
            scale = pseudolabel.native_um(path, None) or known.get(path.stem)
            if scale:
                scales[path] = float(scale)
            else:
                missing.append(path)
        if missing:
            value = simpledialog.askfloat(
                "Image scale", f"{len(missing)} image(s) have no recorded scale (e.g. {missing[0].name}).\n\n"
                "Micrometers per pixel (Motic 40X = 0.2577, BX61 10X = 0.645):",
                initialvalue=0.2577, minvalue=0.000001, parent=self.root)
            if value is None:
                return None
            scales.update({path: value for path in missing})
        return scales

    def stage_all(self, run, paths, scales):
        """Copy the images into the dataset (or find them there); returns their registry names."""
        registry, sources, names = datasets.Registry(), read_sources(run), []
        for path in paths:
            if self.cancel.is_set():
                break
            try:
                name, copied = match_or_stage(registry, path, scales.get(path), sources)
            except (Exception, SystemExit) as error:
                self.messages.put(("log", f"Skipped {path.name}: {error}"))
                continue
            names.append(name)
            write_sources(run, sources)
            self.messages.put(("focus", name))
            self.messages.put(("log", f"Copied {path} -> {datasets.IMAGES / name}" if copied
                               else f"{path.name}: already in the dataset as {name}"))
        return names

    def run_tasks(self, run, tasks, names):
        for task in tasks:
            for start in range(0, len(names), BATCH):
                if self.cancel.is_set():
                    return
                batch = names[start:start + BATCH]
                self.messages.put(("log", f"Generating {task} pseudolabels for {len(batch)} image(s) ..."))
                command = [sys.executable, "-u", str(ROOT / "training" / "pseudolabel.py"), task,
                           "--name", run.name, "--images", *batch]
                try:
                    self.process = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                                    text=True, encoding="utf-8", errors="replace")
                    for line in self.process.stdout:
                        self.messages.put(("log", line.rstrip()))
                    if self.process.wait() and not self.cancel.is_set():
                        self.messages.put(("log", f"{task} failed (exit {self.process.returncode}); see the lines above"))
                except OSError as error:
                    self.messages.put(("log", str(error)))
                finally:
                    self.process = None
                self.messages.put(("refresh", ""))

    # ---------------------------------------------------------------- actions
    def add_pseudolabels(self):
        if not self.ready():
            return
        folder = filedialog.askdirectory(title="Choose a predicted_<folder> from the app / predict.py, "
                                               "or the image folder that contains one")
        if not folder:
            return
        try:
            run = self.active_run()
            images_dir, preds, kinds = find_predictions(folder)
        except ValueError as error:
            messagebox.showerror("No predictions found", str(error))
            return
        kind = kinds[0]
        if len(kinds) > 1:
            answer = messagebox.askyesnocancel(
                "Which segmentations?", "Use the postprocessed segmentations (cleaned up, including edits made in "
                "the app)?\n\nYes: postprocessed\nNo: raw model output")
            if answer is None:
                return
            kind = "postprocessed" if answer else "raw"
        label_dir = preds / f"{kind}_segmentations"
        try:
            paths = [p for p in folder_images(images_dir) if (label_dir / f"{p.stem}.txt").exists()]
        except OSError as error:
            messagebox.showerror("Could not read folder", str(error))
            return
        if not paths:
            messagebox.showinfo("Nothing to add", f"No image in {images_dir} has a segmentation in {label_dir}.")
            return
        scales = self.ask_scales(paths, segm.read_run_config(preds)[1])
        if scales is None:
            return
        answer = messagebox.askyesnocancel(
            "Add pseudolabels to dataset",
            f"Add {len(paths)} image(s) with their {kind} segmentations?\n\n"
            f"Images from: {images_dir}\nSegmentations from: {label_dir}\n"
            f"Images copied to: {datasets.IMAGES}\nPending segmentations: {run / 'seg' / 'raw_segmentations'}\n\n"
            "Originals are not changed. Images already in the dataset keep their labels.\n\n"
            "Also generate boxes, ratings and orientation for them now?\n"
            "Yes: add and generate   No: add segmentations only   Cancel: stop")
        if answer is None:
            return
        try:
            ensure_run(run)
        except (OSError, ValueError) as error:
            messagebox.showerror("Could not prepare the run", str(error))
            return
        self.focus = {p.name for p in paths}
        self.set_busy("Adding pseudolabels")
        self.refresh()
        threading.Thread(target=self.add_worker, args=(run, paths, scales, preds, kind, answer), daemon=True).start()

    def add_worker(self, run, paths, scales, preds, kind, generate_rest):
        try:
            names = self.stage_all(run, paths, scales)
            if names and not self.cancel.is_set():
                sources = read_sources(run)
                for result in import_segmentations(datasets.Registry(), run, preds, kind, names, sources):
                    self.messages.put(("log", result))
                write_sources(run, sources)
                self.messages.put(("refresh", ""))
            if generate_rest and names:
                self.run_tasks(run, ("qc", "rot"), names)
            self.messages.put(("done", "Stopped." if self.cancel.is_set() else
                               f"Added {len(names)} image(s). Red rows are ready to review."))
        except (Exception, SystemExit) as error:
            self.messages.put(("done", f"Adding pseudolabels failed: {error}"))

    def generate(self):
        if not self.ready():
            return
        folder = filedialog.askdirectory(title="Choose a folder of images to generate pseudolabels for")
        if not folder:
            return
        try:
            run = self.active_run()
            paths = folder_images(folder)
        except (OSError, ValueError) as error:
            messagebox.showerror("Could not read folder", str(error))
            return
        if not paths:
            messagebox.showinfo("No images", f"No supported images ({', '.join(sorted(datasets.EXTS))}) in {folder}")
            return
        scales = self.ask_scales(paths)
        if scales is None:
            return
        if not messagebox.askyesno(
                "Generate pseudolabels",
                f"Generate pseudolabels for {len(paths)} image(s)?\n\nImages from: {folder}\n"
                f"Images copied to: {datasets.IMAGES}\nSegmentation + orientation suggestions: {run}\n"
                f"Box + rating suggestions: {PENDING}\n\nRuns the segmentation, ROI / follicle / quality and "
                "orientation models; large slides take minutes each. Originals are not changed and existing "
                "labels are kept."):
            return
        try:
            ensure_run(run)
        except (OSError, ValueError) as error:
            messagebox.showerror("Could not prepare the run", str(error))
            return
        self.focus = {p.name for p in paths}
        self.set_busy("Generating pseudolabels")
        self.refresh()
        threading.Thread(target=self.generate_worker, args=(run, paths, scales), daemon=True).start()

    def generate_worker(self, run, paths, scales):
        try:
            names = self.stage_all(run, paths, scales)
            if names:
                self.run_tasks(run, ("seg", "qc", "rot"), names)
            self.messages.put(("done", "Stopped." if self.cancel.is_set() else
                               f"Generated pseudolabels for {len(names)} image(s). Red rows are ready to review."))
        except (Exception, SystemExit) as error:
            self.messages.put(("done", f"Generating pseudolabels failed: {error}"))

    def review(self):
        if not self.ready():
            return
        red = [iid for iid in self.table.get_children() if "to_review" in self.table.item(iid, "tags")]
        start = (self.selected() or red or list(self.table.get_children()) or [None])[0]
        if start is None:
            messagebox.showinfo("Nothing to review", "The training dataset is empty.")
            return
        try:
            run = self.active_run()
            ensure_run(run)
        except (OSError, ValueError) as error:
            messagebox.showerror("Could not open reviewer", str(error))
            return
        if self.rebuild is not None and self.rebuild.poll() is None:
            self.rebuild.terminate()  # the reviewer finishes the rebuild itself when it closes
            self.append("QC dataset rebuild handed over to the reviewer")
        command = [sys.executable, str(ROOT / "training" / "review_dataset.py"),
                   "--pseudo", str(run), "--start", start, "--confirm-accept"]
        self.set_busy("Review window open")
        self.stop_button.configure(state="disabled")
        self.reviewing = True

        def wait_for_review():
            try:
                result = subprocess.run(command, cwd=ROOT, check=False)
                self.messages.put(("done", f"Review window closed (exit {result.returncode})."))
            except OSError as error:
                self.messages.put(("done", f"Could not open reviewer: {error}"))

        threading.Thread(target=wait_for_review, daemon=True).start()

    def on_click(self, event):
        if self.table.identify_region(event.x, event.y) == "cell" and self.table.identify_column(event.x) == "#1":
            if name := self.table.identify_row(event.y):
                self.delete(name)

    def delete(self, name):
        if not self.ready():
            return
        try:
            run = self.active_run()
            actions, _ = delete_image(datasets.Registry(), run, name, dry_run=True)
        except (OSError, ValueError) as error:
            messagebox.showerror("Could not delete", str(error))
            return
        if not messagebox.askyesno("Delete from training dataset",
                                   f"Permanently delete {name} and its annotations?\n\nRemoves:\n"
                                   + "\n".join(f"  {action}" for action in actions)
                                   + "\n\nOriginal files outside the dataset are not touched. This cannot be undone.",
                                   icon="warning", default="no"):
            return
        try:
            actions, qc_changed = delete_image(datasets.Registry(), run, name)
        except (OSError, ValueError) as error:
            messagebox.showerror("Could not delete", f"{name} was only partly deleted:\n{error}")
            self.refresh()
            return
        self.focus.discard(name)
        self.append(f"Deleted {name}: " + "; ".join(actions))
        if qc_changed:
            self.rebuild_qc()
        self.refresh()

    def rebuild_qc(self):
        """Rebuild datasets/derived (ROI / follicle detector data) in the background if it is out of date."""
        if self.rebuild is not None and self.rebuild.poll() is None:
            return  # poll() starts another round when it finishes
        if qcb.datasets_current(qcb.build_parser().parse_args(["--prepare-only"])):
            return
        REBUILD_LOG.parent.mkdir(parents=True, exist_ok=True)
        self.rebuild_out = open(REBUILD_LOG, "w", encoding="utf-8")
        self.rebuild = subprocess.Popen([sys.executable, "-u", str(ROOT / "training" / "annotate_qc_boxes.py"),
                                         "--prepare-only"], cwd=ROOT, stdout=self.rebuild_out, stderr=subprocess.STDOUT)
        self.append(f"Rebuilding the QC datasets in the background (log: {REBUILD_LOG})")

    def poll(self):
        try:
            while True:
                kind, text = self.messages.get_nowait()
                if kind == "log":
                    self.append(text)
                elif kind == "focus":
                    self.focus.add(text)
                    self.refresh()
                elif kind == "refresh":
                    self.refresh()
                elif kind == "done":
                    self.append(text)
                    self.busy = self.reviewing = False
                    self.status.set("Ready")
                    self.stop_button.configure(state="disabled")
                    self.refresh()
        except queue.Empty:
            pass
        if self.rebuild is not None and self.rebuild.poll() is not None:
            self.rebuild_out.close()
            ok = self.rebuild.returncode == 0
            self.rebuild = None
            self.append("QC datasets rebuilt" if ok else f"QC dataset rebuild stopped or failed, see {REBUILD_LOG}")
            if ok:
                self.rebuild_qc()
        self.root.after(100, self.poll)

    def stop(self):
        if self.reviewing:
            messagebox.showinfo("Review window open", "Close the review window to return to the workflow.")
        elif self.busy:
            self.cancel.set()
            if self.process is not None:
                self.process.terminate()
            self.status.set("Stopping ...")

    def close(self):
        if self.busy:
            messagebox.showwarning("Operation running", "Close the reviewer or press Stop and wait, then close.")
            return
        if self.rebuild is not None and self.rebuild.poll() is None:
            print(f"the QC dataset rebuild keeps running in the background (log: {REBUILD_LOG})", flush=True)
        self.root.destroy()


def main():
    os.chdir(ROOT)
    root = tk.Tk()
    print("Root directory:", ROOT)
    Workflow(root)
    root.mainloop()


if __name__ == "__main__":
    main()
