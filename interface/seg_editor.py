"""Edit and review helpers: load / save predict.py segmentations and the in-browser polygon editor."""

import base64
import csv
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
import yaml

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from training.semseg.add_segmentations import (CLASSES, PRED_ALIASES, cut_polys, line_class,  # noqa: E402
                                               merge_polys, parse_poly, poly_line)

EDITOR_MAX_SIDE = 4096  # longest side of the image sent to the browser
EDITOR_HEIGHT = 720
CLASS_COLORS = {"SC": "#00c8ff", "Epidermis": "#ffc800", "gland": "#00ff00"}  # add_segmentations.py colours
IMAGE_EXTS = (".tif", ".tiff", ".svs", ".png", ".jpg", ".jpeg")
DOC_KEY = "edit_doc"
EDITOR_KEY = "seg_editor"
SAVE_JOBS = "save_jobs"
# one worker: saves run in order, so two saves never write the same CSV at once
_SAVER = ThreadPoolExecutor(max_workers=1, thread_name_prefix="seg-save")


def long_path(p) -> Path:
    """Extended-length path so OneDrive outputs past MAX_PATH (260 chars) still open (as postprocess.long_path)."""
    import os
    if os.name != "nt":
        return Path(p)
    s = os.path.abspath(str(p))
    if s.startswith("\\\\?\\"):
        return Path(s)
    return Path("\\\\?\\UNC\\" + s[2:] if s.startswith("\\\\") else "\\\\?\\" + s)


# ----------------------------------------------------------------------------
# prediction folder I/O
# ----------------------------------------------------------------------------

def run_info(pred_dir: Path) -> dict:
    p = long_path(pred_dir / "run_config.yaml")
    cfg = (yaml.safe_load(p.read_text(encoding="utf-8")) or {}) if p.exists() else {}
    run, params, res = cfg.get("run") or {}, cfg.get("parameters") or {}, cfg.get("resolved") or {}
    return {
        "names": [PRED_ALIASES.get(n, n) for n in run.get("model_class_names") or CLASSES],
        "files": {Path(f["file"]).stem: f for f in res.get("input_files") or []},
        "um_default": params.get("um_per_px"),
        "source": run.get("source"),
        "lateral_clip_frac": res.get("lateral_clip_frac"),
    }


def results_csv(pred_dir: Path) -> Path:
    """_results.csv, or the legacy results.csv if only that exists."""
    p = pred_dir / "_results.csv"
    legacy = pred_dir / "results.csv"
    return legacy if not long_path(p).exists() and long_path(legacy).exists() else p


def read_rows(pred_dir: Path):
    p = long_path(results_csv(pred_dir))
    if not p.exists():
        return [], []
    with p.open(newline="") as f:
        rd = csv.DictReader(f)
        return list(rd), list(rd.fieldnames or [])


def update_row(pred_dir: Path, stem: str, updates: dict, new_row: dict = None) -> dict:
    """Merge `updates` into the CSV row of `stem` (appending `new_row` + updates if it has none)."""
    from measurement import CSV_COLUMNS
    rows, fields = read_rows(pred_dir)
    fields = list(dict.fromkeys(fields + CSV_COLUMNS + list(updates)))
    row = next((r for r in rows if r.get("file name") == stem), None)
    if row is None:
        row = {"file name": stem, **(new_row or {})}
        rows.append(row)
    row.update(updates)
    with long_path(results_csv(pred_dir)).open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        wr.writeheader()
        wr.writerows(rows)
    return row


def list_stems(pred_dir: Path) -> list[str]:
    stems = {r["file name"] for r in read_rows(pred_dir)[0] if r.get("file name")}
    for kind in ("postprocessed", "raw"):
        d = long_path(pred_dir / f"{kind}_segmentations")
        if d.is_dir():
            stems |= {p.stem for p in d.glob("*.txt")}
    return sorted(stems)


def label_path(pred_dir: Path, stem: str):
    """(path, kind) of the label to edit: postprocessed, else raw; None if neither exists."""
    for kind in ("postprocessed", "raw"):
        p = pred_dir / f"{kind}_segmentations" / f"{stem}.txt"
        if long_path(p).exists():
            return p, kind
    return None, None


def find_image(pred_dir: Path, stem: str, info: dict):
    """Source image of `stem`: from run_config's source folder, else the folder holding pred_dir."""
    dirs = []
    if info["source"]:
        src = Path(info["source"])
        dirs.append(src.parent if src.is_file() else src)
    dirs.append(pred_dir.parent)
    name = (info["files"].get(stem) or {}).get("file")
    for d in dirs:
        cands = [d / f"TIFF_{d.name}" / f"{stem}.tif"]  # predict.py's lossless copy of an .svs
        if name:
            cands.append(d / name)
        cands += [d / f"{stem}{ext}" for ext in IMAGE_EXTS]
        for c in cands:
            if long_path(c).is_file():
                return c
    return None


def read_image(path: Path) -> np.ndarray:
    img = cv2.imdecode(np.fromfile(str(long_path(path)), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise OSError(f"could not read {path}")
    return img


@st.cache_data(max_entries=4, show_spinner="Loading image...")
def display_image(path: str, _mtime: float):
    """(JPEG data URL downscaled to EDITOR_MAX_SIDE, native width, native height)."""
    img = read_image(Path(path))
    h, w = img.shape[:2]
    f = min(1.0, EDITOR_MAX_SIDE / max(h, w))
    if f < 1:
        img = cv2.resize(img, (round(w * f), round(h * f)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii"), w, h


def read_polys(path: Path, names: list[str], iw: int, ih: int):
    """({editable class: [normalised polygons as lists]}, other label lines kept verbatim)."""
    polys, other = {c: [] for c in CLASSES if c in names}, []
    wh = np.array([iw, ih], np.float32)
    for line in long_path(path).read_text().splitlines():
        if not line.strip():
            continue
        c = line_class(line)
        name = names[c] if c < len(names) else None
        if name not in polys:
            other.append(line)
            continue
        # predict.py writes every boundary pixel; 1 native px tolerance keeps the outline but drops the stairs
        px = cv2.approxPolyDP(parse_poly(line) * wh, 1.0, True).reshape(-1, 2)
        if len(px) >= 3:
            polys[name].append((px / wh).round(6).tolist())
    return polys, other


# ----------------------------------------------------------------------------
# editor state (st.session_state[DOC_KEY])
# ----------------------------------------------------------------------------

def load_doc(pred_dir: Path, stem: str):
    info = run_info(pred_dir)
    lbl, kind = label_path(pred_dir, stem)
    img_path = find_image(pred_dir, stem, info)
    if lbl is None:
        return f"No raw or postprocessed segmentation found for {stem} in {pred_dir}"
    if img_path is None:
        return f"Source image of {stem} not found (looked in {info['source'] or '-'} and {pred_dir.parent})"
    image, iw, ih = display_image(str(img_path), long_path(img_path).stat().st_mtime)
    polys, other = read_polys(lbl, info["names"], iw, ih)
    prev = st.session_state.get(DOC_KEY) or {}
    st.session_state[DOC_KEY] = {
        "id": f"{pred_dir}|{stem}|{prev.get('loads', 0) + 1}", "loads": prev.get("loads", 0) + 1,
        "pred_dir": str(pred_dir), "stem": stem, "img_path": str(img_path), "info": info, "kind": kind,
        "iw": iw, "ih": ih, "polys": polys, "other": other, "version": 0, "dirty": False, "noop": False,
        "message": f"loaded {kind} segmentation", "pending_save": None,
    }
    return None


def _on_op():
    doc, op = st.session_state.get(DOC_KEY), st.session_state[EDITOR_KEY].get("op")
    if not doc or not op:
        return
    iw, ih, cls = doc["iw"], doc["ih"], op["cls"]
    polys = op["polys"]
    old = [np.array(p, np.float32) for p in polys.get(cls, [])]
    lasso = np.array(op["lasso"], np.float32) * (iw, ih)
    if op["kind"] == "cut":
        new, n_cut, n_hole = cut_polys(old, lasso, iw, ih)
        done = n_cut > 0
        msg = (f"cut {n_cut} {cls} polygon(s)" if done else f"cut does not overlap any {cls} polygon") + (
            f"; ignored inside {n_hole} polygon(s) (holes not supported, cut from the edge)" if n_hole else "")
    else:
        new, n_hit = merge_polys(old, lasso, iw, ih)
        done = True
        msg = f"merged into {n_hit} {cls} polygon(s)" if n_hit else f"added {cls} polygon"
    if done:
        polys[cls] = [np.asarray(p, np.float32).round(6).tolist() for p in new]
    doc.update(polys=polys, version=doc["version"] + 1, dirty=bool(op.get("dirty")) or done, noop=not done,
               message=msg)


def _on_save():
    doc, sv = st.session_state.get(DOC_KEY), st.session_state[EDITOR_KEY].get("save")
    if doc and sv:
        doc["pending_save"] = sv["polys"]


def _on_need_image():
    if st.session_state.get(DOC_KEY):
        st.session_state[DOC_KEY]["image_sent"] = False


def append_user_pane(steps_path: Path, panel: np.ndarray):
    """Appends a captioned 'User Corrected' pane to the existing <stem>_steps.jpg."""
    from postprocess import imwrite_jpg, make_composite
    p = long_path(steps_path)
    steps = read_image(steps_path) if p.exists() else None
    h = steps.shape[0] if steps is not None else 508  # make_composite default: 480 + 28 px caption
    pane = make_composite([(f"User Corrected ({datetime.now():%Y-%m-%d %H:%M})", panel)], target_h=h - 28)
    out = pane if steps is None else np.hstack([steps, np.zeros((h, 4, 3), np.uint8), pane])
    imwrite_jpg(p, out, 90)


def write_labels(doc: dict, polys: dict) -> Path:
    """Overwrites postprocessed_segmentations/<stem>.txt (original kept once in original/)."""
    pred_dir, stem, names = Path(doc["pred_dir"]), doc["stem"], doc["info"]["names"]
    lbl = pred_dir / "postprocessed_segmentations" / f"{stem}.txt"
    backup = pred_dir / "postprocessed_segmentations" / "original" / f"{stem}.txt"
    if long_path(lbl).exists() and not long_path(backup).exists():
        long_path(backup.parent).mkdir(parents=True, exist_ok=True)
        shutil.copy2(long_path(lbl), long_path(backup))
    lines = list(doc["other"]) + [poly_line(names.index(c), np.array(p, np.float32))
                                  for c in names if c in polys for p in polys[c] if len(p) >= 3]
    long_path(lbl.parent).mkdir(parents=True, exist_ok=True)
    with long_path(lbl).open("w", newline="\n") as f:
        f.writelines(l + "\n" for l in lines)
    return lbl


def remeasure_doc(doc: dict) -> str:
    """Re-measures the saved labels: rewrites <stem>_measurement.jpg, appends the correction to
    <stem>_steps.jpg and updates the CSV row. Returns a status message."""
    from measurement import _rasterise, tissue_area_um2
    from postprocess import LATERAL_CLIP_FRAC, imwrite_jpg, remeasure_labels, work_size

    pred_dir, stem, info = Path(doc["pred_dir"]), doc["stem"], doc["info"]
    lbl = pred_dir / "postprocessed_segmentations" / f"{stem}.txt"
    img_path = Path(doc["img_path"])
    img = read_image(img_path)
    entry = info["files"].get(stem) or {}
    um = entry.get("um_per_px") or info["um_default"] or 1.0
    # re-measure at the resolution predict.py postprocessed at, so edited rows compare with the others
    wsize = work_size(img.shape[1], img.shape[0], um, entry.get("processed_um_per_px"))
    if wsize:
        um *= img.shape[1] / wsize[0]
        img = cv2.resize(img, wsize, interpolation=cv2.INTER_AREA)
    class_index = {n: k + 1 for k, n in enumerate(info["names"])}
    mask = _rasterise(long_path(lbl), *img.shape[:2])
    res = remeasure_labels(img, mask, class_index, um, info["lateral_clip_frac"] or LATERAL_CLIP_FRAC,
                           source_path=long_path(img_path))
    if res is None:
        return "labels saved; SC or Epidermis is empty, so measurements were not updated"
    row_extra, panel, corrected = res
    imwrite_jpg(long_path(pred_dir / f"{stem}_measurement.jpg"), panel, 90)
    append_user_pane(pred_dir / f"{stem}_steps.jpg", corrected)
    src = Path(info["source"]) if info["source"] else pred_dir.parent
    update_row(pred_dir, stem, {**row_extra, "edited": datetime.now().isoformat(timespec="seconds")},
               new_row={"folder name": src.name, "total_tissue_um2": round(tissue_area_um2(img, um), 2)})
    return "measurements, steps image and CSV row updated"


def _describe_error(e: Exception) -> str:
    if isinstance(e, PermissionError):
        name = Path(str(e.filename)).name if e.filename else "an output file"
        return f"{name} is open in another program (e.g. Excel or an image viewer); close it and save again"
    return str(e)


def _run_job(doc: dict, job: dict):
    job["started"] = time.time()
    try:
        job["message"] = remeasure_doc(doc)
    except Exception as e:  # noqa: BLE001 - reported in the page header
        job["message"], job["error"] = f"re-measure failed: {_describe_error(e)}", True
    job["end"] = time.time()


def submit_save(doc: dict, polys: dict):
    """Writes the labels now and queues the slow re-measure; progress goes to st.session_state[SAVE_JOBS]."""
    write_labels(doc, polys)
    job = {"stem": doc["stem"], "pred_dir": doc["pred_dir"], "queued": time.time(), "started": None,
           "end": None, "message": "", "error": False}
    jobs = st.session_state.setdefault(SAVE_JOBS, [])
    jobs.append(job)
    del jobs[:-20]
    _SAVER.submit(_run_job, dict(doc), job)


def is_saving(pred_dir, stem: str) -> bool:
    return any(j["end"] is None and j["pred_dir"] == str(pred_dir) and j["stem"] == stem
               for j in st.session_state.get(SAVE_JOBS, []))


_EDITOR = st.components.v2.component(
    "seg_editor",
    html="""
<div class="seg-ed" tabindex="0">
  <div class="top">
    <div class="bar"></div>
    <div class="status"></div>
  </div>
  <div class="hint"></div>
  <canvas></canvas>
</div>
""",
    css="""
.seg-ed { outline: none; font-family: var(--st-font, sans-serif); color: var(--st-text-color); }
.seg-ed:focus canvas { box-shadow: 0 0 0 2px var(--st-primary-color); }
/* stays visible while the page scrolls past the canvas */
.top { position: sticky; top: var(--seg-ed-top, 3.75rem); z-index: 10; padding: 6px 0;
  background: var(--st-background-color, #fff); border-bottom: 1px solid var(--st-border-color, #ccc); }
.bar { display: flex; flex-wrap: wrap; align-items: center; gap: 12px; }
.grp { display: flex; flex-wrap: wrap; align-items: center; gap: 4px; }
.grp.right { margin-left: auto; }
.bar button { border: 2px solid var(--st-border-color, #888); background: var(--st-secondary-background-color);
  color: var(--st-text-color); border-radius: 6px; padding: 4px 10px; cursor: pointer; font-size: 0.85rem; }
.bar button.on { background: var(--st-primary-color); color: #fff; }
.bar button.primary { background: var(--st-primary-color); color: #fff; border-color: var(--st-primary-color);
  margin-right: 8px; }
.bar button:disabled { opacity: 0.35; cursor: default; }
.spin { display: inline-block; width: 0.8em; height: 0.8em; margin-right: 6px; vertical-align: -0.1em;
  border: 2px solid rgba(255, 255, 255, 0.4); border-top-color: #fff; border-radius: 50%;
  animation: seg-spin 0.8s linear infinite; }
@keyframes seg-spin { to { transform: rotate(360deg); } }
.pos { font-size: 0.85rem; min-width: 3.5em; text-align: center; }
canvas { display: block; width: 100%; margin-top: 6px; cursor: crosshair; touch-action: none; border-radius: 4px; }
.status { margin-top: 4px; font-size: 0.85rem; }
.status.dirty { color: var(--st-red-color, #d33); }
.hint { margin-top: 4px; font-size: 0.75rem; opacity: 0.7; }
""",
    js=(Path(__file__).with_name("seg_editor.js")).read_text(encoding="utf-8"),
)


def editor(pred_dir: Path, stem: str, nav: dict = None, on_nav=None):
    """Mounts the polygon editor for `stem`. Save writes the labels and queues the re-measure in the
    background (see submit_save); returns True when a save was queued. `nav` = {"label", "prev", "next"}
    drives the toolbar's image arrows; `on_nav` runs when one is used (the step, -1 or 1, is in
    st.session_state[EDITOR_KEY]["nav"])."""
    doc = st.session_state.get(DOC_KEY)
    if not doc or doc["pred_dir"] != str(pred_dir) or doc["stem"] != stem:
        err = load_doc(pred_dir, stem)
        if err:
            st.error(err)
            return False
        doc = st.session_state[DOC_KEY]
    queued = False
    if doc["pending_save"] is not None:
        polys, doc["pending_save"] = doc["pending_save"], None
        try:
            submit_save(doc, polys)
            doc.update(polys=polys, dirty=False, message="saved; re-measuring in the background")
            queued = True
        except Exception as e:  # noqa: BLE001 - keep the edits in the browser, show why the save failed
            doc.update(polys=polys, dirty=True, message=f"save failed: {_describe_error(e)}")
        doc.update(version=doc["version"] + 1, noop=False)

    # the multi-MB image goes out once per document; reruns for merge / cut / save only carry polygons
    image = None
    if not doc.get("image_sent"):
        image = display_image(doc["img_path"], long_path(doc["img_path"]).stat().st_mtime)[0]
        doc["image_sent"] = True
    _EDITOR(
        key=EDITOR_KEY,
        data={k: doc[k] for k in ("iw", "ih", "polys", "version", "dirty", "noop", "message")} | {
            "doc": doc["id"], "height": EDITOR_HEIGHT, "image": image, "nav": nav,
            "saving": is_saving(pred_dir, stem),
            "classes": [{"name": c, "color": CLASS_COLORS.get(c, "#ffffff")} for c in doc["polys"]],
        },
        on_op_change=_on_op,
        on_save_change=_on_save,
        on_need_image_change=_on_need_image,
        on_nav_change=on_nav or (lambda: None),
    )
    return queued
