# Training

Run everything from the repo root. Each trainer loads the YAML next to it; `--config <yaml>` uses another
file, command-line flags override both, and each run records the values it used (`args.json` / `args.yaml`).

| Model | Trainer | Config | Data | Output |
|---|---|---|---|---|
| SC / Epidermis / gland segmentation | `semseg/train_semseg.py` | `semseg/semseg.yaml` | registry `seg` images + `datasets/annotations/seg` | `runs/semseg/<name>` |
| ROI detector | `detection/train_det.py --target roi` | `detection/roi.yaml` | `datasets/derived/yolo_det` | `runs/det/roi/<name>` |
| Follicle detector | `detection/train_det.py --target follicle` | `detection/follicle.yaml` | `datasets/derived/yolo_follicle` | `runs/det/follicle/<name>` |
| Section quality | `quality/train_qual.py` | `quality/qual.yaml` | `datasets/annotations/qc/sections.csv` | `runs/qual/<name>` |
| Orientation | `rotation/rotate.py` | `rotation/rotate.yaml` | registry images with a `rot_k` | `runs/rotation/` |
| ROI + follicle + quality (QC) | `qc_pipeline/qc_pipeline.py` | `qc_pipeline/qc_pipeline.yaml` + the three above | `datasets/annotations/qc` | `runs/qc_pipeline/<name>` |

Copy a finished model into `models/` and point `base_config.yaml` at it to use it in `predict.py`.

Train everything in one go (dataset check, detector data, segmentation, ROI + follicle + quality, orientation;
weights copied to `models/<name>_*_best.pt`, logs in `runs/train_all/<name>/`; `-Activate` also updates
`base_config.yaml`):

    .\train_all.ps1 [-Name dec] [-Activate]

## Data (`training/datasets.py`)
    datasets/images/            every training image once (all tasks)
    datasets/registry.csv       file, subject, split, tasks (seg / qc), um_per_px, rot_k, sha256, origin
    datasets/annotations/seg/   data.yaml + <stem>.txt YOLO-seg polygons
    datasets/annotations/qc/    boxes.csv, sections.csv, excluded.txt, pending/
    datasets/derived/           yolo_det/, yolo_follicle/ (rebuilt by annotate_qc_boxes.py; safe to delete)
                                cache/: per-slide downscaled image + follicle tiles, so a rebuild only reads
                                new / changed slides (box edits: ~2 s; empty cache: ~2.5 min)
A subject (one slide: .jpg / .tif / _1 / -42Y5X84-W10 / _with_roi / _corrected renditions share one) has one
split in every task, so no model is validated on a slide another task trained on. New subjects get a split
automatically (~20% val); edit `split` in registry.csv to move a subject (all its rows). `rot_k` = clockwise
quarter turns that make the image upright; segmentation images get it from their labels on accept.
    python training/datasets.py status    # images per task and split; per slide which annotations are missing
    python training/datasets.py check     # missing files, mixed splits per subject, duplicates, orphan labels

## Filling in missing annotations (pseudolabels, reviewed before they count)

### Desktop workflow

Run `python training/pseudolabel_workflow.py` from the repository root. The window lists every image in the
training dataset with its Segmentation / Boxes & ratings / Orientation status (Accepted, To review, Missing) and
when it was last modified (its segmentation file, or any edit or Accept in the reviewer; updated when the reviewer
closes; recorded in `datasets/annotations/modified.json`). Red rows (sorted to the top) need review: images from the folder you just
chose, plus any image with pending pseudolabels. Green rows are fully accepted. Three actions:

1. **Add pseudolabels to dataset**: choose a `predicted_<folder>` made by the app or `predict.py` (or the image
    folder that contains one). Pick postprocessed (includes edits made in the app) or raw segmentations if both
    exist. The images are copied into `datasets/images` (an image already in the dataset, by content, is reused
    and keeps its labels) and their segmentations become pending labels; optionally boxes, ratings and
    orientation are generated for them too.
2. **Generate pseudolabels**: choose an image folder. The images are copied in and the segmentation,
    ROI / follicle / quality and orientation models run on just those images (Stop ends it). Existing
    pending or accepted labels are kept.
3. **Review training dataset** (or double-click a row): opens the reviewer at the selected or first red
    image. Correct outlines, boxes, ratings and orientation, then **Accept**; its confirmation lists
    locations and annotation counts. Accept registers available annotations even if others are missing.
    Edits to already accepted labels save in place; orientation changes need Accept. Accept (and quitting
    the reviewer) rebuilds `datasets/derived` (ROI / follicle detector data) in the background when the
    accepted boxes changed (a few seconds, log `runs/qc_prepare.log`). **Delete slide** (top bar) removes the
    current image and all its labels from the dataset, same as **×** below, after the same warning.

Image scale: embedded MPP or the prediction's `run_config.yaml` is used, otherwise you are asked once (um/px).
Original files are never changed. Click **×** on a row to delete that image from the dataset: after a
confirmation listing everything removed, it permanently deletes the image, its accepted and pending
segmentation, its accepted and pending boxes / ratings, its orientation suggestion, rendition rows and registry
row, and rebuilds the detector data if boxes were removed. This cannot be undone.

The lower panel shows where the selected image and its labels are: pending segmentation in
`runs/pseudo/<run>/seg/raw_segmentations` (run chosen top left), accepted in `datasets/annotations/seg`;
pending boxes/ratings in `datasets/annotations/qc/pending_pseudo` (shared by all runs), accepted ones and the
registry in `datasets/annotations/qc` and `datasets/registry.csv`. Training is a separate step. Do not run another
reviewer or generator against the same dataset while the window is writing to it.

### Command line

    python training/pseudolabel.py natives --dirs "<MDE-TIFF>;<W Cheng Raw images>" --apply   # natives of jpg-only slides
    python training/pseudolabel.py align              # same-pixel renditions -> datasets/annotations/renditions.csv
    python training/pseudolabel.py seg --name r1      # copy labels from a rendition, else predict (raw model output)
    python training/pseudolabel.py qc --name r1       # copy boxes + ratings, else ROI/follicle models + quality ratings
    python training/pseudolabel.py rot --name r1      # rot_k suggestions + sheet.jpg; --apply after checking
Trainers use one image per rendition group (finest um/px), so copies of a slide are not trained on twice.
Review everything (segmentation, boxes + ratings, orientation; pending pseudolabels and accepted
annotations) slide by slide in one window; a / Accept makes a slide's pending annotations training data:
    python training/review_dataset.py          # 1-6 pick what to edit (SC, Epidermis, Gland, Follicle, ROI, Rate),
                                               # o turns the orientation inset, g slide list, a accept, ? all keys
The single-task tools still work:
    python training/semseg/add_segmentations.py --source runs/pseudo/r1/seg/src --preds runs/pseudo/r1/seg
    python training/annotate_qc_boxes.py --pred-source runs/pseudo/r1/qc/src --pending datasets/annotations/qc/pending_pseudo

## Segmentation
    python training/semseg/add_segmentations.py               # draw / correct polygons of the registry's seg images
    python training/semseg/add_segmentations.py --add <imgs> --um-per-px 0.645   # register new images first
    python training/semseg/train_semseg.py train --name v9
    python training/semseg/show_train_samples.py              # montage of augmented training crops

## ROI & follicle boxes, section ratings
    python training/annotate_qc_boxes.py   (g / "Images v" = searchable image list; r = rate mode: hover a section + 1/2/3, 0 clears, drag dividers)
        -> datasets/annotations/qc/{boxes.csv, sections.csv} and rebuilds datasets/derived/{yolo_det,yolo_follicle} on quit
        --all also lists the non-qc images in datasets/images (boxing one registers it for qc)
    python training/annotate_qc_boxes.py --prepare-only           # rebuild yolo_det + yolo_follicle without annotating
    python training/annotate_qc_boxes.py --pred-source <slides> --um-per-px 0.2577 --preds <roi detections.csv>,<follicle detections.csv>
        pseudolabels: review train_det.py predict boxes on new slides (>= --min-conf 0.25); a / Accept copies the slide
        into datasets/images, registers it with its um/px and adds its boxes and ratings; unaccepted edits wait in
        datasets/annotations/qc/pending/
        yolo_follicle = 1024 px follicle tiles of each slide resampled to 2.5 um/px (--follicle-um-per-px), same val
        slides as yolo_det, plus fold<k>.yaml for 5-fold CV by slide. Images without um/px in the registry
        (downscaled .jpg = original um/px x original long side / jpg long side) are skipped with a warning.

    python training/detection/train_det.py train --target roi --name r4
    python training/detection/train_det.py train --target follicle --name f5   # stamps the tile um/px into the weights
    python training/detection/train_det.py predict --target roi --source <slides>
    python training/detection/train_det.py predict --target follicle --weights <best.pt> --source <slides> --um-per-px 0.2577

    python training/quality/train_qual.py train --name cv3     # 5-fold CV by slide + final model (cv_summary.json, oof_predictions.csv, final/best.pt)
    python training/quality/train_qual.py predict --weights runs/qual/cv3/final/best.pt --rois datasets/annotations/qc/boxes.csv
        --rois also takes sections.csv or a train_det.py detections.csv (--source = the images it refers to, --min-conf);
        without --rois, ROIs are detected with --roi-weights and saved to <out>/detections.csv

## QC pipeline (ROI + follicle detectors + quality model)
    python training/qc_pipeline/qc_pipeline.py train --name p4
        --only roi|follicle|qual trains one part; --roi-weights / --follicle-weights <best.pt> / --qual-run <run dir> reuse models
    python training/qc_pipeline/qc_pipeline.py eval --run runs/qc_pipeline/p4
        val slides: ROI + follicle mAP and IoU matching, follicle mask areas (ROI area wrongly removed / kept by
        follicle masking vs the annotated boxes), quality on annotated (oracle) and detected (e2e) sections,
        each slide scored by its out-of-fold CV model -> <run>/eval/metrics.json, section_eval.csv, *_matches.csv,
        follicle_areas.csv, overlays/
    python training/qc_pipeline/qc_pipeline.py cv --name fcv1   # follicle detector: train + eval each fold<k>.yaml
        -> runs/qc_pipeline/fcv1/cv_metrics.json (per fold + pooled out-of-fold); rerun resumes, --folds 0,1 runs a subset.
        Use this, not the single val split, to compare follicle training changes.
    python training/qc_pipeline/qc_pipeline.py predict --run runs/qc_pipeline/p4 --source <slides>
    python training/qc_pipeline/qc_pipeline.py --set roi.epochs=2 --set qual.folds=2 train --name quick
