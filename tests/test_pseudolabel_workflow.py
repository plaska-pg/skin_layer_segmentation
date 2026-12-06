import argparse
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import yaml
from PIL import Image

from training import datasets
from training import pseudolabel_workflow as workflow
from training import annotate_qc_boxes as boxes
from training import review_dataset


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.images = self.root / "workspace" / "images"
        self.seg = self.root / "workspace" / "annotations" / "seg"
        self.qc = self.root / "workspace" / "annotations" / "qc"
        self.seg.mkdir(parents=True)
        (self.seg / "data.yaml").write_text(yaml.safe_dump({"names": {0: "SC", 1: "Epidermis", 2: "gland"},
                                                            "reference_um_per_px": 0.5}))
        for name, value in (("IMAGES", self.images), ("SEG", self.seg), ("QC", self.qc),
                            ("RENDITIONS", self.root / "workspace" / "annotations" / "renditions.csv"),
                            ("MODIFIED", self.root / "workspace" / "annotations" / "modified.json")):
            patcher = patch.object(datasets, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        patcher = patch.object(workflow, "PENDING", self.qc / "pending_pseudo")
        patcher.start()
        self.addCleanup(patcher.stop)
        self.registry = datasets.Registry(self.root / "workspace" / "registry.csv")
        self.run = self.root / "runs" / "review"
        self.sources = {}

    def image(self, name, color="white"):
        path = self.root / name
        Image.new("RGB", (12, 12), color).save(path)
        return path

    def test_find_predictions_accepts_output_or_image_folder(self):
        images = self.root / "slides"
        preds = images / "predicted_slides"
        (preds / "raw_segmentations").mkdir(parents=True)
        (preds / "postprocessed_segmentations").mkdir()
        self.assertEqual(workflow.find_predictions(preds), (images, preds, ["postprocessed", "raw"]))
        self.assertEqual(workflow.find_predictions(images), (images, preds, ["postprocessed", "raw"]))
        elsewhere = self.root / "originals"
        elsewhere.mkdir()
        (preds / "run_config.yaml").write_text(yaml.safe_dump({"run": {"source": str(elsewhere)}}))
        self.assertEqual(workflow.find_predictions(preds)[0], elsewhere)
        with self.assertRaisesRegex(ValueError, "No predictions"):
            workflow.find_predictions(elsewhere)

    def test_match_or_stage_reuses_registered_copy(self):
        original = self.image("slide.png")
        self.assertEqual(workflow.match_or_stage(self.registry, original, 0.5, self.sources), ("slide.png", True))
        renamed = self.root / "renamed.png"
        renamed.write_bytes(original.read_bytes())
        self.assertEqual(workflow.match_or_stage(self.registry, renamed, 0.5, self.sources), ("slide.png", False))
        other = self.root / "other"
        other.mkdir()
        Image.new("RGB", (12, 12), "black").save(other / "slide.png")
        with self.assertRaisesRegex(ValueError, "different image"):
            workflow.match_or_stage(self.registry, other / "slide.png", 0.5, self.sources)

    def test_seg_modified_follows_pending_then_accepted_label(self):
        workflow.stage_image(self.registry, self.image("slide.png"), 0.5, self.sources)
        self.assertIsNone(workflow.seg_modified(self.registry, self.run, "slide.png"))
        pending = workflow.ensure_run(self.run) / "slide.txt"
        pending.write_text("0 0 0 1 0 1 1\n")
        self.assertEqual(workflow.seg_label_path(self.registry, self.run, "slide.png"), pending)
        self.assertIsNotNone(workflow.seg_modified(self.registry, self.run, "slide.png"))
        (self.seg / "slide.txt").write_text("0 0 0 1 0 1 1\n")
        self.registry.register("slide.png", ["seg"])
        self.assertEqual(workflow.seg_label_path(self.registry, self.run, "slide.png"), self.seg / "slide.txt")

    def test_delete_image_removes_only_that_image(self):
        keep, gone = self.image("keep.png"), self.image("gone.png", "black")
        for image in (keep, gone):
            workflow.stage_image(self.registry, image, 0.5, self.sources)
        write_sources = dict(self.sources)
        labels = workflow.ensure_run(self.run)
        for stem in ("keep", "gone"):
            (self.seg / f"{stem}.txt").write_text("0 0 0 1 0 1 1\n")
            (labels / f"{stem}.txt").write_text("0 0 0 1 0 1 1\n")
        self.registry.register("gone.png", ["seg", "qc"])
        self.registry.register("keep.png", ["seg", "qc"])
        box = ["roi", 0, 0, 5, 0, 5, 5, 0, 5]
        for folder in (self.qc, workflow.PENDING):
            boxes.write_annotations(folder / "boxes.csv", {"keep.png": [box], "gone.png": [box]})
        (self.run / "rot").mkdir(parents=True)
        (self.run / "rot" / "suggestions.csv").write_text("file,rot_k,source\nkeep.png,1,x\ngone.png,2,x\n")
        datasets.RENDITIONS.write_text("a,b\ngone.png,keep.png\n", encoding="utf-8")
        workflow.write_sources(self.run, write_sources)
        datasets.mark_modified("gone.png")
        datasets.mark_modified("keep.png")

        planned, _ = workflow.delete_image(self.registry, self.run, "gone.png", dry_run=True)
        self.assertTrue((self.images / "gone.png").exists())
        self.assertIn("gone.png", self.registry.rows)
        actions, qc_changed = workflow.delete_image(self.registry, self.run, "gone.png")
        self.assertEqual(actions, planned)
        self.assertTrue(qc_changed)
        self.assertFalse((self.images / "gone.png").exists())
        self.assertNotIn("gone.png", datasets.Registry(self.registry.path).rows)
        self.assertFalse((self.seg / "gone.txt").exists())
        self.assertFalse((labels / "gone.txt").exists())
        for folder in (self.qc, workflow.PENDING):
            self.assertEqual(list(boxes.load_csv(folder / "boxes.csv")), ["keep.png"])
        self.assertIn("keep.png", (self.run / "rot" / "suggestions.csv").read_text())
        self.assertNotIn("gone.png", (self.run / "rot" / "suggestions.csv").read_text())
        self.assertNotIn("gone.png", datasets.RENDITIONS.read_text(encoding="utf-8"))
        self.assertNotIn("gone.png", workflow.read_sources(self.run))
        self.assertEqual(list(datasets.modified_times()), ["keep.png"])
        self.assertTrue((self.images / "keep.png").exists() and (self.seg / "keep.txt").exists()
                        and (labels / "keep.txt").exists())
        self.assertEqual(self.registry.check(), [])

    def prepare_args(self):
        return boxes.build_parser().parse_args([
            "--prepare-only", "--csv", str(self.qc / "boxes.csv"), "--exclude", str(self.qc / "excluded.txt"),
            "--dataset", str(self.root / "derived" / "yolo_det"),
            "--follicle-dataset", str(self.root / "derived" / "yolo_follicle")])

    def test_qc_fingerprint_tracks_boxes_not_ratings(self):
        box = ["roi", 0, 0, 5, 0, 5, 5, 0, 5]
        boxes.write_annotations(self.qc / "boxes.csv", {"slide.png": [box]})
        args = self.prepare_args()
        with patch.object(boxes, "Registry", return_value=self.registry):
            first = boxes.source_fingerprint(args)
            (self.qc / "sections.csv").write_text("ratings changed")
            self.assertEqual(boxes.source_fingerprint(args), first)
            self.assertFalse(boxes.datasets_current(args))
            boxes.fingerprint_path(args).parent.mkdir(parents=True)
            boxes.fingerprint_path(args).write_text(first)
            self.assertTrue(boxes.datasets_current(args))
            boxes.write_annotations(self.qc / "boxes.csv", {"slide.png": [box, ["follicle", 1, 1, 2, 1, 2, 2, 1, 2]]})
            self.assertNotEqual(boxes.source_fingerprint(args), first)
            self.assertFalse(boxes.datasets_current(args))

    def test_accept_rebuilds_qc_datasets_once_per_change(self):
        boxes.write_annotations(self.qc / "boxes.csv", {"slide.png": [["roi", 0, 0, 5, 0, 5, 5, 0, 5]]})
        hub = object.__new__(review_dataset.Hub)
        hub.prepare_args = self.prepare_args()
        hub.rebuild, hub.rebuild_out, hub.rebuild_fp, hub.rebuild_again = None, None, None, False
        hub.toast, hub.dirty = ("", 0.0), False
        process = Mock()
        process.poll.return_value = None
        with patch.object(boxes, "Registry", return_value=self.registry), \
                patch.object(review_dataset, "REBUILD_LOG", self.root / "qc_prepare.log"), \
                patch.object(review_dataset.subprocess, "Popen", return_value=process) as popen:
            hub.rebuild_qc()
            self.assertEqual(popen.call_count, 1)
            self.assertIn("--prepare-only", popen.call_args.args[0])
            hub.rebuild_qc()
            self.assertEqual(popen.call_count, 1)
            self.assertTrue(hub.rebuild_again)
            process.poll.return_value, process.returncode = 0, 0
            hub.check_rebuild()
            self.assertIsNone(hub.rebuild)
            self.assertEqual(popen.call_count, 1)
            boxes.write_annotations(self.qc / "boxes.csv", {})
            hub.rebuild_qc()
            self.assertEqual(popen.call_count, 2)
            hub.rebuild_out.close()

    def test_stage_copies_without_accepting_or_changing_source(self):
        original = self.image("slide.png")
        contents = original.read_bytes()
        destination = workflow.stage_image(self.registry, original, 0.5, self.sources)
        self.assertEqual(original.read_bytes(), contents)
        self.assertEqual(destination.read_bytes(), contents)
        self.assertEqual(self.registry.tasks(original.name), set())
        self.assertEqual(self.sources[original.name]["image"], str(original.resolve()))
        with self.assertRaises(ValueError):
            workflow.stage_image(self.registry, original, 0.5, self.sources)
        duplicate = self.root / "duplicate.png"
        duplicate.write_bytes(contents)
        with self.assertRaisesRegex(ValueError, "identical"):
            workflow.stage_image(self.registry, duplicate, 0.5, self.sources)

    def test_import_maps_classes_and_preserves_existing_pending(self):
        original = self.image("slide.png")
        workflow.stage_image(self.registry, original, 0.5, self.sources)
        predictions = self.root / "predictions"
        (predictions / "raw_segmentations").mkdir(parents=True)
        (predictions / "run_config.yaml").write_text(yaml.safe_dump({"run": {"model_class_names": ["Epidermis", "SC"]}}))
        source = predictions / "raw_segmentations" / "slide.txt"
        source.write_text("0 0 0 1 0 1 1\n")
        workflow.import_segmentations(self.registry, self.run, predictions, "raw", [original.name], self.sources)
        destination = self.run / "seg" / "raw_segmentations" / "slide.txt"
        self.assertEqual(destination.read_text(), "1 0 0 1 0 1 1\n")
        destination.write_text("corrected\n")
        workflow.import_segmentations(self.registry, self.run, predictions, "raw", [original.name], self.sources)
        self.assertEqual(destination.read_text(), "corrected\n")
        self.assertEqual(source.read_text(), "0 0 0 1 0 1 1\n")

    def test_import_boxes_preserves_other_and_existing_boxes(self):
        first = self.image("first.png")
        second = self.image("second.png", "black")
        for image in (first, second):
            workflow.stage_image(self.registry, image, 0.5, self.sources)
        pending = workflow.PENDING / "boxes.csv"
        old_box = ["roi", 0, 0, 5, 0, 5, 5, 0, 5]
        boxes.write_annotations(pending, {first.name: [old_box]})
        detections = self.root / "detections.csv"
        detections.write_text("image,class,conf,x1,y1,x2,y2,x3,y3,x4,y4\n"
                              "first.png,roi,0.9,1,1,6,1,6,6,1,6\n"
                              "second.png,follicle,0.9,1,1,4,1,4,4,1,4\n")
        workflow.import_boxes(self.registry, [detections], [first.name, second.name], self.sources)
        saved = boxes.load_csv(pending)
        self.assertEqual(saved[first.name], [old_box])
        self.assertEqual(saved[second.name][0][0], "follicle")
        self.assertFalse(self.registry.has_qc(second.name))

    def test_review_and_accept_in_initially_unlabelled_dataset(self):
        original = self.image("slide.png")
        workflow.stage_image(self.registry, original, 0.5, self.sources)
        labels = workflow.ensure_run(self.run)
        pending = labels / "slide.txt"
        pending.write_text("0 0 0 1 0 1 1\n")
        args = argparse.Namespace(pseudo=str(self.run), split=None, start=None, win="1400x800", confirm_accept=False)
        with patch.object(review_dataset, "Registry", return_value=self.registry), \
                patch.object(datasets, "Registry", return_value=self.registry), \
                patch.object(boxes, "Registry", return_value=self.registry), \
                patch.object(review_dataset, "IMAGES", self.images), patch.object(review_dataset, "SEG", self.seg), \
                patch.object(review_dataset, "QC", self.qc), patch.object(review_dataset, "PENDING", workflow.PENDING), \
                patch.object(review_dataset, "REBUILD_LOG", self.root / "qc_prepare.log"), \
                patch.object(review_dataset.subprocess, "Popen") as popen:
            hub = review_dataset.Hub(args)
            hub.prepare_args = self.prepare_args()
            hub.load()
            self.assertIn(str(pending.resolve()), hub.accept_summary())
            hub.confirm_accept = True
            with patch("tkinter.Tk"), patch("tkinter.messagebox.askyesno", return_value=False):
                hub.accept()
            self.assertTrue(pending.exists())
            self.assertFalse(self.registry.has_seg(original.name))
            hub.confirm_accept = False
            hub.accept()
            self.assertEqual(self.registry.check(), [])
            popen.assert_called_once()  # no record of a previous build, so the first Accept rebuilds
            hub.rebuild_out.close()
        self.assertTrue(self.registry.has_seg(original.name))
        self.assertEqual((self.seg / "slide.txt").read_text(), "0 0 0 1 0 1 1\n")
        self.assertFalse(pending.exists())
        self.assertTrue(original.exists())

    def test_reviewer_delete_slide_removes_it_and_saving_keeps_it_gone(self):
        for name, color in (("keep.png", "white"), ("gone.png", "black")):
            workflow.stage_image(self.registry, self.image(name, color), 0.5, self.sources)
        labels = workflow.ensure_run(self.run)
        for stem in ("keep", "gone"):
            (labels / f"{stem}.txt").write_text("0 0 0 1 0 1 1\n")
        box = ["roi", 0, 0, 5, 0, 5, 5, 0, 5]
        boxes.write_annotations(workflow.PENDING / "boxes.csv", {"keep.png": [box], "gone.png": [list(box)]})
        args = argparse.Namespace(pseudo=str(self.run), split=None, start="gone.png", win="1400x800",
                                  confirm_accept=False)
        with patch.object(review_dataset, "Registry", return_value=self.registry), \
                patch.object(datasets, "Registry", return_value=self.registry), \
                patch.object(boxes, "Registry", return_value=self.registry), \
                patch.object(review_dataset, "IMAGES", self.images), patch.object(review_dataset, "SEG", self.seg), \
                patch.object(review_dataset, "QC", self.qc), patch.object(review_dataset, "PENDING", workflow.PENDING), \
                patch.object(review_dataset, "REBUILD_LOG", self.root / "qc_prepare.log"), \
                patch.object(review_dataset.subprocess, "Popen"):
            hub = review_dataset.Hub(args)
            hub.prepare_args = self.prepare_args()
            hub.load()
            self.assertEqual(hub.items[hub.i].name, "gone.png")
            hub.delete_slide(confirm=False)
            self.assertEqual([p.name for p in hub.items], ["keep.png"])
            self.assertEqual(hub.items[hub.i].name, "keep.png")
            hub.save()
            if hub.rebuild_out:
                hub.rebuild_out.close()
        self.assertFalse((self.images / "gone.png").exists())
        self.assertNotIn("gone.png", self.registry.rows)
        self.assertFalse((labels / "gone.txt").exists())
        self.assertEqual(list(boxes.load_csv(workflow.PENDING / "boxes.csv")), ["keep.png"])
        self.assertTrue((self.images / "keep.png").exists() and (labels / "keep.txt").exists())
        self.assertEqual(self.registry.check(), [])

    def test_reviewer_records_last_modified_only_for_edited_slides(self):
        for name, color in (("one.png", "white"), ("two.png", "black")):
            workflow.stage_image(self.registry, self.image(name, color), 0.5, self.sources)
        args = argparse.Namespace(pseudo=str(self.run), split=None, start="one.png", win="1400x800",
                                  confirm_accept=False)
        workflow.ensure_run(self.run)
        with patch.object(review_dataset, "Registry", return_value=self.registry), \
                patch.object(datasets, "Registry", return_value=self.registry), \
                patch.object(boxes, "Registry", return_value=self.registry), \
                patch.object(review_dataset, "IMAGES", self.images), patch.object(review_dataset, "SEG", self.seg), \
                patch.object(review_dataset, "QC", self.qc), patch.object(review_dataset, "PENDING", workflow.PENDING):
            hub = review_dataset.Hub(args)
            hub.load()
            hub.save()
            self.assertEqual(datasets.modified_times(), {})
            hub.act("rot")
            hub.save()
            first = datasets.modified_times()
            self.assertEqual(list(first), ["one.png"])
            hub.save()
            self.assertEqual(datasets.modified_times(), first)
            hub.go(1)
            hub.save()
            self.assertEqual(list(datasets.modified_times()), ["one.png"])
            shown = workflow.seg_modified(self.registry, self.run, "one.png", datasets.modified_times())
            self.assertEqual(shown.isoformat(timespec="seconds"), first["one.png"])

    def test_rebuild_reuses_cached_slides_and_prunes_removed_ones(self):
        for name, color in (("a.png", "white"), ("b.png", (200, 120, 160))):
            workflow.stage_image(self.registry, self.image(name, color), 0.5, self.sources)
            self.registry.register(name, ["qc"])
        roi, follicle = ["roi", 1, 1, 10, 1, 10, 10, 1, 10], ["follicle", 2, 2, 8, 2, 8, 8, 2, 8]
        boxes.write_annotations(self.qc / "boxes.csv", {"a.png": [roi], "b.png": [follicle]})
        args = self.prepare_args()
        derived = self.root / "derived"

        def outputs():
            return {str(p.relative_to(derived)): p.read_bytes() for p in derived.rglob("*")
                    if p.is_file() and "cache" not in p.parts and p.name != "sources.sha256"}

        with patch.object(boxes, "Registry", return_value=self.registry):
            boxes.prepare_dataset(args)
            first = outputs()
            self.assertEqual(len(list((derived / "cache").iterdir())), 2)
            with patch.object(boxes.cv2, "imread", side_effect=AssertionError("slide decoded again")):
                boxes.prepare_dataset(args)
                self.assertEqual(outputs(), first)
                boxes.write_annotations(self.qc / "boxes.csv", {"a.png": [roi]})
                boxes.prepare_dataset(args)
            self.assertEqual(len(list((derived / "cache").iterdir())), 1)
            self.assertTrue(boxes.datasets_current(args))

    def test_box_edit_helpers_find_and_move_boxes(self):
        annotator = object.__new__(boxes.Annotator)
        roi = ["roi", 10, 10, 30, 10, 30, 30, 10, 30]
        follicle = ["follicle", 50, 50, 60, 50, 60, 60, 50, 60]
        annotator.cur = lambda: [roi, follicle]
        annotator.classes = ["roi", "follicle"]
        annotator.cls = 0
        roi = annotator.cur()[0]
        self.assertIs(annotator.box_under_cursor(20, 20), roi)
        hist = []
        annotator.hist = lambda: hist
        annotator.move_drag = (roi, 20, 20, roi[1:9].copy())
        roi[1:9] = [15, 15, 35, 15, 35, 35, 15, 35]
        annotator.end_move()
        self.assertEqual(hist, [("move", roi, [10, 10, 30, 10, 30, 30, 10, 30])])


if __name__ == "__main__":
    unittest.main()