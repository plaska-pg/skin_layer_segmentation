import argparse
import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml
import numpy as np

from training import pseudolabel
from training import annotate_qc_boxes
import postprocess


class SegmentationSelectionTests(unittest.TestCase):
    def test_selected_segmentation_transfer_preserves_other_run_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            seg = root / "annotations" / "seg"
            seg.mkdir(parents=True)
            (seg / "data.yaml").write_text(yaml.safe_dump({"names": ["SC"], "reference_um_per_px": 1}))
            output = root / "runs" / "review" / "seg"
            output.mkdir(parents=True)
            config = output / "run_config.yaml"
            config.write_text(yaml.safe_dump({"resolved": {"input_files": [{"file": "other.tif", "um_per_px": 0.4}]}}))
            registry = unittest.mock.Mock()
            registry.tasks.return_value = []
            registry.um_per_px.return_value = 0.5
            args = argparse.Namespace(project=root / "runs", name="review", images=["selected.tif"],
                                      limit=None, device="cpu", weights="unused")
            with patch.object(pseudolabel, "SEG", seg), patch.object(pseudolabel, "Registry", return_value=registry), \
                    patch.object(pseudolabel, "targets", return_value=[("selected.tif", ["source.tif"]),
                                                                       ("other.tif", ["source.tif"])]), \
                    patch.object(pseudolabel, "rendition_transforms", return_value={("source.tif", "selected.tif"): "map"}), \
                    patch.object(pseudolabel, "seg_label", side_effect=lambda name: seg / f"{Path(name).stem}.txt"), \
                    patch.object(pseudolabel, "link"), \
                    patch.object(pseudolabel, "transfer_seg", return_value=["0 0 0 1 0 1 1"]) as transfer:
                pseudolabel.cmd_seg(args)
            transfer.assert_called_once_with("source.tif", "selected.tif", "map")
            self.assertEqual((output / "raw_segmentations" / "selected.txt").read_text(), "0 0 0 1 0 1 1\n")
            inputs = yaml.safe_load(config.read_text())["resolved"]["input_files"]
            self.assertEqual({row["file"] for row in inputs}, {"selected.tif", "other.tif"})

    def test_selected_generation_preserves_pending_and_other_images(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            seg = root / "annotations" / "seg"
            seg.mkdir(parents=True)
            (seg / "data.yaml").write_text(yaml.safe_dump({"names": ["SC"], "reference_um_per_px": 1}))
            output = root / "runs" / "review" / "seg"
            labels = output / "raw_segmentations"
            labels.mkdir(parents=True)
            (labels / "selected.txt").write_text("corrected\n")
            (labels / "other.txt").write_text("other\n")
            (output / "pseudolabels.csv").write_text("image,source,polygons\nother.tif,manual,1\n")
            args = argparse.Namespace(project=root / "runs", name="review", images=["selected.tif"],
                                      limit=None, device="cpu", weights="unused")
            registry = unittest.mock.Mock()
            registry.tasks.return_value = []
            registry.um_per_px.return_value = 0.5
            with patch.object(pseudolabel, "SEG", seg), patch.object(pseudolabel, "Registry", return_value=registry), \
                    patch.object(pseudolabel, "targets", return_value=[("selected.tif", ["source.tif"]),
                                                                       ("other.tif", ["source.tif"])]), \
                    patch.object(pseudolabel, "rendition_transforms", return_value={}), \
                    patch.object(pseudolabel, "seg_label", side_effect=lambda name: seg / f"{Path(name).stem}.txt"), \
                    patch.object(pseudolabel, "link"), patch.object(pseudolabel, "transfer_seg") as transfer:
                pseudolabel.cmd_seg(args)
            transfer.assert_not_called()
            self.assertEqual((labels / "selected.txt").read_text(), "corrected\n")
            self.assertEqual((labels / "other.txt").read_text(), "other\n")
            with (output / "pseudolabels.csv").open(newline="") as stream:
                self.assertEqual(list(csv.reader(stream))[1:], [["other.tif", "manual", "1"]])

    def test_selected_qc_keeps_existing_and_accepted_boxes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            qc = root / "qc"
            pending = qc / "pending_pseudo"
            pending.mkdir(parents=True)
            (qc / "sections.csv").write_text(",".join(annotate_qc_boxes.SECTIONS_HEADER) + "\n")
            box = ["roi", 0, 0, 10, 0, 10, 10, 0, 10]
            annotate_qc_boxes.write_annotations(pending / "boxes.csv", {"pending.tif": [box], "other.tif": [box]})
            registry = unittest.mock.Mock()
            registry.has_qc.side_effect = lambda name: name == "accepted.tif"
            args = argparse.Namespace(project=root / "runs", name="review", images=["pending.tif", "accepted.tif"],
                                      limit=None, only=None, redo=False, min_roi_conf=0.05, sections=5)
            with patch.object(pseudolabel, "QC", qc), patch.object(pseudolabel, "PENDING", pending), \
                    patch.object(pseudolabel, "Registry", return_value=registry), \
                    patch.object(pseudolabel, "targets", return_value=[("pending.tif", []), ("accepted.tif", []),
                                                                       ("other.tif", [])]), \
                    patch.object(pseudolabel, "rendition_transforms", return_value={}), \
                    patch.object(pseudolabel, "link"), patch.object(pseudolabel, "image_size") as image_size:
                pseudolabel.cmd_qc(args)
            image_size.assert_not_called()
            self.assertEqual(annotate_qc_boxes.load_csv(pending / "boxes.csv"),
                             {"pending.tif": [box], "other.tif": [box]})
            registry.save.assert_not_called()

    def test_selected_qc_generates_only_selected_boxes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            qc = root / "qc"
            pending = qc / "pending_pseudo"
            pending.mkdir(parents=True)
            (qc / "sections.csv").write_text(",".join(annotate_qc_boxes.SECTIONS_HEADER) + "\n")
            existing = ["follicle", 0, 0, 5, 0, 5, 5, 0, 5]
            annotate_qc_boxes.write_annotations(pending / "boxes.csv", {"other.tif": [existing]})
            registry = unittest.mock.Mock()
            registry.has_qc.return_value = False
            registry.um_per_px.return_value = 0.5
            args = argparse.Namespace(project=root / "runs", name="review", images=["selected.tif"],
                                      limit=None, only=None, redo=False, min_roi_conf=0.05, sections=5)
            quad = np.array([[0, 0], [10, 0], [10, 10], [0, 10]], dtype=np.float32)
            with patch.object(pseudolabel, "QC", qc), patch.object(pseudolabel, "PENDING", pending), \
                    patch.object(pseudolabel, "Registry", return_value=registry), \
                    patch.object(pseudolabel, "targets", return_value=[("selected.tif", []), ("other.tif", [])]), \
                    patch.object(pseudolabel, "rendition_transforms", return_value={}), \
                    patch.object(pseudolabel, "link"), patch.object(pseudolabel, "image_size", return_value=(12, 12)), \
                    patch.object(pseudolabel.cv2, "imread", return_value=np.zeros((12, 12, 3), np.uint8)), \
                    patch.object(postprocess, "detect_obb", return_value=[(quad, 0.9)]), \
                    patch.object(postprocess, "detect_follicles", return_value=[]), \
                    patch.object(postprocess, "score_sections", return_value=([2] * 5, [])):
                pseudolabel.cmd_qc(args)
            saved = annotate_qc_boxes.load_csv(pending / "boxes.csv")
            self.assertEqual(saved["other.tif"], [existing])
            self.assertEqual(saved["selected.tif"][0][0], "roi")
            with (pending / "sections.csv").open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 5)
            self.assertTrue(all(row["image"] == "selected.tif" and row["rating"] == "2" for row in rows))

    def test_selected_orientation_keeps_existing_suggestions(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            seg = root / "seg"
            seg.mkdir()
            (seg / "data.yaml").write_text(yaml.safe_dump({"names": {0: "SC", 1: "Epidermis"}}))
            output = root / "runs" / "review" / "rot"
            output.mkdir(parents=True)
            suggestions = output / "suggestions.csv"
            suggestions.write_text("file,rot_k,source\nselected.tif,2,manual\nother.tif,1,manual\n")
            registry = unittest.mock.Mock()
            registry.groups.return_value = {"selected.tif": ["selected.tif"], "other.tif": ["other.tif"]}
            registry.rot_k.return_value = None
            args = argparse.Namespace(project=root / "runs", name="review", images=["selected.tif"], apply=False)
            with patch.object(pseudolabel, "SEG", seg), patch.object(pseudolabel, "Registry", return_value=registry), \
                    patch.object(pseudolabel, "rendition_transforms", return_value={}), \
                    patch.object(pseudolabel.cv2, "imread") as imread:
                pseudolabel.cmd_rot(args)
            imread.assert_not_called()
            with suggestions.open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual({row["file"]: row["rot_k"] for row in rows}, {"selected.tif": "2", "other.tif": "1"})

    def test_selected_orientation_adds_only_requested_suggestion(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            seg = root / "seg"
            seg.mkdir()
            (seg / "data.yaml").write_text(yaml.safe_dump({"names": {0: "SC", 1: "Epidermis"}}))
            registry = unittest.mock.Mock()
            registry.groups.return_value = {"new.tif": ["known.tif", "new.tif"],
                                             "known.tif": ["known.tif", "new.tif"]}
            registry.rot_k.side_effect = lambda name: 1 if name == "known.tif" else None
            args = argparse.Namespace(project=root / "runs", name="review", images=["new.tif"], apply=False)
            transform = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
            with patch.object(pseudolabel, "SEG", seg), patch.object(pseudolabel, "Registry", return_value=registry), \
                    patch.object(pseudolabel, "rendition_transforms", return_value={("known.tif", "new.tif"): transform}):
                pseudolabel.cmd_rot(args)
            with (root / "runs" / "review" / "rot" / "suggestions.csv").open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([(row["file"], row["rot_k"]) for row in rows], [("new.tif", "1")])


if __name__ == "__main__":
    unittest.main()