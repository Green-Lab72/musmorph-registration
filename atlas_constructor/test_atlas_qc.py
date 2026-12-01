#!/usr/bin/env python3
"""Pure-Python QC safety tests; these DO NOT validate native MINC computation.

Run: python3 -m unittest -v test_atlas_qc.py
"""

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import atlas_qc as qc


IDENTITY = """MNI Transform File
Transform_Type = Linear;
Linear_Transform =
 1 0 0 0
 0 1 0 0
 0 0 1 0;
"""


class TransformTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)

    def write(self, name, text):
        path = self.directory / name
        path.write_text(text, encoding="utf-8")
        return path

    def test_affine_determinant_and_inverse_flag(self):
        affine = IDENTITY.replace("1 0 0 0", "2 0 0 0")
        path = self.write("scale.xfm", affine)
        self.assertEqual(qc.affine_determinant(path), 2.0)
        path.write_text(affine + "Invert_Flag = True;\n", encoding="utf-8")
        self.assertEqual(qc.affine_determinant(path), 0.5)

    def test_reflection_and_nonfinite_matrix_are_rejected(self):
        for replacement in ("-1", "nan", "inf", "0"):
            with self.subTest(replacement=replacement):
                path = self.write("bad.xfm", IDENTITY.replace("1 0 0 0", replacement + " 0 0 0"))
                with self.assertRaises(ValueError):
                    qc.affine_determinant(path)

    def test_single_relative_grid_records_inversion(self):
        grid = self.write("grid data.mnc", "placeholder: native MINC not tested")
        xfm = self.write("mouse.1_nl_1.xfm", IDENTITY + '''
Transform_Type = Grid_Transform;
Invert_Flag = True;
Displacement_Volume = "grid data.mnc";
''')
        found, inverted, linear = qc.stored_grid(xfm)
        self.assertEqual(found, grid.resolve())
        self.assertTrue(inverted)
        self.assertEqual(linear, [1.0])

    def test_multiple_grids_rejected_instead_of_first_selected(self):
        self.write("grid.mnc", "placeholder")
        block = 'Transform_Type = Grid_Transform;\nDisplacement_Volume = "grid.mnc";\n'
        with self.assertRaisesRegex(ValueError, "exactly one Grid_Transform"):
            qc.stored_grid(self.write("two.xfm", IDENTITY + block + block))

    def test_missing_grid_and_invalid_inversion_are_rejected(self):
        text = 'Transform_Type = Grid_Transform;\nDisplacement_Volume = "missing.mnc";\n'
        with self.assertRaises(ValueError):
            qc.stored_grid(self.write("missing.xfm", text))
        with self.assertRaises(ValueError):
            qc.transform_blocks(self.write("bad_flag.xfm", IDENTITY + "Invert_Flag = Maybe;\n"))


class ClassificationTests(unittest.TestCase):
    def setUp(self):
        self.whole = {"fold_count": 0, "fold_percent": 0, "J_min": 0.2,
                      "low_percent": 1.0, "high_percent": 0.5, "boundary_excluded_count": 0}
        self.eroded = dict(self.whole)
        self.config = {"min_fail": 0.01, "min_warn": 0.05, "low_pct_warn": 5, "high_pct_warn": 2}

    def classify(self):
        return qc.classify(self.whole, self.eroded, self.config)

    def test_clean_pass(self):
        self.assertEqual(self.classify(), ("PASS", []))

    def test_any_whole_fold_warns_even_tiny_percentage(self):
        self.whole.update(fold_count=1, fold_percent=0.00000001, J_min=-0.0001)
        status, reasons = self.classify()
        self.assertEqual(status, "WARN")
        self.assertIn("nonpositive_J_in_whole_mask", reasons)

    def test_eroded_fold_and_near_singular_fail(self):
        self.eroded.update(fold_count=1, J_min=-0.01)
        self.assertEqual(self.classify()[0], "FAIL")
        self.eroded.update(fold_count=0, J_min=0.01)
        self.assertEqual(self.classify()[0], "FAIL")

    def test_extremes_and_unsupported_boundary_warn(self):
        for updates in ({"low_percent": 6}, {"high_percent": 3},
                        {"J_min": 0.02}, {"boundary_excluded_count": 1}):
            with self.subTest(updates=updates):
                original = dict(self.eroded)
                self.eroded.update(updates)
                self.assertEqual(self.classify()[0], "WARN")
                self.eroded = original


class GateTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.project = Path(self.temporary.name)
        self.config = {"project_path": str(self.project), "run_id": "test_run", "profile": "conservative",
                       "specimens": ["mouse.1", "mouse.2"], "qc": {}}
        self.marker = self.project / "Quality/Summary/NL1.passed"
        self.quality = self.project / "Quality/Jacobian"
        self.quality.mkdir(parents=True)
        self.files = []
        for spec in self.config["specimens"]:
            source = self.project / (spec + ".xfm")
            source.write_text(IDENTITY, encoding="utf-8")
            self.files.append(source)
            record = dict.fromkeys(qc.FIELDS, 0)
            record.update(schema=qc.SCHEMA, run_id="test_run", profile="conservative", specimen=spec,
                          stage=1, config_sha256="hash", status="PASS", reasons=[], grid_inverted=False,
                          affine_determinant=1, whole_count=100, eroded_count=80,
                          input_fingerprints=[qc.fingerprint(source, digest=True)])
            (self.quality / f"{spec}_NL1.json").write_text(json.dumps(record), encoding="utf-8")

    def gate(self):
        with contextlib.redirect_stdout(io.StringIO()):
            qc.cohort_gate(self.config, "hash", 1)

    def mutate_record(self, spec, **changes):
        path = self.quality / f"{spec}_NL1.json"
        record = json.loads(path.read_text(encoding="utf-8"))
        record.update(changes)
        path.write_text(json.dumps(record), encoding="utf-8")

    def test_dotted_ids_pass_and_remain_distinct(self):
        self.gate()
        self.assertTrue(self.marker.is_file())
        summary = (self.marker.parent / "NL1_cohort_summary.tsv").read_text(encoding="utf-8")
        self.assertIn("mouse.1", summary)
        self.assertIn("mouse.2", summary)

    def test_warn_fail_error_remove_stale_pass_marker(self):
        for status in ("WARN", "FAIL", "ERROR"):
            with self.subTest(status=status):
                self.mutate_record("mouse.2", status="PASS", reasons=[])
                self.gate()
                self.mutate_record("mouse.2", status=status, reasons=["test condition"])
                with self.assertRaisesRegex(RuntimeError, "blocked before averaging"):
                    self.gate()
                self.assertFalse(self.marker.exists())

    def test_missing_row_blocks_gate(self):
        (self.quality / "mouse.2_NL1.json").unlink()
        with self.assertRaises(RuntimeError):
            self.gate()
        self.assertFalse(self.marker.exists())

    def test_stale_input_blocks_gate(self):
        self.files[1].write_text(IDENTITY + "% changed\n", encoding="utf-8")
        with self.assertRaisesRegex(RuntimeError, "inputs changed"):
            self.gate()
        self.assertFalse(self.marker.exists())

    def test_changed_configuration_and_nan_record_block_gate(self):
        self.mutate_record("mouse.2", config_sha256="stale")
        with self.assertRaises(RuntimeError):
            self.gate()
        self.mutate_record("mouse.2", config_sha256="hash", whole_J_min=float("nan"))
        with self.assertRaisesRegex(RuntimeError, "Nonfinite"):
            self.gate()


if __name__ == "__main__":
    unittest.main()
