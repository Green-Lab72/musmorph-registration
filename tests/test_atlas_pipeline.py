"""Behavioral tests for generation, provenance and failure boundaries."""
import copy
import importlib.util
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest import mock


REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("atlas_pipeline", REPO / "job_scripts/Atlas_Pipeline.py")
pipeline = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pipeline)


def geom(steps=(.024, .024, .024)):
    return {"dimension_order": ["zspace", "yspace", "xspace"], "axes": {
        axis: {"length": 40, "step_mm": steps[i], "start_mm": -1.5,
               "direction_cosines": [float(i == j) for j in range(3)],
               "units": "mm", "direction_cosines_defaulted": False}
        for i, axis in enumerate(pipeline.AXES)}}


def config(root):
    return pipeline.validate_config({"run_name": "test_run", "age": "E15.5", "run_root": str(root / "run"),
        "source_dir": str(root / "sources"), "initial_average": str(root / "average.mnc"),
        "registration_mask": str(root / "mask.mnc"), "minc_toolkit": "/opt/minc/1.9.18", "extra_path": []})


class ParserAndScheduleTests(unittest.TestCase):
    def test_newline_comments_and_whitespace(self):
        self.assertEqual(pipeline.parse_specimens(" A \n# comment\n\n B"), ["A", "B"])
        self.assertEqual(pipeline.parse_specimens("A\nB\n"), ["A", "B"])

    def test_invalid_lists(self):
        for text in ("", "A", "A\nA", "A\n../B", "A\nB.mnc", "A\nreference", "A\nB\tC", "A\n$(echo)"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                pipeline.parse_specimens(text)

    def test_config_unknown_bad_values(self):
        cfg = config(Path("/tmp/test"))
        for key, value in [("typo", 1), ("nl_stages", True), ("array_throttle", 0), ("sampling_floor_voxels", float("nan")),
                           ("age", "unknown"), ("run_root", "/tmp/has space"), ("source_dir", "/tmp/test/run/inputs")]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                pipeline.validate_config({**cfg, key:value})

    def test_json_rejects_duplicate_keys(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "config.json"
            p.write_text('{"age":"E15.5","age":"E18.5"}')
            with self.assertRaises(ValueError):
                pipeline.read_json(p)

    def test_physical_scale_does_not_shrink_with_finer_voxels(self):
        cfg = config(Path("/tmp/test"))
        for voxel in (.016, .024, .027):
            schedule = pipeline.resolve_schedule(cfg, geom((voxel,)*3), [geom((voxel,)*3)])
            self.assertEqual([x["step_mm"] for x in schedule["nonlinear"]], [.275, .205, .137])
            self.assertEqual(schedule["spatial_scale_factor"], 1)

    def test_voxel_scale_leaves_optimizer_controls_unchanged(self):
        cfg = {**config(Path("/tmp/test")), "scale_mode": "voxel_scaled"}
        for voxel in (.016, .024, .027):
            resolved = pipeline.resolve_schedule(cfg, geom((voxel,)*3), [geom((voxel,)*3)])
            self.assertAlmostEqual(resolved["nonlinear"][0]["step_mm"], .275*voxel/.024, places=5)
            self.assertEqual(resolved["nonlinear"][0]["simplex"], .685)
            self.assertEqual(resolved["nonlinear"][0]["weight"], .60)
            self.assertEqual(resolved["nonlinear"][0]["iterations"], 12)

    def test_signed_anisotropic_input_floors(self):
        cfg = config(Path("/tmp/test"))
        reference = geom((-.024, .036, .072))
        snapshot = copy.deepcopy(reference)
        resolved = pipeline.resolve_schedule(cfg, reference, [geom((.1, -.15, .2))])
        self.assertEqual(reference, snapshot)
        self.assertGreaterEqual(min(x["step_mm"] for x in resolved["lsq6"]), .2)
        self.assertGreaterEqual(min(x["step_mm"] for x in resolved["lsq12"]), .072)

    def test_legacy_baseline_reproduces_spatial_numbers(self):
        cfg = {**config(Path("/tmp/test")), "profile": "legacy_016", "nl_stages": 4}
        resolved = pipeline.resolve_schedule(cfg, geom((.016,)*3), [geom((.016,)*3)])
        self.assertEqual([x["step_mm"] for x in resolved["lsq6"]], [.077, .040, .018])
        self.assertEqual([x["step_mm"] for x in resolved["nonlinear"]], [.183, .137, .091, .046])

    def test_pair_index_complete_without_self_pairs(self):
        for n in (2, 3, 52):
            pairs = [pipeline.pair_indices(i,n) for i in range(n*(n-1))]
            self.assertEqual(set(pairs), {(i,j) for i in range(n) for j in range(n) if i != j})
            self.assertEqual(len(pairs), len(set(pairs)))

    def test_same_grid_checks_world_geometry(self):
        original = geom()
        for field, value in (("step_mm", -.024), ("start_mm", 0), ("length", 41), ("direction_cosines", [0,1,0])):
            changed = copy.deepcopy(original)
            changed["axes"]["xspace"][field] = value
            self.assertFalse(pipeline.same_grid(original,changed))

    def test_world_bounds_use_signed_spacing_and_direction_cosines(self):
        g = geom((-.1, .2, .3))
        g["axes"]["xspace"]["direction_cosines"] = [0,1,0]
        g["axes"]["yspace"]["direction_cosines"] = [-1,0,0]
        bounds = pipeline.world_bounds(g)
        self.assertAlmostEqual(bounds[0][0], -6.3)
        self.assertAlmostEqual(bounds[0][1], 1.5)
        self.assertAlmostEqual(bounds[1][0], -5.4)
        self.assertAlmostEqual(bounds[1][1], -1.5)

    def test_missing_or_fractional_mask_rejected_before_registration(self):
        cfg = config(Path("/tmp/test"))
        fake_identity = lambda path, hash_file=False: {"path":str(path),"resolved_path":str(path),"bytes":42,"mtime_ns":1}
        with mock.patch.object(pipeline,"identity",side_effect=fake_identity), mock.patch.object(pipeline,"geometry",return_value=geom()), mock.patch.object(pipeline,"capture",side_effect=["50000","13999"]):
            with self.assertRaisesRegex(ValueError,"binary"):
                pipeline.inspect_inputs(cfg,["A","B"])


class BundleTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="atlas-tests-")
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.cfg = config(self.root)
        self.config_path = self.root / "config.json"
        self.config_path.write_text(json.dumps(self.cfg))
        self.specs = self.root / "specimens.txt"
        self.specs.write_text("A\nB\nC")
        self.bundle = self.root / "bundle with spaces"
        pipeline.generate(self.config_path, self.specs, self.bundle)

    def test_generated_shell_and_no_remote_work(self):
        self.assertFalse(Path(self.cfg["run_root"]).exists())
        for path in [*self.bundle.glob("*.sbatch"), self.bundle / "submit.sh"]:
            subprocess.run(["bash", "-n", str(path)], check=True)
        worker = (self.bundle / "rigid.sbatch").read_text()
        self.assertIn('BUNDLE_DIR="$1"',worker)
        self.assertIn('${2:-0}',worker)
        self.assertNotIn('dirname',worker)
        self.assertNotIn('squeue',worker)

    def test_bundle_mutations_and_existing_outputs_rejected(self):
        with self.assertRaises(ValueError):
            pipeline.generate(self.config_path,self.specs,self.bundle)
        (self.bundle / "specimens.txt").write_text("A\nD\n")
        with self.assertRaises(ValueError):
            pipeline.load_bundle(self.bundle)

    def test_foreign_run_refused(self):
        root = Path(self.cfg["run_root"])
        root.mkdir()
        (root / "historical.mnc").write_text("preserve me")
        with self.assertRaises(ValueError):
            pipeline.ensure_run(self.cfg, "different")
        self.assertEqual((root / "historical.mnc").read_text(), "preserve me")

    def test_successful_dependencies_and_array_chunking(self):
        calls = []
        def fake(args):
            if args[0] == "scontrol":
                return "MaxArraySize = 4"
            calls.append(args)
            return str(100+len(calls))
        with mock.patch.object(pipeline,"capture",side_effect=fake):
            pipeline.submit(self.bundle,"linear")
        self.assertEqual(len(calls),9)  # six affine pairs require two arrays
        for i,args in enumerate(calls):
            dependencies = [s for s in args if s.startswith("--dependency=")]
            self.assertEqual(dependencies, [] if i == 0 else [f"--dependency=afterok:{100+i}"])
            self.assertIn("--kill-on-invalid-dep=yes", args)
        pairs = [args for args in calls if any(s.endswith("affine_pair.sbatch") for s in args)]
        self.assertEqual([args[-1] for args in pairs], ["0", "4"])
        self.assertIn("--array=0-1%12", pairs[1])
        record = pipeline.read_json(Path(self.cfg["run_root"])/"submissions/linear.json")
        self.assertEqual(record["status"],"SUBMITTED")

    def test_submission_failure_does_not_submit_dependents(self):
        calls=[]
        def fake(args):
            if args[0] == "scontrol": return "MaxArraySize = 1000"
            calls.append(args)
            if len(calls)==2: raise subprocess.CalledProcessError(1,args,stderr="fixture rejection")
            return "123"
        with mock.patch.object(pipeline,"capture",side_effect=fake), self.assertRaises(subprocess.CalledProcessError):
            pipeline.submit(self.bundle,"linear")
        self.assertEqual(len(calls),2)
        record=pipeline.read_json(Path(self.cfg["run_root"])/"submissions/linear.json")
        self.assertEqual(record["jobs"][0]["job_id"],"123")
        self.assertIn("in_flight_submission",record)

    def test_nonlinear_requires_completed_previous_checkpoint(self):
        with mock.patch.object(pipeline,"capture",return_value="MaxArraySize = 1000"), self.assertRaises(FileNotFoundError):
            pipeline.submit(self.bundle,"NL1")

    def test_retry_rejects_active_or_missing_accounting(self):
        for output in ("123|RUNNING|", "", "123|MYSTERY|", "123||"):
            with self.subTest(output=output), mock.patch.object(pipeline,"capture",return_value=output), self.assertRaises(ValueError):
                pipeline.verify_terminal_jobs(["123"])
        with mock.patch.object(pipeline,"capture",return_value="123_0|FAILED|\n123_1|COMPLETED|"):
            pipeline.verify_terminal_jobs(["123"])


class FileTests(unittest.TestCase):
    def test_xfm_all_grids_and_matrix_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            transform=root/"transform.xfm"
            linear="MNI Transform File\nTransform_Type = Linear;\nLinear_Transform =\n1 0 0 0\n0 1 0 0\n0 0 1 0;\n"
            transform.write_text(linear + 'Transform_Type = Grid_Transform;\nDisplacement_Volume = "one.mnc";\nTransform_Type = Grid_Transform;\nInvert_Flag = True;\nDisplacement_Volume = "two.mnc";\n')
            (root/"one.mnc").write_bytes(b"fixture")
            with self.assertRaises(ValueError): pipeline.xfm_files(transform)
            (root/"two.mnc").write_bytes(b"fixture")
            self.assertEqual(len(pipeline.xfm_files(transform)),3)
            transform.write_text(linear.replace("1 0 0 0", "-1 0 0 0"))
            with self.assertRaises(ValueError): pipeline.xfm_files(transform)

    def test_file_states_and_changed_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"image.mnc"
            with self.assertRaisesRegex(ValueError,"MISSING"): pipeline.identity(p)
            p.touch()
            with self.assertRaisesRegex(ValueError,"EMPTY"): pipeline.identity(p)
            p.write_bytes(b"fixture")
            record=pipeline.identity(p,True)
            p.write_bytes(b"changed")
            with self.assertRaises(ValueError): pipeline.verify_identity(record)
            broken=Path(tmp)/"broken.mnc"
            broken.symlink_to(Path(tmp)/"absent")
            with self.assertRaisesRegex(ValueError,"BROKEN_SYMLINK"): pipeline.identity(broken)


if __name__ == "__main__":
    unittest.main()
