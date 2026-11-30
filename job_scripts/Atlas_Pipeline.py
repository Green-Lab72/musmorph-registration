#!/usr/bin/env python3
"""Generate and run checkpointed MINC population-atlas jobs. Python >= 3.9.

No registration or submission occurs during `generate`. The generated bundle
contains this exact program; `preflight` reads the actual cluster MINC headers.
See docs/atlas_pipeline.md for the numerical policy and execution boundaries.
"""
from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import fcntl
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import uuid


AXES = ("xspace", "yspace", "zspace")
ID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*\Z")
DEFAULTS = {
    "schema_version": 1,
    "profile": "conservative_v2_intermediate",
    "scale_mode": "physical_mm",
    "sampling_floor_voxels": 1.0,
    "nl_stages": 3,
    "hash_inputs": False,
    "array_throttle": 12,
    "account": "mmarazita",
    "memory_mb": 30000,
    "linear_time": "24:00:00",
    "nonlinear_time": "36:00:00",
    "minc_toolkit": "/ihome/rgreen/mdj72/minc-toolkit_v2/opt/minc/1.9.18",
    "extra_path": ["/ix1/rgreen/mdj72/miniconda3/envs/mdj_env/bin"],
}
REQUIRED = {"run_name", "age", "run_root", "source_dir", "initial_average", "registration_mask"}


def fail(message):
    raise ValueError(message)


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def json_text(value):
    return json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"


def write_json(path, value):
    path = Path(path)
    tmp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    tmp.write_text(json_text(value), encoding="utf-8")
    os.replace(tmp, path)


def read_json(path):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                fail(f"Duplicate JSON key: {key}")
            result[key] = value
        return result
    return json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=pairs,
                      parse_constant=lambda x: fail(f"Nonfinite JSON number: {x}"))


def absolute_path(value, field):
    if not isinstance(value, str) or any(ord(c) < 32 for c in value) or not Path(value).is_absolute():
        fail(f"{field} must be an absolute path without control characters")
    if ".." in Path(value).parts:
        fail(f"{field} must not contain '..'")
    return str(Path(value))


def validate_config(raw):
    if not isinstance(raw, dict):
        fail("Configuration must be a JSON object")
    unknown = set(raw) - REQUIRED - set(DEFAULTS)
    missing = REQUIRED - set(raw)
    if unknown or missing:
        fail(f"Configuration keys: missing={sorted(missing)}, unknown={sorted(unknown)}")
    cfg = {**DEFAULTS, **raw}
    if type(cfg["schema_version"]) is not int or cfg["schema_version"] != 1:
        fail("Only schema_version 1 is supported")
    for key in ("run_name", "account"):
        if not isinstance(cfg[key], str) or not ID_PATTERN.fullmatch(cfg[key]):
            fail(f"Invalid {key}")
    if cfg["age"] not in ("E15.5", "E18.5"):
        fail("Declare age as E15.5 or E18.5; run each age separately")
    for key in ("run_root", "source_dir", "initial_average", "registration_mask", "minc_toolkit"):
        cfg[key] = absolute_path(cfg[key], key)
    # The installed xfmavg Perl utility itself invokes shell commands on paths.
    if not re.fullmatch(r"/[A-Za-z0-9_./-]+", cfg["run_root"]):
        fail("run_root must contain only letters, digits, /, _, ., - (xfmavg compatibility)")
    if Path(cfg["run_root"]) == Path("/"):
        fail("run_root cannot be /")
    for key in ("source_dir", "initial_average", "registration_mask"):
        if Path(cfg["run_root"]) in (Path(cfg[key]), *Path(cfg[key]).parents):
            fail(f"{key} must be outside the new run_root")
    if cfg["profile"] not in ("legacy_016", "conservative_v2_intermediate"):
        fail("Unknown profile")
    if cfg["scale_mode"] not in ("physical_mm", "voxel_scaled"):
        fail("scale_mode must be physical_mm or voxel_scaled")
    for key, low, high in (("nl_stages", 0, 4), ("array_throttle", 1, 200), ("memory_mb", 1000, 1000000)):
        if type(cfg[key]) is not int or not low <= cfg[key] <= high:
            fail(f"{key} must be an integer between {low} and {high}")
    floor = cfg["sampling_floor_voxels"]
    if isinstance(floor, bool) or not isinstance(floor, (int, float)) or not math.isfinite(floor) or floor < 1:
        fail("sampling_floor_voxels must be finite and >= 1")
    if type(cfg["hash_inputs"]) is not bool:
        fail("hash_inputs must be true or false")
    for key in ("linear_time", "nonlinear_time"):
        if not isinstance(cfg[key], str) or not re.fullmatch(r"(?:\d+-)?\d+:\d{2}:\d{2}", cfg[key]):
            fail(f"Invalid Slurm duration: {key}")
    if not isinstance(cfg["extra_path"], list):
        fail("extra_path must be a list of absolute directories")
    cfg["extra_path"] = [absolute_path(p, "extra_path entry") for p in cfg["extra_path"]]
    return cfg


def parse_specimens(text):
    specs = [line.strip() for line in text.splitlines() if line.strip() and not line.lstrip().startswith("#")]
    if len(specs) < 2:
        fail("Population atlas construction requires at least two distinct specimens")
    if len(specs) != len(set(specs)):
        fail("Duplicate specimen IDs")
    for spec in specs:
        if not ID_PATTERN.fullmatch(spec) or spec.endswith(".mnc") or spec in ("LM_average", "LM_average_mask", "reference", "mask"):
            fail(f"Invalid specimen ID {spec!r}; use a basename without .mnc")
    return specs


def identity(path, hash_file=False):
    p = Path(path)
    if p.is_symlink() and not p.exists():
        fail(f"BROKEN_SYMLINK: {p}")
    if not p.is_file():
        fail(f"MISSING or not a regular file: {p}")
    stat = p.stat()
    if stat.st_size == 0:
        fail(f"EMPTY: {p}")
    info = {"path": str(p), "resolved_path": str(p.resolve()), "bytes": stat.st_size,
            "mtime_ns": stat.st_mtime_ns}
    if hash_file:
        info["sha256"] = digest(p)
    return info


def verify_identity(info):
    if identity(info["path"], "sha256" in info) != info:
        fail(f"File changed since recorded: {info['path']}")


def capture(command):
    proc = subprocess.run([str(x) for x in command], check=True, text=True, capture_output=True)
    return proc.stdout.strip()


def geometry(path):
    """Read MINC world geometry; preserve signed steps, starts and array order."""
    p = str(path)
    dims = capture(["mincinfo", "-vardims", "image", p]).split()
    if len(dims) != 3 or set(dims) != set(AXES):
        fail(f"Expected a scalar 3-D MINC image, got {dims}: {p}")
    result = {"dimension_order": dims, "axes": {}}
    for index, axis in enumerate(AXES):
        attrs = capture(["mincinfo", "-varatts", axis, p]).split()
        def attr(name):
            return capture(["mincinfo", "-attvalue", axis + ":" + name, p])
        if not {"step", "start", "units"}.issubset(attrs):
            fail(f"Missing step/start/units for {axis}: {p}")
        if attr("units").strip().strip('"') != "mm":
            fail(f"Expected millimetres for {axis}: {p}")
        if "spacing" in attrs and attr("spacing") != "regular__":
            fail(f"Irregular voxel spacing is unsupported: {p}")
        default = [float(i == index) for i in range(3)]
        cos = [float(x) for x in attr("direction_cosines").split()] if "direction_cosines" in attrs else default
        step, start = float(attr("step")), float(attr("start"))
        length = int(capture(["mincinfo", "-dimlength", axis, p]))
        if (len(cos) != 3 or length < 2 or step == 0 or
                not all(math.isfinite(x) for x in [step, start, *cos]) or
                not math.isclose(sum(x*x for x in cos), 1.0, abs_tol=1e-5)):
            fail(f"Invalid geometry for {axis}: {p}")
        result["axes"][axis] = {"length": length, "step_mm": step, "start_mm": start,
                                "direction_cosines": cos, "units": "mm",
                                "direction_cosines_defaulted": "direction_cosines" not in attrs}
    for a, b in itertools.combinations(AXES, 2):
        dot = sum(x*y for x, y in zip(result["axes"][a]["direction_cosines"], result["axes"][b]["direction_cosines"]))
        if abs(dot) > 1e-5:
            fail(f"Nonorthogonal axes are unsupported: {p}")
    return result


def same_grid(left, right):
    if left["dimension_order"] != right["dimension_order"]:
        return False
    for axis in AXES:
        a, b = left["axes"][axis], right["axes"][axis]
        if a["length"] != b["length"]:
            return False
        for x, y in zip([a["step_mm"], a["start_mm"], *a["direction_cosines"]],
                        [b["step_mm"], b["start_mm"], *b["direction_cosines"]]):
            if not math.isclose(x, y, rel_tol=1e-7, abs_tol=1e-7):
                return False
    return True


def voxel_count(geom):
    return math.prod(geom["axes"][a]["length"] for a in AXES)


def world_bounds(geom):
    corners = []
    for indices in itertools.product(*[(0, geom["axes"][a]["length"]-1) for a in AXES]):
        corners.append([sum((geom["axes"][a]["start_mm"] + index*geom["axes"][a]["step_mm"]) *
                            geom["axes"][a]["direction_cosines"][world_axis]
                            for a,index in zip(AXES, indices)) for world_axis in range(3)])
    return [[min(c[i] for c in corners), max(c[i] for c in corners)] for i in range(3)]


def spacing(geom):
    return [abs(geom["axes"][axis]["step_mm"]) for axis in AXES]


def resolve_schedule(cfg, reference_geometry, source_geometries):
    """Spatial scaling is explicit. Optimizer controls are never voxel-scaled."""
    legacy = cfg["profile"] == "legacy_016"
    reference_mm = 0.016 if legacy else 0.024
    if legacy:
        linear = [[(.077, .178), (.040, .123), (.018, .073)],
                  [(.023, .224), (.018, .112), (.016, .077)]]
        nonlinear = [(.183, .549, .457, 20, .8, .98, .8),
                     (.137, .366, .457, 10, .8, .98, .8),
                     (.091, .275, .457, 8, .8, .98, .8),
                     (.046, .137, .275, 6, .8, .98, .8)]
    else:
        # Rounded commands from the supplied 24-um fixed-target generator.
        # Transfer to evolving population targets is an unvalidated candidate.
        linear = [[(.116, .267), (.060, .185), (.027, .109)],
                  [(.035, .336), (.027, .168), (.024, .116)]]
        nonlinear = [(.275, .824, .685, 12, .60, .980, .50),
                     (.205, .549, .685, 8, .55, .985, .50),
                     (.137, .412, .685, 5, .50, .990, .45),
                     (.091, .275, .412, 3, .45, .995, .40)]
    target_spacing = spacing(reference_geometry)
    factor = max(target_spacing) / reference_mm if cfg["scale_mode"] == "voxel_scaled" else 1.0
    source_floor = max(x for g in source_geometries for x in spacing(g))
    target_floor = max(target_spacing)
    floors = [max(source_floor, target_floor), target_floor]
    result = {"baseline_voxel_mm": reference_mm, "scale_mode": cfg["scale_mode"],
              "spatial_scale_factor": factor, "simplex_scaling": "unchanged",
              "anisotropy_policy": "isotropic_matching_at_coarsest_axis_floor",
              "reference_spacing_xyz_mm": target_spacing,
              "source_coarsest_spacing_mm": source_floor}
    def spatial(value, floor):
        # Round upwards so formatting cannot put a sampling step below its floor.
        return math.ceil(max(value * factor, floor * cfg["sampling_floor_voxels"]) * 1e6 - 1e-9) / 1e6
    for name, levels, floor in zip(("lsq6", "lsq12"), linear, floors):
        result[name] = [{"fwhm_mm": spatial(step, floor), "step_mm": spatial(step, floor),
                         "simplex": simplex, "tolerance": tolerance}
                        for (step, simplex), tolerance in zip(levels, (.005, .002, .001))]
    result["nonlinear"] = []
    for stage, (step, lattice, simplex, iterations, weight, stiffness, ratio) in enumerate(nonlinear[:cfg["nl_stages"]], 1):
        step_value = spatial(step, target_floor)
        result["nonlinear"].append({"stage": stage, "fwhm_mm": step_value,
            "step_mm": step_value, "lattice_diameter_mm": max(spatial(lattice, target_floor), step_value),
            "simplex": simplex, "iterations": iterations, "weight": weight,
            "stiffness": stiffness, "similarity_cost_ratio": ratio,
            "max_def_magnitude": 1.0, "sub_lattice": 6, "tolerance": .0001})
    return result


def xfm_files(path):
    """Audit every inline grid reference, retaining the XFM's logical directory."""
    path = Path(path)
    identity(path)
    text = re.sub(r"(?m)^\s*%.*$", "", path.read_text(encoding="utf-8"))
    if not text.lstrip().startswith("MNI Transform File"):
        fail(f"Invalid XFM header: {path}")
    types = re.findall(r"Transform_Type\s*=\s*(\w+)\s*;", text)
    if not types or any(t not in ("Linear", "Grid_Transform") for t in types):
        fail(f"Unsupported/missing XFM components: {path}")
    matrices = re.findall(r"Linear_Transform\s*=\s*([^;]+);", text)
    if len(matrices) != types.count("Linear"):
        fail(f"Missing/malformed linear component: {path}")
    for matrix in matrices:
        numbers = [float(x) for x in matrix.split()]
        if len(numbers) != 12 or not all(math.isfinite(x) for x in numbers):
            fail(f"Invalid linear matrix: {path}")
        a,b,c,_,d,e,f,_,g,h,i,_ = numbers
        determinant = a*(e*i-f*h)-b*(d*i-f*g)+c*(d*h-e*g)
        if not math.isfinite(determinant) or determinant <= 0:
            fail(f"Singular or reflecting affine component: {path}")
    refs = re.findall(r'Displacement_Volume\s*=\s*(?:"([^"\n]+)"|([^;\n]+))\s*;', text)
    if len(refs) != types.count("Grid_Transform"):
        fail(f"Missing/malformed displacement-grid reference: {path}")
    files = [path]
    for quoted, unquoted in refs:
        ref = Path(quoted or unquoted.strip())
        grid = ref if ref.is_absolute() else path.parent / ref
        identity(grid)
        files.append(grid)
    return files


@contextlib.contextmanager
def lock(path):
    with Path(path).open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            fail(f"Another process holds the lock: {path}")
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def load_bundle(bundle):
    bundle = Path(bundle).resolve()
    hashes = read_json(bundle / "bundle_hashes.json")
    for name, expected in hashes.items():
        if Path(name).name != name or digest(bundle / name) != expected:
            fail(f"Generated bundle changed: {name}; create a new bundle/run")
    cfg = validate_config(read_json(bundle / "config.json"))
    specs = parse_specimens((bundle / "specimens.txt").read_text())
    bundle_id = hashlib.sha256(json_text(hashes).encode()).hexdigest()
    return bundle, cfg, specs, bundle_id


def ensure_run(cfg, bundle_id):
    root = Path(cfg["run_root"])
    root.mkdir(parents=True, exist_ok=True)
    marker = root / "bundle_id.txt"
    if not marker.exists():
        if any(root.iterdir()):
            fail(f"Run root is not empty and has no bundle identity: {root}")
        with marker.open("x") as stream:
            stream.write(bundle_id + "\n")
    if marker.read_text().strip() != bundle_id:
        fail("Run root belongs to another configuration/bundle")
    for name in ("logs", "state", "attempts", "submissions"):
        (root / name).mkdir(exist_ok=True)
    return root


def inspect_inputs(cfg, specs):
    inputs = {"reference": cfg["initial_average"], "mask": cfg["registration_mask"]}
    inputs.update({spec: str(Path(cfg["source_dir"]) / (spec + ".mnc")) for spec in specs})
    records = {key: {"identity": identity(path, cfg["hash_inputs"]), "geometry": geometry(path)}
               for key, path in inputs.items()}
    source_paths = [r["identity"]["resolved_path"] for r in records.values()]
    if len(set(source_paths)) != len(source_paths):
        fail("Two input roles resolve to the same file; verify the specimen/reference manifest")
    if not same_grid(records["reference"]["geometry"], records["mask"]["geometry"]):
        fail("Registration mask and initial average must have identical geometry")
    reference_bounds = world_bounds(records["reference"]["geometry"])
    for spec in specs:
        bounds = world_bounds(records[spec]["geometry"])
        if any(min(a[1],b[1]) <= max(a[0],b[0]) for a,b in zip(bounds, reference_bounds)):
            fail(f"No world-space field-of-view overlap: {spec}; verify initialization/geometry")
    count = voxel_count(records["mask"]["geometry"])
    mask = inputs["mask"]
    zeros = float(capture(["mincstats", "-quiet", "-count", "-range", "0,0", mask]))
    ones = float(capture(["mincstats", "-quiet", "-count", "-range", "1,1", mask]))
    if not math.isfinite(zeros + ones) or zeros + ones != count or ones <= 0:
        fail("Mask must be nonempty, finite and binary (exact stored real values 0 and 1)")
    records["mask"]["binary_counts"] = {"zero": int(zeros), "one": int(ones)}
    for key, path in inputs.items():
        if key == "mask":
            continue
        values = [float(x) for x in capture(["mincstats", "-quiet", "-count", "-min", "-max", path]).split()]
        if len(values) != 3 or not all(math.isfinite(x) for x in values) or values[0] != voxel_count(records[key]["geometry"]) or values[1] >= values[2]:
            fail(f"Image is nonfinite, empty or constant: {path}")
        records[key]["intensity_stats"] = dict(zip(("finite_voxels", "min", "max"), values))
    return records


def preflight(bundle):
    bundle, cfg, specs, bundle_id = load_bundle(bundle)
    root = ensure_run(cfg, bundle_id)
    with lock(root / "state/preflight.lock"):
        existing = root / "resolved_run.json"
        if existing.exists():
            data = read_json(existing)
            if data["bundle_id"] != bundle_id:
                fail("Resolved run belongs to another bundle")
            for record in data["inputs"].values():
                verify_identity(record["identity"])
            print("Existing preflight input identities are unchanged")
            return data
        required_tools = ["mincinfo", "mincstats", "mincblur", "minctracc", "mincresample", "mincaverage", "xfmconcat"]
        if len(specs) > 2:
            required_tools.extend(["xfmavg", "octave"])
        missing = [name for name in required_tools if shutil.which(name) is None]
        if missing:
            fail(f"Missing cluster executables: {', '.join(missing)}")
        records = inspect_inputs(cfg, specs)
        schedule = resolve_schedule(cfg, records["reference"]["geometry"], [records[s]["geometry"] for s in specs])
        data = {"bundle_id": bundle_id, "created_utc": now(), "config": cfg, "specimens": specs,
                "inputs": records, "schedule": schedule,
                "software_paths": {name: shutil.which(name) for name in required_tools},
                "mincinfo_version": capture(["mincinfo", "-version"]),
                "status": "PREFLIGHT_COMPLETE_NOT_ANATOMICAL_VALIDATION"}
        write_json(existing, data)
        (root / "resolved_schedule.txt").write_text(json_text(schedule))
        print(f"Preflight complete; inspect {root / 'resolved_schedule.txt'}")
        return data


def task_key(task, index):
    return f"{task}.{index}"


def read_receipt(root, task, index=0):
    path = root / "state" / (task_key(task, index) + ".json")
    receipt = read_json(path)
    required = {"bundle_id", "status", "task", "index", "input_files", "output_files", "outputs"}
    if (not isinstance(receipt, dict) or not required.issubset(receipt) or
            receipt.get("status") != "COMPUTED_NOT_REVIEWED" or
            receipt.get("task") != task or receipt.get("index") != index or
            not isinstance(receipt["outputs"], dict) or not receipt["outputs"]):
        fail(f"Invalid completion record: {path}")
    for record in receipt["input_files"] + receipt["output_files"]:
        verify_identity(record)
    return receipt


def linear_options(kind, level):
    return ["-xcorr", "-" + kind, "-w_translations", ".4", ".4", ".4",
            "-w_rotations", ".0174533", ".0174533", ".0174533",
            "-w_scales", ".02", ".02", ".02", "-w_shear", ".02", ".02", ".02",
            "-step", *[level["step_mm"]]*3, "-simplex", level["simplex"],
            "-use_simplex", "-tol", level["tolerance"]]


class Runner:
    def __init__(self, root, data, task, index, work):
        self.root, self.data, self.task, self.index, self.work = root, data, task, index, work
        self.cfg, self.specs, self.schedule = data["config"], data["specimens"], data["schedule"]
        self.input_files, self.outputs, self.transforms = {}, {}, []
        self.reference = self.use(self.cfg["initial_average"])
        self.mask = self.use(self.cfg["registration_mask"])

    def use(self, path):
        for file in xfm_files(path) if str(path).endswith(".xfm") else [Path(path)]:
            self.input_files[str(file)] = identity(file, str(file).endswith(".xfm"))
        return Path(path)

    def need(self, task, index, output):
        receipt = read_receipt(self.root, task, index)
        if receipt["bundle_id"] != self.data["bundle_id"]:
            fail("Dependency belongs to another bundle")
        return self.use(receipt["outputs"][output])

    def command(self, *args):
        command = [str(x) for x in args]
        print(shlex.join(command), flush=True)
        with (self.work / "commands.jsonl").open("a") as log:
            log.write(json.dumps({"started_utc": now(), "argv": command}) + "\n")
        subprocess.run(command, check=True)

    def output(self, key, path):
        self.outputs[key] = str(path)
        return path

    def source(self, index):
        return self.use(Path(self.cfg["source_dir"]) / (self.specs[index] + ".mnc"))

    def blur(self, source, level, label):
        prefix = self.work / label
        self.command("mincblur", "-no_apodize", "-fwhm", level["fwhm_mm"], source, prefix)
        return Path(str(prefix) + "_blur.mnc")

    def resample(self, source, xfm, label="image.mnc"):
        xfm_files(xfm)
        out = self.work / label
        self.command("mincresample", "-float", "-trilinear", "-like", self.reference,
                     "-transformation", xfm, source, out)
        values = [float(x) for x in capture(["mincstats", "-quiet", "-count", "-min", "-max", out]).split()]
        expected = voxel_count(self.data["inputs"]["reference"]["geometry"])
        if len(values) != 3 or not all(math.isfinite(x) for x in values) or values[0] != expected or values[1] >= values[2]:
            fail(f"Resampling produced a constant or nonfinite image: {out}")
        return self.output("image", out)

    def fit_linear(self, kind, sources, targets):
        previous = None
        for level_index, (level, source, target) in enumerate(zip(self.schedule[kind], sources, targets), 1):
            out = self.work / f"{kind}_{level_index}.xfm"
            init = ["-identity"] if previous is None else ["-transformation", previous]
            self.command("minctracc", *linear_options(kind, level), *init,
                         "-model_mask", self.mask, source, target, out)
            xfm_files(out)
            previous = out
        return previous

    def average(self, task, checkpoint):
        files = [self.need(task, i, "image") for i in range(len(self.specs))]
        for file in files:
            if not same_grid(geometry(file), self.data["inputs"]["reference"]["geometry"]):
                fail(f"Wrong grid before averaging: {file}")
        filelist = self.work / "average_inputs.txt"
        filelist.write_text("".join(str(p) + "\n" for p in files))
        out = self.work / "average.mnc"
        self.command("mincaverage", "-2", "-float", "-nonormalize", "-filelist", filelist, out)
        self.output("average", out)
        # The actual target used by each subject and the resulting average differ.
        # The recorded target hash is never silently replaced by the new average.
        rows = ["specimen\tsource\ttransform\tregistered_image\tcheckpoint\tstatus\n"]
        for i, spec in enumerate(self.specs):
            xfm = self.need(task, i, "cumulative_xfm")
            rows.append(f"{spec}\t{self.source(i)}\t{xfm}\t{files[i]}\t{checkpoint}\tCOMPUTED_NOT_REVIEWED\n")
        manifest = self.work / "subjects.tsv"
        manifest.write_text("".join(rows))
        self.output("subjects", manifest)

    def transform_record(self, path, source, target, components, population_affine=False):
        target_record = ({"space": "population_affine", "grid_reference": identity(target),
                          "definition": "mean of pairwise affine transforms; no single matching target image"}
                         if population_affine else {"matching_target": identity(target)})
        self.transforms.append({"path": str(path), "source": identity(source), "target": target_record,
            "direction": "pipeline_source_to_target", "cumulative": True,
            "components_in_application_order": [str(p) for p in components],
            "grid_dependencies": [identity(p) for p in xfm_files(path)[1:]],
            "stage": self.task, "profile": self.cfg["profile"]})

    def run(self):
        n, i = len(self.specs), self.index
        if self.task == "prepare":
            for j, level in enumerate(self.schedule["lsq6"]):
                self.output(f"blur{j}", self.blur(self.reference, level, f"reference_L{j}"))
        elif self.task == "rigid":
            source = self.source(i)
            blurs = [self.blur(source, level, f"source_L{j}") for j, level in enumerate(self.schedule["lsq6"])]
            targets = [self.need("prepare", 0, f"blur{j}") for j in range(3)]
            xfm = self.fit_linear("lsq6", blurs, targets)
            self.output("cumulative_xfm", xfm)
            self.resample(source, xfm)
            self.transform_record(xfm, source, self.reference, [xfm])
        elif self.task == "rigid_average":
            self.average("rigid", "LSQ6")
        elif self.task == "affine_blur":
            source = self.need("rigid", i, "image")
            for j, level in enumerate(self.schedule["lsq12"]):
                self.output(f"blur{j}", self.blur(source, level, f"source_L{j}"))
        elif self.task == "affine_pair":
            src, dst = pair_indices(i, n)
            sources = [self.need("affine_blur", src, f"blur{j}") for j in range(3)]
            targets = [self.need("affine_blur", dst, f"blur{j}") for j in range(3)]
            self.output("pair_xfm", self.fit_linear("lsq12", sources, targets))
        elif self.task == "affine":
            pairs = [self.need("affine_pair", i*(n-1)+j, "pair_xfm") for j in range(n-1)]
            average = self.work / "affine_average.xfm"
            # For N=2 the mean of the one pair transform is that transform.
            if len(pairs) == 1:
                shutil.copyfile(pairs[0], average)
            else:
                self.command("xfmavg", *pairs, average)
            rigid = self.need("rigid", i, "cumulative_xfm")
            cumulative = self.work / "source_to_lsq12.xfm"
            self.command("xfmconcat", rigid, average, cumulative)
            self.output("cumulative_xfm", cumulative)
            source = self.source(i)
            self.resample(source, cumulative)
            self.transform_record(cumulative, source, self.reference, [rigid, average], population_affine=True)
        elif self.task == "affine_average":
            self.average("affine", "LSQ12")
        elif self.task.startswith("nl_prepare_"):
            stage = int(self.task.rsplit("_", 1)[1])
            target_task = "affine_average" if stage == 1 else f"nl_average_{stage-1}"
            target = self.need(target_task, 0, "average")
            self.output("target", target)
            self.output("blur", self.blur(target, self.schedule["nonlinear"][stage-1], "target"))
        elif self.task.startswith("nl_average_"):
            stage = int(self.task.rsplit("_", 1)[1])
            self.average(f"nl_{stage}", f"NL{stage}")
        elif self.task.startswith("nl_"):
            stage = int(self.task.rsplit("_", 1)[1])
            level = self.schedule["nonlinear"][stage-1]
            affine_image = self.need("affine", i, "image")
            source_blur = self.blur(affine_image, level, "source")
            target = self.need(f"nl_prepare_{stage}", 0, "target")
            target_blur = self.need(f"nl_prepare_{stage}", 0, "blur")
            previous = None if stage == 1 else self.need(f"nl_{stage-1}", i, "nonlinear_xfm")
            init = ["-identity"] if previous is None else ["-transformation", previous]
            nonlinear = self.work / f"affine_to_nl{stage}.xfm"
            self.command("minctracc", "-xcorr", "-step", *[level["step_mm"]]*3,
                "-simplex", level["simplex"], "-use_simplex", "-tol", level["tolerance"],
                "-iterations", level["iterations"], "-similarity_cost_ratio", level["similarity_cost_ratio"],
                "-weight", level["weight"], "-stiffness", level["stiffness"], "-nonlinear", "corrcoeff",
                "-sub_lattice", level["sub_lattice"], "-lattice_diameter", *[level["lattice_diameter_mm"]]*3,
                "-max_def_magnitude", level["max_def_magnitude"], "-model_mask", self.mask,
                *init, source_blur, target_blur, nonlinear)
            affine = self.need("affine", i, "cumulative_xfm")
            cumulative = self.work / f"source_to_nl{stage}.xfm"
            self.command("xfmconcat", affine, nonlinear, cumulative)
            self.output("nonlinear_xfm", nonlinear)
            self.output("cumulative_xfm", cumulative)
            source = self.source(i)
            self.resample(source, cumulative)
            self.transform_record(cumulative, source, target, [affine, nonlinear])
        else:
            fail(f"Unknown task: {self.task}")


def pair_indices(index, n):
    if n < 2 or not 0 <= index < n*(n-1):
        fail("Invalid pairwise array index")
    source, offset = divmod(index, n-1)
    return source, offset + (offset >= source)


def phases(cfg, n):
    result = {"linear": [("preflight", 1), ("prepare", 1), ("rigid", n), ("rigid_average", 1),
                          ("affine_blur", n), ("affine_pair", n*(n-1)), ("affine", n), ("affine_average", 1)]}
    for stage in range(1, cfg["nl_stages"]+1):
        result[f"NL{stage}"] = [(f"nl_prepare_{stage}", 1), (f"nl_{stage}", n), (f"nl_average_{stage}", 1)]
    return result


def execute(bundle, task, index):
    bundle, cfg, specs, bundle_id = load_bundle(bundle)
    counts = dict(entry for phase in phases(cfg, len(specs)).values() for entry in phase)
    if task not in counts or task == "preflight" or not 0 <= index < counts[task]:
        fail("Invalid task/index")
    root = ensure_run(cfg, bundle_id)
    data = read_json(root / "resolved_run.json")
    if data["bundle_id"] != bundle_id:
        fail("Wrong resolved configuration")
    for record in data["inputs"].values():
        # Full hashes, when requested, were computed once at preflight. Recheck
        # metadata here, and hash small transform files in task receipts.
        verify_identity({k:v for k,v in record["identity"].items() if k != "sha256"})
    key = task_key(task, index)
    with lock(root / "state" / (key + ".lock")):
        receipt_path = root / "state" / (key + ".json")
        if receipt_path.exists():
            read_receipt(root, task, index)
            print(f"Reusing completed, unchanged task: {key}")
            return
        work = root / "attempts" / key / uuid.uuid4().hex
        work.mkdir(parents=True)
        runner = Runner(root, data, task, index, work)
        try:
            runner.run()
            output_files = {}
            for path in runner.outputs.values():
                for file in xfm_files(path) if path.endswith(".xfm") else [Path(path)]:
                    output_files[str(file)] = identity(file, str(file).endswith(".xfm"))
            receipt = {"bundle_id": bundle_id, "task": task, "index": index,
                "completed_utc": now(), "status": "COMPUTED_NOT_REVIEWED",
                "job_id": os.environ.get("SLURM_JOB_ID"), "array_job_id": os.environ.get("SLURM_ARRAY_JOB_ID"),
                "input_files": list(runner.input_files.values()), "output_files": list(output_files.values()),
                "outputs": runner.outputs, "transforms": runner.transforms,
                "commands": str(work / "commands.jsonl")}
            write_json(receipt_path, receipt)
        except Exception as exc:
            write_json(work / "failure.json", {"time_utc": now(), "error": str(exc), "task": key})
            raise


def environment_text(cfg):
    toolkit = shlex.quote(cfg["minc_toolkit"])
    extra = ":".join(cfg["extra_path"])
    path_line = ('export PATH="$MINC_TOOLKIT/bin:$MINC_TOOLKIT/pipeline"' +
                 (":" + shlex.quote(extra) if extra else "") + ':"$PATH"\n')
    return (f"export MINC_TOOLKIT={toolkit}\n" + path_line +
        'export LD_LIBRARY_PATH="$MINC_TOOLKIT/lib:${LD_LIBRARY_PATH:-}"\n'
        'export PERL5LIB="$MINC_TOOLKIT/perl:${PERL5LIB:-}"\n'
        'export MINC_FORCE_V2=1\nexport OMP_NUM_THREADS=1\nexport ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1\n')


def generate(config_path, specimen_path, output):
    cfg = validate_config(read_json(config_path))
    specs = parse_specimens(Path(specimen_path).read_text())
    output = Path(output).resolve()
    if output.exists():
        fail(f"Output bundle already exists: {output}; choose a new directory")
    output.mkdir(parents=True)
    (output / "config.json").write_text(json_text(cfg))
    (output / "specimens.txt").write_text("\n".join(specs) + "\n")
    shutil.copyfile(Path(__file__), output / "atlas_pipeline.py")
    for phase in phases(cfg, len(specs)).values():
        for task, count in phase:
            time = cfg["nonlinear_time"] if task.startswith("nl_") else cfg["linear_time"]
            header = (f"#!/bin/bash\n#SBATCH --account={cfg['account']}\n#SBATCH --nodes=1\n"
                      f"#SBATCH --cpus-per-task=1\n#SBATCH --mem={cfg['memory_mb']}M\n"
                      f"#SBATCH --time={time}\n#SBATCH --job-name={cfg['run_name']}_{task}\n")
            if count > 1:
                header += f"#SBATCH --array=0-{count-1}%{cfg['array_throttle']}\n"
            # Slurm spools the script. BUNDLE_DIR is an explicit argument,
            # never inferred from the spooled script's own path.
            body = 'set -euo pipefail\nBUNDLE_DIR="$1"\n' + environment_text(cfg)
            if task == "preflight":
                body += 'exec python3 "$BUNDLE_DIR/atlas_pipeline.py" preflight --bundle "$BUNDLE_DIR"\n'
            else:
                task_index = '"$(( ${SLURM_ARRAY_TASK_ID:-0} + ${2:-0} ))"' if count > 1 else '"${2:-0}"'
                body += (f'exec python3 "$BUNDLE_DIR/atlas_pipeline.py" execute --bundle "$BUNDLE_DIR" '
                         f'--task {task} --index {task_index}\n')
            (output / (task + ".sbatch")).write_text(header + body)
    submit = ('#!/bin/bash\nset -euo pipefail\n'
              'BUNDLE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"\n' + environment_text(cfg) +
              'exec python3 "$BUNDLE_DIR/atlas_pipeline.py" submit --bundle "$BUNDLE_DIR" "$@"\n')
    (output / "submit.sh").write_text(submit)
    hashes = {p.name: digest(p) for p in output.iterdir() if p.is_file()}
    write_json(output / "bundle_hashes.json", hashes)
    print(f"Generated {output}; no jobs submitted. Copy the entire bundle to the cluster.")
    print("First command on cluster: bash /absolute/path/to/bundle/submit.sh --stage linear")
    print("Resolution is read during cluster preflight; inspect resolved_schedule.txt before NL1.")


def verify_terminal_jobs(ids):
    if not ids:
        return
    terminal = {"COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "OUT_OF_MEMORY", "NODE_FAIL", "PREEMPTED", "BOOT_FAIL", "DEADLINE", "REVOKED"}
    rows = capture(["sacct", "-n", "-P", "-j", ",".join(ids), "--format=JobIDRaw,State"]).splitlines()
    seen = set()
    for row in rows:
        fields = row.split("|")
        if len(fields) < 2:
            fail("Malformed sacct output")
        base = re.split(r"[_.]", fields[0])[0]
        if base not in ids:
            continue
        seen.add(base)
        if not fields[1].split():
            fail(f"Missing accounting state: {row}")
        state = fields[1].split()[0].rstrip("+")
        if state not in terminal:
            fail(f"Prior submission is still active or has unknown state: {row}")
    if seen != set(ids):
        fail("Accounting has not confirmed every previous job; retry later")


def submit(bundle, stage, retry=False):
    bundle, cfg, specs, bundle_id = load_bundle(bundle)
    graph = phases(cfg, len(specs))
    if stage not in graph:
        fail(f"Stage must be one of {list(graph)}")
    # Slurm's MaxArraySize limits the highest index, not just the task count.
    # Chunk large pair arrays into local indices and pass an explicit offset.
    cluster_config = capture(["scontrol", "show", "config"])
    match = re.search(r"\bMaxArraySize\s*=\s*(\d+)", cluster_config)
    if match is None or int(match.group(1)) < 1:
        fail("Cannot determine Slurm MaxArraySize; no jobs submitted")
    array_capacity = int(match.group(1))
    root = ensure_run(cfg, bundle_id)
    with lock(root / "submissions/submit.lock"):
        if stage != "linear":
            number = int(stage[2:])
            previous = "affine_average" if number == 1 else f"nl_average_{number-1}"
            read_receipt(root, previous)
        record_path = root / "submissions" / (stage + ".json")
        if record_path.exists():
            previous = read_json(record_path)
            if not retry:
                fail("Stage already submitted. Use --retry only after its jobs terminate; completed tasks are reused.")
            if previous.get("in_flight_submission"):
                fail("An earlier sbatch outcome is unknown; reconcile job IDs before retrying")
            verify_terminal_jobs([job["job_id"] for job in previous["jobs"]])
            archive = record_path.with_name(stage + "." + uuid.uuid4().hex + ".json")
            shutil.copyfile(record_path, archive)
        record = {"bundle_id": bundle_id, "stage": stage, "started_utc": now(), "jobs": [], "status": "SUBMITTING"}
        write_json(record_path, record)
        dependency = None
        try:
            for task, count in graph[stage]:
                for offset in range(0, count, array_capacity):
                    size = min(count-offset, array_capacity)
                    args = ["sbatch", "--parsable", "--kill-on-invalid-dep=yes",
                            "--output=" + str(root / "logs" / (task + "-%A_%a.out"))]
                    if count > 1:
                        args.append(f"--array=0-{size-1}%{cfg['array_throttle']}")
                    if dependency:
                        args.append("--dependency=afterok:" + dependency)
                    args.extend([str(bundle / (task + ".sbatch")), str(bundle), str(offset)])
                    record["in_flight_submission"] = {"task": task, "argv": args}
                    write_json(record_path, record)
                    response = capture(args)
                    if not re.fullmatch(r"\d+", response):
                        fail(f"Unexpected sbatch reply; reconcile submission before retrying: {response!r}")
                    dependency = response
                    record["jobs"].append({"task": task, "offset": offset, "job_id": response, "argv": args})
                    record.pop("in_flight_submission")
                    write_json(record_path, record)
        except Exception:
            record["status"] = "SUBMISSION_INTERRUPTED_REQUIRES_RECONCILIATION"
            write_json(record_path, record)
            raise
        record["status"] = "SUBMITTED"
        write_json(record_path, record)
        print(f"Submitted {stage}: {', '.join(j['job_id'] for j in record['jobs'])}")
        print(f"Job records: {record_path}. Completion is not anatomical approval.")


def status(bundle):
    _, cfg, _, bundle_id = load_bundle(bundle)
    root = Path(cfg["run_root"])
    checkpoints = [("LSQ6", "rigid_average"), ("LSQ12", "affine_average")]
    checkpoints += [(f"NL{i}", f"nl_average_{i}") for i in range(1, cfg["nl_stages"]+1)]
    for name, task in checkpoints:
        path = root / "state" / (task_key(task, 0) + ".json")
        if not path.exists():
            print(f"{name}: NO_COMPLETION_RECORD")
            continue
        receipt = read_receipt(root, task)
        if receipt["bundle_id"] != bundle_id:
            fail(f"Wrong bundle in {path}")
        print(f"{name}: COMPUTED_NOT_REVIEWED\n  Average: {receipt['outputs']['average']}"
              f"\n  Subject manifest: {receipt['outputs']['subjects']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    gen = sub.add_parser("generate", help="Generate a portable bundle; do not submit jobs")
    gen.add_argument("--config", required=True)
    gen.add_argument("--specimens", required=True)
    gen.add_argument("--output", required=True)
    pre = sub.add_parser("preflight", help="Read actual inputs and resolve the schedule in the configured run root")
    pre.add_argument("--bundle", required=True)
    run = sub.add_parser("execute", help="Internal worker used by generated jobs")
    run.add_argument("--bundle", required=True)
    run.add_argument("--task", required=True)
    run.add_argument("--index", type=int, required=True)
    send = sub.add_parser("submit", help="Submit one checkpoint phase on the cluster")
    send.add_argument("--bundle", required=True)
    send.add_argument("--stage", default="linear")
    send.add_argument("--retry", action="store_true")
    show = sub.add_parser("status", help="List completed checkpoints and their actual output paths")
    show.add_argument("--bundle", required=True)
    args = parser.parse_args()
    try:
        if args.command == "generate":
            generate(args.config, args.specimens, args.output)
        elif args.command == "preflight":
            preflight(args.bundle)
        elif args.command == "execute":
            execute(args.bundle, args.task, args.index)
        elif args.command == "submit":
            submit(args.bundle, args.stage, args.retry)
        else:
            status(args.bundle)
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        if isinstance(exc, subprocess.CalledProcessError) and exc.stderr:
            print(exc.stderr, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
