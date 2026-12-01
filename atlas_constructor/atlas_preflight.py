#!/usr/bin/env python3
"""Cluster preflight for the resolution-aware MINC atlas constructor.

Usage: python3 atlas_preflight.py --config /absolute/path/run_config.json
Resume check: add --verify-snapshot to rehash the recorded inputs/tools/masks.

No third-party Python packages are required. This checks numeric and geometric
prerequisites; it cannot validate anatomical correspondence or landmark quality.
Inputs are already initialized, resampled, intensity-normalized scalar MINCs.
It never changes input data, geometry, or registration inputs. Outputs are a
binary model mask, its QC erosion, an audit report and a success marker.

MINC command documentation: https://bic-mni.github.io/man-pages/man/minccalc.html
and https://bic-mni.github.io/man-pages/man/mincstats.html
"""

import argparse
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile


TOOLS = (
    "minctracc", "mincblur", "mincresample", "mincaverage", "mincinfo",
    "mincstats", "minccalc", "mincmorph", "mincblob", "mincreshape", "xfmavg",
    "xfmconcat", "octave",
)
MINCTRACC_OPTIONS = (
    "-clobber", "-xcorr", "-lsq6", "-lsq12", "-w_translations",
    "-w_rotations", "-w_scales", "-w_shear", "-step", "-simplex",
    "-use_simplex", "-tol", "-iterations", "-similarity_cost_ratio",
    "-weight", "-stiffness", "-nonlinear", "-sub_lattice",
    "-lattice_diameter", "-max_def_magnitude", "-model_mask",
    "-identity", "-transformation",
)
AXES = ("xspace", "yspace", "zspace")
DEFAULT_DIRECTIONS = {
    "xspace": [1.0, 0.0, 0.0],
    "yspace": [0.0, 1.0, 0.0],
    "zspace": [0.0, 0.0, 1.0],
}
FLOAT_TOKEN = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$")


class PreflightError(RuntimeError):
    pass


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def file_metadata(path):
    """Metadata follows symlinks; resolved_path also detects retargeted links."""
    path = Path(path)
    stat = path.stat()
    return {"resolved_path": str(path.resolve()), "bytes": stat.st_size,
            "mtime_ns": stat.st_mtime_ns, "inode": stat.st_ino, "device": stat.st_dev}


def require_metadata(path, record):
    actual = file_metadata(path)
    for key, value in actual.items():
        if key not in record or record[key] != value:
            raise PreflightError("File snapshot {} changed/missing for {}: recorded {!r}, current {!r}".format(
                key, path, record.get(key), value))


def atomic_json(path, value):
    path = Path(path)
    with tempfile.NamedTemporaryFile("w", dir=str(path.parent), delete=False,
                                     encoding="utf-8") as stream:
        tmp = Path(stream.name)
        try:
            json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
        except BaseException:
            tmp.unlink()
            raise
    tmp.replace(path)


def command(args, check=True, timeout=None):
    """Never invoke a shell; filenames and expression strings remain arguments."""
    args = [str(arg) for arg in args]
    try:
        result = subprocess.run(args, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, universal_newlines=True,
                                timeout=timeout, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise PreflightError("Cannot execute {}: {}".format(args[0], exc)) from exc
    if check and result.returncode:
        raise PreflightError("Command failed (exit {}): {}\n{}".format(
            result.returncode, repr(args),
            (result.stderr + "\n" + result.stdout)[-6000:].strip()))
    return result


def numbers(output, expected, context):
    tokens = output.split()
    if len(tokens) != expected or any(not FLOAT_TOKEN.fullmatch(x) for x in tokens):
        raise PreflightError("Expected {} finite numbers from {}; received {!r}".format(
            expected, context, output[:1000]))
    values = [float(token) for token in tokens]
    if not all(math.isfinite(value) for value in values):
        raise PreflightError("Nonfinite numeric result from " + context)
    return values


def whole_number(value, context):
    if value < 0 or not value.is_integer():
        raise PreflightError("Expected a nonnegative integer for {}: {}".format(context, value))
    return int(value)


def info(path, *args, optional=False):
    result = command(["mincinfo", *args, str(path)], check=not optional)
    if result.returncode:
        return None
    return result.stdout.strip()


def geometry(path, voxel_mm):
    dims = info(path, "-vardims", "image").split()
    if len(dims) != 3 or set(dims) != set(AXES):
        raise PreflightError("{} must have exactly xspace/yspace/zspace image dimensions; got {}".format(path, dims))
    result = {"dimension_order": dims, "axes": {}}
    # Tolerance permits decimal header serialization, not another acquisition grid.
    step_atol = max(1e-8, voxel_mm * 1e-5)
    for axis in AXES:
        length = whole_number(numbers(info(path, "-dimlength", axis), 1,
                                      "{} {} length".format(path, axis))[0], axis)
        if length < 2:
            raise PreflightError("{}: {} length must be at least 2".format(path, axis))
        step = numbers(info(path, "-attvalue", axis + ":step"), 1, axis + " step")[0]
        start = numbers(info(path, "-attvalue", axis + ":start"), 1, axis + " start")[0]
        if not math.isclose(abs(step), voxel_mm, rel_tol=0, abs_tol=step_atol):
            raise PreflightError("{}: {} step {} differs from requested +/-{} mm (tolerance {})".format(
                path, axis, step, voxel_mm, step_atol))
        attributes = set(info(path, "-varatts", axis).split())
        direction_text = (info(path, "-attvalue", axis + ":direction_cosines")
                          if "direction_cosines" in attributes else None)
        direction = (numbers(direction_text, 3, axis + " direction_cosines")
                     if direction_text is not None else list(DEFAULT_DIRECTIONS[axis]))
        if not math.isclose(sum(x*x for x in direction), 1.0, rel_tol=0, abs_tol=1e-5):
            raise PreflightError("{}: {} direction cosine vector is not unit length".format(path, axis))
        spacing = info(path, "-attvalue", axis + ":spacing") if "spacing" in attributes else None
        if spacing is not None and spacing.strip('"') not in ("regular__", "regular"):
            raise PreflightError("{}: {} has unsupported spacing {!r}".format(path, axis, spacing))
        units = info(path, "-attvalue", axis + ":units") if "units" in attributes else None
        if units is not None and units.strip('"').lower() not in ("mm", "millimeter", "millimeters"):
            raise PreflightError("{}: {} is not in millimeters: {!r}".format(path, axis, units))
        result["axes"][axis] = {"length": length, "step": step, "start": start,
                                "direction_cosines": direction,
                                "direction_cosines_defaulted": direction_text is None,
                                "spacing": spacing, "units": units}
    # Oblique orthonormal grids are supported; skewed grids are not.
    for i, first in enumerate(AXES):
        for second in AXES[i+1:]:
            dot = sum(a*b for a, b in zip(result["axes"][first]["direction_cosines"],
                                          result["axes"][second]["direction_cosines"]))
            if abs(dot) > 1e-5:
                raise PreflightError("{} has nonorthogonal {} / {} axes".format(path, first, second))
    result["voxel_count"] = math.prod(result["axes"][axis]["length"] for axis in AXES)
    return result


def require_common_grid(actual, reference, path):
    for axis in AXES:
        cur, ref = actual["axes"][axis], reference["axes"][axis]
        if cur["length"] != ref["length"]:
            raise PreflightError("{} {} length differs from landmark-average grid".format(path, axis))
        for key, atol in (("step", 1e-8), ("start", 1e-5)):
            if not math.isclose(cur[key], ref[key], rel_tol=0, abs_tol=atol):
                raise PreflightError("{} {} {} differs from landmark-average grid: {} vs {}".format(
                    path, axis, key, cur[key], ref[key]))
        if any(not math.isclose(a, b, rel_tol=0, abs_tol=1e-6)
               for a, b in zip(cur["direction_cosines"], ref["direction_cosines"])):
            raise PreflightError("{} {} direction cosines differ from landmark-average grid".format(path, axis))


def statistics(path, mask=None):
    args = ["mincstats", "-quiet", "-count", "-min", "-max", "-mean", "-stddev"]
    if mask is not None:
        args += ["-mask", str(mask), "-mask_range", "0.5,1.5"]
    args.append(str(path))
    # mincstats prints these basic statistics in this fixed order.
    values = numbers(command(args).stdout, 5, "mincstats " + str(path))
    result = dict(zip(("count", "min", "max", "mean", "stddev"), values))
    result["count"] = whole_number(result["count"], "mincstats count")
    if result["count"] == 0:
        raise PreflightError("No valid voxels in {}{}".format(path, " under model mask" if mask else ""))
    if result["max"] < result["min"] or result["stddev"] < 0:
        raise PreflightError("Inconsistent statistics for " + str(path))
    return result


def invalid_voxels(path, expected_count, temp_dir):
    invalid_path = Path(temp_dir) / "invalid_voxels.mnc"
    # isnan() also recognizes MINC invalid-data sentinels. The extra comparisons
    # catch IEEE NaNs/infinities if this MINC backend passes them through.
    # 1e100 is deliberately beyond plausible normalized image intensities; it
    # also prevents huge finite values from overflowing squared statistics.
    expression = "isnan(A[0]) ? 1 : ((A[0] != A[0]) ? 1 : ((abs(A[0]) > 1e100) ? 1 : 0))"
    command(["minccalc", "-clobber", "-quiet", "-byte", "-unsigned", "-range", "0", "1",
             "-expression", expression, path, invalid_path])
    values = numbers(command(["mincstats", "-quiet", "-count", "-sum", invalid_path]).stdout,
                     2, "invalid-voxel scan " + str(path))
    count, bad = (whole_number(x, "invalid-voxel scan") for x in values)
    invalid_path.unlink()
    if count != expected_count:
        raise PreflightError("Invalid-voxel scan for {} returned {} voxels; expected {}".format(path, count, expected_count))
    if bad:
        raise PreflightError("{} contains {} invalid, nonfinite, or >1e100-magnitude voxel values".format(path, bad))
    return bad


def inspect_tools(report):
    report["tools"] = {}
    for name in TOOLS:
        location = shutil.which(name)
        if not location:
            raise PreflightError("Required executable not found on PATH: " + name)
        location = str(Path(location).absolute())
        help_result = command([location, "--help" if name == "octave" else "-help"],
                              check=False, timeout=45)
        help_text = help_result.stdout + help_result.stderr
        version = command([location, "--version" if name == "octave" else "-version"],
                          check=False, timeout=45)
        report["tools"][name] = {
            "path": location, **file_metadata(location),
            "sha256": sha256(location), "help_returncode": help_result.returncode,
            "help": help_text, "version_returncode": version.returncode,
            "version": (version.stdout + version.stderr),
        }
    for name, required in (("minctracc", MINCTRACC_OPTIONS),
                           ("mincblur", ("-no_apodize", "-fwhm"))):
        help_text = report["tools"][name]["help"]
        missing = [option for option in required if not re.search(
            r"(?<![\w-])" + re.escape(option) + r"(?![\w-])", help_text)]
        report["tools"][name]["required_options"] = list(required)
        report["tools"][name]["missing_options"] = missing
        if missing:
            raise PreflightError("{} help does not advertise required options: {}. Check the intended MINC environment.".format(
                name, ", ".join(missing)))


def run(config_path):
    with open(config_path, encoding="utf-8") as stream:
        config = json.load(stream)
    project = Path(config["project_path"])
    if not project.is_absolute():
        raise PreflightError("project_path must be absolute")
    quality = project / "Quality"
    quality.mkdir(parents=True, exist_ok=True)
    marker = quality / "preflight.passed"
    if marker.exists():
        marker.unlink()
    report = {
        "schema_version": 1, "status": "RUNNING", "started_utc": utc_now(),
        "config_path": str(Path(config_path).resolve()), "config_sha256": sha256(config_path),
        "config": config, "python": sys.version, "hostname": os.uname().nodename,
        "environment": {name: os.environ.get(name) for name in
                        ("PATH", "MINC_TOOLKIT", "MINC_FORCE_V2", "LD_LIBRARY_PATH", "PERL5LIB")},
        "files": [], "warnings": [],
        "scope": "Numeric, executable, common-grid and model-mask checks; not anatomical or landmark validation.",
        "determinant_convention_probe": "Not performed by preflight; nonlinear QC must verify its own convention.",
    }
    try:
        voxel_mm = float(config["voxel_mm"])
        if not math.isfinite(voxel_mm) or voxel_mm <= 0:
            raise PreflightError("voxel_mm must be finite and positive")
        specimens = config["specimens"]
        if (not isinstance(specimens, list) or len(specimens) < 2 or
                len(set(specimens)) != len(specimens) or
                any(not isinstance(spec, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", spec)
                    for spec in specimens)):
            raise PreflightError("specimens must contain at least two unique safe filename stems")
        average = Path(config["lm_average"])
        mask = Path(config["lm_mask"])
        if not average.is_absolute() or not mask.is_absolute():
            raise PreflightError("lm_average and lm_mask must be absolute paths")
        erosion_count = config.get("qc", {}).get("erosions", 2)
        if isinstance(erosion_count, bool) or not isinstance(erosion_count, int) or erosion_count < 0:
            raise PreflightError("qc.erosions must be a nonnegative integer")
        inputs = [("landmark_average", average), ("landmark_mask", mask)]
        inputs += [(spec, project / "Source" / "MNC" / (spec + ".mnc")) for spec in specimens]
        for role, path in inputs:
            if not path.is_file() or path.stat().st_size == 0:
                raise PreflightError("Missing or empty {} input: {}".format(role, path))
        masks_dir = project / "Source" / "Masks"
        masks_dir.mkdir(parents=True, exist_ok=True)
        registration_mask = masks_dir / "registration_mask.mnc"
        eroded_mask = masks_dir / "eroded_mask.mnc"
        if any(path.resolve() in (registration_mask.resolve(), eroded_mask.resolve()) for _, path in inputs):
            raise PreflightError("Input paths must not alias the generated model/QC mask outputs")
        inspect_tools(report)
        reference = geometry(average, voxel_mm)
        with tempfile.TemporaryDirectory(prefix="preflight_", dir=str(quality)) as work:
            for role, path in inputs:
                print("Checking {}: {}".format(role, path), flush=True)
                before = file_metadata(path)
                geom = geometry(path, voxel_mm)
                require_common_grid(geom, reference, path)
                record = {"role": role, "path": str(path), **before,
                          "geometry": geom, "sha256": sha256(path)}
                report["files"].append(record)
                record["invalid_voxels"] = invalid_voxels(path, geom["voxel_count"], work)
                stats = statistics(path)
                record["statistics"] = stats
                if stats["count"] != geom["voxel_count"]:
                    raise PreflightError("{} has only {} valid voxels of {}".format(path, stats["count"], geom["voxel_count"]))
                if role != "landmark_mask" and (stats["max"] <= stats["min"] or stats["stddev"] <= 0):
                    raise PreflightError("{} has no usable intensity variance".format(path))
                require_metadata(path, record)
            # Build into temporary paths and promote only valid masks.
            temp_registration = Path(work) / "registration_mask.mnc"
            temp_eroded = Path(work) / "eroded_mask.mnc"
            command(["minccalc", "-clobber", "-quiet", "-byte", "-unsigned", "-range", "0", "1",
                     "-expression", "A[0] > 0.5 ? 1 : 0", mask, temp_registration])
            if erosion_count:
                command(["mincmorph", "-clobber", "-byte", "-successive", "E" * erosion_count,
                         temp_registration, temp_eroded])
            else:
                shutil.copyfile(temp_registration, temp_eroded)
            report["masks"] = {}
            for key, path in (("registration", temp_registration), ("eroded", temp_eroded)):
                mask_stats = statistics(path)
                count = whole_number(numbers(command(["mincstats", "-quiet", "-count", "-floor", "0.5", path]).stdout,
                                               1, key + " mask count")[0], key + " mask count")
                if not count:
                    raise PreflightError(key + " mask is empty; check mask/erosion count")
                if mask_stats["min"] < 0 or mask_stats["max"] > 1:
                    raise PreflightError(key + " mask is not bounded by 0 and 1")
                report["masks"][key] = {"statistics": mask_stats, "foreground_voxels": count,
                                       "foreground_fraction": count / reference["voxel_count"],
                                       "sha256": sha256(path)}
            for record in report["files"]:
                if record["role"] == "landmark_mask":
                    continue
                masked = statistics(record["path"], temp_registration)
                record["model_mask_statistics"] = masked
                if masked["count"] != report["masks"]["registration"]["foreground_voxels"]:
                    raise PreflightError("Missing valid data under model mask: " + record["path"])
                if masked["max"] <= masked["min"] or masked["stddev"] <= 0:
                    raise PreflightError("No usable intensity variance under model mask: " + record["path"])
            for record in report["files"]:
                require_metadata(record["path"], record)
            temp_registration.replace(registration_mask)
            temp_eroded.replace(eroded_mask)
            report["masks"]["registration"]["path"] = str(registration_mask)
            report["masks"]["eroded"]["path"] = str(eroded_mask)
            report["masks"]["registration"].update(file_metadata(registration_mask))
            report["masks"]["eroded"].update(file_metadata(eroded_mask))
        report["status"] = "PASSED"
        report["finished_utc"] = utc_now()
        atomic_json(quality / "preflight.json", report)
        atomic_json(marker, {"run_id": config.get("run_id"), "config_sha256": report["config_sha256"],
                             "completed_utc": report["finished_utc"]})
        print("Preflight PASSED; anatomical alignment still requires visual review.", flush=True)
        return 0
    except Exception as exc:
        report["status"] = "FAILED"
        report["finished_utc"] = utc_now()
        report["error"] = str(exc)
        atomic_json(quality / "preflight.json", report)
        raise


def verify_snapshot(config_path):
    """Read-only resume check; does not execute MINC tools or rewrite artifacts.

    Hash the stored executable paths, so this check does not depend on the
    submitter's login PATH. The generated jobs must still bind the saved MINC
    environment before execution. Shared libraries and interpreter dependencies
    are not recursively fingerprinted.
    """
    try:
        with open(config_path, encoding="utf-8") as stream:
            config = json.load(stream)
        project = Path(config["project_path"])
        if not project.is_absolute():
            raise PreflightError("project_path must be absolute")
        quality = project / "Quality"
        with open(quality / "preflight.json", encoding="utf-8") as stream:
            report = json.load(stream)
        with open(quality / "preflight.passed", encoding="utf-8") as stream:
            marker = json.load(stream)
        config_hash = sha256(config_path)
        if report.get("status") != "PASSED":
            raise PreflightError("There is no successful saved preflight report")
        if report.get("config_sha256") != config_hash or marker.get("config_sha256") != config_hash:
            raise PreflightError("Configuration differs from the successful preflight snapshot")
        if marker.get("run_id") != config.get("run_id"):
            raise PreflightError("Preflight marker run_id differs from the requested run")
        records = report.get("files", [])
        expected_inputs = [("landmark_average", config["lm_average"]),
                           ("landmark_mask", config["lm_mask"])]
        expected_inputs += [(spec, str(project / "Source" / "MNC" / (spec + ".mnc")))
                            for spec in config["specimens"]]
        if [(record.get("role"), record.get("path")) for record in records] != expected_inputs:
            raise PreflightError("Recorded input manifest is incomplete or differs from config")
        for role in ("registration", "eroded"):
            record = report.get("masks", {}).get(role)
            expected_mask = project / "Source" / "Masks" / (
                "registration_mask.mnc" if role == "registration" else "eroded_mask.mnc")
            if not record or record.get("path") != str(expected_mask):
                raise PreflightError("Generated {} mask snapshot is missing/inconsistent".format(role))
            records.append(record)
        for name in TOOLS:
            record = report.get("tools", {}).get(name)
            if not record or not Path(record.get("path", "")).is_absolute():
                raise PreflightError("Recorded tool snapshot is missing/inconsistent: " + name)
            records.append(record)
        for record in records:
            path = Path(record["path"])
            if not path.is_file():
                raise PreflightError("Snapshot file is missing: " + str(path))
            require_metadata(path, record)
            # Always hash unchanged-metadata files too: identical size/timestamps
            # cannot establish unchanged contents.
            if sha256(path) != record.get("sha256"):
                raise PreflightError("Snapshot SHA256 differs: " + str(path))
            require_metadata(path, record)
        print("Resume snapshot verified: config, inputs, generated masks and stored tool executables are unchanged.", flush=True)
        return 0
    except (PreflightError, OSError, ValueError, KeyError, TypeError) as exc:
        raise PreflightError("Resume snapshot verification failed: {}. Do not resume this mixed state; create a new project for changed inputs/configuration/tools.".format(exc)) from exc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--verify-snapshot", action="store_true",
                        help="Read-only: verify the successful preflight snapshot before resume")
    args = parser.parse_args()
    try:
        return (verify_snapshot(Path(args.config)) if args.verify_snapshot else run(Path(args.config)))
    except (PreflightError, OSError, ValueError, KeyError, TypeError) as exc:
        print("ERROR: {}".format(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
