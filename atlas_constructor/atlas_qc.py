#!/usr/bin/env python3
"""Fail-closed native-grid QC for the atlas constructor (Python stdlib only).

This screens the ONE stored displacement field in each cumulative nonlinear
checkpoint. MINC mincblob -determinant reports det(I + grad(u)) - 1, so one is
added. Invert_Flag is recorded, never ignored or converted by merely taking a
reciprocal. These are stored-field grid-node metrics, NOT a full source-to-atlas
Jacobian map or a guarantee of positive Jacobians between nodes. The separately
reported source-to-LSQ12 affine determinant must be finite and positive.

Commands:
  python3 atlas_qc.py stage --config CONFIG --spec ID --stage 1
  python3 atlas_qc.py gate  --config CONFIG --stage 1

Stage records PASS/WARN/FAIL and returns zero if computation completed. Invalid
inputs or tool failures produce ERROR and a nonzero exit. The cohort gate accepts
PASS only, and creates Quality/Summary/NL1.passed only after all rows validate.
No image-similarity score is claimed: atlas construction changes the target at
each round, and zero-filled outside-mask correlations are not masked metrics.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
from datetime import datetime, timezone


SCHEMA = 1
FIELDS = [
    "run_id", "specimen", "stage", "profile", "status", "reasons",
    "grid_inverted", "affine_determinant", "magnitude_mean_mm", "magnitude_max_mm",
    "whole_count", "whole_J_min", "whole_J_max", "whole_J_mean",
    "whole_fold_count", "whole_fold_percent", "whole_low_percent", "whole_high_percent",
    "whole_boundary_excluded_count",
    "eroded_count", "eroded_J_min", "eroded_J_max", "eroded_J_mean",
    "eroded_fold_count", "eroded_fold_percent", "eroded_low_percent", "eroded_high_percent",
    "eroded_boundary_excluded_count",
]


def now():
    return datetime.now(timezone.utc).isoformat()


def require_file(path):
    path = Path(path)
    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError(f"Missing or empty file: {path}")
    return path


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_write(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    try:
        temporary.write_text(text, encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def run(*args):
    command = [str(x) for x in args]
    print("+ " + shlex.join(command), flush=True)
    result = subprocess.run(command, text=True, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, check=False)
    if result.stderr:
        print(result.stderr, file=sys.stderr, end="" if result.stderr.endswith("\n") else "\n")
    if result.returncode:
        raise RuntimeError(f"Command exited {result.returncode}: {shlex.join(command)}")
    return result.stdout.strip()


def scalar(*args, count=False):
    output = run(*args)
    parts = output.split()
    if len(parts) != 1:
        raise ValueError(f"Expected exactly one numeric result, got {output!r}: {args[0]}")
    try:
        value = float(parts[0])
    except ValueError as exc:
        raise ValueError(f"Nonnumeric result: {output!r}") from exc
    if not math.isfinite(value):
        raise ValueError(f"Nonfinite result: {output!r}")
    if count:
        if value < 0 or not value.is_integer():
            raise ValueError(f"Invalid voxel count: {output!r}")
        return int(value)
    return value


def stat(path, flag, mask=None, *limits, count=False):
    command = ["mincstats", "-quiet", flag]
    if mask is not None:
        command += ["-mask", str(mask), "-mask_range", "0.5,1.5"]
    command += [str(v) for v in limits] + [str(path)]
    return scalar(*command, count=count)


def reject_invalid_volume(path, temporary):
    """Detect MINC missing values and numeric overflow instead of skipping them.

    isnan() recognizes MINC invalid-data sentinels; the explicit large-value test
    also catches infinities. 1e100 is far beyond a physically meaningful value.
    """
    run("minccalc", "-clobber", "-quiet", "-byte", "-unsigned", "-range", "0", "1",
        "-expression", "isnan(A[0]) ? 1 : ((abs(A[0]) > 1.0e100) ? 1 : 0)",
        path, temporary)
    invalid = stat(temporary, "-sum", count=True)
    Path(temporary).unlink(missing_ok=True)
    if invalid:
        raise ValueError(f"{invalid} invalid/nonfinite samples in {path}")


def transform_blocks(path):
    text = require_file(path).read_text(encoding="utf-8")
    # MNI XFM comment lines begin with %. Generated names cannot contain line breaks.
    text = re.sub(r"(?m)^\s*%.*$", "", text)
    starts = list(re.finditer(r"\bTransform_Type\s*=\s*([A-Za-z_]+)\s*;", text))
    if not starts:
        raise ValueError(f"No recognized transform blocks in {path}")
    blocks = []
    for i, match in enumerate(starts):
        body = text[match.end(): starts[i + 1].start() if i + 1 < len(starts) else len(text)]
        flags = re.findall(r"\bInvert_Flag\s*=\s*([^;]+)\s*;", body)
        if len(flags) > 1 or (flags and flags[0].strip().lower() not in {"true", "false"}):
            raise ValueError(f"Invalid/duplicate Invert_Flag in {path}")
        blocks.append((match.group(1), body, bool(flags and flags[0].strip().lower() == "true")))
    return blocks


def linear_determinant(body, inverted):
    matches = re.findall(r"\bLinear_Transform\s*=\s*([^;]+);", body)
    if len(matches) != 1:
        raise ValueError("Linear transform must contain exactly one 3 x 4 matrix")
    values = [float(v) for v in matches[0].split()]
    if len(values) != 12 or not all(math.isfinite(v) for v in values):
        raise ValueError("Linear transform matrix is not a finite 3 x 4 matrix")
    a, b, c, _, d, e, f, _, g, h, i, _ = values
    det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
    if not math.isfinite(det) or det <= 0:
        raise ValueError(f"Nonpositive/nonfinite affine determinant: {det}")
    effective = 1.0 / det if inverted else det
    if not math.isfinite(effective) or effective <= 0:
        raise ValueError(f"Invalid effective affine determinant: {effective}")
    return effective


def affine_determinant(path):
    determinant = 1.0
    for kind, body, inverted in transform_blocks(path):
        if kind != "Linear":
            raise ValueError(f"Expected affine-only transform in {path}, found {kind}")
        determinant *= linear_determinant(body, inverted)
    if not math.isfinite(determinant) or determinant <= 0:
        raise ValueError(f"Nonpositive/nonfinite cumulative affine determinant in {path}")
    return determinant


def stored_grid(path):
    grids = []
    auxiliary_linear = []
    for kind, body, inverted in transform_blocks(path):
        if kind == "Linear":
            auxiliary_linear.append(linear_determinant(body, inverted))
            continue
        if kind != "Grid_Transform":
            raise ValueError(f"Unsupported transform type {kind} in {path}")
        names = re.findall(r'\bDisplacement_Volume\s*=\s*(?:"([^"\n]+)"|([^;\n]+))\s*;', body)
        if len(names) != 1:
            raise ValueError(f"Expected exactly one Displacement_Volume in grid block: {path}")
        filename = (names[0][0] or names[0][1]).strip()
        grid = Path(filename)
        if not grid.is_absolute():
            grid = Path(path).parent / grid
        grids.append((require_file(grid).resolve(), inverted))
    if len(grids) != 1:
        raise ValueError(f"Native-grid QC requires exactly one Grid_Transform; found {len(grids)} in {path}")
    return grids[0][0], grids[0][1], auxiliary_linear


def validate_grid_geometry(grid):
    """mincblob does not implement oblique/permuted direction-cosine handling."""
    dimensions = run("mincinfo", "-vardims", "image", grid).split()
    expected = {"xspace", "yspace", "zspace", "vector_dimension"}
    if len(dimensions) != 4 or set(dimensions) != expected:
        raise ValueError(f"Expected one three-component 3D deformation grid: {dimensions}")
    if scalar("mincinfo", "-dimlength", "vector_dimension", grid, count=True) != 3:
        raise ValueError("Deformation grid vector_dimension must have length 3")
    geometry = {}
    for index, dim in enumerate(("xspace", "yspace", "zspace")):
        default = [int(i == index) for i in range(3)]
        attributes = run("mincinfo", "-varatts", dim, grid).split()
        direction = ([float(v) for v in run("mincinfo", "-attvalue", f"{dim}:direction_cosines", grid).split()]
                     if "direction_cosines" in attributes else default)
        if len(direction) != 3 or any(not math.isfinite(v) or abs(v - d) > 1e-7
                                      for v, d in zip(direction, default)):
            raise ValueError(f"mincblob native-grid QC supports canonical axis directions only; {dim}={direction}")
        length = scalar("mincinfo", "-dimlength", dim, grid, count=True)
        step = scalar("mincinfo", "-attvalue", f"{dim}:step", grid)
        start = scalar("mincinfo", "-attvalue", f"{dim}:start", grid)
        if length < 3 or step == 0:
            raise ValueError(f"Invalid differentiation geometry for {dim}: size={length}, step={step}")
        geometry[dim] = {"length": length, "step": step, "start": start, "direction_cosines": direction}
    return geometry


def check_zero_field_convention(grid, prefix):
    zero = Path(str(prefix) + "_zero_probe_temporary.mnc")
    result = Path(str(prefix) + "_zero_det_probe_temporary.mnc")
    try:
        run("minccalc", "-clobber", "-quiet", "-float", "-expression", "A[0] * 0.0", grid, zero)
        run("mincblob", "-clobber", "-determinant", zero, result)
        low, high = stat(result, "-min"), stat(result, "-max")
        if max(abs(low), abs(high)) > 1e-7:
            raise ValueError(f"Unexpected local mincblob determinant convention: zero-field min/max {low}/{high}")
        return {"zero_field_delta_min": low, "zero_field_delta_max": high,
                "interpretation": "mincblob determinant output plus one"}
    finally:
        zero.unlink(missing_ok=True)
        result.unlink(missing_ok=True)


def interior_grid_mask(jacobian, geometry, prefix):
    """Remove mincblob's uncomputed outermost plane in EACH spatial dimension."""
    whole = Path(str(prefix) + "_ones_temporary.mnc")
    cropped = Path(str(prefix) + "_interior_crop_temporary.mnc")
    interior = Path(str(prefix) + "_valid_derivative_interior.mnc")
    try:
        run("minccalc", "-clobber", "-quiet", "-byte", "-unsigned", "-range", "0", "1",
            "-expression", "1", jacobian, whole)
        command = ["mincreshape", "-clobber", "-quiet"]
        for dim in ("xspace", "yspace", "zspace"):
            command += ["-dimrange", f"{dim}=1,{geometry[dim]['length'] - 2}"]
        run(*command, whole, cropped)
        run("mincresample", "-clobber", "-quiet", "-nearest_neighbour", "-byte", "-unsigned",
            "-nofill", "-like", jacobian, cropped, interior)
        expected = math.prod(geometry[dim]["length"] - 2 for dim in geometry)
        observed = stat(interior, "-count", None, "-floor", "0.5", "-ceil", "1.5", count=True)
        if expected != observed:
            raise ValueError(f"Derivative-interior mask count mismatch: expected {expected}, got {observed}")
        return interior
    finally:
        whole.unlink(missing_ok=True)
        cropped.unlink(missing_ok=True)


def metrics(jacobian, mask):
    count = stat(mask, "-count", None, "-floor", "0.5", "-ceil", "1.5", count=True)
    if count <= 0:
        raise ValueError(f"Empty anatomical mask on native deformation grid: {mask}")
    jac_count = stat(jacobian, "-count", mask, count=True)
    if jac_count != count:
        raise ValueError(f"Jacobian/mask valid sample mismatch: {jac_count} != {count}")
    fold = stat(jacobian, "-count", mask, "-ceil", "0", count=True)
    low = stat(jacobian, "-count", mask, "-ceil", "0.5", count=True)
    high = stat(jacobian, "-count", mask, "-floor", "2", count=True)
    if not 0 <= fold <= low <= count or not 0 <= high <= count:
        raise ValueError("Invalid Jacobian distribution counts")
    result = {
        "count": count,
        "J_min": stat(jacobian, "-min", mask),
        "J_max": stat(jacobian, "-max", mask),
        "J_mean": stat(jacobian, "-mean", mask),
        "fold_count": fold, "fold_percent": 100.0 * fold / count,
        "low_percent": 100.0 * low / count, "high_percent": 100.0 * high / count,
    }
    if not result["J_min"] <= result["J_mean"] <= result["J_max"]:
        raise ValueError("Inconsistent Jacobian minimum/mean/maximum")
    return result


def classify(whole, eroded, qc):
    failures = []
    warnings = []
    if eroded["fold_count"] or eroded["J_min"] <= 0:
        failures.append("nonpositive_J_in_eroded_mask")
    elif eroded["J_min"] <= float(qc.get("min_fail", 0.01)):
        failures.append("near_singular_eroded_J_min")
    if whole["fold_count"] or whole["J_min"] <= 0:
        warnings.append("nonpositive_J_in_whole_mask")
    if eroded["low_percent"] > float(qc.get("low_pct_warn", 5.0)):
        warnings.append("eroded_low_J_percent")
    if eroded["high_percent"] > float(qc.get("high_pct_warn", 2.0)):
        warnings.append("eroded_high_J_percent")
    if 0 < eroded["J_min"] < float(qc.get("min_warn", 0.05)):
        warnings.append("low_positive_eroded_J_min")
    if whole.get("boundary_excluded_count", 0) or eroded.get("boundary_excluded_count", 0):
        warnings.append("anatomical_mask_reaches_grid_derivative_boundary")
    return ("FAIL" if failures else "WARN" if warnings else "PASS", failures + warnings)


def row_text(records, header=True):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=FIELDS, delimiter="\t", lineterminator="\n",
                            extrasaction="ignore")
    if header:
        writer.writeheader()
    for record in records:
        row = dict(record)
        row["reasons"] = ";".join(record.get("reasons", [])) or "."
        writer.writerow(row)
    return stream.getvalue()


def fingerprint(path, digest=False):
    path = require_file(path).resolve()
    st = path.stat()
    result = {"path": str(path), "size": st.st_size, "mtime_ns": st.st_mtime_ns}
    if digest:
        result["sha256"] = sha256(path)
    return result


def verify_fingerprint(saved):
    return saved == fingerprint(saved["path"], digest="sha256" in saved)


def stage_qc(config, config_hash, spec, stage):
    project = Path(config["project_path"])
    quality = project / "Quality/Jacobian"
    quality.mkdir(parents=True, exist_ok=True)
    summary = project / "Quality/Summary"
    summary.mkdir(parents=True, exist_ok=True)
    (summary / f"NL{stage}.passed").unlink(missing_ok=True)
    prefix = quality / f"{spec}_NL{stage}"
    record_path = Path(str(prefix) + ".json")
    table_path = Path(str(prefix) + ".tsv")
    record_path.unlink(missing_ok=True)
    table_path.unlink(missing_ok=True)
    record = {
        "schema": SCHEMA, "run_id": config["run_id"], "config_sha256": config_hash,
        "specimen": spec, "stage": stage, "profile": config["profile"],
        "created_utc": now(), "status": "ERROR", "reasons": [],
        "schedule": config["schedule"]["nl"][stage - 1],
        "scope": "one_stored_displacement_field_native_grid_nodes_not_full_chain_morphometry",
    }
    try:
        xfm = require_file(project / "nl/XFM" / f"{spec}_nl_{stage}.xfm")
        affine = require_file(project / "lsq12/XFM" / f"{spec}_origtolsq12.xfm")
        cumulative = require_file(project / "nl/XFM" / f"{spec}_origtonl_{stage}.xfm")
        warped = require_file(project / "nl/MNC" / f"{spec}_nl_{stage}.mnc")
        mask = require_file(project / "Source/Masks/registration_mask.mnc")
        eroded = require_file(project / "Source/Masks/eroded_mask.mnc")
        grid, inverted, auxiliary = stored_grid(xfm)
        record["grid_inverted"] = inverted
        record["grid_path"] = str(grid)
        geometry = validate_grid_geometry(grid)
        record["grid_geometry"] = geometry
        record["excluded_grid_boundary_nodes_per_side"] = 1
        record["auxiliary_nl_linear_determinants"] = auxiliary
        record["affine_determinant"] = affine_determinant(affine)
        record["input_fingerprints"] = [fingerprint(p, digest=p.suffix == ".xfm")
                                        for p in (xfm, affine, cumulative, grid, warped, mask, eroded)]
        paths = {name: Path(str(prefix) + suffix) for name, suffix in {
            "magnitude": "_magnitude.mnc", "delta": "_determinant_minus_1.mnc",
            "jacobian": "_jacobian.mnc", "whole_mask": "_mask_like_grid.mnc",
            "eroded_mask": "_eroded_mask_like_grid.mnc", "folds": "_fold_J_le_0.mnc",
            "lowj": "_low_J_le_0.5.mnc", "invalid": "_invalid_temporary.mnc",
        }.items()}
        reject_invalid_volume(grid, paths["invalid"])
        record["mincblob_convention_probe"] = check_zero_field_convention(grid, prefix)
        run("mincblob", "-clobber", "-magnitude", grid, paths["magnitude"])
        run("mincblob", "-clobber", "-determinant", grid, paths["delta"])
        run("minccalc", "-clobber", "-quiet", "-float", "-expression", "A[0] + 1.0",
            paths["delta"], paths["jacobian"])
        interior = interior_grid_mask(paths["jacobian"], geometry, prefix)
        paths["derivative_interior"] = interior
        boundary_excluded = {}
        for src, dest in ((mask, paths["whole_mask"]), (eroded, paths["eroded_mask"])):
            temporary = Path(str(dest) + ".resample_temporary.mnc")
            run("mincresample", "-clobber", "-quiet", "-nearest_neighbour", "-byte", "-unsigned",
                "-nofill", "-like", paths["jacobian"], src, temporary)
            reject_invalid_volume(temporary, paths["invalid"])
            before = stat(temporary, "-count", None, "-floor", "0.5", "-ceil", "1.5", count=True)
            run("minccalc", "-clobber", "-quiet", "-byte", "-unsigned", "-range", "0", "1",
                "-expression", "(A[0] > 0.5 && A[1] > 0.5) ? 1 : 0", temporary, interior, dest)
            after = stat(dest, "-count", None, "-floor", "0.5", "-ceil", "1.5", count=True)
            if after > before:
                raise ValueError("Boundary exclusion unexpectedly increased the anatomical mask")
            boundary_excluded[str(dest)] = before - after
            temporary.unlink(missing_ok=True)
        for name in ("jacobian", "magnitude", "whole_mask", "eroded_mask"):
            reject_invalid_volume(paths[name], paths["invalid"])
        for name, cutoff in (("folds", "0.0"), ("lowj", "0.5")):
            run("minccalc", "-clobber", "-quiet", "-byte", "-unsigned", "-range", "0", "1",
                "-expression", f"(A[0] <= {cutoff} && A[1] > 0.5) ? 1 : 0",
                paths["jacobian"], paths["whole_mask"], paths[name])
        whole = metrics(paths["jacobian"], paths["whole_mask"])
        inner = metrics(paths["jacobian"], paths["eroded_mask"])
        whole["boundary_excluded_count"] = boundary_excluded[str(paths["whole_mask"])]
        inner["boundary_excluded_count"] = boundary_excluded[str(paths["eroded_mask"])]
        for name, values in (("whole", whole), ("eroded", inner)):
            record.update({f"{name}_{key}": value for key, value in values.items()})
        record["magnitude_mean_mm"] = stat(paths["magnitude"], "-mean", paths["whole_mask"])
        record["magnitude_max_mm"] = stat(paths["magnitude"], "-max", paths["whole_mask"])
        if record["magnitude_mean_mm"] < 0 or record["magnitude_max_mm"] < record["magnitude_mean_mm"]:
            raise ValueError("Invalid displacement magnitude statistics")
        record["status"], record["reasons"] = classify(whole, inner, config["qc"])
        record["products"] = {k: str(v) for k, v in paths.items() if k != "invalid"}
        record["completed_utc"] = now()
    except Exception as exc:
        record["status"] = "ERROR"
        record["reasons"] = [f"{type(exc).__name__}: {exc}"]
        atomic_write(record_path, json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + "\n")
        atomic_write(table_path, row_text([record]))
        raise
    atomic_write(record_path, json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + "\n")
    atomic_write(table_path, row_text([record]))
    print(f"{spec} NL{stage}: {record['status']}; {'; '.join(record['reasons']) or 'native-grid checks passed'}")


def cohort_gate(config, config_hash, stage):
    project = Path(config["project_path"])
    summary = project / "Quality/Summary"
    summary.mkdir(parents=True, exist_ok=True)
    marker = summary / f"NL{stage}.passed"
    marker.unlink(missing_ok=True)
    records, errors = [], []
    for spec in config["specimens"]:
        path = project / "Quality/Jacobian" / f"{spec}_NL{stage}.json"
        try:
            record = json.loads(require_file(path).read_text(encoding="utf-8"))
            if any(record.get(key) != value for key, value in {
                "schema": SCHEMA, "run_id": config["run_id"], "config_sha256": config_hash,
                "specimen": spec, "stage": stage, "profile": config["profile"],
            }.items()):
                raise ValueError("QC identity/configuration does not match this run")
            for key in FIELDS:
                if key not in record:
                    raise ValueError(f"Incomplete QC record: missing {key}")
            numeric = FIELDS[FIELDS.index("affine_determinant"):]
            if any(isinstance(record[k], bool) or not isinstance(record[k], (int, float))
                   or not math.isfinite(record[k]) for k in numeric):
                raise ValueError("Nonfinite/nonnumeric QC metric in record")
            if not record.get("input_fingerprints") or not all(verify_fingerprint(p) for p in record["input_fingerprints"]):
                raise ValueError("QC inputs changed after metrics were calculated")
            if record["status"] != "PASS":
                errors.append(f"{spec}: {record['status']} ({'; '.join(record.get('reasons', []))})")
            records.append(record)
        except Exception as exc:
            errors.append(f"{spec}: ERROR ({exc})")
            records.append({"run_id": config["run_id"], "specimen": spec, "stage": stage,
                            "profile": config["profile"], "status": "ERROR", "reasons": [str(exc)]})
    atomic_write(summary / f"NL{stage}_cohort_summary.tsv", row_text(records))
    report = {"run_id": config["run_id"], "config_sha256": config_hash, "stage": stage,
              "created_utc": now(), "cohort_size": len(config["specimens"]),
              "status": "BLOCKED" if errors else "PASS", "errors": errors}
    atomic_write(summary / f"NL{stage}_gate.json", json.dumps(report, indent=2) + "\n")
    if errors:
        raise RuntimeError("Cohort gate blocked before averaging:\n" + "\n".join(errors))
    atomic_write(marker, json.dumps(report, indent=2) + "\n")
    print(f"NL{stage}: all {len(records)} specimens PASS; cohort averaging may proceed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    subparsers = parser.add_subparsers(dest="command", required=True)
    for command in ("stage", "gate"):
        sub = subparsers.add_parser(command)
        sub.add_argument("--config", required=True, type=Path)
        sub.add_argument("--stage", required=True, type=int)
        if command == "stage":
            sub.add_argument("--spec", required=True)
    args = parser.parse_args()
    config = json.loads(require_file(args.config).read_text(encoding="utf-8"))
    qc = config["qc"]
    fail, warn = float(qc.get("min_fail", 0.01)), float(qc.get("min_warn", 0.05))
    if not math.isfinite(fail) or not math.isfinite(warn) or not 0 < fail < warn:
        raise ValueError("QC requires finite thresholds 0 < min_fail < min_warn")
    for key, default in (("low_pct_warn", 5.0), ("high_pct_warn", 2.0)):
        value = float(qc.get(key, default))
        if not math.isfinite(value) or not 0 <= value <= 100:
            raise ValueError(f"Invalid percentage threshold {key}")
    if not 1 <= args.stage <= len(config["schedule"]["nl"]) <= 4:
        raise ValueError("Stage is outside the generated NL1-NL4 schedule")
    specimens = config["specimens"]
    if not specimens or len(set(specimens)) != len(specimens):
        raise ValueError("Specimen list must be nonempty and unique")
    if any(not isinstance(s, str) or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", s) is None
           for s in specimens):
        raise ValueError("Unsafe specimen identifier")
    if args.command == "stage":
        if args.spec not in specimens:
            raise ValueError("Specimen is not in the immutable run configuration")
        stage_qc(config, sha256(args.config), args.spec, args.stage)
    else:
        cohort_gate(config, sha256(args.config), args.stage)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
