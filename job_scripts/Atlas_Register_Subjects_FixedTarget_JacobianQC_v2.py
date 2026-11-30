#!/usr/bin/env python3
"""
Atlas_Register_Subjects_FixedTarget_JacobianQC_v2.py
====================================================

Generate SLURM scripts for fixed-target MINC subject-to-atlas registration with
stage-wise nonlinear outputs and Jacobian quality control.

The generator supports two scientifically distinct pilot branches:

  full
      Start from the pre-LSQ6, landmark-initialized/preprocessed source images.
      Estimate new fixed-target LSQ6, LSQ12, and nonlinear transforms.

  reuse_affine
      Start from the same original source images but import an existing
      source->atlas affine transform for each specimen. Reconstruct an UNMASKED
      LSQ12-space image in the new project, then estimate only a new fixed-target
      nonlinear transform. The final transform remains source->atlas because the
      imported affine is concatenated with the new nonlinear transform.

Important design choices
------------------------
* The atlas is fixed at every registration level.
* Registration inputs are unmasked; only the target/model mask is supplied.
* Each nonlinear level is a separate checkpoint and writes a cumulative XFM,
  a one-resampling source->atlas image, and Jacobian QC products.
* The script never silently chooses a different final nonlinear stage for each
  subject. Pilot mode records PASS/WARN/FAIL without stopping. Production mode
  stops the cohort before the next level if any subject fails the hard gate.
* Schedules are scaled from a documented 0.027-mm reference schedule using the
  user-entered atlas voxel size. Therefore, the comments and filenames always
  reflect the actual requested resolution.
* The conservative_v1 hyperparameters are a validated pilot baseline through
  NL3 for the current zfhx test set, not a universal optimum.
* conservative_v2_intermediate keeps NL1-NL3 identical to conservative_v1 and
  changes only the fourth-stage spatial geometry. It is an experimental test
  of a more gradual refinement between NL3 and the original fine NL4 grid.
* Select one uniform profile and one uniform final stage for the entire cohort
  after pilot QC. Never choose a different endpoint per specimen.

Generated scripts
-----------------
atlas_prepare.sh
prepare_reuse_affine_array.sh              (reuse_affine mode only)
lsq6_specimen_array.sh                     (full mode only)
lsq12_specimen_array.sh                    (full mode only)
nl_stage_1_array.sh ... nl_stage_N_array.sh
nl_stage_1_gate.sh  ... nl_stage_N_gate.sh
finalize_selected_stage.sh
run_pipeline.sh

The nonlinear QC table includes whole-mask and eroded-mask Jacobian metrics,
displacement magnitude, masked image RMSE/correlation, and a PASS/WARN/FAIL
status. Fold and low-Jacobian masks are retained for visual inspection.
"""

from __future__ import annotations

import math
import os
import shlex
from pathlib import Path
from typing import Any


# -----------------------------------------------------------------------------
# Prompt helpers
# -----------------------------------------------------------------------------


def prompt_text(message: str, default: str | None = None) -> str:
    suffix = f" [{default}]" if default is not None else ""
    value = input(f"{message}{suffix}: ").strip()
    if value:
        return value
    if default is not None:
        return default
    raise ValueError(f"A value is required for: {message}")


def prompt_float(message: str, default: float) -> float:
    while True:
        raw = prompt_text(message, str(default))
        try:
            value = float(raw)
        except ValueError:
            print(f"Please enter a numeric value, not {raw!r}.")
            continue
        if not math.isfinite(value) or value <= 0:
            print("Value must be finite and greater than zero.")
            continue
        return value


def prompt_int(message: str, default: int, minimum: int, maximum: int) -> int:
    while True:
        raw = prompt_text(message, str(default))
        try:
            value = int(raw)
        except ValueError:
            print(f"Please enter an integer, not {raw!r}.")
            continue
        if minimum <= value <= maximum:
            return value
        print(f"Value must be between {minimum} and {maximum}.")


def prompt_choice(message: str, choices: tuple[str, ...], default: str) -> str:
    choices_text = "/".join(choices)
    while True:
        value = prompt_text(f"{message} ({choices_text})", default).lower()
        if value in choices:
            return value
        print(f"Choose one of: {', '.join(choices)}")


def q(value: str | Path) -> str:
    """Shell-quote a fixed value embedded in a generated script."""
    return shlex.quote(str(value))


def mm(value: float) -> str:
    """Stable compact millimetre formatting for commands and filenames."""
    return f"{value:.3f}"


# -----------------------------------------------------------------------------
# User configuration
# -----------------------------------------------------------------------------

PROJECT_NAME = prompt_text("Project name", "fixed_target_pilot")
CLUSTER_ROOT = prompt_text(
    "Cluster parent directory",
    "/ix1/rgreen/mdj72/common_space_analysis/fixed_target_pilots",
).rstrip("/")
PROJECT_PATH = f"{CLUSTER_ROOT}/{PROJECT_NAME}/"

LOCAL_SCRIPT_PATH = Path(
    prompt_text("Local directory in which generated scripts will be written", ".")
).expanduser().resolve()
LOCAL_SCRIPT_PATH.mkdir(parents=True, exist_ok=True)
os.chdir(LOCAL_SCRIPT_PATH)

SPECIMEN_LIST = Path(prompt_text("Local specimen-list file (one ID per line)"))
if not SPECIMEN_LIST.is_file():
    raise FileNotFoundError(f"Specimen list does not exist: {SPECIMEN_LIST}")

with SPECIMEN_LIST.open("r", encoding="utf-8") as handle:
    SPECIMEN_IDS = [
        line.strip()
        for line in handle
        if line.strip() and not line.lstrip().startswith("#")
    ]

if not SPECIMEN_IDS:
    raise ValueError("The specimen list contains no usable IDs.")
if len(SPECIMEN_IDS) != len(set(SPECIMEN_IDS)):
    raise ValueError("The specimen list contains duplicate IDs.")

ATLAS_FILENAME = prompt_text("Fixed atlas filename", "Landmarking_2_Atlas_refined.mnc")
ATLAS_MASK_FILENAME = prompt_text("Fixed-atlas binary registration-mask filename", "LM_average_mask.mnc")
ATLAS_VOXEL_MM = prompt_float("Nominal isotropic atlas voxel size in mm", 0.024)

START_MODE = prompt_choice(
    "Registration start mode",
    ("full", "reuse_affine"),
    "full",
)

IMPORTED_AFFINE_DIR = ""
if START_MODE == "reuse_affine":
    IMPORTED_AFFINE_DIR = prompt_text(
        "Cluster directory containing <SPEC>_origtolsq12.xfm",
        "/ix1/rgreen/mdj72/zfhx_registration/lsq12/XFM",
    ).rstrip("/")

PROFILE_NAME = prompt_choice(
    "Nonlinear hyperparameter profile",
    ("conservative_v1", "conservative_v2_intermediate", "legacy_control"),
    "conservative_v1",
)
MAX_NL_STAGE = prompt_int("Highest nonlinear level to generate", 3, 1, 4)
RUN_LABEL = prompt_text(
    "Run label recorded in configuration and final manifests",
    f"{PROJECT_NAME}__{START_MODE}__{PROFILE_NAME}__NL{MAX_NL_STAGE}",
)
if "\t" in RUN_LABEL or "\n" in RUN_LABEL:
    raise ValueError("Run label may not contain tabs or newlines.")
QC_MODE = prompt_choice("QC gate mode", ("pilot", "production"), "pilot")

# QC thresholds are deliberately exposed. In production, a hard failure in the
# eroded anatomical mask stops the cohort before the next nonlinear level.
MASK_EROSIONS = prompt_int("Number of atlas-mask erosions for interior QC", 2, 0, 10)
WHOLE_FOLD_PERCENT_WARN = prompt_float(
    "Whole-mask fold percentage that triggers WARN", 0.01
)
ERODED_FOLD_PERCENT_FAIL = float(
    prompt_text("Eroded-mask fold percentage that triggers FAIL", "0.0")
)
LOW_J_PERCENT_WARN = prompt_float(
    "Eroded-mask percentage with J <= 0.5 that triggers WARN", 5.0
)
HIGH_J_PERCENT_WARN = prompt_float(
    "Eroded-mask percentage with J >= 2 that triggers WARN", 2.0
)
ERODED_J_MIN_FAIL = prompt_float(
    "Positive eroded-mask J minimum at or below which to FAIL", 0.01
)
POSITIVE_J_MIN_WARN = prompt_float(
    "Positive eroded-mask J minimum below which to WARN", 0.05
)
if POSITIVE_J_MIN_WARN <= ERODED_J_MIN_FAIL:
    raise ValueError(
        "POSITIVE_J_MIN_WARN must be greater than ERODED_J_MIN_FAIL."
    )

# Cluster parameters
SLURM_ACCOUNT = prompt_text("SLURM account", "mmarazita")
ARRAY_THROTTLE = prompt_int("Maximum concurrent array tasks", 12, 1, 200)
N_NODES = "1"
ATLAS_TIME, ATLAS_MEM = "03:00:00", "16000M"
LSQ6_TIME, LSQ6_MEM = "08:00:00", "30000M"
LSQ12_TIME, LSQ12_MEM = "12:00:00", "30000M"
NL_TIME, NL_MEM = "36:00:00", "30000M"
MASTER_TIME, MASTER_MEM = "07-00:00:00", "2000M"


# -----------------------------------------------------------------------------
# Resolution-aware schedules
# -----------------------------------------------------------------------------

# Ratios are taken from the documented 0.027-mm fixed-target schedule. Scaling
# by ATLAS_VOXEL_MM keeps the schedule tied to the actual target resolution.
REF_VOXEL_MM = 0.027


def scaled(reference_value: float) -> float:
    return reference_value * (ATLAS_VOXEL_MM / REF_VOXEL_MM)


LSQ6_LEVELS = [
    {"step": scaled(0.130), "simplex": scaled(0.300), "tol": 0.005},
    {"step": scaled(0.067), "simplex": scaled(0.208), "tol": 0.002},
    {"step": scaled(0.030), "simplex": scaled(0.123), "tol": 0.001},
]

LSQ12_LEVELS = [
    {"step": scaled(0.039), "simplex": scaled(0.378), "tol": 0.005},
    {"step": scaled(0.030), "simplex": scaled(0.189), "tol": 0.002},
    {"step": scaled(0.027), "simplex": scaled(0.130), "tol": 0.001},
]

# The standard NL4 geometry halves both step and lattice relative to NL3.
# At 0.024 mm this jumps from approximately 0.137/0.412 mm to
# 0.069/0.205 mm. conservative_v2_intermediate changes only the NL4 geometry
# to approximately 0.091/0.275 mm at 0.024 mm. Controls remain identical to
# conservative_v1, making this a geometry ablation rather than a broad sweep.
if PROFILE_NAME == "conservative_v2_intermediate":
    nl4_ref_step = 0.102
    nl4_ref_lattice = 0.309
else:
    nl4_ref_step = 0.078
    nl4_ref_lattice = 0.231

NL_GEOMETRY = [
    {
        "stage": 1,
        "step": scaled(0.309),
        "lattice": scaled(0.927),
        "simplex": scaled(0.771),
    },
    {
        "stage": 2,
        "step": scaled(0.231),
        "lattice": scaled(0.618),
        "simplex": scaled(0.771),
    },
    {
        "stage": 3,
        "step": scaled(0.154),
        "lattice": scaled(0.464),
        "simplex": scaled(0.771),
    },
    {
        "stage": 4,
        "step": scaled(nl4_ref_step),
        "lattice": scaled(nl4_ref_lattice),
        "simplex": scaled(0.464),
    },
]

# legacy_control reproduces the current fixed-target generator's nonlinear
# controls. conservative_v1 intentionally lowers update weight and the
# similarity/cost ratio and reduces fine-stage iterations. It is a pilot profile
# and must be validated on representative specimens before cohort production.
NL_PROFILES: dict[str, list[dict[str, float | int]]] = {
    "legacy_control": [
        {"iterations": 20, "weight": 0.80, "stiffness": 0.980, "cost_ratio": 0.80},
        {"iterations": 10, "weight": 0.80, "stiffness": 0.980, "cost_ratio": 0.80},
        {"iterations": 8, "weight": 0.80, "stiffness": 0.980, "cost_ratio": 0.80},
        {"iterations": 6, "weight": 0.80, "stiffness": 0.980, "cost_ratio": 0.80},
    ],
    "conservative_v1": [
        {"iterations": 12, "weight": 0.60, "stiffness": 0.980, "cost_ratio": 0.50},
        {"iterations": 8, "weight": 0.55, "stiffness": 0.985, "cost_ratio": 0.50},
        {"iterations": 5, "weight": 0.50, "stiffness": 0.990, "cost_ratio": 0.45},
        {"iterations": 3, "weight": 0.45, "stiffness": 0.995, "cost_ratio": 0.40},
    ],
    # Same controls as conservative_v1; only NL4 spatial geometry differs.
    "conservative_v2_intermediate": [
        {"iterations": 12, "weight": 0.60, "stiffness": 0.980, "cost_ratio": 0.50},
        {"iterations": 8, "weight": 0.55, "stiffness": 0.985, "cost_ratio": 0.50},
        {"iterations": 5, "weight": 0.50, "stiffness": 0.990, "cost_ratio": 0.45},
        {"iterations": 3, "weight": 0.45, "stiffness": 0.995, "cost_ratio": 0.40},
    ],
}

NL_LEVELS: list[dict[str, Any]] = []
for geometry, controls in zip(NL_GEOMETRY, NL_PROFILES[PROFILE_NAME], strict=True):
    level = {**geometry, **controls, "max_def": 1.0, "sub_lattice": 6}
    NL_LEVELS.append(level)


# -----------------------------------------------------------------------------
# Cluster paths
# -----------------------------------------------------------------------------

SCRIPTS = PROJECT_PATH + "Scripts/"
QUALITY = PROJECT_PATH + "Quality/"
QUALITY_JAC = QUALITY + "Jacobian/"
QUALITY_LOGS = QUALITY + "logs/"
QUALITY_SUMMARY = QUALITY + "Summary/"
QUALITY_STATUS = QUALITY + "Status/"
ATLAS_DIR = PROJECT_PATH + "Source/Atlas/"
SOURCE_MNC = PROJECT_PATH + "Source/MNC/"
SOURCE_XFM = PROJECT_PATH + "Source/XFM/"
LSQ6_BLUR = PROJECT_PATH + "lsq6/Blurred/"
LSQ6_MNC = PROJECT_PATH + "lsq6/MNC/"
LSQ6_XFM = PROJECT_PATH + "lsq6/XFM/"
LSQ12_BLUR = PROJECT_PATH + "lsq12/Blurred/"
LSQ12_MNC = PROJECT_PATH + "lsq12/MNC/"
LSQ12_XFM = PROJECT_PATH + "lsq12/XFM/"
NL_BLUR = PROJECT_PATH + "nl/Blurred/"
NL_MNC = PROJECT_PATH + "nl/MNC/"
NL_XFM = PROJECT_PATH + "nl/XFM/"
FINAL_MNC = PROJECT_PATH + "final/MNC/"
FINAL_XFM = PROJECT_PATH + "final/XFM/"

ATLAS = ATLAS_DIR + ATLAS_FILENAME
REG_MASK = ATLAS_DIR + ATLAS_MASK_FILENAME
APPLY_MASK = ATLAS_DIR + ATLAS_MASK_FILENAME.replace(".mnc", "_apply.mnc")
ERODED_MASK = ATLAS_DIR + ATLAS_MASK_FILENAME.replace(".mnc", "_eroded.mnc")
ATLAS_MASKED = ATLAS_DIR + ATLAS_FILENAME.replace(".mnc", "_masked_for_qc.mnc")

DIRECTORIES = [
    SCRIPTS,
    QUALITY,
    QUALITY_JAC,
    QUALITY_LOGS,
    QUALITY_SUMMARY,
    QUALITY_STATUS,
    ATLAS_DIR,
    SOURCE_MNC,
    SOURCE_XFM,
    LSQ6_BLUR,
    LSQ6_MNC,
    LSQ6_XFM,
    LSQ12_BLUR,
    LSQ12_MNC,
    LSQ12_XFM,
    NL_BLUR,
    NL_MNC,
    NL_XFM,
    FINAL_MNC,
    FINAL_XFM,
]

SPEC_ARRAY = " ".join(q(spec) for spec in SPECIMEN_IDS)
ARRAY_SPEC = f"0-{len(SPECIMEN_IDS) - 1}%{ARRAY_THROTTLE}"


# -----------------------------------------------------------------------------
# Script-writing helpers
# -----------------------------------------------------------------------------


def slurm_header(mem: str, time: str, job_name: str, array: str | None = None) -> str:
    lines = [
        "#!/bin/bash",
        f"#SBATCH --account={SLURM_ACCOUNT}",
        f"#SBATCH --nodes={N_NODES}",
        f"#SBATCH --mem={mem}",
        f"#SBATCH --time={time}",
        f"#SBATCH --job-name={job_name}",
    ]
    if array is not None:
        lines.append(f"#SBATCH --array={array}")
    lines.extend(
        [
            "",
            "set -euo pipefail",
            'export PATH="/ix1/rgreen/mdj72/miniconda3/envs/mdj_env/bin:$PATH"',
            "export MINC_TOOLKIT=/ihome/rgreen/mdj72/minc-toolkit_v2/opt/minc/1.9.18",
            'export PATH="$MINC_TOOLKIT/bin:$MINC_TOOLKIT/pipeline:$PATH"',
            'export LD_LIBRARY_PATH="$MINC_TOOLKIT/lib:${LD_LIBRARY_PATH:-}"',
            "export MINC_FORCE_V2=1",
            'export PERL5LIB="$MINC_TOOLKIT/perl:${PERL5LIB:-}"',
            "",
            f"cd {q(SCRIPTS)}",
            'echo "The job started at $(date)."',
            "",
        ]
    )
    return "\n".join(lines)


def common_shell_vars() -> str:
    return "\n".join(
        [
            f"PROJECT={q(PROJECT_PATH)}",
            f"ATLAS={q(ATLAS)}",
            f"REG_MASK={q(REG_MASK)}",
            f"APPLY_MASK={q(APPLY_MASK)}",
            f"ERODED_MASK={q(ERODED_MASK)}",
            f"ATLAS_MASKED={q(ATLAS_MASKED)}",
            f"SOURCE_MNC={q(SOURCE_MNC)}",
            f"SOURCE_XFM={q(SOURCE_XFM)}",
            f"LSQ6_BLUR={q(LSQ6_BLUR)}",
            f"LSQ6_MNC={q(LSQ6_MNC)}",
            f"LSQ6_XFM={q(LSQ6_XFM)}",
            f"LSQ12_BLUR={q(LSQ12_BLUR)}",
            f"LSQ12_MNC={q(LSQ12_MNC)}",
            f"LSQ12_XFM={q(LSQ12_XFM)}",
            f"NL_BLUR={q(NL_BLUR)}",
            f"NL_MNC={q(NL_MNC)}",
            f"NL_XFM={q(NL_XFM)}",
            f"QUALITY_JAC={q(QUALITY_JAC)}",
            f"QUALITY_LOGS={q(QUALITY_LOGS)}",
            f"QUALITY_SUMMARY={q(QUALITY_SUMMARY)}",
            f"QUALITY_STATUS={q(QUALITY_STATUS)}",
            f"FINAL_MNC={q(FINAL_MNC)}",
            f"FINAL_XFM={q(FINAL_XFM)}",
            "",
        ]
    )


def specimen_preamble() -> str:
    return "\n".join(
        [
            f"SPECS=({SPEC_ARRAY})",
            'SPEC="${SPECS[$SLURM_ARRAY_TASK_ID]}"',
            'echo "Processing specimen: $SPEC (task $SLURM_ARRAY_TASK_ID)"',
            "",
        ]
    )


def preflight_block(paths: list[str]) -> str:
    quoted = " ".join(paths)
    return "\n".join(
        [
            f"for required in {quoted}; do",
            '    if [ ! -s "$required" ]; then',
            '        echo "ERROR: required file is missing or empty: $required" >&2',
            "        exit 1",
            "    fi",
            "done",
            "",
        ]
    )


def linear_command(kind: str, level: dict[str, float]) -> str:
    if kind not in {"lsq6", "lsq12"}:
        raise ValueError(kind)
    return (
        "minctracc -clobber -xcorr "
        f"-{kind} "
        "-w_translations 0.4 0.4 0.4 "
        "-w_rotations 0.0174533 0.0174533 0.0174533 "
        "-w_scales 0.02 0.02 0.02 "
        "-w_shear 0.02 0.02 0.02 "
        f"-step {mm(level['step'])} {mm(level['step'])} {mm(level['step'])} "
        f"-simplex {mm(level['simplex'])} -use_simplex "
        f"-tol {level['tol']}"
    )


def nl_command(level: dict[str, Any]) -> str:
    return (
        "minctracc -clobber -xcorr "
        "-w_translations 0.4 0.4 0.4 "
        "-w_rotations 0.0174533 0.0174533 0.0174533 "
        "-w_scales 0.02 0.02 0.02 "
        "-w_shear 0.02 0.02 0.02 "
        f"-step {mm(level['step'])} {mm(level['step'])} {mm(level['step'])} "
        f"-simplex {mm(level['simplex'])} -use_simplex -tol 0.0001 "
        f"-iterations {level['iterations']} "
        f"-similarity_cost_ratio {level['cost_ratio']:.3f} "
        f"-weight {level['weight']:.3f} "
        f"-stiffness {level['stiffness']:.3f} "
        "-nonlinear corrcoeff "
        f"-sub_lattice {level['sub_lattice']} "
        f"-lattice_diameter {mm(level['lattice'])} {mm(level['lattice'])} {mm(level['lattice'])} "
        f"-max_def_magnitude {level['max_def']:.3f} -xcorr"
    )


def write_script(filename: str, text: str) -> None:
    path = LOCAL_SCRIPT_PATH / filename
    path.write_text(text.rstrip() + "\n", encoding="utf-8")
    path.chmod(0o755)


# -----------------------------------------------------------------------------
# Atlas preparation
# -----------------------------------------------------------------------------

atlas_lines = [
    slurm_header(ATLAS_MEM, ATLAS_TIME, "fixed_atlas_prepare"),
    common_shell_vars(),
    "mkdir -p " + " ".join(q(path) for path in DIRECTORIES),
    preflight_block(["\"$ATLAS\"", "\"$REG_MASK\""]),
    'echo "Checking that registration mask is binary-like."',
    'mincstats -quiet -min -max -mean "$REG_MASK" | tee "$QUALITY_LOGS/atlas_mask_stats.txt"',
    "",
    "# Apply mask is for display/final averaging only; it is never used to estimate a transform.",
    'mincmorph -clobber -byte -successive DD "$REG_MASK" "$APPLY_MASK"',
]

if MASK_EROSIONS > 0:
    atlas_lines.extend(
        [
            "# Eroded mask excludes immediate target-boundary effects from the strict Jacobian gate.",
            f'mincmorph -clobber -byte -successive {"E" * MASK_EROSIONS} "$REG_MASK" "$ERODED_MASK"',
        ]
    )
else:
    atlas_lines.append('cp -f "$REG_MASK" "$ERODED_MASK"')

atlas_lines.extend(
    [
        'mincmath -clobber -mult "$ATLAS" "$REG_MASK" "$ATLAS_MASKED"',
        "",
        "# Fixed-atlas blurs for the linear schedule.",
    ]
)

for idx, level in enumerate(LSQ6_LEVELS, start=1):
    atlas_lines.append(
        f'mincblur -clobber -no_apodize -fwhm {mm(level["step"])} '
        f'"$ATLAS" "{ATLAS_DIR}Atlas_LSQ6_{idx}"'
    )
for idx, level in enumerate(LSQ12_LEVELS, start=1):
    atlas_lines.append(
        f'mincblur -clobber -no_apodize -fwhm {mm(level["step"])} '
        f'"$ATLAS" "{ATLAS_DIR}Atlas_LSQ12_{idx}"'
    )

atlas_lines.extend(["", "# Fixed-atlas blurs for each nonlinear checkpoint."])
for level in NL_LEVELS[:MAX_NL_STAGE]:
    stage = level["stage"]
    atlas_lines.append(
        f'mincblur -clobber -no_apodize -fwhm {mm(level["step"])} '
        f'"$ATLAS" "{ATLAS_DIR}Atlas_NL{stage}"'
    )

atlas_lines.extend(['echo "Atlas preparation completed at $(date)."'])
write_script("atlas_prepare.sh", "\n".join(atlas_lines))


# -----------------------------------------------------------------------------
# Linear preparation: full or reuse_affine
# -----------------------------------------------------------------------------

if START_MODE == "full":
    # LSQ6
    lines = [
        slurm_header(LSQ6_MEM, LSQ6_TIME, "fixed_lsq6", ARRAY_SPEC),
        common_shell_vars(),
        specimen_preamble(),
        preflight_block(['"$SOURCE_MNC/${SPEC}.mnc"', '"$ATLAS"', '"$REG_MASK"']),
    ]
    for idx, level in enumerate(LSQ6_LEVELS, start=1):
        lines.append(
            f'mincblur -clobber -no_apodize -fwhm {mm(level["step"])} '
            f'"$SOURCE_MNC/${{SPEC}}.mnc" "$LSQ6_BLUR/${{SPEC}}_L{idx}"'
        )
    lines.append("")

    for idx, level in enumerate(LSQ6_LEVELS, start=1):
        src = f'"$LSQ6_BLUR/${{SPEC}}_L{idx}_blur.mnc"'
        target = q(f"{ATLAS_DIR}Atlas_LSQ6_{idx}_blur.mnc")
        out = f'"$LSQ6_XFM/${{SPEC}}_lsq6_{idx}.xfm"'
        init = "-identity" if idx == 1 else f'-transformation "$LSQ6_XFM/${{SPEC}}_lsq6_{idx - 1}.xfm"'
        lines.append(
            f"{linear_command('lsq6', level)} {src} {target} {out} "
            f'-model_mask "$REG_MASK" {init}'
        )

    lines.extend(
        [
            "",
            'mincresample -clobber -float -trilinear -like "$ATLAS" '
            '-transformation "$LSQ6_XFM/${SPEC}_lsq6_3.xfm" '
            '"$SOURCE_MNC/${SPEC}.mnc" "$LSQ6_MNC/${SPEC}_lsq6.mnc"',
            'mincmath -clobber -mult "$LSQ6_MNC/${SPEC}_lsq6.mnc" '
            '"$APPLY_MASK" "$LSQ6_MNC/${SPEC}_lsq6_masked.mnc"',
            'echo "LSQ6 completed for $SPEC at $(date)."',
        ]
    )
    write_script("lsq6_specimen_array.sh", "\n".join(lines))

    # LSQ12
    lines = [
        slurm_header(LSQ12_MEM, LSQ12_TIME, "fixed_lsq12", ARRAY_SPEC),
        common_shell_vars(),
        specimen_preamble(),
        preflight_block(
            [
                '"$LSQ6_MNC/${SPEC}_lsq6.mnc"',
                '"$LSQ6_XFM/${SPEC}_lsq6_3.xfm"',
                '"$ATLAS"',
                '"$REG_MASK"',
            ]
        ),
    ]

    for idx, level in enumerate(LSQ12_LEVELS, start=1):
        lines.append(
            f'mincblur -clobber -no_apodize -fwhm {mm(level["step"])} '
            f'"$LSQ6_MNC/${{SPEC}}_lsq6.mnc" "$LSQ12_BLUR/${{SPEC}}_L{idx}"'
        )
    lines.append("")

    for idx, level in enumerate(LSQ12_LEVELS, start=1):
        src = f'"$LSQ12_BLUR/${{SPEC}}_L{idx}_blur.mnc"'
        target = q(f"{ATLAS_DIR}Atlas_LSQ12_{idx}_blur.mnc")
        out = f'"$LSQ12_XFM/${{SPEC}}_lsq12_{idx}.xfm"'
        init = "-identity" if idx == 1 else f'-transformation "$LSQ12_XFM/${{SPEC}}_lsq12_{idx - 1}.xfm"'
        lines.append(
            f"{linear_command('lsq12', level)} {src} {target} {out} "
            f'-model_mask "$REG_MASK" {init}'
        )

    lines.extend(
        [
            "",
            'xfmconcat -clobber "$LSQ6_XFM/${SPEC}_lsq6_3.xfm" '
            '"$LSQ12_XFM/${SPEC}_lsq12_3.xfm" '
            '"$LSQ12_XFM/${SPEC}_origtolsq12.xfm"',
            'mincresample -clobber -float -trilinear -like "$ATLAS" '
            '-transformation "$LSQ12_XFM/${SPEC}_origtolsq12.xfm" '
            '"$SOURCE_MNC/${SPEC}.mnc" "$LSQ12_MNC/${SPEC}_lsq12.mnc"',
            'mincmath -clobber -mult "$LSQ12_MNC/${SPEC}_lsq12.mnc" '
            '"$APPLY_MASK" "$LSQ12_MNC/${SPEC}_lsq12_masked.mnc"',
            'echo "LSQ12 completed for $SPEC at $(date)."',
        ]
    )
    write_script("lsq12_specimen_array.sh", "\n".join(lines))

else:
    lines = [
        slurm_header(LSQ12_MEM, LSQ12_TIME, "reuse_old_affine", ARRAY_SPEC),
        common_shell_vars(),
        specimen_preamble(),
        f"IMPORTED_AFFINE_DIR={q(IMPORTED_AFFINE_DIR)}",
        'old_affine="$IMPORTED_AFFINE_DIR/${SPEC}_origtolsq12.xfm"',
        preflight_block(['"$SOURCE_MNC/${SPEC}.mnc"', '"$old_affine"', '"$ATLAS"']),
        'cp -f "$old_affine" "$LSQ12_XFM/${SPEC}_origtolsq12.xfm"',
        "# Reconstruct a fresh UNMASKED affine-space image. Do not use a historical masked image as NL input.",
        'mincresample -clobber -float -trilinear -like "$ATLAS" '
        '-transformation "$LSQ12_XFM/${SPEC}_origtolsq12.xfm" '
        '"$SOURCE_MNC/${SPEC}.mnc" "$LSQ12_MNC/${SPEC}_lsq12.mnc"',
        'mincmath -clobber -mult "$LSQ12_MNC/${SPEC}_lsq12.mnc" '
        '"$APPLY_MASK" "$LSQ12_MNC/${SPEC}_lsq12_masked.mnc"',
        'echo "Imported affine and reconstructed LSQ12 input for $SPEC at $(date)."',
    ]
    write_script("prepare_reuse_affine_array.sh", "\n".join(lines))


# -----------------------------------------------------------------------------
# Reusable nonlinear QC shell function
# -----------------------------------------------------------------------------


def qc_function_text(stage: int, level: dict[str, Any]) -> str:
    # The current nl_stage_X.xfm is cumulative from affine space through stage X.
    # mincblob -determinant writes det(J)-1 in this MINC toolchain, so add one.
    previous_warped = (
        '"$LSQ12_MNC/${SPEC}_lsq12.mnc"'
        if stage == 1
        else f'"$NL_MNC/${{SPEC}}_nl_{stage - 1}.mnc"'
    )
    return f'''\npercentage() {{
    awk -v n="$1" -v d="$2" 'BEGIN {{ if (d > 0) printf "%.8f", 100.0*n/d; else printf "nan" }}'
}}

float_gt() {{ awk -v a="$1" -v b="$2" 'BEGIN {{ exit !(a>b) }}'; }}
float_lt() {{ awk -v a="$1" -v b="$2" 'BEGIN {{ exit !(a<b) }}'; }}
float_le() {{ awk -v a="$1" -v b="$2" 'BEGIN {{ exit !(a<=b) }}'; }}

run_stage_qc() {{
    local stage={stage}
    local nl_xfm="$NL_XFM/${{SPEC}}_nl_${{stage}}.xfm"
    local warped="$NL_MNC/${{SPEC}}_nl_${{stage}}.mnc"
    local previous_warped={previous_warped}
    local stage_tag="NL${{stage}}"
    local prefix="$QUALITY_JAC/${{SPEC}}_${{stage_tag}}"

    local grid_name
    grid_name=$(awk -F= '/Displacement_Volume/ {{ gsub(/[ ;\"]/, "", $2); print $2; exit }}' "$nl_xfm")
    if [ -z "$grid_name" ]; then
        echo "ERROR: no Displacement_Volume entry in $nl_xfm" >&2
        exit 1
    fi

    local grid
    case "$grid_name" in
        /*) grid="$grid_name" ;;
        *)  grid="$(dirname "$nl_xfm")/$grid_name" ;;
    esac
    if [ ! -s "$grid" ]; then
        echo "ERROR: missing deformation grid: $grid" >&2
        exit 1
    fi

    local magnitude="${{prefix}}_magnitude.mnc"
    local determinant_delta="${{prefix}}_determinant_minus_1.mnc"
    local jacobian="${{prefix}}_jacobian.mnc"
    local mask_like="${{prefix}}_mask_like_grid.mnc"
    local eroded_like="${{prefix}}_eroded_mask_like_grid.mnc"
    local folds="${{prefix}}_fold_J_le_0.mnc"
    local lowj="${{prefix}}_low_J_le_0.5.mnc"
    local warped_masked="${{prefix}}_warped_masked.mnc"
    local previous_masked="${{prefix}}_previous_stage_masked.mnc"

    mincblob -clobber -magnitude "$grid" "$magnitude"
    mincblob -clobber -determinant "$grid" "$determinant_delta"
    minccalc -clobber -quiet -float -expression 'A[0] + 1.0' \
        "$determinant_delta" "$jacobian"

    mincresample -clobber -quiet -nearest_neighbour -like "$jacobian" \
        "$REG_MASK" "$mask_like"
    mincresample -clobber -quiet -nearest_neighbour -like "$jacobian" \
        "$ERODED_MASK" "$eroded_like"

    minccalc -clobber -quiet -byte -unsigned -range 0 1 \
        -expression '(A[0] <= 0.0 && A[1] > 0.5) ? 1 : 0' \
        "$jacobian" "$mask_like" "$folds"
    minccalc -clobber -quiet -byte -unsigned -range 0 1 \
        -expression '(A[0] <= 0.5 && A[1] > 0.5) ? 1 : 0' \
        "$jacobian" "$mask_like" "$lowj"

    mincmath -clobber -mult "$warped" "$REG_MASK" "$warped_masked"
    mincmath -clobber -mult "$previous_warped" "$REG_MASK" "$previous_masked"

    local whole_total whole_fold whole_low whole_high whole_jmin whole_jmax whole_jmean
    local eroded_total eroded_fold eroded_low eroded_high eroded_jmin eroded_jmax eroded_jmean
    local mag_mean mag_max whole_fold_pct eroded_fold_pct eroded_low_pct eroded_high_pct

    whole_total=$(mincstats -quiet -count -mask "$mask_like" -mask_range 0.5,1.5 "$jacobian" | awk 'NR==1{{print $1}}')
    whole_fold=$(mincstats -quiet -count -ceil 0 -mask "$mask_like" -mask_range 0.5,1.5 "$jacobian" | awk 'NR==1{{print $1}}')
    whole_low=$(mincstats -quiet -count -ceil 0.5 -mask "$mask_like" -mask_range 0.5,1.5 "$jacobian" | awk 'NR==1{{print $1}}')
    whole_high=$(mincstats -quiet -count -floor 2 -mask "$mask_like" -mask_range 0.5,1.5 "$jacobian" | awk 'NR==1{{print $1}}')
    whole_jmin=$(mincstats -quiet -min -mask "$mask_like" -mask_range 0.5,1.5 "$jacobian" | awk 'NR==1{{print $1}}')
    whole_jmax=$(mincstats -quiet -max -mask "$mask_like" -mask_range 0.5,1.5 "$jacobian" | awk 'NR==1{{print $1}}')
    whole_jmean=$(mincstats -quiet -mean -mask "$mask_like" -mask_range 0.5,1.5 "$jacobian" | awk 'NR==1{{print $1}}')

    eroded_total=$(mincstats -quiet -count -mask "$eroded_like" -mask_range 0.5,1.5 "$jacobian" | awk 'NR==1{{print $1}}')
    eroded_fold=$(mincstats -quiet -count -ceil 0 -mask "$eroded_like" -mask_range 0.5,1.5 "$jacobian" | awk 'NR==1{{print $1}}')
    eroded_low=$(mincstats -quiet -count -ceil 0.5 -mask "$eroded_like" -mask_range 0.5,1.5 "$jacobian" | awk 'NR==1{{print $1}}')
    eroded_high=$(mincstats -quiet -count -floor 2 -mask "$eroded_like" -mask_range 0.5,1.5 "$jacobian" | awk 'NR==1{{print $1}}')
    eroded_jmin=$(mincstats -quiet -min -mask "$eroded_like" -mask_range 0.5,1.5 "$jacobian" | awk 'NR==1{{print $1}}')
    eroded_jmax=$(mincstats -quiet -max -mask "$eroded_like" -mask_range 0.5,1.5 "$jacobian" | awk 'NR==1{{print $1}}')
    eroded_jmean=$(mincstats -quiet -mean -mask "$eroded_like" -mask_range 0.5,1.5 "$jacobian" | awk 'NR==1{{print $1}}')

    mag_mean=$(mincstats -quiet -mean -mask "$mask_like" -mask_range 0.5,1.5 "$magnitude" | awk 'NR==1{{print $1}}')
    mag_max=$(mincstats -quiet -max -mask "$mask_like" -mask_range 0.5,1.5 "$magnitude" | awk 'NR==1{{print $1}}')

    whole_fold_pct=$(percentage "$whole_fold" "$whole_total")
    eroded_fold_pct=$(percentage "$eroded_fold" "$eroded_total")
    eroded_low_pct=$(percentage "$eroded_low" "$eroded_total")
    eroded_high_pct=$(percentage "$eroded_high" "$eroded_total")

    local comparison previous_comparison rmse xcorr previous_rmse previous_xcorr delta_xcorr delta_rmse_improvement
    comparison=$(minccmp -xcorr -rmse "$warped_masked" "$ATLAS_MASKED")
    rmse=$(printf '%s\n' "$comparison" | awk '$1=="rmse:"{{print $2}}')
    xcorr=$(printf '%s\n' "$comparison" | awk '$1=="xcorr:"{{print $2}}')

    previous_comparison=$(minccmp -xcorr -rmse "$previous_masked" "$ATLAS_MASKED")
    previous_rmse=$(printf '%s\n' "$previous_comparison" | awk '$1=="rmse:"{{print $2}}')
    previous_xcorr=$(printf '%s\n' "$previous_comparison" | awk '$1=="xcorr:"{{print $2}}')
    delta_xcorr=$(awk -v current="$xcorr" -v previous="$previous_xcorr" 'BEGIN {{ printf "%.10g", current-previous }}')
    delta_rmse_improvement=$(awk -v current="$rmse" -v previous="$previous_rmse" 'BEGIN {{ printf "%.10g", previous-current }}')

    local status="PASS"
    local reasons="."

    if [ "$eroded_fold" -gt 0 ] || float_le "$eroded_jmin" 0; then
        status="FAIL"
        reasons="nonpositive_J_in_eroded_mask"
    elif float_le "$eroded_jmin" {ERODED_J_MIN_FAIL}; then
        status="FAIL"
        reasons="near_singular_J_min"
    elif float_gt "$whole_fold_pct" {WHOLE_FOLD_PERCENT_WARN} || \
         float_gt "$eroded_low_pct" {LOW_J_PERCENT_WARN} || \
         float_gt "$eroded_high_pct" {HIGH_J_PERCENT_WARN} || \
         float_lt "$eroded_jmin" {POSITIVE_J_MIN_WARN}; then
        status="WARN"
        reasons="extreme_J_distribution"
    fi

    # Explicit eroded fold-percentage hard gate. This can be relaxed only by
    # changing the generated-project configuration, not silently per subject.
    if float_gt "$eroded_fold_pct" {ERODED_FOLD_PERCENT_FAIL}; then
        status="FAIL"
        reasons="eroded_fold_percent_exceeded"
    fi

    local tsv="$QUALITY_JAC/${{SPEC}}_${{stage_tag}}.tsv"
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
        "$SPEC" "$stage_tag" {q(PROFILE_NAME)} {mm(level['step'])} {mm(level['lattice'])} \
        {level['iterations']} {level['weight']:.3f} {level['stiffness']:.3f} {level['cost_ratio']:.3f} \
        "$mag_mean" "$mag_max" \
        "$whole_jmin" "$whole_jmax" "$whole_jmean" "$whole_total" "$whole_fold" "$whole_fold_pct" \
        "$eroded_jmin" "$eroded_jmax" "$eroded_jmean" "$eroded_total" "$eroded_fold" "$eroded_fold_pct" \
        "$eroded_low_pct" "$eroded_high_pct" \
        "$previous_xcorr" "$previous_rmse" "$xcorr" "$rmse" "$delta_xcorr" "$delta_rmse_improvement" \
        "$status" "$reasons" \
        > "$tsv"

    printf '%s\t%s\t%s\n' "$SPEC" "$status" "$reasons" \
        > "$QUALITY_STATUS/${{SPEC}}_${{stage_tag}}.status.tsv"

    echo "Jacobian QC for $SPEC $stage_tag"
    echo "  whole-mask J min/max/mean: $whole_jmin / $whole_jmax / $whole_jmean"
    echo "  whole-mask fold percent:  $whole_fold_pct %"
    echo "  eroded J min/max/mean:     $eroded_jmin / $eroded_jmax / $eroded_jmean"
    echo "  eroded fold percent:       $eroded_fold_pct %"
    echo "  eroded J<=0.5 percent:     $eroded_low_pct %"
    echo "  eroded J>=2 percent:       $eroded_high_pct %"
    echo "  previous masked xcorr/RMSE:$previous_xcorr / $previous_rmse"
    echo "  current masked xcorr/RMSE: $xcorr / $rmse"
    echo "  delta xcorr / RMSE gain:   $delta_xcorr / $delta_rmse_improvement"
    echo "  status:                    $status ($reasons)"
}}
'''


# -----------------------------------------------------------------------------
# Nonlinear checkpoint scripts and cohort gates
# -----------------------------------------------------------------------------

TSV_HEADER = (
    "specimen\tstage\tprofile\tstep_mm\tlattice_mm\titerations\tweight\tstiffness\t"
    "similarity_cost_ratio\tmagnitude_mean_mm\tmagnitude_max_mm\t"
    "whole_J_min\twhole_J_max\twhole_J_mean\twhole_mask_voxels\t"
    "whole_fold_voxels\twhole_fold_percent\t"
    "eroded_J_min\teroded_J_max\teroded_J_mean\teroded_mask_voxels\t"
    "eroded_fold_voxels\teroded_fold_percent\t"
    "eroded_percent_J_le_0.5\teroded_percent_J_ge_2\t"
    "previous_masked_xcorr\tprevious_masked_rmse\t"
    "masked_xcorr\tmasked_rmse\tdelta_xcorr\tdelta_rmse_improvement\t"
    "status\treasons"
)

for level in NL_LEVELS[:MAX_NL_STAGE]:
    stage = int(level["stage"])
    previous_stage = stage - 1
    lines = [
        slurm_header(NL_MEM, NL_TIME, f"fixed_NL{stage}", ARRAY_SPEC),
        common_shell_vars(),
        specimen_preamble(),
        f"PROFILE={q(PROFILE_NAME)}",
        f"STAGE={stage}",
        f"STEP={mm(level['step'])}",
        f"LATTICE={mm(level['lattice'])}",
        "",
        preflight_block(
            [
                '"$SOURCE_MNC/${SPEC}.mnc"',
                '"$LSQ12_MNC/${SPEC}_lsq12.mnc"',
                '"$LSQ12_XFM/${SPEC}_origtolsq12.xfm"',
                '"$ATLAS"',
                '"$REG_MASK"',
                '"$ERODED_MASK"',
            ]
            + ([f'"$NL_XFM/${{SPEC}}_nl_{previous_stage}.xfm"'] if stage > 1 else [])
        ),
        f'mincblur -clobber -no_apodize -fwhm {mm(level["step"])} '
        f'"$LSQ12_MNC/${{SPEC}}_lsq12.mnc" "$NL_BLUR/${{SPEC}}_NL{stage}"',
        "",
    ]

    init = (
        "-identity"
        if stage == 1
        else f'-transformation "$NL_XFM/${{SPEC}}_nl_{previous_stage}.xfm"'
    )
    lines.append(
        f"{nl_command(level)} "
        f'"$NL_BLUR/${{SPEC}}_NL{stage}_blur.mnc" '
        f'{q(f"{ATLAS_DIR}Atlas_NL{stage}_blur.mnc")} '
        f'"$NL_XFM/${{SPEC}}_nl_{stage}.xfm" '
        f'-model_mask "$REG_MASK" {init}'
    )

    lines.extend(
        [
            "",
            "# Compose the imported/new affine with the cumulative nonlinear transform.",
            f'xfmconcat -clobber "$LSQ12_XFM/${{SPEC}}_origtolsq12.xfm" '
            f'"$NL_XFM/${{SPEC}}_nl_{stage}.xfm" '
            f'"$NL_XFM/${{SPEC}}_origtonl_{stage}.xfm"',
            "# Resample the original source exactly once for this checkpoint.",
            f'mincresample -clobber -float -trilinear -like "$ATLAS" '
            f'-transformation "$NL_XFM/${{SPEC}}_origtonl_{stage}.xfm" '
            f'"$SOURCE_MNC/${{SPEC}}.mnc" "$NL_MNC/${{SPEC}}_nl_{stage}.mnc"',
            f'mincmath -clobber -mult "$NL_MNC/${{SPEC}}_nl_{stage}.mnc" '
            f'"$APPLY_MASK" "$NL_MNC/${{SPEC}}_nl_{stage}_masked.mnc"',
            qc_function_text(stage, level),
            "run_stage_qc",
            f'echo "NL{stage} completed for $SPEC at $(date)."',
        ]
    )
    write_script(f"nl_stage_{stage}_array.sh", "\n".join(lines))

    # Cohort-level summary and gate
    gate_lines = [
        slurm_header("4000M", "02:00:00", f"gate_NL{stage}"),
        common_shell_vars(),
        f"STAGE={stage}",
        f"QC_MODE={q(QC_MODE)}",
        f"SUMMARY=\"$QUALITY_SUMMARY/NL{stage}_cohort_summary.tsv\"",
        f"printf '%s\\n' {q(TSV_HEADER)} > \"$SUMMARY\"",
        "missing=0",
        "failures=0",
        f"SPECS=({SPEC_ARRAY})",
        "for SPEC in \"${SPECS[@]}\"; do",
        f'    row="$QUALITY_JAC/${{SPEC}}_NL{stage}.tsv"',
        f'    status_file="$QUALITY_STATUS/${{SPEC}}_NL{stage}.status.tsv"',
        '    if [ ! -s "$row" ] || [ ! -s "$status_file" ]; then',
        '        echo "MISSING QC output for $SPEC" >&2',
        "        missing=$((missing + 1))",
        "        continue",
        "    fi",
        '    cat "$row" >> "$SUMMARY"',
        "    status=$(awk -F'\\t' 'NR==1{print $2}' \"$status_file\")",
    "    reason=$(awk -F'\\t' 'NR==1{print $3}' \"$status_file\")",
        '    if [ "$status" = "FAIL" ]; then failures=$((failures + 1)); fi',
        "done",
        "",
        'echo "Cohort QC summary: $SUMMARY"',
        'echo "Missing rows: $missing"',
        'echo "FAIL specimens: $failures"',
        "if command -v column >/dev/null 2>&1; then column -t -s $'\\t' \"$SUMMARY\"; else cat \"$SUMMARY\"; fi",
        "",
        'if [ "$missing" -gt 0 ]; then exit 3; fi',
        'if [ "$QC_MODE" = "production" ] && [ "$failures" -gt 0 ]; then',
        f'    echo "Production gate stopped after NL{stage}: $failures specimen(s) failed." >&2',
        "    exit 4",
        "fi",
        f'echo "NL{stage} cohort gate completed at $(date)."',
    ]
    write_script(f"nl_stage_{stage}_gate.sh", "\n".join(gate_lines))


# -----------------------------------------------------------------------------
# Finalization
# -----------------------------------------------------------------------------

final_lines = [
    slurm_header("4000M", "02:00:00", "finalize_fixed_target"),
    common_shell_vars(),
    f"DEFAULT_FINAL_STAGE={MAX_NL_STAGE}",
    'FINAL_STAGE="${1:-$DEFAULT_FINAL_STAGE}"',
    'case "$FINAL_STAGE" in 1|2|3|4) ;; *) echo "ERROR: FINAL_STAGE must be 1-4" >&2; exit 2 ;; esac',
    'if [ "$FINAL_STAGE" -gt "$DEFAULT_FINAL_STAGE" ]; then echo "ERROR: requested stage was not generated" >&2; exit 2; fi',
    f"SPECS=({SPEC_ARRAY})",
    'manifest="$PROJECT/final/final_outputs.tsv"',
    "mkdir -p \"$FINAL_MNC\" \"$FINAL_XFM\"",
    "printf 'run_label\\tspecimen\\tstart_mode\\tprofile\\tstage\\tqc_status\\tqc_reason\\tvolume\\ttransform\\n' > \"$manifest\"",
    'for SPEC in "${SPECS[@]}"; do',
    '    src_mnc="$NL_MNC/${SPEC}_nl_${FINAL_STAGE}.mnc"',
    '    src_xfm="$NL_XFM/${SPEC}_origtonl_${FINAL_STAGE}.xfm"',
    '    status_file="$QUALITY_STATUS/${SPEC}_NL${FINAL_STAGE}.status.tsv"',
    '    if [ ! -s "$src_mnc" ] || [ ! -s "$src_xfm" ] || [ ! -s "$status_file" ]; then',
    '        echo "ERROR: missing selected-stage output or QC status for $SPEC" >&2',
    "        exit 1",
    "    fi",
    "    status=$(awk -F'\\t' 'NR==1{print $2}' \"$status_file\")",
    "    reason=$(awk -F'\\t' 'NR==1{print $3}' \"$status_file\")",
    '    if [ "$status" = "FAIL" ] && [ "${ALLOW_FAILED_FINALIZATION:-0}" != "1" ]; then',
    '        echo "ERROR: refusing to finalize failed transform for $SPEC." >&2',
    "        exit 2",
    "    fi",
    '    if [ "$status" = "WARN" ] && [ "${ALLOW_WARN_FINALIZATION:-0}" != "1" ]; then',
    '        echo "ERROR: refusing to finalize WARN transform for $SPEC without explicit override." >&2',
    "        exit 3",
    "    fi",
    '    out_mnc="$FINAL_MNC/${SPEC}_to_fixed_atlas.mnc"',
    '    out_xfm="$FINAL_XFM/${SPEC}_to_fixed_atlas.xfm"',
    '    ln -sfn "$src_mnc" "$out_mnc"',
    '    ln -sfn "$src_xfm" "$out_xfm"',
    f'    printf "%s\\t%s\\t%s\\t%s\\t%s\\t%s\\t%s\\t%s\\t%s\\n" {q(RUN_LABEL)} "$SPEC" {q(START_MODE)} {q(PROFILE_NAME)} "NL${{FINAL_STAGE}}" "$status" "$reason" "$out_mnc" "$out_xfm" >> "$manifest"',
    "done",
    'echo "Finalized uniform NL${FINAL_STAGE} outputs: $manifest"',
]
write_script("finalize_selected_stage.sh", "\n".join(final_lines))


# -----------------------------------------------------------------------------
# Master submission chain
# -----------------------------------------------------------------------------

master_lines = [
    slurm_header(MASTER_MEM, MASTER_TIME, "run_fixed_target_pipeline"),
    f"cd {q(SCRIPTS)}",
    'echo "Mode: ' + START_MODE + '"',
    'echo "Profile: ' + PROFILE_NAME + '"',
    f'echo "Nominal atlas voxel size: {ATLAS_VOXEL_MM:.6f} mm"',
    f'echo "Final generated nonlinear stage: NL{MAX_NL_STAGE}"',
    f'echo "QC mode: {QC_MODE}"',
    "",
    "sbatch -W atlas_prepare.sh",
]

if START_MODE == "full":
    master_lines.extend(
        [
            "sbatch -W lsq6_specimen_array.sh",
            "sbatch -W lsq12_specimen_array.sh",
        ]
    )
else:
    master_lines.append("sbatch -W prepare_reuse_affine_array.sh")

for stage in range(1, MAX_NL_STAGE + 1):
    master_lines.append(f"sbatch -W nl_stage_{stage}_array.sh")
    master_lines.append(f"sbatch -W nl_stage_{stage}_gate.sh")

if QC_MODE == "production":
    master_lines.extend(
        [
            "sbatch -W finalize_selected_stage.sh",
            'echo "Production fixed-target registration pipeline completed at $(date)."',
        ]
    )
else:
    master_lines.extend(
        [
            'echo "Pilot registration and QC completed. No stage was declared canonical."',
            'echo "Review Quality/Summary and stage images, then rerun one uniform profile/stage in production mode."',
            'echo "Pilot pipeline completed at $(date)."',
        ]
    )
write_script("run_pipeline.sh", "\n".join(master_lines))


# -----------------------------------------------------------------------------
# Human-readable project configuration
# -----------------------------------------------------------------------------

config_lines = [
    f"PROJECT_NAME={PROJECT_NAME}",
    f"PROJECT_PATH={PROJECT_PATH}",
    f"RUN_LABEL={RUN_LABEL}",
    f"START_MODE={START_MODE}",
    f"IMPORTED_AFFINE_DIR={IMPORTED_AFFINE_DIR}",
    f"ATLAS={ATLAS}",
    f"REG_MASK={REG_MASK}",
    f"ATLAS_VOXEL_MM={ATLAS_VOXEL_MM}",
    f"PROFILE={PROFILE_NAME}",
    f"MAX_NL_STAGE={MAX_NL_STAGE}",
    f"QC_MODE={QC_MODE}",
    f"MASK_EROSIONS={MASK_EROSIONS}",
    f"WHOLE_FOLD_PERCENT_WARN={WHOLE_FOLD_PERCENT_WARN}",
    f"ERODED_FOLD_PERCENT_FAIL={ERODED_FOLD_PERCENT_FAIL}",
    f"LOW_J_PERCENT_WARN={LOW_J_PERCENT_WARN}",
    f"HIGH_J_PERCENT_WARN={HIGH_J_PERCENT_WARN}",
    f"ERODED_J_MIN_FAIL={ERODED_J_MIN_FAIL}",
    f"POSITIVE_J_MIN_WARN={POSITIVE_J_MIN_WARN}",
    "",
    "LSQ6 schedule:",
]
for idx, level in enumerate(LSQ6_LEVELS, start=1):
    config_lines.append(
        f"  L{idx}: step/FWHM={mm(level['step'])} simplex={mm(level['simplex'])} tol={level['tol']}"
    )
config_lines.append("LSQ12 schedule:")
for idx, level in enumerate(LSQ12_LEVELS, start=1):
    config_lines.append(
        f"  L{idx}: step/FWHM={mm(level['step'])} simplex={mm(level['simplex'])} tol={level['tol']}"
    )
config_lines.append("Nonlinear schedule:")
if PROFILE_NAME == "conservative_v2_intermediate":
    config_lines.append("  NOTE: NL1-NL3 equal conservative_v1; NL4 uses intermediate spatial geometry only.")
for level in NL_LEVELS[:MAX_NL_STAGE]:
    config_lines.append(
        "  NL{stage}: step/FWHM={step} lattice={lattice} simplex={simplex} "
        "iterations={iterations} weight={weight:.3f} stiffness={stiffness:.3f} "
        "similarity_cost_ratio={cost_ratio:.3f}".format(
            stage=level["stage"],
            step=mm(level["step"]),
            lattice=mm(level["lattice"]),
            simplex=mm(level["simplex"]),
            iterations=level["iterations"],
            weight=level["weight"],
            stiffness=level["stiffness"],
            cost_ratio=level["cost_ratio"],
        )
    )

(LOCAL_SCRIPT_PATH / "generated_project_configuration.txt").write_text(
    "\n".join(config_lines) + "\n", encoding="utf-8"
)


# Immutable local specimen/run manifest. Upload this alongside the scripts.
manifest_header = (
    "run_label\tproject_path\tspecimen\tstart_mode\tprofile\t"
    "max_nl_stage\texpected_source_mnc\texpected_affine_xfm\n"
)
manifest_rows = [manifest_header]
for specimen in SPECIMEN_IDS:
    manifest_rows.append(
        f"{RUN_LABEL}\t{PROJECT_PATH}\t{specimen}\t{START_MODE}\t{PROFILE_NAME}\t"
        f"{MAX_NL_STAGE}\t{SOURCE_MNC}{specimen}.mnc\t"
        f"{LSQ12_XFM}{specimen}_origtolsq12.xfm\n"
    )
(LOCAL_SCRIPT_PATH / "generated_specimen_manifest.tsv").write_text(
    "".join(manifest_rows), encoding="utf-8"
)

# -----------------------------------------------------------------------------
# Completion report
# -----------------------------------------------------------------------------

print("\nGeneration complete.")
print(f"  Local output directory: {LOCAL_SCRIPT_PATH}")
print(f"  Cluster project:        {PROJECT_PATH}")
print(f"  Specimens:              {len(SPECIMEN_IDS)}")
print(f"  Run label:              {RUN_LABEL}")
print(f"  Start mode:             {START_MODE}")
print(f"  Atlas voxel size:       {ATLAS_VOXEL_MM:.6f} mm")
print(f"  Nonlinear profile:      {PROFILE_NAME}")
print(f"  Highest NL level:       NL{MAX_NL_STAGE}")
print(f"  QC mode:                {QC_MODE}")
print("\nCreate/populate the cluster project directories shown below:")
print("mkdir -p " + " ".join(DIRECTORIES))
print(f"\nPlace atlas and mask in: {ATLAS_DIR}")
print(f"Place original pre-LSQ6 source images in: {SOURCE_MNC}")
if START_MODE == "reuse_affine":
    print(f"Imported affine transforms will be read from: {IMPORTED_AFFINE_DIR}")
print(f"Upload generated scripts to: {SCRIPTS}")
print("Submit with:")
print(f"  sbatch {SCRIPTS}run_pipeline.sh")
print("\nPilot rule: inspect every stage and select one uniform profile/stage for the cohort.")
