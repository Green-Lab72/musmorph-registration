#!/usr/bin/env python3
"""Generate a MINC/SLURM population-atlas build; Python >=3.8, stdlib only.

Preserves landmark-initialized sources -> rigid -> all-pairs affine averaging
-> evolving nonlinear cohort averages. See README.txt for the input contract.
The companion atlas_preflight.py and atlas_qc.py must be beside this generator.
Generation never submits jobs. Existing generated projects are never overwritten.
"""
import argparse
import hashlib
import json
import math
import re
import shlex
import shutil
import sys
from pathlib import Path

VERSION = "1.0.0"
REFERENCE_MM = 0.027
DEFAULT_VOXEL_MM = 0.0282233


def schedule(voxel_mm, profile="conservative_v1", max_stage=3):
    """Scale the attached QC generator's unrounded 0.027-mm reference table.

    This scales FWHM, step, lattice and simplex as that generator did. Simplex
    scaling is a retained optimizer convention, not a purely spatial quantity.
    Dimensionless controls, weights, tolerances and max_def_magnitude stay fixed.
    """
    if not math.isfinite(voxel_mm) or voxel_mm <= 0:
        raise ValueError("voxel_mm must be finite and positive")
    factor = voxel_mm / REFERENCE_MM
    result = {}
    for name, steps, simplexes in [
        ("lsq6", [0.130, 0.067, 0.030], [0.300, 0.208, 0.123]),
        ("lsq12", [0.039, 0.030, 0.027], [0.378, 0.189, 0.130]),
    ]:
        result[name] = [dict(step=s * factor, fwhm=s * factor,
                             simplex=x * factor, tol=t)
                        for s, x, t in zip(steps, simplexes, [0.005, 0.002, 0.001])]
    fourth = (0.102, 0.309) if profile == "conservative_v2_intermediate" else (0.078, 0.231)
    result["nl"] = [dict(stage=i + 1, step=s * factor, fwhm=s * factor,
                         lattice=d * factor, simplex=x * factor, iterations=n,
                         weight=w, stiffness=k, cost_ratio=c, tol=0.0001,
                         max_def=1.0, sub_lattice=6)
                    for i, (s, d, x, n, w, k, c) in enumerate([
                        (.309, .927, .771, 12, .60, .980, .50),
                        (.231, .618, .771, 8, .55, .985, .50),
                        (.154, .464, .771, 5, .50, .990, .45),
                        (*fourth, .464, 3, .45, .995, .40),
                    ][:max_stage])]
    return result


def number(x):
    return format(x, ".9g")


def quote(x):
    return shlex.quote(str(x))


def read_specimens(path):
    values = []
    for raw in Path(path).read_text(encoding="utf-8-sig").splitlines():
        value = raw.strip()
        if not value or value.startswith("#"):
            continue
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value) or value.endswith(".mnc"):
            raise ValueError("IDs must be filename stems using letters/digits/_.-: " + repr(value))
        if "_to_" in value:
            raise ValueError("ID contains reserved pair separator '_to_': " + value)
        values.append(value)
    if len(values) < 2 or len(values) != len(set(values)):
        raise ValueError("An atlas needs at least two distinct specimen IDs; duplicates are rejected")
    return values


EXAMPLE = {
    "name": "new_embryo_atlas",
    "project_path": "/path/to/projects/new_embryo_atlas",
    "specimen_list": "specimens.txt",
    "voxel_mm": DEFAULT_VOXEL_MM,
    "profile": "conservative_v1",
    "max_nl_stage": 3,
    "experimental_nl4": False,
    "minc_toolkit": "/opt/minc/1.9.18",
    "octave_bin": "/path/to/conda/envs/atlas-registration/bin",
    "account": "your_slurm_account",
    "partition": "",
    "array_throttle": 12,
    "array_chunk_size": 1000,
    "qc": {"erosions": 2, "min_fail": .01, "min_warn": .05,
           "low_pct_warn": 5.0, "high_pct_warn": 2.0},
    "resources": {
        "prepare": {"time": "03:00:00", "mem": "16000M"},
        "lsq6": {"time": "08:00:00", "mem": "30000M"},
        "lsq12": {"time": "12:00:00", "mem": "30000M"},
        "nl": {"time": "36:00:00", "mem": "30000M"},
        "average": {"time": "06:00:00", "mem": "30000M"},
        "gate": {"time": "00:30:00", "mem": "4000M"},
    },
}


def load_config(path, voxel_override=None):
    raw = json.loads(Path(path).read_text())
    allowed = set(EXAMPLE) | {"lm_average", "lm_mask"}
    if set(raw) - allowed:
        raise ValueError("Unknown configuration keys: " + ", ".join(sorted(set(raw) - allowed)))
    for required in ("name", "project_path", "specimen_list"):
        if required not in raw:
            raise ValueError("Required configuration key missing: " + required)
    cfg = json.loads(json.dumps(EXAMPLE))
    for key, value in raw.items():
        if key == "resources":
            if set(value) - set(cfg[key]):
                raise ValueError("Unknown resource group")
            for group, settings in value.items():
                if set(settings) - {"time", "mem"}:
                    raise ValueError("Resource settings are time and mem only")
                cfg[key][group].update(settings)
        elif key == "qc":
            if set(value) - set(cfg[key]):
                raise ValueError("Unknown QC setting")
            cfg[key].update(value)
        else:
            cfg[key] = value
    if voxel_override is not None:
        cfg["voxel_mm"] = voxel_override
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", cfg["name"]):
        raise ValueError("name must use letters/digits/_.-")
    for key in ("project_path", "minc_toolkit", "octave_bin"):
        value = cfg[key]
        if not isinstance(value, str) or not value.startswith("/") or any(c.isspace() for c in value):
            raise ValueError(key + " must be an absolute cluster path without whitespace")
        if ".." in Path(value).parts:
            raise ValueError("Parent traversal is not supported in cluster paths")
        cfg[key] = str(Path(value))
    if cfg["project_path"] == "/":
        raise ValueError("Use a new dedicated project directory")
    for key in ("account", "partition"):
        if not re.fullmatch(r"[A-Za-z0-9_.-]*", cfg[key]):
            raise ValueError("Invalid SLURM " + key)
    for key in ("array_throttle", "array_chunk_size"):
        if type(cfg[key]) is not int or cfg[key] < 1:
            raise ValueError(key + " must be a positive integer")
    if cfg["array_chunk_size"] > 1000:
        raise ValueError("array_chunk_size must be <=1000; lower it for your cluster MaxArraySize")
    if cfg["profile"] not in ("conservative_v1", "conservative_v2_intermediate"):
        raise ValueError("Only conservative profiles are supported")
    if type(cfg["max_nl_stage"]) is not int or cfg["max_nl_stage"] not in (1, 2, 3, 4):
        raise ValueError("max_nl_stage must be 1..4; NL5 is removed")
    if type(cfg["experimental_nl4"]) is not bool:
        raise ValueError("experimental_nl4 must be a JSON boolean")
    if cfg["max_nl_stage"] == 4 and not cfg["experimental_nl4"]:
        raise ValueError("NL4 requires experimental_nl4=true in a separate project")
    qc = cfg["qc"]
    if type(qc["erosions"]) is not int or not 0 <= qc["erosions"] <= 10:
        raise ValueError("qc.erosions must be an integer from 0 to 10")
    if not 0 < qc["min_fail"] < qc["min_warn"] < 1:
        raise ValueError("Require 0 < min_fail < min_warn < 1")
    for key in ("low_pct_warn", "high_pct_warn"):
        if not math.isfinite(qc[key]) or not 0 <= qc[key] <= 100:
            raise ValueError("QC distribution thresholds must be finite percentages")
    for setting in cfg["resources"].values():
        if not re.fullmatch(r"(?:[0-9]+-)?[0-9]+:[0-9]{2}:[0-9]{2}", setting["time"]):
            raise ValueError("SLURM time must be [days-]hours:minutes:seconds")
        if not re.fullmatch(r"[1-9][0-9]*[KMGTP]?", setting["mem"]):
            raise ValueError("Invalid SLURM memory value")
    specpath = Path(cfg.pop("specimen_list")).expanduser()
    if not specpath.is_absolute():
        specpath = Path(path).resolve().parent / specpath
    cfg["specimens"] = read_specimens(specpath)
    cfg["voxel_mm"] = float(cfg["voxel_mm"])
    cfg["schedule"] = schedule(cfg["voxel_mm"], cfg["profile"], cfg["max_nl_stage"])
    for key, name in (("lm_average", "LM_average.mnc"), ("lm_mask", "LM_average_mask.mnc")):
        cfg.setdefault(key, str(Path(cfg["project_path"]) / "Source/MNC" / name))
        if not Path(cfg[key]).is_absolute() or any(c.isspace() for c in cfg[key]):
            raise ValueError(key + " must be an absolute cluster path without whitespace")
    if any(Path(cfg[key]) == Path(cfg["project_path"]) / "Source/MNC" / (s + ".mnc")
           for key in ("lm_average", "lm_mask") for s in cfg["specimens"]):
        raise ValueError("Initial average/mask must not also be listed as specimens")
    cfg["generator_version"] = VERSION
    cfg["reference_voxel_mm"] = REFERENCE_MM
    cfg["run_id"] = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:20]
    return cfg


def registration(level, kind=None):
    step = number(level["step"])
    pieces = ["minctracc -clobber"]
    if kind:
        pieces += ["-xcorr -" + kind]
    pieces += ["-w_translations 0.4 0.4 0.4",
               "-w_rotations 0.0174533 0.0174533 0.0174533",
               "-w_scales 0.02 0.02 0.02 -w_shear 0.02 0.02 0.02",
               "-step " + " ".join([step] * 3),
               "-simplex " + number(level["simplex"]) + " -use_simplex -tol " + number(level["tol"])]
    if kind is None:
        pieces += ["-nonlinear corrcoeff",
                   "-iterations " + str(level["iterations"]),
                   "-weight " + number(level["weight"]),
                   "-stiffness " + number(level["stiffness"]),
                   "-similarity_cost_ratio " + number(level["cost_ratio"]),
                   "-sub_lattice " + str(level["sub_lattice"]) + " -lattice_diameter " + " ".join([number(level["lattice"])] * 3),
                   "-max_def_magnitude " + number(level["max_def"]) ]
    pieces.append('-model_mask "$MASK"')
    return " ".join(pieces)


def blur(src, prefix, level):
    return 'mincblur -clobber -no_apodize -fwhm ' + number(level["fwhm"]) + " " + src + " " + prefix


SUBMITTER = r'''#!/usr/bin/env python3
"""Submit only this generated dependency graph; --resume skips completed nodes.
No queue-wide cancellation or polling. A failed dependency must be cancelled
using its recorded exact job ID before resubmission.
"""
import argparse
import fcntl
import getpass
import json
import re
import subprocess
import sys
from pathlib import Path

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()
    scripts = Path(__file__).resolve().parent
    cfg = json.loads((scripts/'config.resolved.json').read_text())
    project = Path(cfg['project_path'])
    if scripts != project/'Scripts':
        raise SystemExit('Install the complete generated directory at ' + str(project/'Scripts'))
    for path in ('Quality/logs', 'Quality/Done', 'Quality/Locks'):
        (project/path).mkdir(parents=True, exist_ok=True)
    subprocess.run(['sha256sum', '--check', '--status', 'generated.sha256'], cwd=str(scripts), check=True)
    lock = (project/'Quality/Locks/submission.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    graph = json.loads((scripts/'jobs.json').read_text())
    ledger = project/'Quality/submissions.jsonl'
    if ledger.exists():
        entries = [json.loads(x) for x in ledger.read_text().splitlines() if x.strip()]
        if not args.resume:
            raise SystemExit('Submission ledger exists; inspect logs and use --resume after failed/pending jobs end.')
        out = subprocess.run(['squeue', '--noheader', '--user', getpass.getuser(), '--format=%i|%T'],
                             text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if out.returncode:
            raise SystemExit('Cannot verify prior job status: ' + out.stderr)
        prior_ids = {entry['job_id'] for entry in entries}
        active = [line for line in out.stdout.splitlines()
                  if line.split('|', 1)[0].strip().split('_', 1)[0] in prior_ids]
        if active:
            raise SystemExit('Prior project jobs are still queued/running: ' + '; '.join(active) +
                             '\nInspect Quality/submissions.jsonl; cancel exact blocked job IDs if necessary.')
    if args.resume and (project/'Quality/preflight.passed').exists():
        subprocess.run([sys.executable, str(scripts/'atlas_preflight.py'), '--config',
                        str(scripts/'config.resolved.json'), '--verify-snapshot'], check=True)
    submitted = {}
    for node in graph:
        marks = [project/'Quality/Done'/(node['name']+'.'+str(i)+'.done') for i in node['tasks']]
        complete = all(p.is_file() and p.read_text().strip() == cfg['run_id'] for p in marks)
        if complete:
            if not args.resume:
                raise SystemExit('Existing outputs require --resume or a fresh project.')
            print('Complete: ' + node['name'])
            continue
        deps = [submitted[name] for name in node['depends'] if name in submitted]
        cmd = ['sbatch', '--parsable']
        if deps:
            cmd += ['--dependency=afterok:' + ':'.join(deps)]
        cmd += [str(scripts/(node['name']+'.sh'))]
        if args.dry_run:
            print(' '.join(cmd))
            submitted[node['name']] = 'DRY_'+node['name']
            continue
        output = subprocess.check_output(cmd, text=True).strip()
        job_id = output.split(';', 1)[0]
        if not re.fullmatch(r'[0-9]+', job_id):
            raise SystemExit('Unexpected sbatch response: ' + output)
        submitted[node['name']] = job_id
        with ledger.open('a') as out:
            out.write(json.dumps(dict(name=node['name'], job_id=job_id, run_id=cfg['run_id']))+'\n')
        print(node['name'] + ': ' + job_id, flush=True)
    print('Submission complete. Check Quality/logs; NL gates require every specimen to PASS.')

if __name__ == '__main__':
    main()
'''


def generate(cfg, output):
    output = Path(output).resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError("Output directory must be empty: " + str(output))
    helpers = [Path(__file__).resolve().with_name(n) for n in ("atlas_preflight.py", "atlas_qc.py")]
    for helper in helpers:
        if not helper.is_file():
            raise ValueError("Required companion missing: " + str(helper))
    output.mkdir(parents=True, exist_ok=True)
    graph = []
    files = []

    def write(name, content):
        path = output / name
        path.write_text(content.rstrip() + "\n", encoding="utf-8")
        if name.endswith((".sh", ".py")):
            path.chmod(0o755)
        files.append(path)

    p = cfg["project_path"]
    n = len(cfg["specimens"])
    write("config.resolved.json", json.dumps(cfg, indent=2, sort_keys=True))
    write("specimens.txt", "\n".join(cfg["specimens"]))
    for helper in helpers:
        write(helper.name, helper.read_text())
    write("Atlas_Constructor.source.py", Path(__file__).read_text())
    write("submit_pipeline.py", SUBMITTER)
    write("run_pipeline.sh", '#!/usr/bin/env bash\nset -euo pipefail\ncd ' + quote(p + '/Scripts') + '\nexec python3 submit_pipeline.py "$@"')
    common = f'''#!/usr/bin/env bash
set -euo pipefail
export LC_ALL=C
export MINC_TOOLKIT={quote(cfg['minc_toolkit'])}
OCTAVE_BIN={quote(cfg['octave_bin'])}
export PATH="$MINC_TOOLKIT/bin:$MINC_TOOLKIT/pipeline:$OCTAVE_BIN:$PATH"
export LD_LIBRARY_PATH="$MINC_TOOLKIT/lib:${{LD_LIBRARY_PATH:-}}"
export PERL5LIB="$MINC_TOOLKIT/perl:${{PERL5LIB:-}}"
export MINC_FORCE_V2=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1
P={quote(p)}
S="$P/Scripts"
LM={quote(cfg['lm_average'])}
MASK="$P/Source/Masks/registration_mask.mnc"
RUN_ID={quote(cfg['run_id'])}
mkdir -p "$P"/{{Quality/{{logs,Done,Locks,Summary,Jacobian}},Source/{{Masks,Blurred}},lsq6/{{Blurred,MNC,XFM}},lsq12/{{Blurred,MNC,XFM}},nl/{{INIT,Blurred,MNC,XFM}}}}
cd "$S"
sha256sum --check --status generated.sha256
mapfile -t SPECS < "$S/specimens.txt"
fail() {{ echo "ERROR: $*" >&2; exit 1; }}
need() {{ [[ -s "$1" ]] || fail "Missing or empty file: $1"; }}
begin_job() {{
    JOB_KEY="$1.${{SLURM_ARRAY_TASK_ID:-0}}"
    DONE="$P/Quality/Done/$JOB_KEY.done"
    exec 9>"$P/Quality/Locks/$JOB_KEY.lock"
    flock -n 9 || fail "Concurrent task: $JOB_KEY"
    if [[ -s "$DONE" ]]; then
        [[ $(cat "$DONE") == "$RUN_ID" ]] || fail "Foreign completion marker"
        echo "Already complete: $JOB_KEY"; exit 0
    fi
    trap 'rc=$?; echo "FAILED $JOB_KEY line $LINENO exit $rc" >&2; exit "$rc"' ERR
    echo "Starting $JOB_KEY on $(hostname) at $(date -u)"
}}
end_job() {{
    printf '%s\\n' "$RUN_ID" > "$DONE.tmp.$BASHPID"
    mv "$DONE.tmp.$BASHPID" "$DONE"
    echo "Completed $JOB_KEY at $(date -u)"
}}
select_spec() {{ SPEC="${{SPECS[$1]}}"; SRC="$P/Source/MNC/$SPEC.mnc"; need "$SRC"; }}
resample() {{ mincresample -clobber -float -trilinear -like "$LM" -transformation "$1" "$2" "$3"; need "$3"; }}
'''
    write("common.sh", common)

    def job(name, body, depends, resource, count=None, offset=0):
        res = cfg["resources"][resource]
        header = ["#!/usr/bin/env bash", "#SBATCH --nodes=1", "#SBATCH --ntasks=1", "#SBATCH --cpus-per-task=1",
                  "#SBATCH --mem=" + res["mem"], "#SBATCH --time=" + res["time"],
                  "#SBATCH --job-name=" + cfg["name"] + "_" + name,
                  "#SBATCH --output=" + p + "/Quality/logs/" + name + "_%A_%a.out",
                  "#SBATCH --error=" + p + "/Quality/logs/" + name + "_%A_%a.err"]
        for key in ("account", "partition"):
            if cfg[key]:
                header.append("#SBATCH --" + key + "=" + cfg[key])
        if count is not None:
            header.append("#SBATCH --array=0-" + str(count - 1) + "%" + str(cfg["array_throttle"]))
        header += ["set -euo pipefail", "source " + quote(p + "/Scripts/common.sh"), "begin_job " + quote(name)]
        if name != "prepare":
            header += ['need "$P/Quality/preflight.passed"']
        if count is not None:
            header += ["INDEX=$((SLURM_ARRAY_TASK_ID + " + str(offset) + "))"]
        write(name + ".sh", "\n".join(header) + "\n" + body + "\nend_job\n")
        graph.append(dict(name=name, depends=depends, tasks=list(range(count or 1))))
        return name

    def array_jobs(base, body, deps, resource, total=None):
        total = n if total is None else total
        chunks = []
        chunk_size = cfg["array_chunk_size"]
        for offset in range(0, total, chunk_size):
            name = base if total <= chunk_size else base + "_chunk_" + str(offset // chunk_size)
            chunks.append(job(name, body, deps, resource, min(chunk_size, total - offset), offset))
        return chunks

    prepare = ['python3 "$S/atlas_preflight.py" --config "$S/config.resolved.json"']
    for i, level in enumerate(cfg["schedule"]["lsq6"]):
        prepare += [blur('"$LM"', '"$P/Source/Blurred/LM_lsq6_L' + str(i) + '"', level)]
    job("prepare", "\n".join(prepare), [], "prepare")
    body = ['select_spec "$INDEX"']
    for i, level in enumerate(cfg["schedule"]["lsq6"]):
        prefix = f'"$P/lsq6/Blurred/${{SPEC}}_L{i}"'
        body += [blur('"$SRC"', prefix, level)]
        init = "-identity" if i == 0 else f'-transformation "$P/lsq6/XFM/${{SPEC}}_lsq6_{i-1}.xfm"'
        body += [registration(level, "lsq6") + f' {init} "$P/lsq6/Blurred/${{SPEC}}_L{i}_blur.mnc" "$P/Source/Blurred/LM_lsq6_L{i}_blur.mnc" "$P/lsq6/XFM/${{SPEC}}_lsq6_{i}.xfm"']
    body += ['resample "$P/lsq6/XFM/${SPEC}_lsq6_2.xfm" "$SRC" "$P/lsq6/MNC/${SPEC}_lsq6.mnc"']
    rigid = array_jobs("lsq6_array", "\n".join(body), ["prepare"], "lsq6")

    def average_body(stage, target):
        return '\n'.join(['images=()', 'for SPEC in "${SPECS[@]}"; do',
                          f'    item="$P/{stage}/MNC/${{SPEC}}_{stage}.mnc"',
                          '    need "$item"; images+=("$item")', 'done',
                          f'mincaverage -clobber -2 -float -nonormalize "${{images[@]}}" {target}',
                          f'need {target}'])

    job("lsq6_average", average_body("lsq6", '"$P/lsq6/' + cfg["name"] + '_lsq6_average.mnc"'), rigid, "average")
    body = ['select_spec "$INDEX"']
    for i, level in enumerate(cfg["schedule"]["lsq12"]):
        body += [blur('"$P/lsq6/MNC/${SPEC}_lsq6.mnc"', f'"$P/lsq12/Blurred/${{SPEC}}_L{i}"', level)]
    blurs = array_jobs("lsq12_blur_array", "\n".join(body), ["lsq6_average"], "lsq12")
    body = [f'I=$((INDEX / {n}))', f'J=$((INDEX % {n}))', 'SPEC="${SPECS[$I]}"', 'TARGET="${SPECS[$J]}"']
    # Includes self registrations, as in the supplied all-pairs constructor.
    for i, level in enumerate(cfg["schedule"]["lsq12"]):
        init = "-identity" if i == 0 else f'-transformation "$P/lsq12/XFM/${{SPEC}}_to_${{TARGET}}_lsq12_{i-1}.xfm"'
        body += [registration(level, "lsq12") + f' {init} "$P/lsq12/Blurred/${{SPEC}}_L{i}_blur.mnc" "$P/lsq12/Blurred/${{TARGET}}_L{i}_blur.mnc" "$P/lsq12/XFM/${{SPEC}}_to_${{TARGET}}_lsq12_{i}.xfm"']
    pairs = array_jobs("lsq12_pair_array", "\n".join(body), blurs, "lsq12", n * n)
    body = '''select_spec "$INDEX"
transforms=()
for TARGET in "${SPECS[@]}"; do
    item="$P/lsq12/XFM/${SPEC}_to_${TARGET}_lsq12_2.xfm"
    need "$item"; transforms+=("$item")
done
xfmavg -verbose -clobber "${transforms[@]}" "$P/lsq12/XFM/${SPEC}_lsq12_AVG.xfm"
xfmconcat -clobber "$P/lsq6/XFM/${SPEC}_lsq6_2.xfm" "$P/lsq12/XFM/${SPEC}_lsq12_AVG.xfm" "$P/lsq12/XFM/${SPEC}_origtolsq12.xfm"
resample "$P/lsq12/XFM/${SPEC}_origtolsq12.xfm" "$SRC" "$P/lsq12/MNC/${SPEC}_lsq12.mnc"
'''
    affine = array_jobs("lsq12_average_xfm_array", body, pairs, "lsq12")
    affine_avg = '"$P/lsq12/' + cfg["name"] + '_lsq12_average.mnc"'
    job("lsq12_average", average_body("lsq12", affine_avg), affine, "average")
    previous_job = "lsq12_average"
    for level in cfg["schedule"]["nl"]:
        stage = level["stage"]
        target = affine_avg if stage == 1 else f'"$P/nl/MNC/NL_{stage-1}_average.mnc"'
        pre = [f'need {target}']
        if stage > 1:
            pre += [f'need "$P/Quality/Summary/NL{stage-1}.passed"']
        pre += [blur(target, f'"$P/nl/INIT/target_NL{stage}"', level)]
        job(f"nl_{stage}_prepare", "\n".join(pre), [previous_job], "prepare")
        body = ['select_spec "$INDEX"', blur('"$P/lsq12/MNC/${SPEC}_lsq12.mnc"', f'"$P/nl/Blurred/${{SPEC}}_NL{stage}"', level)]
        init = "-identity" if stage == 1 else f'-transformation "$P/nl/XFM/${{SPEC}}_nl_{stage-1}.xfm"'
        body += [registration(level) + f' {init} "$P/nl/Blurred/${{SPEC}}_NL{stage}_blur.mnc" "$P/nl/INIT/target_NL{stage}_blur.mnc" "$P/nl/XFM/${{SPEC}}_nl_{stage}.xfm"',
                 '# The current NL transform already includes earlier nonlinear stages.',
                 f'xfmconcat -clobber "$P/lsq12/XFM/${{SPEC}}_origtolsq12.xfm" "$P/nl/XFM/${{SPEC}}_nl_{stage}.xfm" "$P/nl/XFM/${{SPEC}}_origtonl_{stage}.xfm"',
                 f'resample "$P/nl/XFM/${{SPEC}}_origtonl_{stage}.xfm" "$SRC" "$P/nl/MNC/${{SPEC}}_nl_{stage}.mnc"',
                 f'python3 "$S/atlas_qc.py" stage --config "$S/config.resolved.json" --spec "$SPEC" --stage {stage}']
        nl_jobs = array_jobs(f"nl_{stage}_array", "\n".join(body), [f"nl_{stage}_prepare"], "nl")
        gate = job(f"nl_{stage}_gate", f'python3 "$S/atlas_qc.py" gate --config "$S/config.resolved.json" --stage {stage}', nl_jobs, "gate")
        body = [f'need "$P/Quality/Summary/NL{stage}.passed"', 'images=()', 'for SPEC in "${SPECS[@]}"; do',
                f'    item="$P/nl/MNC/${{SPEC}}_nl_{stage}.mnc"', '    need "$item"; images+=("$item")', 'done',
                f'mincaverage -clobber -2 -float -nonormalize "${{images[@]}}" "$P/nl/MNC/NL_{stage}_average.mnc"',
                f'need "$P/nl/MNC/NL_{stage}_average.mnc"']
        previous_job = job(f"nl_{stage}_average", "\n".join(body), [gate], "average")
    final_stage = cfg["max_nl_stage"]
    final_base = cfg["name"] + f"_Atlas_NL{final_stage}"
    finalizer = f'''need "$P/Quality/Summary/NL{final_stage}.passed"
need "$P/nl/MNC/NL_{final_stage}_average.mnc"
ln -sfn "NL_{final_stage}_average.mnc" "$P/nl/MNC/{final_base}.mnc"
printf 'specimen\\tinitialized_source\\ttransform\\tregistered_image\\tstage\\n' > "$P/Quality/final_manifest.tsv"
for SPEC in "${{SPECS[@]}}"; do
    need "$P/nl/XFM/${{SPEC}}_origtonl_{final_stage}.xfm"
    printf '%s\\t%s\\t%s\\t%s\\tNL{final_stage}\\n' "$SPEC" "$P/Source/MNC/$SPEC.mnc" "$P/nl/XFM/${{SPEC}}_origtonl_{final_stage}.xfm" "$P/nl/MNC/${{SPEC}}_nl_{final_stage}.mnc" >> "$P/Quality/final_manifest.tsv"
done
echo "Atlas candidate: $P/nl/MNC/{final_base}.mnc"
echo "Numerical screening passed. Independent anatomical review remains required."
'''
    job("finalize", finalizer, [previous_job], "gate")
    write("jobs.json", json.dumps(graph, indent=2))
    # Manifest covers the generator snapshot, all helpers, jobs, and configuration.
    sums = "".join(hashlib.sha256(f.read_bytes()).hexdigest() + "  " + f.name + "\n" for f in files)
    (output / "generated.sha256").write_text(sums)
    print("Generated " + str(len(graph)) + " job groups in " + str(output))
    print("Voxel size: " + number(cfg["voxel_mm"]) + " mm; final stage: NL" + str(final_stage))
    print("Install all generated files at " + p + "/Scripts and run: bash run_pipeline.sh")
    print("Nothing has been submitted. All NL cohort gates require PASS only.")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, help="JSON settings file")
    ap.add_argument("--output-dir", type=Path, help="Empty local directory; default project_path/Scripts")
    ap.add_argument("--voxel-mm", type=float, help="Override voxel_mm without editing schedules")
    ap.add_argument("--write-example", type=Path, help="Write an editable example JSON and exit")
    ap.add_argument("--print-schedule", action="store_true", help="Print scaled defaults without creating jobs")
    args = ap.parse_args()
    try:
        if args.write_example:
            with args.write_example.open("x") as out:
                json.dump(EXAMPLE, out, indent=2)
                out.write("\n")
            return
        if args.print_schedule:
            print(json.dumps(schedule(DEFAULT_VOXEL_MM if args.voxel_mm is None else args.voxel_mm), indent=2))
            return
        if not args.config:
            ap.error("provide --config or --write-example or --print-schedule")
        cfg = load_config(args.config, args.voxel_mm)
        generate(cfg, args.output_dir or Path(cfg["project_path"]) / "Scripts")
    except (ValueError, OSError, TypeError, KeyError) as exc:
        raise SystemExit("ERROR: " + str(exc))


if __name__ == "__main__":
    main()
