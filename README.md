# Registering embryo heads and adult skulls

The workflow below uses the [cohort atlas constructor](atlas_constructor/Atlas_Constructor.py) and [example configuration](configs/cohort.example.json). The [earlier checkpointed E15.5/E18.5 workflow](docs/atlas_pipeline.md) and [TAG format reference](docs/tag_format_reference.md) are still available. Replace the example paths and Slurm account with values for your installation.

Build one population atlas per cohort, plot the registered specimens against their own atlas, then transfer landmarks from that atlas back to each animal. The starting inputs are the landmark-initialized, normalized specimens, `LM_average.mnc` and its reviewed `LM_average_mask.mnc`. **Already have the final atlas and `Quality/final_manifest.tsv`?** Set the four shell variables for your cohort below, then go straight to [Plot the registered images](#3-plot-the-registered-images).

| | October embryo heads | Adult skulls |
|---|---|---|
| Example project directory | `/path/to/projects/embryo_head_atlas` | `/path/to/projects/adult_skull_atlas` |
| Cohort and isotropic voxel spacing | 20 specimens, **0.0282233 mm** | 19 specimens, **0.0525 mm** |
| Named final atlas in `nl/MNC/` | `embryo_head_atlas_Atlas_NL3.mnc` | `adult_skull_atlas_Atlas_NL3.mnc` |
| Registered files to plot | `Z_*_nl_3.mnc` | `mut_wt_*_skull_nl_3.mnc` |

## 1. Edit the cohort configuration

Choose **one** setup below. Keep these variables in the same Bash shell. On a workstation, set `P` to the corresponding local project directory.

```bash
# Embryo heads
NAME=embryo_head_atlas
P=/path/to/projects/embryo_head_atlas
N=20
PATTERN='Z_*_nl_3.mnc'
```

```bash
# Adult skulls
NAME=adult_skull_atlas
P=/path/to/projects/adult_skull_atlas
N=19
PATTERN='mut_wt_*_skull_nl_3.mnc'
```

For a fresh run, check these three inputs:

- `$P/specimens.txt` contains one **bare filename stem** per animal. Exclude averages, masks and intermediate files. Include the initialization reference if it belongs to the cohort being analyzed.
- `$P/Source/MNC/<specimen>.mnc` contains each **finished, initialized, normalized** volume on the common grid. The adult project has same-named volumes in `Source/Norm/` and `Source/MNC/`. Stage the approved normalized copies in `Source/MNC/` before generating jobs.
- The average and mask default to `$P/Source/MNC/LM_average.mnc` and `$P/Source/MNC/LM_average_mask.mnc`. If your approved pair is in `Source/Norm/`, add `lm_average` and `lm_mask` to the configuration with their absolute paths.

Keep `Atlas_Constructor.py`, `atlas_preflight.py` and `atlas_qc.py` together in `$P/atlas_constructor/`. Save the following embryo example as **`$P/atlas_constructor/config.json`**. For the adult run, change `name`, `project_path` and `voxel_mm` to the adult values above. `../specimens.txt` is resolved from the JSON file's directory. The constructor scales the registration schedule from `voxel_mm`.

```json
{
  "name": "embryo_head_atlas",
  "project_path": "/path/to/projects/embryo_head_atlas",
  "specimen_list": "../specimens.txt",
  "voxel_mm": 0.0282233,
  "profile": "conservative_v1",
  "max_nl_stage": 3,
  "minc_toolkit": "/opt/minc/1.9.18",
  "octave_bin": "/path/to/conda/envs/atlas-registration/bin",
  "account": "your_slurm_account"
}
```

**Software.** The constructor uses Python 3.8+ and the standard library. The jobs need Bash 4 or newer, `sha256sum`, `flock`, Slurm, MINC Toolkit 1.9.18 and a working Octave for `xfmavg`. Each generated job sources `Scripts/common.sh` for the MINC/Octave paths, library paths and `MINC_FORCE_V2`. For a new plotting installation, run `conda env create -f atlas_environment.yml` followed by `conda activate atlas-registration`. Install 3D Slicer on the workstation used to place points. [Companion Conda environment](atlas_environment.yml)

## 2. Register the images

Run on the **cluster login node**. For a fresh cohort, `Scripts/` must be empty or absent. If that directory contains only an older `spec_list.txt`, preserve it outside `Scripts/` and reconcile it with the root specimen list first. Generate the complete bundle for your project rather than reusing scripts with absolute paths from an older run.

```bash
cd "$P"
python3 atlas_constructor/Atlas_Constructor.py --config atlas_constructor/config.json --output-dir Scripts
bash Scripts/run_pipeline.sh --dry-run
bash Scripts/run_pipeline.sh
```

If a complete `Scripts/` bundle was already generated for **this exact project and cohort**, inspect `Scripts/config.resolved.json` and `Scripts/specimens.txt`. With no submission ledger, start at the dry run. With an unfinished ledger, follow the recovery instructions below.

The launcher submits the dependencies. `prepare.sh` checks the inputs and blurs the initialization target. LSQ6 rigidly aligns each animal to `LM_average`. LSQ12 registers all ordered specimen pairs, including self-pairs, and averages each animal's affine transforms. NL1, NL2 and NL3 register each affine-aligned specimen to the evolving cohort average. Each round must pass numerical QC before its mean becomes the next target. `finalize.sh` writes the final atlas link and the specimen-to-transform manifest.

| What to check | Where or how |
|---|---|
| Job is running, stalled or failed | `squeue -u "$USER"`, then `Quality/submissions.jsonl` for job IDs and `Quality/logs/` for the first failed job's error. |
| Other interruption | Resolve the first failure. Let running jobs finish and cancel only confirmed blocked descendants by their exact ledger IDs. From `$P`, run `python3 Scripts/submit_pipeline.py --resume --dry-run`, then `python3 Scripts/submit_pipeline.py --resume`. Matching completed tasks are skipped. |
| Numerical QC | `atlas_preflight.py` writes `Quality/preflight.json`. `atlas_qc.py` runs automatically for each specimen and round. Read `NL3_gate.json` and `NL3_cohort_summary.tsv` in `Quality/Summary/`. A `WARN`, `FAIL` or `ERROR` blocks averaging. The affected `Quality/Jacobian/<id>_NL3.json` gives reasons and its companion Jacobian maps locate the issue. |
| Build finished | Confirm `Quality/Summary/NL3.passed`, `nl/MNC/NL_3_average.mnc` and `Quality/final_manifest.tsv`. The named atlas in the cohort table links to this mean. The manifest should have one data row per animal. |

For a read-only check on an interrupted run, use `python3 Scripts/atlas_preflight.py --config Scripts/config.resolved.json --verify-snapshot`. For manual QC debugging, `atlas_qc.py stage --help` and `atlas_qc.py gate --help` describe the per-specimen and cohort commands. Rerunning those commands writes QC records and can invalidate a previous gate, so preserve the original records and use an idle run.

## 3. Plot the registered images

Run the full cohort on a workstation or allocated compute node with the plotting environment active. Set `PLOT` to your copy of `enhanced_mesh_dist_tool.py` (version `2026.10.21.registration_qc.1`). The path below is the plotting repository used for the October analysis.

```bash
PLOT="$HOME/github/musmorph-registration/plotting_tools/enhanced_mesh_dist_tool.py"
M="$P/nl/MNC"
ATLAS="$M/${NAME}_Atlas_NL3.mnc"
Q="$P/Quality/Surface_NL3"
cohort=("$ATLAS" -d "$M" -p "$PATTERN" --expected-specimens "$N")
python3 "$PLOT" "${cohort[@]}" --thresholds-only
```

**Embryo heads.** Preview the contour in the atlas and specimens. The October final heatmap used **0.50 for both surfaces**. The earlier 0.40 choice was for the initialization mask. Look at the snout and the limbs/paws where they enter the field. Surrounding mounting material can attach to the head at a low threshold.

```bash
python3 "$PLOT" "${cohort[@]}" --preview-thresholds 0.35 0.40 0.45 0.50 -o "$Q/preview"
TA=0.50
TS=0.50
```

**Adult skulls.** Choose candidate values from the adult profiles in **real image intensity units**. Inspect the preview PNGs for bone, sutures, background and field-of-view edges. The unsigned-short storage range alone does not give a bone threshold.

```bash
read -r -p 'Adult thresholds to preview, separated by spaces: ' -a candidates
python3 "$PLOT" "${cohort[@]}" --preview-thresholds "${candidates[@]}" -o "$Q/preview"
read -r -p 'Reviewed adult atlas threshold: ' TA
read -r -p 'Reviewed adult specimen threshold: ' TS
```

**For either cohort**, generate the heatmaps, rankings and overlays using the thresholds chosen for that cohort:

```bash
python3 "$PLOT" "${cohort[@]}" --registration-qc \
  --threshold-atlas "$TA" --threshold-specimen "$TS" --no-viz -o "$Q/results"
```

Open `*_registration_qc.csv` and the paired outline/checkerboard PNGs in `overlays/`. Start with extraction failures, the largest symmetric surface distances and the lowest fixed-ROI intensity correlations. In the October embryo run, 20 were selected and 19 measured. One specimen reached the image boundary at the selected threshold. The report keeps it as an extraction failure.

To open one heatmap on your workstation, give the specimen as the second positional argument. Replace the example ID with an actual specimen stem. Use the matching cohort's `TA` and `TS`.

```bash
id=your_specimen_stem
python3 "$PLOT" "$ATLAS" "$M/${id}_nl_3.mnc" --registration-qc \
  --threshold-atlas "$TA" --threshold-specimen "$TS" -o "$Q/view_$id"
```

| Plotting choice | How to use it |
|---|---|
| Interactive heatmap | On a graphical workstation, repeat the command without `--no-viz`. Left/Right cycles animals, `M` shows the mean, `U` changes mm/voxel units and `V` picks a vertex. Blue means an atlas vertex lies inside the specimen surface, red outside. Review individuals because opposite signed offsets can cancel. |
| Variable contrast | `--threshold-mode relative` adapts the cutoff to each volume's intensity landmarks. `atlas` shares a numeric cutoff, `per-volume` runs independent Otsu, and `quantile` matches the positive-voxel percentile. To use the chosen policy, omit fixed specimen overrides. For reviewed exceptions, replace the two threshold flags with `--threshold-map thresholds.json`, e.g. `{"atlas":0.50,"default_specimen":0.50,"specimen_nl_3.mnc":0.45}`. |
| Exports and sensitivity | Add `--histogram` for a PNG, `--save-vtp` for an atlas with distance arrays, `--save-meshes` for PLYs, or `--save-per-vertex` for CSV. `--threshold-sensitivity 0.10` perturbs the specimen threshold fraction by ±10%. `--qc-mask` changes the intensity-correlation ROI only. Run `python3 "$PLOT" --help` for sampling, surface smoothing, simplification and color range options. |

## 4. Place landmarks on the final atlas

Open **`$ATLAS`** in 3D Slicer. In **Markups → Fiducial**, create a list named `atlas_landmarks`. Place and label homologous points on the final NL3 anatomy, refine them in all three slice views, and verify a known left/right feature. Save the original Markups list and export the defined points as `atlas_landmarks.fcsv`. If the list has a parent transform, harden it on an export copy so its saved coordinates are in atlas space.

On the machine running MINC, set up a directory for this landmark revision. Place the exported FCSV at `$L/atlas_landmarks.fcsv`. Set the helper path to the cloned repository’s `helper_scripts/` directory.

```bash
L="$P/Landmarks/NL3_v1"
H="$HOME/github/musmorph-registration/helper_scripts"
mkdir -p "$L"/{ras,atlas_tag,xfm,subject_tag,from_tag,subject_fcsv,check}
```

If you already have `atlas_landmarks.tag` in **single-volume MINC world XYZ (RAS), millimetres**, put it in `$L/atlas_tag/`. For a Slicer FCSV, run [Export the atlas TAG](#export-the-atlas-tag). It handles the LPS/RAS header in the supplied converter's input and retains your original anatomical names.

## 5. Backpropagate the landmarks

Each `<id>_origtonl_3.xfm` maps an initialized specimen to the final atlas. **Invert it once** to move atlas points into that specimen. Keep all referenced displacement-grid `.mnc` files with the XFMs. On the cluster, `source "$P/Scripts/common.sh"` loads the project's MINC tools and changes to `Scripts/`. The commands below use absolute paths.

Try one specimen first. The example takes its ID from the completed manifest. `-vol1` selects the single point set and `-transformation` is the full spelling of the toolkit option.

```bash
id=$(awk -F '\t' 'NR==2 {print $1}' "$P/Quality/final_manifest.tsv")
xfminvert "$P/nl/XFM/${id}_origtonl_3.xfm" "$L/check/${id}_atlastoorig.xfm"
transformtags -vol1 -transformation "$L/check/${id}_atlastoorig.xfm" \
  "$L/atlas_tag/atlas_landmarks.tag" "$L/check/${id}_subject_landmarks.tag"
```

To process the cohort, take the actual transform path from each manifest row. Use a fresh landmark revision directory for a new point set.

```bash
(
  set -euo pipefail
  {
    IFS= read -r header
    while IFS=$'\t' read -r id initialized forward registered stage; do
      [[ "$stage" == NL3 && -s "$forward" ]]
      inverse="$L/xfm/${id}_atlastoorig.xfm"
      xfminvert "$forward" "$inverse"
      transformtags -vol1 -transformation "$inverse" "$L/atlas_tag/atlas_landmarks.tag" \
        "$L/subject_tag/${id}_subject_landmarks.tag"
    done
  } < "$P/Quality/final_manifest.tsv"
)
```

[Return the subject points to Slicer](#return-the-subject-points-to-slicer) and overlay each set on **`Source/MNC/<id>.mnc`**, the initialized source used for registration. Check a left/right landmark and the snout or another clear boundary in all three planes. For a round trip, apply the forward XFM to the returned subject TAG and compare its world coordinates with the original atlas TAG. Anatomical accuracy is assessed against independently placed specimen landmarks.

If the required output is in **raw scanner space** and initialization moved the anatomy, concatenate the verified *raw → initialized* XFM first and `<id>_origtonl_3.xfm` second using `xfmconcat`. Invert that combined transform and apply it to the atlas TAG exactly as above. A change in sampling that preserved the same anatomical world frame needs no additional transform. [MINC transformtags](https://bic-mni.github.io/man-pages/man/transformtags.html) · [MINC transform order](https://bic-mni.github.io/man-pages/man/xfmconcat.html)

## Slicer and the supplied landmark converters

These two recipes are needed when passing landmarks through FCSV. The supplied converters copy numeric XYZ. An LPS point `(2, −3, 4)` is RAS `(−2, 3, 4)`. The order `zspace yspace xspace` in a MINC header describes voxel storage. Use *world* XYZ for TAGs. [Slicer FCSV conventions](https://slicer.readthedocs.io/en/latest/developer_guide/modules/markups.html)

### Export the atlas TAG

Run once after placing the points. This gives `fcsv_to_tag.py` a working RAS copy with numeric labels `F-1`, `F-2`, etc. Keep `atlas_landmarks.fcsv` as the anatomical label key. Compare the printed expected count with the actual TAG count. The supplied helper's own count is off by one. ### <- fcsv_to_tag.py functions as is but needs looked into ###

<details>
<summary>Commands to convert the Slicer export to an atlas TAG</summary>

```bash
python3 - "$L" <<'PY'
import csv, math, sys
from pathlib import Path
p = Path(sys.argv[1])
lines = (p / "atlas_landmarks.fcsv").read_text(encoding="utf-8-sig").splitlines()
system = next((s.split("=", 1)[1].strip().upper() for s in lines
               if s.lower().startswith("# coordinatesystem") and "=" in s), "")
if system not in {"LPS", "1", "RAS", "0"}:
    raise ValueError("Check the coordinate-system declaration in the exported FCSV")
rows = list(csv.reader(s for s in lines if s.strip() and not s.startswith("#")))
if not rows:
    raise ValueError("The atlas FCSV contains no landmarks")
with (p / "ras/atlas_landmarks.fcsv").open("w", newline="") as f:
    f.write("# Markups fiducial file version = 4.11\n# CoordinateSystem = RAS\n")
    f.write("# columns = id,x,y,z,ow,ox,oy,oz,vis,sel,lock,label,desc,associatedNodeID\n")
    writer = csv.writer(f)
    for i, row in enumerate(rows, 1):
        x, y, z = map(float, row[1:4])
        if len(row) < 14 or not row[11].strip() or not all(map(math.isfinite, (x, y, z))):
            raise ValueError(f"Review atlas point {i}")
        if system in {"LPS", "1"}:
            x, y = -x, -y
        writer.writerow([i, x, y, z, 1, 0, 0, 0, 1, 1, 0, f"F-{i}", "", ""])
print(len(rows), "atlas landmarks expected")
PY
python3 "$H/fcsv_to_tag.py" "$L/ras" "$L/atlas_tag"
awk '/"Marker"/ {n++} END {print n+0, "atlas TAG points"}' "$L/atlas_tag/atlas_landmarks.tag"
```

</details>

### Return the subject points to Slicer

The supplied `tag_to_fcsv.py` copies XYZ and declares the output LPS. The block below writes **RAS** files for these MINC world points. For TAGs made above, it restores anatomical names by numeric ID. If you started with a standalone TAG, omit `atlas_landmarks.fcsv` from this revision directory. The block then uses the names in the TAG, or numbered labels for anonymous points. Load the files in `subject_fcsv/` into Slicer. ### <- tag_to_fcsv.py
works as is, but look into this ###
<details>
<summary>Commands to convert subject TAGs and restore landmark labels</summary>

```bash
python3 "$H/tag_to_fcsv.py" "$L/subject_tag" "$L/from_tag"
python3 - "$L" "$P/Quality/final_manifest.tsv" <<'PY'
import csv, math, re, shlex, sys
from pathlib import Path
p, manifest = map(Path, sys.argv[1:])
def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.reader(s for s in f if s.strip() and not s.startswith("#")))
master = p / "atlas_landmarks.fcsv"
labels = [r[11] for r in rows(master)] if master.exists() else None
with manifest.open(newline="") as f:
    subjects = [r["specimen"] for r in csv.DictReader(f, delimiter="\t")]
for subject in subjects:
    stem = subject + "_subject_landmarks"
    tag = (p / "subject_tag" / (stem + ".tag")).read_text()
    if not re.search(r"\bVolumes\s*=\s*1\s*;", tag):
        raise ValueError(f"{subject}: expected a single-volume TAG")
    body = re.search(r"\bPoints\s*=\s*(.*?);", tag, re.S).group(1)
    points = [shlex.split(s) for s in body.splitlines() if s.strip() and not s.lstrip().startswith("%")]
    coords = rows(p / "from_tag" / (stem + ".fcsv"))
    if not points:
        raise ValueError(f"{subject}: empty TAG")
    if labels is not None:
        ids = [int(pt[5]) for pt in points]
        if sorted(ids) != list(range(1, len(labels)+1)) or len(coords) != len(points):
            raise ValueError(f"{subject}: check landmark count and IDs")
    with (p / "subject_fcsv" / (stem + ".fcsv")).open("w", newline="") as f:
        f.write("# Markups fiducial file version = 4.11\n# CoordinateSystem = RAS\n")
        f.write("# columns = id,x,y,z,ow,ox,oy,oz,vis,sel,lock,label,desc,associatedNodeID\n")
        writer = csv.writer(f)
        for i, pt in enumerate(points, 1):
            xyz = tuple(map(float, pt[:3]))
            if len(xyz) != 3 or not all(map(math.isfinite, xyz)):
                raise ValueError(f"{subject}: invalid point {i}")
            if labels is None:
                name = pt[-1] if len(pt) in (4, 7) and pt[-1] not in ("", "Marker") else f"F-{i}"
            else:
                if tuple(map(float, coords[i-1][1:4])) != xyz:
                    raise ValueError(f"{subject}: TAG/FCSV mismatch at point {i}")
                name = labels[int(pt[5])-1]
            writer.writerow([i, *xyz, 1, 0, 0, 0, 1, 1, 0, name, "", ""])
print(f"Wrote labeled RAS files for {len(subjects)} specimens")
PY
```

</details>

**Other supplied tools.** `test_atlas_constructor.py` and `test_atlas_qc.py` check a new installation. Run each with `python3` from `atlas_constructor/`. `combine_tags.py -d TAG_DIR -s SPECIMEN_LIST -r REF` makes paired *reference/specimen* TAGs for earlier initialization from matching point rows. `bmp_to_mnc.py INPUT_DIR OUTPUT.mnc --spacing MM` imports a BMP stack, and `downsample_mncs.py INPUT_DIR OUTPUT_DIR FACTOR` resamples volumes. The registration begins after those upstream tools have produced the reviewed inputs.

## Abridged instructions

1. Pick the embryo or adult settings, check `specimens.txt`, and edit `atlas_constructor/config.json` with the project path and voxel size.
2. From `$P`, run `python3 atlas_constructor/Atlas_Constructor.py --config atlas_constructor/config.json --output-dir Scripts`, then `bash Scripts/run_pipeline.sh --dry-run` and `bash Scripts/run_pipeline.sh`. For an existing interrupted run, use `python3 Scripts/submit_pipeline.py --resume` after resolving the failure.
3. Confirm the NL3 gate and final manifest. Plot `<name>_Atlas_NL3.mnc` against the cohort's `*_nl_3.mnc` files with `enhanced_mesh_dist_tool.py`. Preview the boundaries before fixing both thresholds.
4. Place points on the final atlas in Slicer. Export a single-volume world-RAS TAG.
5. For each animal, invert `<id>_origtonl_3.xfm`, apply the inverse to the atlas TAG with `transformtags`, then open the labeled points on that animal's initialized source.
