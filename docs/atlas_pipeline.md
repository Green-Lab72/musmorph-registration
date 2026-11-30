# Checkpointed population-atlas generator

`job_scripts/Atlas_Pipeline.py` builds on the existing population workflow: initialized sources → LSQ6 → pairwise LSQ12 → evolving nonlinear averages. The historical `Atlas_Pipeline_016mm.py`, fixed-target generators, and tag/FCSV converters are unchanged. This is a new executable candidate, not a retroactive repair of historical runs or a validated anatomical protocol.

The aim is to make the calculations explicit and recoverable while retaining opportunities to inspect individual specimens. A sharper average and a sampled Jacobian PASS do not establish that anatomy was preserved. This generator does not issue anatomical PASS scores, silently choose a different stage for each specimen, or publish `final/` outputs.

## Resolution policy

Actual source, initial-average, and mask geometry is read with `mincinfo` on the machine holding the data. Local job generation needs no server connection and no guessed voxel size. Preflight records signed steps, starts, dimension order, direction cosines, units, resolved symlinks and input identities. It requires regular 3-D scalar images in millimetres and checks the mask against the reference grid and exact binary values. Nonzero starts and negative steps are preserved. Missing units cause an actionable error; verify acquisition/provenance before changing headers.

Choose the scaling policy explicitly in JSON:

| Setting | How spatial numbers are calculated | Intended use |
|---|---|---|
| `physical_mm` (default) | Keep the profile's matching scales in mm; increase blur/step when needed to respect the voxel floor | Comparing similar anatomy sampled at different voxel sizes |
| `voxel_scaled` | Multiply FWHM, step and neighborhood diameter by `max(abs(reference steps)) / baseline_voxel_mm`, then apply the voxel floor | An explicit experiment maintaining approximate voxel-relative matching scales |

The floor is `sampling_floor_voxels × coarsest absolute voxel step`. LSQ6 uses the coarsest axis across all original sources and the reference; subsequent stages use the reference because their registration inputs have been resampled onto that grid. This is a conservative isotropic matching schedule for possibly anisotropic images, not a claim that the input sampling is isotropic. Every axis remains recorded; very anisotropic inputs may warrant preprocessing or a different method.

FWHM and step are stored as separate fields, although the provided presets intentionally give them equal values. The nonlinear matching neighborhood is recorded separately as `lattice_diameter_mm`. Simplex settings, tolerances, iteration counts, update weight, stiffness, similarity/cost ratio and maximum deformation setting are held fixed when voxel size changes. There is no empirically established rule here for automatically scaling optimizer controls or compensating for different embryo ages/sizes.

`conservative_v2_intermediate` uses the rounded numerical settings of the supplied 0.024-mm fixed-target pilot as a candidate baseline. At 0.016, 0.024 and 0.027 mm, `physical_mm` retains NL steps/FWHMs of 0.275, 0.205, 0.137 and optionally 0.091 mm. Under `voxel_scaled`, the first NL step at 0.016 mm is approximately 0.183334 mm. These are different experiments; smaller voxels do not by themselves justify a finer anatomical deformation model.

`legacy_016` retains the older 0.016-mm script's spatial and optimizer numbers at its baseline. It is provided for comparison. It does **not** reproduce the old masking behavior or endorse the old late nonlinear stages. Transferring either preset to evolving population targets requires anatomical assessment; the fixed-target pilot's PASS results do not validate that transfer.

Inspect `resolved_schedule.txt` and `resolved_run.json` after preflight. Every actual command is logged as an argument list in its task's `commands.jsonl` and printed into the Slurm log. [MINC minctracc documentation](https://bic-mni.github.io/man-pages/man/minctracc.html) describes the underlying controls.

## Configure and generate locally

Requirements: Python 3.9 or newer; MINC/Octave are needed on the execution machine, not for generation. The example contains explicit placeholder data paths. Set those paths and the age to the intended cohort; use a **new empty run directory**. Input images remain at their existing paths.

```bash
cd ~/github/musmorph-registration
cp configs/atlas_pipeline.example.json /private/tmp/my_atlas.json
# Edit /private/tmp/my_atlas.json with the actual cluster paths and age.
# Prepare /private/tmp/specimens.txt: one exact Source/MNC basename per line, without .mnc.
python3 job_scripts/Atlas_Pipeline.py generate \
  --config /private/tmp/my_atlas.json \
  --specimens /private/tmp/specimens.txt \
  --output /private/tmp/my_atlas_bundle
```

At least two distinct specimens are required for population affine registration. Whitespace, blank lines and full-line comments are handled; duplicates, path components and ambiguous reserved IDs are rejected. No last-line newline is required. Age metadata is an explicit cohort declaration, not inferred from IDs or verified against an unavailable subject database.

Copy the entire bundle to the server using your usual method. It contains the frozen Python worker, configuration, specimen list, scripts and their checksums. Do not edit a generated bundle to change a running experiment; generate a new bundle/run instead. Runtime output paths must avoid spaces and shell metacharacters because the installed `xfmavg` internally uses shell commands. The bundle directory itself can contain spaces.

## Run in checkpoints on the server

The following use `/path/to/my_atlas_bundle` as a placeholder for the copied bundle. These commands are prepared instructions; no cluster jobs were submitted during development.

Optionally run preflight alone on a compute node first:

```bash
sbatch /path/to/my_atlas_bundle/preflight.sbatch /path/to/my_atlas_bundle
```

After that job completes and its configuration/geometry checks are satisfactory, or to run preflight as the first dependency in the linear phase:

```bash
bash /path/to/my_atlas_bundle/submit.sh --stage linear
```

That phase submits preflight, reference blurs, rigid subjects/average, per-subject affine blurs, pairwise affine registration, cumulative affine subjects, and the affine average. Each job depends on successful completion of its predecessor. Failed array tasks prevent dependent averaging. The script exits after **submission**, with job IDs recorded under `submissions/`; it does not report that the jobs completed.

Inspect the individual affine images and reference coverage before nonlinear registration. Then submit a single nonlinear checkpoint:

```bash
bash /path/to/my_atlas_bundle/submit.sh --stage NL1
```

After completion and review, `--stage NL2` submits only NL2, and similarly for NL3/NL4 if generated. The default `nl_stages=3` prepares three possible checkpoints; it does not automatically execute or select NL3. `nl_stages=0` supports an affine-only build. There is no batch command that silently advances through every NL stage.

List completed checkpoint paths with:

```bash
python3 /path/to/my_atlas_bundle/atlas_pipeline.py status --bundle /path/to/my_atlas_bundle
```

For each checkpoint, the command reports its average image and a `subjects.tsv` giving exact source, cumulative transform and unmasked resample paths. Files stay within their recorded task attempt directories so no relative XFM grid references are broken by relocation. Completion is labeled `COMPUTED_NOT_REVIEWED`.

## Efficiency and recovery

- Reference blurs are shared; each subject's affine blurs are generated once and shared across pairwise jobs. Population affine registration still costs N(N−1) fits; this implementation does not claim to change that algorithmic cost.
- Slurm arrays have configurable concurrency. Submission reads the cluster's `MaxArraySize` and splits larger arrays into sequential batches with explicit index offsets. A batch's success is required before the next begins, keeping concurrency bounded.
- Every task writes into a new attempt directory and records completion atomically only after its output files and XFM grid dependencies exist. Failed attempts are retained for diagnosis. Existing historical directories and generated bundles are refused as output destinations.
- `--retry` resubmits a phase only after accounting confirms its previous jobs terminated. Unchanged completed tasks are reused; unfinished tasks get new attempt directories. No deletion or overwrite of earlier attempts occurs. Unknown submission outcomes require job-ID reconciliation before retrying. `sacct`, `scontrol`, and filesystem advisory locks must work on the cluster.
- `hash_inputs=false` records resolved path, size, modification time and geometry, avoiding an additional full read of every large scan. Set it true for SHA-256 identities at preflight. Routine tasks check input metadata; they do not repeatedly rehash all scans. Input data should be immutable during a run. Small transform files are hashed in completion records.
- Runtime receipts record source/target identities, component order, grid dependencies, stage, profile and Slurm job IDs. The bundle checksum identifies the exact generator/configuration; `resolved_run.json` records tool paths and the reported MINC version.

Generated jobs use `afterok` and cancellation of invalid dependencies; successful submission alone is not completion. [Slurm dependency documentation](https://slurm.schedmd.com/sbatch.html#OPT_dependency).

## Anatomical and numerical boundaries

Registration inputs and averages are unmasked. Only the target/model mask is passed to registration. The supplied initial mask remains fixed on the common reference grid; inspect its coverage as population averages evolve. This implementation does not automatically create per-subject masks, update the mask anatomically, or correct cropping/coverage biases in the mean.

Each cumulative checkpoint is resampled once from its exact pipeline source. The NL fit still uses the affine resample, as in the existing construction algorithm. Later NL transforms refine the prior affine-space NL transform; only the affine and the resulting cumulative NL mapping are concatenated. Prior NL checkpoints are not concatenated again. The exact target average used to estimate each NL fit is recorded separately from the new average produced afterward.

The pipeline preserves the existing pairwise affine averaging approach. It has no nonlinear mean-deformation recentering and does not claim to create an unbiased atlas. `orig`/pipeline source means the exact input image, which may already be initialized and normalized; raw-acquisition landmark propagation still requires the separate initialization chain.

Preflight rejects bad file geometry, nonbinary masks, constant/nonfinite image statistics, singular/reflected affine components and missing XFM grid dependencies. These checks catch execution problems. They do not prevent nonlinear folding, establish correspondence, or prove that a supplied displacement grid is anatomically valid. **No topology guarantee is introduced by resolution scaling or by the conservative preset.** Review the individual registered specimens and anatomically meaningful landmarks at each selected checkpoint. A numerical Jacobian screen can complement that review, but is not an acceptance decision by itself.

Existing historical affine outputs are not automatically imported: their source/target provenance would need a dedicated import manifest. Resume currently applies to checkpoints produced by this new bundle. No historical registrations need to be rerun merely to install or inspect this generator.

## Verification

```bash
python3 -B -m unittest discover -s tests -v
# Optional real-MINC test on two tiny synthetic images; no Slurm:
python3 -B tests/smoke_atlas_pipeline.py --output /private/tmp/new_atlas_smoke
```

The tests cover malformed inputs, 16/24/27-µm schedules, signed anisotropic geometry, pair indexing, changed files, missing displacement grids, shell syntax, bundle immutability, successful dependencies, array chunking, submission failure and retry restrictions. The real-MINC smoke test runs through NL2 and checks cumulative point propagation/inversion, original-source resampling and task reuse. MINC range diagnostics, even when commands return zero, are counted in its result and retained in its log. It does not validate real embryo anatomy, cluster execution, larger-cohort Octave averaging, or the scientific quality of nonlinear checkpoints.
