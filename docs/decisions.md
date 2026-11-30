# Project decisions

## 2026-10-01 — focus on atlas construction

Earlier work used the 0.016-mm population-atlas generator, with increasing folding/distortion in later nonlinear stages despite clean-looking averages and usable landmark backpropagation. The conservative fixed-target NL3 PASS score is insufficient to select NL3 scientifically. The latest separate QC tests have not addressed the main concern. Prior generated handoffs remain historical context, not a mandate to follow their entire roadmap.

Current implementation: add `job_scripts/Atlas_Pipeline.py` alongside the existing scripts, with actual-header resolution handling, explicit physical/voxel scaling, unmasked registration inputs, successful SLURM dependencies, immutable inputs/configuration records, and one nonlinear checkpoint per submission. Preserve the old generators and current tag/FCSV conversion behavior. A copied configuration and subject list are required before generating a real run bundle; no cluster job has been launched.

The conservative fixed-target controls are available as an atlas-building candidate, not a validated atlas-building prescription. The physical-mm policy is the default so simply acquiring finer voxels does not automatically request finer deformation. The alternative voxel-scaled policy is explicit and recorded. Neither guarantees fold-free or anatomically correct registration. Future profile changes should respond to specific observed anatomy.

Working tag examples should be checked with actual MINC readers and known point correspondences before making converter changes. Primary MNI tag documentation has been located and linked in `docs/tag_format_reference.md`.
