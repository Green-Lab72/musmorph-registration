# musmorph-registration

MINC preprocessing, population-atlas construction, fixed-target registration,
and surface comparison utilities.

The new [checkpointed atlas generator](docs/atlas_pipeline.md) reads actual MINC
geometry on the execution machine, records an explicit resolution policy, and
submits one nonlinear checkpoint at a time. Start with
`job_scripts/Atlas_Pipeline.py` and `configs/atlas_pipeline.example.json`.
It is an executable candidate workflow; synthetic execution tests do not
establish anatomical validity or guarantee fold-free registrations.

Existing scripts and historical protocols remain available. See the [tag-format reference](docs/tag_format_reference.md) before considering
changes to the current tag/FCSV workflow.
