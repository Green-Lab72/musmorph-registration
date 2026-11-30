MESH DISTANCE TOOL: REGISTERED EMBRYO COHORT QC
Updated 21 October 2026 | Tool version 2026.10.21.registration_qc.1

WHAT CAUSED THE BLOCK

Your command was valid for one specimen. Its -p "*.mnc" did not select the
other specimens: a pattern is used only together with -d/--directory.

The automatic thresholds were extracting surrounding medium as well as the
head. Keeping the largest component cannot separate medium that is attached
to the head. A rendering transfer-function adjustment in Slicer changes what
you see; this tool needs an explicit anatomical segmentation threshold.

There was a second problem in the old result. The specimen mesh had 181,248
boundary edges after simplification/cleaning. The old tool nevertheless gave
inside/outside signs and an enclosed volume. Those signed results should not
be used to judge registration or biological growth. Your reported +0.2648 mm
mean came from the wrong/invalid surfaces, rather than a verified head-to-head
comparison. Opposite registration offsets can also cancel in a signed mean.

The earlier initialization LM_average.mnc supplied in this conversation
confirms that low thresholds follow the block. On that image, 0.40 follows
the head much better. This is a starting threshold to inspect, not a proven
threshold for the final NL3 atlas or every registered specimen.

QUICK START

1. Replace your existing plotting_tools/enhanced_mesh_dist_tool.py with the
   updated file in this package. Keep a backup of the old file if desired.
   Keep using the Python environment in which your old tool ran.

2. Work in the directory containing the final NL3 atlas and the registered
   Z_*_nl_3.mnc specimens. On your cluster this is expected to be:

   cd /path/to/embryo_head_atlas/nl/MNC

   On your Mac, use the corresponding local directory instead.

3. Preview the head extraction for the entire cohort. This does not compute
   meshes or distances and does not modify the images:

   python3 ~/github/musmorph-registration/plotting_tools/enhanced_mesh_dist_tool.py \
     embryo_head_atlas_Atlas_NL3.mnc \
     -d . -p "Z_*_nl_3.mnc" --expected-specimens 20 \
     --preview-thresholds 0.35 0.40 0.45 0.50 \
     -o threshold_check

   Open the PNG files in threshold_check. Cyan should follow the outer head,
   excluding the mounting block while retaining the anatomy you intend to
   compare. Red/INVALID means the segmentation failed a preview check. These
   are three central slices, so inspect suspicious cases in your volume viewer
   as well. Final mesh extraction uses the full-resolution volume.

   For a faster first look at only the specimen from your original command:

   python3 ~/github/musmorph-registration/plotting_tools/enhanced_mesh_dist_tool.py \
     embryo_head_atlas_Atlas_NL3.mnc Z_T_27_Eby_9_reoriented_nl_3.mnc \
     --preview-thresholds 0.35 0.40 0.45 0.50 -o threshold_check_single

4. If 0.40 outlines the head appropriately in the atlas AND the specimens,
   compare the cohort:

   python3 ~/github/musmorph-registration/plotting_tools/enhanced_mesh_dist_tool.py \
     embryo_head_atlas_Atlas_NL3.mnc \
     -d . -p "Z_*_nl_3.mnc" --expected-specimens 20 \
     --registration-qc \
     --threshold-atlas 0.40 --threshold-specimen 0.40 \
     --no-viz -o registration_qc

   Set BOTH thresholds. Supplying only --threshold-atlas leaves the original
   relative landmark policy active for specimens, which can raise their
   thresholds substantially on this dataset.

5. Open registration_qc/*_registration_qc.csv. Extraction failures appear
   first. Among measured specimens, surface_rank=1 has the largest symmetric
   surface mismatch; intensity_rank=1 has the lowest intensity correlation.
   Review the first few in BOTH rankings using their PNGs under
   registration_qc/overlays. The script prints these two shortlists too.

   Do not assume that the specimen named in the example is an outlier: its
   identity was used only because it was in your original command.

WHAT TO LOOK FOR

Column                          Meaning / review direction
------------------------------  ---------------------------------------------
symmetric_mean_surface_mm       Mean absolute distance in both directions;
                                larger means worse outer-surface agreement.
symmetric_p95_surface_mm         95th percentile of the pooled two directions;
                                larger highlights substantial local mismatch.
ncc_fixed_atlas_roi              Pearson correlation in the same atlas ROI for
                                every specimen; lower means worse intensity
                                agreement, including internal structures.
dice                            Independent outer-mask overlap, 0 to 1;
                                smaller means poorer outline overlap.
centroid_offset_mm              Distance between foreground centroids;
                                larger can flag residual pose/shape mismatch.
mask_volume_ratio               Specimen mask size divided by atlas mask size;
                                strongly affected by segmentation/anatomy.
status                          MEASURED_REVIEW_REQUIRED is a measurement,
                                not an automatic registration pass.
                                FAILED_REVIEW_EXTRACTION needs threshold/FOV
                                inspection before judging its registration.

Each overlay PNG contains axial, coronal and sagittal views at three levels.
For each pair, the left panel overlays cyan atlas and orange specimen outlines
on the atlas. The right panel alternates atlas/specimen intensities as a
checkerboard. Look for jumps or duplicated boundaries across tile borders.
Intensity display contrast is adjusted separately for readability; the images
are not moved, fitted or re-registered. Internal misalignment can remain even
when the outlines and surface distances look good.

Differences in anatomy, stain, damage, intensity correction, and segmentation
can also worsen these metrics. Confirm an apparent outlier in slices before
excluding it or rerunning registration. Do not tune thresholds to minimize a
distance score. The atlas includes the specimens being examined, so this is
a residual mismatch screen rather than independent validation.

IF A COMMON THRESHOLD DOES NOT FIT EVERY IMAGE

Use visible anatomy to choose thresholds per volume. Copy
thresholds.example.json into your working directory, then edit it. Its keys
are "atlas", "default_specimen", and optionally exact specimen basenames or
stems. For example, an individually justified threshold can be added as:

  "Z_T_27_Eby_9_reoriented_nl_3.mnc": 0.45

That 0.45 is an illustration, not a recommendation for this specimen.
Run with the map instead of the two explicit threshold arguments:

   python3 ~/github/musmorph-registration/plotting_tools/enhanced_mesh_dist_tool.py \
     embryo_head_atlas_Atlas_NL3.mnc \
     -d . -p "Z_*_nl_3.mnc" --expected-specimens 20 \
     --registration-qc --threshold-map thresholds.example.json \
     --no-viz -o registration_qc_custom

Per-specimen map entries override --threshold-specimen. An explicit atlas
threshold overrides the atlas map entry. Otherwise the map defaults apply.

INTERACTIVE REVIEW

Omit --no-viz on a machine with a display to show the colored atlas mesh.
Left/Right (or brackets) cycles through individual specimens and the cohort
mean; M returns to the mean. The title names the current specimen. Existing
U, Tab, P, S and vertex-picking controls are retained. Review individuals:
averaging signed distance maps can hide opposite offsets.

Optional --save-vtp saves the atlas with per-specimen distance arrays for
ParaView or another VTK reader. --save-meshes saves processed PLY meshes.
--save-per-vertex writes a large vertex CSV; it is unnecessary for ranking.

HOW THE REVISED ANALYSIS WORKS

* --registration-qc selects outer-surface mode. Each volume is segmented
  independently above its chosen physical intensity threshold. The largest
  6-connected 3D component is retained and enclosed holes are filled. There
  is no shared anatomical clipping mask that could force a good outline.
* The binary outer mask receives Gaussian regularization with sigma 0.5
  voxel before its 0.5 isosurface is extracted. This resolves ambiguous
  voxel junctions seen in the full-resolution initialization average. The
  same setting is used for every volume. It does not smooth the source
  intensities or change registration transforms. --surface-sigma-vox 0
  disables it; edge validity is still required. Gaussian surface regularization
  can shift the derived boundary slightly; record the setting with results.
* No closing/dilation is applied by default (--closing-voxels 0). Optional
  closing affects the segmentation and must be treated as an analysis choice.
  Dice/centroids use the binary masks before surface regularization.
* Full-resolution meshes retain the image affine and physical millimeters.
  Registered images must have matching canonical grids/affines; the tool
  refuses to silently realign them.
* Signed distances/enclosed volumes require closed, edge-manifold surfaces.
  Clipping at an input image face is rejected rather than capped. The check
  does not prove absence of all possible geometric self-intersections.
* Mesh cleaning no longer deletes non-manifold triangles. Specimen decimation
  uses VTK topology-preserving settings with a default error control of one
  quarter of the smallest voxel size (about 0.00706 mm here). If the candidate
  opens the surface, the original mesh is retained. The 400,000-vertex target
  is approximate; difficult specimens can remain much larger. The atlas is
  not decimated. --no-simplification disables specimen decimation.
* Symmetric distances use 20,000 deterministic, uniform-area samples on EACH
  mesh and nearest-triangle distances in each direction. The 95th percentile
  is not a maximum Hausdorff distance. This sampling avoids ranking by mesh
  vertex density. Original atlas-vertex signed maps are retained separately.
* Dice, intensity correlation and PNGs use every second voxel by default
  (--qc-stride 2). Meshes stay at full resolution. --qc-stride 1 uses all voxels
  for the image metrics too and needs more memory.
* Correlation uses a fixed atlas outer-mask ROI, never only the shared mask
  intersection. Optional --qc-mask changes this intensity ROI only; it never
  clips either surface. Leave it unset for the commands above.
* The tool streams specimens rather than holding every full-resolution mesh
  at once. It records thresholds, geometry, selected paths, input size/mtime,
  command/settings and failures in the JSON report. Input size/mtime are not
  cryptographic content hashes. Failed specimens remain visible in the CSV;
  extraction errors produce exit code 2 after saving available results.

Legacy intensity isosurfaces and threshold policies are still available when
--registration-qc is omitted. Required signed-surface validity checks apply to
them too. --skip-mesh-checks is retained as a compatibility argument but does
not disable those checks. Older results may therefore stop with an explicit
surface error rather than repeat an unreliable signed measurement.

FILES WRITTEN

threshold_check/
  <image>_threshold_preview.png
  threshold_preview_details.json

registration_qc/
  <atlas>_20spec_registration_qc.csv
  <atlas>_20spec_registration_qc_README.txt
  <atlas>_20spec_report.txt
  <atlas>_20spec_stats.json
  overlays/<specimen>_registration_QC.png

The specimen count in output names follows the number selected. If atlas
extraction fails, atlas_surface_error.json explains the cause.

DEPENDENCIES AND VALIDATION

Required: numpy, scipy, nibabel, h5py (MINC2), scikit-image, vtk, matplotlib.
Open3D is optional and used for accelerated signed-distance queries when
installed. Otherwise the tool uses VTK. fast_simplification is no longer
needed. Your previously working environment should already contain most or
all requirements; only install missing packages rather than replacing the
environment. requirements.txt lists the required package names.

Run the supplied regression checks in that environment:

   python3 test_mesh_registration_qc.py

See VALIDATION.txt for the actual checks and limits. Twelve tests passed,
including a 0.6 mm translation and an internal mismatch with an unchanged
outer boundary. Full-resolution MINC loading/extraction was also checked on
the earlier initialization average. The final NL3 atlas and the registered
specimen volumes were not supplied here; no real cohort outlier is claimed.
The included Validation_Examples plot uses synthetic data, not a real cohort.

Implementation references:
https://vtk.org/doc/nightly/html/classvtkDecimatePro.html
https://vtk.org/doc/nightly/html/classvtkImplicitPolyDataDistance.html
https://scikit-image.org/docs/stable/api/skimage.measure.html#skimage.measure.marching_cubes
