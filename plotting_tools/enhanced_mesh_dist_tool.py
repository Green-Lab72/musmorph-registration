#!/usr/bin/env python3
"""
Enhanced mesh distance comparison and registration QC (2026-10-21).

Negative = atlas query point is inside the specimen surface.
Positive = atlas query point is outside the specimen surface.
These signs do not diagnose biological growth or shrinkage after registration.

Otsu and relative intensity landmarks can select mounting medium. Use
--preview-thresholds before interpreting surfaces. --registration-qc uses
independent outer masks, closed-surface checks, symmetric unsigned distances,
fixed-ROI intensity correlation, Dice, centroid offset and slice checkerboards.
Outer masks receive consistent 0.5-voxel Gaussian surface regularization;
the original image intensities and registered coordinates are unchanged.
The default legacy intensity mode remains available. Signed measurements refuse
open/non-manifold meshes; simplification preserves topology and is checked.

World coordinates are preserved through NiBabel affines. No re-registration or
cropping to a shared anatomical outline is performed. --qc-mask affects only
intensity scoring. The existing U/Tab/P/S and vertex-picking controls remain;
Left/Right cycles individual specimens and M returns to the cohort mean.

Dependencies: numpy, scipy, nibabel, scikit-image, vtk, matplotlib.
Open3D is optional for faster distance queries; VTK is the fallback.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import glob
import json
import math
import os
import re
import sys
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import nibabel as nib
from scipy import ndimage as ndi

try:
    import open3d as o3d  # Optional accelerated distance backend.
except ImportError:
    o3d = None
import vtk
from skimage import measure
from skimage.filters import threshold_otsu
from vtk.util import numpy_support

# pyplot is imported lazily so a headless run can select Agg before first import.
import matplotlib

TOOL_VERSION = "2026.10.21.registration_qc.1"


# --------------------------------------------------------------------------- #
# Defaults
# --------------------------------------------------------------------------- #

DEFAULT_SIMPLIFICATION_THRESHOLD = 400_000
INTENSITY_SAMPLE_CAP = 8_000_000   # voxels sampled for Otsu / landmarks
QUANTILE_SAMPLE_CAP = 400_000      # voxels retained for quantile lookups
SD_QUERY_CHUNK = 500_000           # atlas vertices per signed-distance query
SAMPLE_SEED = 1234                 # fixed so thresholds are reproducible


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #

def sanitize(name: str) -> str:
    """Make a string safe for use as a filename / VTK array name."""
    return re.sub(r"[^A-Za-z0-9_.\-]+", "_", name).strip("_")


def strip_volume_ext(path: str) -> str:
    base = os.path.basename(path)
    for ext in (".nii.gz", ".nii", ".mnc.gz", ".mnc", ".hdr", ".img"):
        if base.lower().endswith(ext):
            return base[: -len(ext)]
    return os.path.splitext(base)[0]


def summarize(arr: Optional[np.ndarray]) -> Dict[str, float]:
    """Standard summary statistics for a signed-distance array."""
    if arr is None:
        return {}
    a = np.asarray(arr, dtype=np.float64).ravel()
    if a.size == 0:
        return {}
    n = a.size
    neg = int(np.count_nonzero(a < 0))
    pos = int(np.count_nonzero(a > 0))
    p05, p25, p50, p75, p95 = np.percentile(a, [5, 25, 50, 75, 95])
    return {
        "n": int(n),
        "mean": float(a.mean()),
        "std": float(a.std()),
        "min": float(a.min()),
        "max": float(a.max()),
        "median": float(p50),
        "mean_abs": float(np.abs(a).mean()),
        "rms": float(np.sqrt(np.mean(a * a))),
        "p05": float(p05),
        "p25": float(p25),
        "p75": float(p75),
        "p95": float(p95),
        "negative_count": neg,
        "positive_count": pos,
        "negative_pct": float(100.0 * neg / n),
        "positive_pct": float(100.0 * pos / n),
    }


def numpy_to_polydata(vertices: np.ndarray, faces: np.ndarray) -> vtk.vtkPolyData:
    """Vectorised numpy -> vtkPolyData (far faster than inserting cell by cell)."""
    verts = np.ascontiguousarray(vertices, dtype=np.float64)
    tris = np.ascontiguousarray(faces, dtype=np.int64)

    points = vtk.vtkPoints()
    points.SetData(numpy_support.numpy_to_vtk(verts, deep=True))

    id_dtype = np.int64 if vtk.vtkIdTypeArray().GetDataTypeSize() == 8 else np.int32
    cell_array = vtk.vtkCellArray()

    if hasattr(cell_array, "SetData"):  # VTK >= 9.0 (SetCells deprecated in 9.6)
        offsets = numpy_support.numpy_to_vtkIdTypeArray(
            np.arange(0, 3 * (tris.shape[0] + 1), 3, dtype=id_dtype), deep=True
        )
        connectivity = numpy_support.numpy_to_vtkIdTypeArray(
            np.ascontiguousarray(tris.ravel(), dtype=id_dtype), deep=True
        )
        cell_array.SetData(offsets, connectivity)
    else:  # legacy [n, i, j, k] packed format
        cells = np.empty((tris.shape[0], 4), dtype=id_dtype)
        cells[:, 0] = 3
        cells[:, 1:] = tris
        cell_array.SetCells(
            tris.shape[0], numpy_support.numpy_to_vtkIdTypeArray(cells.ravel(), deep=True)
        )

    polydata = vtk.vtkPolyData()
    polydata.SetPoints(points)
    polydata.SetPolys(cell_array)
    return polydata


def get_diverging_cmap(name: str = "coolwarm"):
    """Colormap lookup that works both pre- and post-matplotlib 3.9."""
    try:
        return matplotlib.colormaps[name]
    except (AttributeError, KeyError):
        import matplotlib.cm as cm

        return cm.get_cmap(name)


# --------------------------------------------------------------------------- #
# Intensity profiling and threshold policy
# --------------------------------------------------------------------------- #

@dataclass
class IntensityProfile:
    """Scale-invariant description of one volume's intensity distribution."""

    dmin: float
    dmax: float
    otsu: float
    background: float          # B: median of sub-Otsu positive voxels (noise floor)
    foreground: float          # L: median of supra-Otsu voxels (tissue level)
    n_positive: int
    sample: np.ndarray = field(repr=False, default_factory=lambda: np.array([]))

    @property
    def contrast(self) -> float:
        return self.foreground - self.background

    def fraction_of(self, threshold: float) -> float:
        """Where `threshold` sits between the two landmarks, as a fraction."""
        if self.contrast <= 0:
            return float("nan")
        return float((threshold - self.background) / self.contrast)

    def threshold_at(self, fraction: float) -> float:
        """Inverse of `fraction_of`."""
        return float(self.background + fraction * self.contrast)

    def quantile_of(self, threshold: float) -> float:
        """Fraction of positive voxels at or below `threshold`."""
        if self.sample.size == 0:
            return float("nan")
        return float(np.searchsorted(self.sample, threshold) / self.sample.size)

    def value_at_quantile(self, q: float) -> float:
        if self.sample.size == 0:
            return float("nan")
        return float(np.quantile(self.sample, min(max(q, 0.0), 1.0)))

    def to_dict(self) -> Dict[str, float]:
        return {
            "min": self.dmin,
            "max": self.dmax,
            "otsu": self.otsu,
            "background": self.background,
            "tissue": self.foreground,
            "contrast": self.contrast,
            "n_positive_sampled": int(self.n_positive),
        }


class ThresholdPolicy:
    """Resolves a threshold for each volume according to the selected mode."""

    MODES = ("relative", "atlas", "per-volume", "quantile")

    def __init__(
        self,
        mode: str = "relative",
        explicit_atlas: Optional[float] = None,
        explicit_specimen: Optional[float] = None,
        fraction: Optional[float] = None,
        overrides: Optional[Dict[str, float]] = None,
    ):
        if mode not in self.MODES:
            raise ValueError(f"unknown threshold mode: {mode}")
        self.mode = mode
        self.overrides = overrides or {}
        self.explicit_atlas = explicit_atlas if explicit_atlas is not None else self.overrides.get('atlas')
        self.explicit_specimen = explicit_specimen
        self.fraction = fraction

        # Filled in once the atlas has been profiled.
        self.atlas_profile: Optional[IntensityProfile] = None
        self.atlas_threshold: Optional[float] = None
        self.atlas_fraction: Optional[float] = None
        self.atlas_quantile: Optional[float] = None

    # -- atlas ------------------------------------------------------------- #

    def resolve_atlas(self, profile: IntensityProfile) -> Tuple[float, str]:
        if self.explicit_atlas is not None:
            value, source = float(self.explicit_atlas), "explicit (--threshold-atlas)"
        elif self.fraction is not None:
            value = profile.threshold_at(self.fraction)
            source = f"fraction f={self.fraction:.4f} of atlas landmarks"
        else:
            value, source = profile.otsu, "Otsu on atlas"

        self.atlas_profile = profile
        self.atlas_threshold = value
        self.atlas_fraction = self.fraction if self.fraction is not None else profile.fraction_of(value)
        self.atlas_quantile = profile.quantile_of(value)
        return value, source

    # -- specimens --------------------------------------------------------- #

    def resolve_specimen(self, profile: IntensityProfile, name: str) -> Tuple[float, str]:
        for key in (name, strip_volume_ext(name)):
            if key in self.overrides:
                return float(self.overrides[key]), f'explicit threshold map: {key}'
        if self.explicit_specimen is not None:
            return float(self.explicit_specimen), "explicit (--threshold-specimen)"

        if 'default_specimen' in self.overrides:
            return float(self.overrides['default_specimen']), 'threshold map: default_specimen'
        if self.mode == "per-volume":
            return profile.otsu, "Otsu on this volume"

        if self.atlas_profile is None:
            raise RuntimeError("atlas must be profiled before specimens")

        if self.mode == "atlas":
            value = float(self.atlas_threshold)
            self._check_absolute_transfer(profile, value, name)
            return value, "atlas threshold reused verbatim"

        if self.mode == "quantile":
            q = float(self.atlas_quantile)
            return profile.value_at_quantile(q), f"quantile q={q:.4f} of positive voxels"

        # relative (default)
        f = self.fraction if self.fraction is not None else float(self.atlas_fraction)
        if not math.isfinite(f):
            raise ValueError(
                "could not derive a threshold fraction from the atlas (its background "
                "and tissue landmarks are indistinguishable). Pass --threshold-fraction "
                "explicitly, e.g. --threshold-fraction 0.5 for half-maximum."
            )
        if profile.contrast <= 0:
            raise ValueError(
                f"{name}: background and tissue intensity landmarks are indistinguishable "
                f"(B={profile.background:.4g}, L={profile.foreground:.4g}); this volume may "
                f"be empty, binary, or already masked to tissue only. Supply "
                f"--threshold-specimen explicitly."
            )
        return profile.threshold_at(f), f"fraction f={f:.4f} of this volume's landmarks"

    def _check_absolute_transfer(
        self, profile: IntensityProfile, value: float, name: str
    ) -> None:
        """Absolute reuse is only valid on a shared intensity scale - verify that."""
        atlas = self.atlas_profile
        if atlas is None:
            return
        ratio = (
            profile.foreground / atlas.foreground
            if atlas.foreground not in (0.0,) and math.isfinite(atlas.foreground)
            else float("nan")
        )
        out_of_range = not (profile.dmin < value < profile.dmax)
        badly_scaled = math.isfinite(ratio) and (ratio > 3.0 or ratio < 1.0 / 3.0)

        if out_of_range or badly_scaled:
            raise ValueError(
                f"--threshold-mode atlas cannot be used here.\n"
                f"    atlas    : range [{atlas.dmin:.4g}, {atlas.dmax:.4g}], "
                f"tissue level {atlas.foreground:.4g}\n"
                f"    {name:<9}: range [{profile.dmin:.4g}, {profile.dmax:.4g}], "
                f"tissue level {profile.foreground:.4g}\n"
                f"    The two volumes are on different intensity scales"
                + (f" (~{ratio:.3g}x apart)" if math.isfinite(ratio) else "")
                + f", so the absolute threshold {value:.4g} does not transfer.\n"
                f"    Use --threshold-mode relative (the default), which shares the "
                f"threshold in scale-invariant units, or intensity-normalise the "
                f"volumes to a common scale first."
            )


# --------------------------------------------------------------------------- #
# Data containers
# --------------------------------------------------------------------------- #

@dataclass
class VolumeMesh:
    """A surface mesh extracted from one volume, plus its provenance."""

    path: str
    vertices: np.ndarray
    faces: np.ndarray
    affine: np.ndarray
    threshold: float
    threshold_source: str
    voxel_sizes: np.ndarray
    profile: IntensityProfile
    n_components: Optional[int] = None
    qc: Dict[str, object] = field(default_factory=dict)
    geometry: Dict[str, float] = field(default_factory=dict)
    sampled_data: Optional[np.ndarray] = field(default=None, repr=False)
    sampled_mask: Optional[np.ndarray] = field(default=None, repr=False)
    sample_stride: int = 1

    @property
    def name(self) -> str:
        return os.path.basename(self.path)


@dataclass
class SpecimenResult:
    """Signed distances (and provenance) for one specimen."""

    name: str
    path: str
    distances_mm: np.ndarray
    threshold: float
    threshold_source: str
    profile: IntensityProfile
    qc: Dict[str, object]
    stats: Dict[str, float]
    geometry: Dict[str, float] = field(default_factory=dict)
    sensitivity: Dict[str, Dict[str, float]] = field(default_factory=dict)
    registration_qc: Dict[str, object] = field(default_factory=dict)


@dataclass
class DistanceResults:
    """Cohort-level results sampled on the atlas surface."""

    atlas: VolumeMesh
    mm_per_voxel: float = 1.0
    specimens: List[SpecimenResult] = field(default_factory=list)
    failures: Dict[str, str] = field(default_factory=dict)

    mean_mm: Optional[np.ndarray] = None
    median_mm: Optional[np.ndarray] = None
    sd_across_mm: Optional[np.ndarray] = None

    # -- convenience views used by the exporters --------------------------- #

    @property
    def specimen_names(self) -> List[str]:
        return [s.name for s in self.specimens]

    @property
    def per_specimen_mm(self) -> List[np.ndarray]:
        return [s.distances_mm for s in self.specimens]

    @property
    def specimen_stats(self) -> Dict[str, Dict[str, float]]:
        return {s.name: s.stats for s in self.specimens}

    @property
    def specimen_count(self) -> int:
        return len(self.specimens)

    @property
    def mean_vox(self) -> Optional[np.ndarray]:
        if self.mean_mm is None or self.mm_per_voxel <= 0:
            return None
        return self.mean_mm / self.mm_per_voxel

    def finalize(self) -> None:
        if not self.specimens:
            return
        stack = np.vstack([s.distances_mm for s in self.specimens])
        self.mean_mm = stack.mean(axis=0)
        self.median_mm = np.median(stack, axis=0)
        self.sd_across_mm = (
            stack.std(axis=0, ddof=1)
            if stack.shape[0] > 1
            else np.zeros(stack.shape[1], dtype=np.float32)
        )
        del stack


# --------------------------------------------------------------------------- #
# Mesh processing
# --------------------------------------------------------------------------- #

class MeshProcessor:
    """Volume -> surface mesh, and mesh -> signed distance."""

    def __init__(
        self,
        simplification_threshold: float = DEFAULT_SIMPLIFICATION_THRESHOLD,
        largest_component: bool = False,
        run_mesh_checks: bool = True,
        surface_mode: str = "intensity",
        closing_voxels: int = 0,
        mesh_error_mm: Optional[float] = None,
        surface_sigma_vox: float = 0.5,
    ):
        self.simplification_threshold = simplification_threshold
        self.largest_component = largest_component
        self.run_mesh_checks = True  # Required for signed distances.
        self.surface_mode = surface_mode
        self.closing_voxels = closing_voxels
        self.mesh_error_mm = mesh_error_mm
        self.surface_sigma_vox = surface_sigma_vox
        self.last_surface_info = {}
        self.last_foreground = None
        self.current_voxel_size = 1.0

    # -- loading / profiling ----------------------------------------------- #

    @staticmethod
    def load_volume(filepath: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Load a volume in canonical orientation. Returns (data, affine, voxel_sizes)."""
        img = nib.as_closest_canonical(nib.load(filepath))
        # float32 halves peak memory relative to the float64 default.
        data = img.get_fdata(dtype=np.float32)
        if data.ndim != 3 or min(data.shape) < 3:
            raise ValueError(f"Expected a scalar 3D image, got {data.shape}: {filepath}")
        if not np.isfinite(data).all() or not np.isfinite(img.affine).all():
            raise ValueError(f"Nonfinite image data or affine: {filepath}")
        if abs(np.linalg.det(img.affine[:3, :3])) < 1e-15:
            raise ValueError(f"Singular image affine: {filepath}")
        return data, img.affine, nib.affines.voxel_sizes(img.affine)

    @staticmethod
    def compute_intensity_profile(
        data: np.ndarray, sample_cap: int = INTENSITY_SAMPLE_CAP
    ) -> IntensityProfile:
        """Estimate Otsu split plus background/tissue landmarks from a subsample."""
        flat = data.reshape(-1)
        n = flat.size
        if n > sample_cap:
            rng = np.random.default_rng(SAMPLE_SEED)
            sample = flat[rng.integers(0, n, sample_cap)]
        else:
            sample = flat

        pos = sample[sample > 0]
        dmin, dmax = float(data.min()), float(data.max())

        if pos.size < 16:
            return IntensityProfile(
                dmin=dmin, dmax=dmax, otsu=0.075,
                background=0.0, foreground=max(dmax, 1e-6),
                n_positive=int(pos.size),
            )

        # Otsu is computed over positive voxels only, so the (usually enormous)
        # air peak at exactly zero cannot drag the split down.
        constant_foreground = bool(np.ptp(pos) <= np.finfo(np.float32).eps * max(abs(dmax), 1.0))
        otsu = float(np.median(pos)) if constant_foreground else float(threshold_otsu(pos))

        above = pos[pos > otsu]
        foreground = float(np.median(above)) if above.size else float(np.median(pos))

        # Background is measured over ALL sub-Otsu voxels, zeros included: air is
        # the background level. Taking positive voxels only biases it upward and
        # collapses both landmarks onto the same value for binary/masked volumes.
        below_all = sample[sample <= otsu]
        background = float(np.median(below_all)) if below_all.size else 0.0

        if foreground <= background:  # degenerate; fall back to the full range
            background = float(min(dmin, 0.0))
            foreground = float(dmax)
            if constant_foreground:
                otsu = 0.5 * (background + foreground)

        # Sorted subsample retained for quantile <-> intensity lookups.
        if pos.size > QUANTILE_SAMPLE_CAP:
            rng = np.random.default_rng(SAMPLE_SEED + 1)
            keep = pos[rng.integers(0, pos.size, QUANTILE_SAMPLE_CAP)]
        else:
            keep = pos
        keep = np.sort(np.asarray(keep, dtype=np.float32))

        return IntensityProfile(
            dmin=dmin, dmax=dmax, otsu=otsu,
            background=background, foreground=foreground,
            n_positive=int(pos.size), sample=keep,
        )

    @staticmethod
    def describe_volume(name: str, data: np.ndarray, voxel_sizes: np.ndarray,
                        profile: IntensityProfile) -> None:
        print(f"  Shape: {data.shape}, Range: [{profile.dmin:.4g}, {profile.dmax:.4g}]")
        print(f"  Voxel sizes (mm): {np.round(voxel_sizes, 4)}")
        print(
            f"  Intensity landmarks: background {profile.background:.4g} | "
            f"tissue {profile.foreground:.4g} | Otsu {profile.otsu:.4g}"
        )

    # -- surface extraction ------------------------------------------------ #

    @staticmethod
    def foreground_mask(data, threshold, closing_voxels=0):
        """Independent volume segmentation; never clips to a shared atlas ROI."""
        mask = np.asarray(data > threshold, dtype=bool)
        if not mask.any() or mask.all():
            raise ValueError("Threshold produces an empty or all-foreground volume")
        structure = ndi.generate_binary_structure(3, 1)
        labels, count = ndi.label(mask, structure=structure)
        sizes = np.bincount(labels.ravel())
        sizes[0] = 0
        largest = int(sizes.argmax())
        raw_count = int(mask.sum())
        mask = labels == largest
        del labels, sizes
        selected_count = int(mask.sum())
        # Detect actual clipping before morphology; padding is not a repair for
        # missing anatomy and must not manufacture a watertight cap at the FOV.
        faces_touched = [f"{axis}:{edge}" for axis in range(3) for edge in (0, -1)
                         if np.take(mask, edge, axis=axis).any()]
        if faces_touched:
            raise ValueError("Selected foreground reaches the image boundary (" +
                             ', '.join(faces_touched) + "). Check threshold/FOV; "
                             "the tool will not invent caps to assign distance signs.")
        if closing_voxels:
            mask = ndi.binary_closing(mask, structure=structure, iterations=closing_voxels)
        mask = ndi.binary_fill_holes(mask, structure=structure)
        bbox = ndi.find_objects(mask.astype(np.uint8), max_label=1)[0]
        return mask, {
            "volume_components": int(count), "raw_threshold_voxels": raw_count,
            "largest_component_voxels": selected_count,
            "largest_component_retained_fraction": selected_count / raw_count,
            "outer_mask_voxels": int(mask.sum()), "outer_mask_fraction": float(mask.mean()),
            "closing_voxels": int(closing_voxels), "fill_enclosed_holes": True,
            "component_connectivity": 6, "image_boundary_touched": False,
            "bbox_ijk_inclusive": [[int(x.start), int(x.stop - 1)] for x in bbox],
        }

    def generate_mesh_marching_cubes(self, data, threshold, affine, name=""):
        print(f"  Generating {self.surface_mode} surface (threshold={threshold:.4g})...")
        dmin, dmax = float(data.min()), float(data.max())
        if not (math.isfinite(threshold) and dmin < threshold < dmax):
            raise ValueError(f"Threshold {threshold:g} outside [{dmin:g}, {dmax:g}] for {name}")
        self.current_voxel_size = float(np.min(nib.affines.voxel_sizes(affine)))
        self.last_foreground = None
        self.last_surface_info = {"surface_mode": self.surface_mode}
        offset = np.zeros(3, dtype=float)
        volume, level = data, threshold
        if self.surface_mode == 'outer':
            foreground, info = self.foreground_mask(data, threshold, self.closing_voxels)
            self.last_foreground = foreground
            self.last_surface_info.update(info)
            self.last_surface_info['surface_smoothing_sigma_vox'] = self.surface_sigma_vox
            # A tight crop plus a known-empty border saves marching-cubes work.
            # The original FOV was checked above; offset restores original IJK.
            box = tuple(slice(lo, hi + 1) for lo, hi in info['bbox_ijk_inclusive'])
            offset = np.array([x.start for x in box], dtype=float) - 1.0
            volume = np.pad(foreground[box].astype(np.float32), 1)
            if self.surface_sigma_vox:
                volume = ndi.gaussian_filter(volume, sigma=self.surface_sigma_vox,
                                             mode='constant', cval=0.0)
            level = 0.5
        verts, faces, _, _ = measure.marching_cubes(
            volume, level=level, spacing=(1., 1., 1.), allow_degenerate=False,
            method='lewiner')
        verts = np.asarray(verts, dtype=np.float64) + offset
        world = nib.affines.apply_affine(affine, verts)
        print(f"  Generated: {len(world):,} vertices, {len(faces):,} faces")
        return np.ascontiguousarray(world), np.ascontiguousarray(faces)

    @staticmethod
    def polydata_arrays(poly):
        v = numpy_support.vtk_to_numpy(poly.GetPoints().GetData()).copy()
        cells = numpy_support.vtk_to_numpy(poly.GetPolys().GetData())
        f = cells.reshape(-1, 4)[:, 1:].copy()
        return v, f

    @staticmethod
    def topology(poly):
        def edges(boundary):
            f = vtk.vtkFeatureEdges()
            f.SetInputData(poly)
            f.FeatureEdgesOff(); f.ManifoldEdgesOff()
            f.SetBoundaryEdges(boundary); f.SetNonManifoldEdges(not boundary)
            f.Update()
            return int(f.GetOutput().GetNumberOfCells())
        boundary, nonmanifold = edges(True), edges(False)
        return {"closed": boundary == 0 and nonmanifold == 0,
                "boundary_edges": boundary, "non_manifold_edges": nonmanifold,
                "self_intersection_checked": False,
                "topology_scope": "edge closure/manifold checks; not exhaustive self-intersection proof"}

    @staticmethod
    def keep_largest_component(vertices, faces, quiet=False):
        poly = numpy_to_polydata(vertices, faces)
        c = vtk.vtkPolyDataConnectivityFilter()
        c.SetInputData(poly); c.SetExtractionModeToAllRegions(); c.Update()
        count = int(c.GetNumberOfExtractedRegions())
        c.SetExtractionModeToLargestRegion(); c.Update()
        clean = vtk.vtkCleanPolyData(); clean.SetInputConnection(c.GetOutputPort()); clean.Update()
        v, f = MeshProcessor.polydata_arrays(clean.GetOutput())
        if count > 1 and not quiet:
            print(f"  Kept largest of {count} surface components")
        return v, f, count

    def clean_mesh(self, vertices, faces, quiet=False):
        if vertices.size == 0 or faces.size == 0:
            raise ValueError("Empty mesh")
        clean = vtk.vtkCleanPolyData()
        clean.SetInputData(numpy_to_polydata(vertices, faces))
        clean.SetTolerance(0.0)
        clean.ConvertPolysToLinesOff(); clean.ConvertLinesToPointsOff()
        clean.Update()
        triangles = vtk.vtkTriangleFilter(); triangles.SetInputConnection(clean.GetOutputPort())
        triangles.PassLinesOff(); triangles.PassVertsOff(); triangles.Update()
        # Do not delete non-manifold triangles to make the edge count look good:
        # that can create the thousands of holes seen in the original report.
        topology = self.topology(triangles.GetOutput())
        normals = vtk.vtkPolyDataNormals()
        normals.SetInputConnection(triangles.GetOutputPort())
        normals.ConsistencyOn(); normals.AutoOrientNormalsOn(); normals.SplittingOff()
        normals.ComputePointNormalsOn(); normals.ComputeCellNormalsOn(); normals.Update()
        poly = vtk.vtkPolyData(); poly.DeepCopy(normals.GetOutput())
        v, f = self.polydata_arrays(poly)
        a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
        signed_volume = float(np.einsum('ij,ij->i', a, np.cross(b, c)).sum() / 6.)
        flipped = signed_volume < 0
        if flipped:
            reverse = vtk.vtkReverseSense(); reverse.SetInputData(poly)
            reverse.ReverseCellsOn(); reverse.ReverseNormalsOn(); reverse.Update()
            poly.DeepCopy(reverse.GetOutput())
        qc = dict(topology, vertices=poly.GetNumberOfPoints(), faces=poly.GetNumberOfCells(),
                  orientation_flipped=flipped)
        if not qc['closed'] and not quiet:
            print(f"  [invalid surface] {qc['boundary_edges']:,} boundary and "
                  f"{qc['non_manifold_edges']:,} non-manifold edges")
        return poly, qc

    def simplify_mesh_if_needed(self, vertices, faces, force=False, quiet=False):
        if not (force or len(vertices) > self.simplification_threshold):
            return vertices, faces
        original, before = self.clean_mesh(vertices, faces, quiet=True)
        if not before['closed']:
            return vertices, faces
        reduction = float(np.clip(1. - self.simplification_threshold / len(vertices), 0., .98))
        d = vtk.vtkDecimatePro(); d.SetInputData(original)
        d.SetTargetReduction(reduction); d.PreserveTopologyOn(); d.SplittingOff()
        d.BoundaryVertexDeletionOff(); d.SetErrorIsAbsolute(1)
        error = self.mesh_error_mm if self.mesh_error_mm is not None else self.current_voxel_size * .25
        d.SetAbsoluteError(error); d.AccumulateErrorOn(); d.Update()
        v, f = self.polydata_arrays(d.GetOutput())
        _, after = self.clean_mesh(v, f, quiet=True)
        if not after['closed']:
            print("  [warn] simplification opened the surface; retaining the original mesh")
            return vertices, faces
        if not quiet:
            print(f"  Topology-preserving simplification: {len(vertices):,} -> {len(v):,} vertices "
                  f"(error control {error:.5g} mm; target count is approximate)")
        return v, f

    def prepare_mesh(self, data, threshold, affine, name="", simplify=True, quiet=False):
        vertices, faces = self.generate_mesh_marching_cubes(data, threshold, affine, name)
        count = self.last_surface_info.get('volume_components')
        if self.largest_component or self.surface_mode == 'outer':
            vertices, faces, surface_count = self.keep_largest_component(vertices, faces, quiet)
            self.last_surface_info['extracted_surface_components'] = surface_count
            if count is None:
                count = surface_count
        if simplify:
            vertices, faces = self.simplify_mesh_if_needed(vertices, faces, quiet=quiet)
        poly, qc = self.clean_mesh(vertices, faces, quiet)
        if not qc['closed']:
            raise ValueError(f"{name}: surface is open/non-manifold "
                             f"({qc['boundary_edges']} boundary, {qc['non_manifold_edges']} non-manifold edges). Signed distance and "
                             "enclosed volume were not computed. Check thresholds with "
                             "--preview-thresholds and try --surface-mode outer.")
        return (*self.polydata_arrays(poly), count)

    @staticmethod
    def mesh_geometry(vertices, faces):
        v, f = np.asarray(vertices, float), np.asarray(faces, int)
        a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
        return {'surface_area_mm2': .5 * float(np.linalg.norm(np.cross(b-a, c-a), axis=1).sum()),
                'enclosed_volume_mm3': abs(float(np.einsum('ij,ij->i', a, np.cross(b,c)).sum()/6.))}

    def build_specimen_scene(self, specimen_vertices_mm, specimen_faces, quiet=False):
        poly, qc = self.clean_mesh(specimen_vertices_mm, specimen_faces, quiet)
        if not qc['closed']:
            raise ValueError("Open/non-manifold surface: refusing inside/outside signs")
        if o3d is not None:
            v, f = self.polydata_arrays(poly)
            legacy = o3d.geometry.TriangleMesh()
            legacy.vertices = o3d.utility.Vector3dVector(v)
            legacy.triangles = o3d.utility.Vector3iVector(f.astype(np.int32))
            scene = o3d.t.geometry.RaycastingScene()
            scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(legacy))
            qc['distance_backend'] = 'Open3D ray casting (closed mesh)'
            return ('open3d', scene), qc
        connected = vtk.vtkPolyDataConnectivityFilter()
        connected.SetInputData(poly); connected.SetExtractionModeToAllRegions(); connected.Update()
        if connected.GetNumberOfExtractedRegions() != 1:
            raise ValueError('VTK signed-distance fallback requires one connected outer boundary; '
                             'use --surface-mode outer/--largest-component or install Open3D '
                             'for legacy multi-component surfaces')
        implicit = vtk.vtkImplicitPolyDataDistance(); implicit.SetInput(poly)
        qc['distance_backend'] = 'VTK implicit polydata distance (closed, oriented mesh)'
        return ('vtk', implicit), qc

    @staticmethod
    def query_signed_distances(scene, atlas_vertices_mm):
        backend, engine = scene
        pts = np.ascontiguousarray(atlas_vertices_mm, dtype=np.float32)
        out = np.empty(len(pts), dtype=np.float32)
        for start in range(0, len(pts), SD_QUERY_CHUNK):
            stop = min(start + SD_QUERY_CHUNK, len(pts))
            if backend == 'open3d':
                tensor = o3d.core.Tensor(pts[start:stop])
                try:
                    values = engine.compute_signed_distance(tensor, nsamples=5).numpy()
                except TypeError:  # Older installed Open3D.
                    values = engine.compute_signed_distance(tensor).numpy()
            else:
                values_vtk = vtk.vtkDoubleArray()
                values_vtk.SetNumberOfComponents(1); values_vtk.SetNumberOfTuples(stop-start)
                engine.FunctionValue(numpy_support.numpy_to_vtk(pts[start:stop], deep=True), values_vtk)
                values = numpy_support.vtk_to_numpy(values_vtk)
            out[start:stop] = values
        if not np.isfinite(out).all():
            raise ValueError("Distance backend produced nonfinite values")
        return out

    def signed_distances(self, atlas_vertices_mm, specimen_vertices_mm, specimen_faces, quiet=False):
        scene, qc = self.build_specimen_scene(specimen_vertices_mm, specimen_faces, quiet)
        return self.query_signed_distances(scene, atlas_vertices_mm), qc


# --------------------------------------------------------------------------- #
# Batch processing
# --------------------------------------------------------------------------- #

class BatchProcessor:
    def __init__(self, mesh_processor: MeshProcessor, policy: ThresholdPolicy,
                 registration_qc=False, qc_stride=2, qc_samples=20000,
                 output_dir="./output", qc_mask=None):
        self.mesh_processor = mesh_processor
        self.policy = policy
        self.registration_qc = registration_qc
        self.qc_stride = qc_stride
        self.qc_samples = qc_samples
        self.output_dir = output_dir
        self.qc_mask_path = qc_mask
        self.qc_roi = None
        self.qc_failures = {}
        self.atlas = None
        self.atlas_scene = None
        self.atlas_samples = None

    # -- atlas -------------------------------------------------------------- #

    def process_atlas(self, path: str) -> VolumeMesh:
        print(f"\nProcessing atlas: {os.path.basename(path)}")
        data, affine, voxel_sizes = self.mesh_processor.load_volume(path)
        profile = self.mesh_processor.compute_intensity_profile(data)
        self.mesh_processor.describe_volume(os.path.basename(path), data, voxel_sizes, profile)

        threshold, source = self.policy.resolve_atlas(profile)
        print(f"  Threshold: {threshold:.4g}  [{source}]")
        if math.isfinite(self.policy.atlas_fraction or float("nan")):
            print(
                f"  -> that is f={self.policy.atlas_fraction:.4f} of the way from "
                f"background to tissue intensity"
            )

        # The atlas is never simplified: vertex correspondence must stay stable.
        vertices, faces, n_components = self.mesh_processor.prepare_mesh(
            data, threshold, affine, name=os.path.basename(path), simplify=False
        )
        image_shape = list(data.shape)
        surface_info = dict(self.mesh_processor.last_surface_info)
        sampled_data = sampled_mask = None
        if self.registration_qc:
            step = self.qc_stride
            sampled_data = data[::step, ::step, ::step].copy()
            sampled_mask = self.mesh_processor.last_foreground[::step, ::step, ::step].copy()
        self.mesh_processor.last_foreground = None
        del data

        # QC on a copy: the atlas vertex array must stay exactly as-is, since every
        # distance array and the per-vertex CSV are indexed against it.
        _, atlas_qc = self.mesh_processor.clean_mesh(vertices, faces)
        atlas_qc.update(surface_info)
        atlas_qc['image_shape_ijk'] = image_shape
        if n_components is not None:
            atlas_qc["source_components"] = n_components
        geometry = self.mesh_processor.mesh_geometry(vertices, faces)
        print(
            f"  Surface area: {geometry['surface_area_mm2']:.2f} mm^2 | "
            f"enclosed volume: {geometry['enclosed_volume_mm3']:.2f} mm^3"
        )

        return VolumeMesh(
            path=path, vertices=vertices, faces=faces, affine=affine,
            threshold=threshold, threshold_source=source, voxel_sizes=voxel_sizes,
            profile=profile, n_components=n_components, qc=atlas_qc, geometry=geometry,
            sampled_data=sampled_data, sampled_mask=sampled_mask,
            sample_stride=self.qc_stride if self.registration_qc else 1,
        )

    # -- specimens ---------------------------------------------------------- #

    def process_specimen(
        self,
        path: str,
        atlas_vertices: np.ndarray,
        sensitivity: Optional[float] = None,
        save_mesh_dir: Optional[str] = None,
    ) -> SpecimenResult:
        """Load, mesh, and measure one specimen, then release its mesh.

        Specimens are streamed rather than accumulated: only the per-vertex
        distance array (a few MB) is retained, not the surface itself.
        """
        name = os.path.basename(path)
        print(f"\nProcessing: {name}")

        data, affine, voxel_sizes = self.mesh_processor.load_volume(path)
        if self.registration_qc and (list(data.shape) != self.atlas.qc['image_shape_ijk']
                                    or not np.allclose(affine, self.atlas.affine, rtol=0, atol=1e-5)):
            raise ValueError('Registration QC grid/affine differs from atlas; no silent alignment is applied')
        profile = self.mesh_processor.compute_intensity_profile(data)
        self.mesh_processor.describe_volume(name, data, voxel_sizes, profile)

        threshold, source = self.policy.resolve_specimen(profile, name)
        print(f"  Threshold: {threshold:.4g}  [{source}]")

        vertices, faces, n_components = self.mesh_processor.prepare_mesh(
            data, threshold, affine, name=name, simplify=True
        )

        surface_info = dict(self.mesh_processor.last_surface_info)
        sampled_data = sampled_mask = None
        volume_qc = {}
        if self.registration_qc:
            step = self.qc_stride
            sampled_data = data[::step, ::step, ::step].copy()
            sampled_mask = self.mesh_processor.last_foreground[::step, ::step, ::step].copy()
            volume_qc = registration_volume_metrics(self.atlas, sampled_data, sampled_mask,
                                                     affine, self.qc_roi)
            self.qc_failures[name] = dict(volume_qc)
        self.mesh_processor.last_foreground = None
        if save_mesh_dir:
            self._write_ply(save_mesh_dir, strip_volume_ext(path), vertices, faces)

        geometry = self.mesh_processor.mesh_geometry(vertices, faces)
        print(
            f"  Surface area: {geometry['surface_area_mm2']:.2f} mm^2 | "
            f"enclosed volume: {geometry['enclosed_volume_mm3']:.2f} mm^3"
        )

        print("  Computing signed distances...")
        scene, qc = self.mesh_processor.build_specimen_scene(vertices, faces)
        distances = self.mesh_processor.query_signed_distances(scene, atlas_vertices)
        qc.update(surface_info)
        registration_qc = {}
        if self.registration_qc:
            points = sample_surface(vertices, faces, self.qc_samples)
            registration_qc = dict(volume_qc, **symmetric_surface_metrics(
                self.atlas_samples, points, self.atlas_scene, scene))
            overlay_path = os.path.join(self.output_dir, 'overlays',
                                       sanitize(strip_volume_ext(path)) + '_registration_QC.png')
            save_registration_overlay(self.atlas, sampled_data, sampled_mask, name, overlay_path)
            registration_qc['overlay_file'] = os.path.abspath(overlay_path)
            print(f"  QC: symmetric mean {registration_qc['symmetric_mean_surface_mm']:.4f} mm | "
                  f"Dice {registration_qc['dice']:.3f} | NCC {registration_qc['ncc_fixed_atlas_roi']}")
            self.qc_failures.pop(name, None)
        qc["threshold"] = float(threshold)
        qc["threshold_source"] = source
        if n_components is not None:
            qc["source_components"] = n_components
        del vertices, faces

        stats = summarize(distances)
        print(
            f"    mean {stats['mean']:+.4f} mm | median {stats['median']:+.4f} | "
            f"RMS {stats['rms']:.4f} | range [{stats['min']:+.3f}, {stats['max']:+.3f}]"
        )

        result = SpecimenResult(
            name=name, path=path, distances_mm=distances, threshold=float(threshold),
            threshold_source=source, profile=profile, qc=qc, stats=stats,
            geometry=geometry, registration_qc=registration_qc,
        )

        if sensitivity:
            result.sensitivity = self._threshold_sensitivity(
                data, affine, profile, threshold, atlas_vertices, sensitivity, name
            )

        self.mesh_processor.last_foreground = None
        del data
        return result

    def _threshold_sensitivity(
        self, data: np.ndarray, affine: np.ndarray, profile: IntensityProfile,
        threshold: float, atlas_vertices: np.ndarray, delta: float, name: str,
    ) -> Dict[str, Dict[str, float]]:
        """Re-measure with the specimen threshold perturbed by +/- delta.

        Only the specimen threshold moves: this is the conservative check, asking
        how much of the measured offset is an artefact of where the specimen's
        surface was drawn rather than a real shape difference.
        """
        out: Dict[str, Dict[str, float]] = {}
        f_nominal = profile.fraction_of(threshold)
        if not math.isfinite(f_nominal) or f_nominal <= 0:
            print("  [warn] cannot perturb threshold on this volume - skipping sensitivity")
            return out

        print(f"  Threshold sensitivity (+/-{100 * delta:.0f}% of f={f_nominal:.4f}):")
        for tag, factor in (("low", 1.0 - delta), ("high", 1.0 + delta)):
            f_pert = f_nominal * factor
            thr = profile.threshold_at(f_pert)
            if not (profile.dmin < thr < profile.dmax):
                print(f"    {tag}: perturbed threshold {thr:.4g} out of range - skipped")
                continue
            try:
                v, f_, _ = self.mesh_processor.prepare_mesh(
                    data, thr, affine, name=name, simplify=True, quiet=True
                )
                d, _ = self.mesh_processor.signed_distances(atlas_vertices, v, f_, quiet=True)
                del v, f_
                s = summarize(d)
                del d
                out[tag] = {
                    "fraction": float(f_pert), "threshold": float(thr),
                    "mean": s["mean"], "rms": s["rms"], "median": s["median"],
                }
                print(f"    {tag:<4} thr={thr:.4g}  mean={s['mean']:+.4f} mm")
            except Exception as exc:
                print(f"    {tag}: failed ({exc})")
        return out

    # -- cohort ------------------------------------------------------------- #

    def run_cohort(
        self,
        atlas: VolumeMesh,
        specimen_paths: Sequence[str],
        sensitivity: Optional[float] = None,
        save_mesh_dir: Optional[str] = None,
    ) -> DistanceResults:
        print("\n### Computing Signed Distances (atlas -> each specimen) ###")

        mm_per_voxel = float(np.mean(nib.affines.voxel_sizes(atlas.affine)))
        if not math.isfinite(mm_per_voxel) or mm_per_voxel <= 0:
            mm_per_voxel = 1.0

        results = DistanceResults(atlas=atlas, mm_per_voxel=mm_per_voxel)
        self.atlas = atlas
        if self.registration_qc:
            self.atlas_scene, _ = self.mesh_processor.build_specimen_scene(atlas.vertices, atlas.faces, quiet=True)
            self.atlas_samples = sample_surface(atlas.vertices, atlas.faces, self.qc_samples)
            if self.qc_mask_path:
                roi, roi_affine, _ = self.mesh_processor.load_volume(self.qc_mask_path)
                if list(roi.shape) != atlas.qc['image_shape_ijk'] or not np.allclose(roi_affine, atlas.affine, rtol=0, atol=1e-5):
                    raise ValueError('--qc-mask must have the same canonical grid/affine as the atlas')
                self.qc_roi = roi[::self.qc_stride, ::self.qc_stride, ::self.qc_stride] > .5
                del roi

        for path in specimen_paths:
            try:
                results.specimens.append(
                    self.process_specimen(path, atlas.vertices, sensitivity, save_mesh_dir)
                )
            except Exception as exc:
                print(f"  [error] {os.path.basename(path)}: {exc}")
                results.failures[os.path.basename(path)] = str(exc)

        results.finalize()

        if results.mean_mm is not None:
            agg = summarize(results.mean_mm)
            print(
                f"\n  Mean surface offset: {agg['mean']:+.4f} +/- {agg['std']:.4f} mm "
                f"(RMS {agg['rms']:.4f} mm)"
            )
            print(
                f"  Atlas points inside specimen (negative): {agg['negative_count']:,} vertices "
                f"({agg['negative_pct']:.1f}%)"
            )
            print(
                f"  Atlas points outside specimen (positive): {agg['positive_count']:,} vertices "
                f"({agg['positive_pct']:.1f}%)"
            )
        return results

    @staticmethod
    def _write_ply(directory: str, label: str, vertices: np.ndarray, faces: np.ndarray) -> str:
        os.makedirs(directory, exist_ok=True)
        out = os.path.join(directory, f"{sanitize(label)}_mesh.ply")
        writer = vtk.vtkPLYWriter(); writer.SetFileName(out)
        writer.SetInputData(numpy_to_polydata(vertices, faces))
        if writer.Write() != 1:
            raise OSError(f"Could not write {out}")
        print(f"  wrote {out}")
        return out


def collect_specimen_paths(
    directory: str, pattern: str, exclude: Optional[str] = None
) -> List[str]:
    paths = sorted(glob.glob(os.path.join(directory, pattern)))
    if exclude:
        excluded = os.path.realpath(exclude)
        paths = [p for p in paths if os.path.realpath(p) != excluded]
    if not paths:
        raise ValueError(f"No files matching pattern '{pattern}' found in {directory}")
    return paths


def sample_surface(vertices, faces, count, seed=SAMPLE_SEED):
    """Deterministic uniform-area surface samples, independent of tessellation."""
    v, f = np.asarray(vertices), np.asarray(faces)
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    areas = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    if not np.isfinite(areas).all() or areas.sum() <= 0:
        raise ValueError("Cannot sample a zero-area surface")
    rng = np.random.default_rng(seed)
    selected = rng.choice(len(f), size=count, p=areas / areas.sum())
    u = np.sqrt(rng.random(count)); w = rng.random(count)
    return ((1-u[:, None])*a[selected] + (u*(1-w))[:, None]*b[selected]
            + (u*w)[:, None]*c[selected]).astype(np.float32)


def registration_volume_metrics(atlas, data, foreground, affine, roi=None):
    """Fixed-grid intensity and independent-mask checks; no fitting/resampling."""
    if data.shape != atlas.sampled_data.shape or not np.allclose(affine, atlas.affine, rtol=0, atol=1e-5):
        raise ValueError("Registration QC requires matching canonical grids/affines. "
                         "Use already registered volumes; this tool will not realign them.")
    a, b = atlas.sampled_mask, foreground
    na, nb = int(a.sum()), int(b.sum())
    if not na or not nb:
        raise ValueError("Empty foreground for registration QC")
    fixed_roi = a if roi is None else roi
    if fixed_roi.shape != a.shape or not fixed_roi.any():
        raise ValueError("QC ROI is empty or on a different grid")
    x = np.asarray(atlas.sampled_data[fixed_roi], dtype=np.float64)
    y = np.asarray(data[fixed_roi], dtype=np.float64)
    x -= x.mean(); y -= y.mean()
    norm = float(np.linalg.norm(x) * np.linalg.norm(y))
    ncc = float(np.clip(np.dot(x, y)/norm, -1., 1.)) if norm > 1e-12 else None
    ca = np.asarray(ndi.center_of_mass(a)) * atlas.sample_stride
    cb = np.asarray(ndi.center_of_mass(b)) * atlas.sample_stride
    shift = nib.affines.apply_affine(affine, cb) - nib.affines.apply_affine(affine, ca)
    return {'dice': 2. * int(np.count_nonzero(a & b)) / (na + nb),
            'ncc_fixed_atlas_roi': ncc,
            'centroid_offset_mm': float(np.linalg.norm(shift)),
            'centroid_dx_mm': float(shift[0]), 'centroid_dy_mm': float(shift[1]),
            'centroid_dz_mm': float(shift[2]), 'mask_volume_ratio': nb / na,
            'intensity_roi_voxels_sampled': int(fixed_roi.sum()),
            'qc_stride': atlas.sample_stride,
            'intensity_roi_source': 'external QC mask' if roi is not None else 'fixed atlas outer mask'}


def symmetric_surface_metrics(atlas_samples, specimen_samples, atlas_scene, specimen_scene):
    forward = np.abs(MeshProcessor.query_signed_distances(specimen_scene, atlas_samples))
    reverse = np.abs(MeshProcessor.query_signed_distances(atlas_scene, specimen_samples))
    return {'symmetric_mean_surface_mm': float(.5*(forward.mean()+reverse.mean())),
            'symmetric_p95_surface_mm': float(np.percentile(np.r_[forward, reverse], 95)),
            'atlas_to_specimen_mean_abs_mm': float(forward.mean()),
            'specimen_to_atlas_mean_abs_mm': float(reverse.mean()),
            'atlas_to_specimen_p95_abs_mm': float(np.percentile(forward, 95)),
            'specimen_to_atlas_p95_abs_mm': float(np.percentile(reverse, 95)),
            'surface_samples_per_direction': int(len(forward)),
            'surface_sampling': 'uniform triangle area, deterministic seed 1234',
            'status': 'MEASURED_REVIEW_REQUIRED'}


def save_registration_overlay(atlas, data, specimen_mask, name, filename):
    """Native-grid contours plus checkerboards; no image registration is done."""
    import matplotlib.pyplot as plt
    a, b = atlas.sampled_data, data
    mask_a = atlas.sampled_mask
    roi_values = a[mask_a]
    low, high = np.percentile(roi_values, [1, 99])
    if high <= low:
        low, high = float(a.min()), float(a.max())
    def normalize(image, mask):
        values = image[mask]
        lo, hi = np.percentile(values, [1, 99])
        return np.clip((image-lo)/max(float(hi-lo), 1e-8), 0, 1)
    a_norm = normalize(a, mask_a)
    b_norm = normalize(b, mask_a)  # fixed ROI; display contrast only
    fig, axes = plt.subplots(3, 6, figsize=(16, 8), constrained_layout=True)
    for row, (axis, label) in enumerate(((2, 'Axial'), (1, 'Coronal'), (0, 'Sagittal'))):
        positions = np.flatnonzero(mask_a.any(axis=tuple(i for i in range(3) if i != axis)))
        indices = np.round(np.quantile(positions, [.25, .5, .75])).astype(int)
        for col, index in enumerate(indices):
            sl = lambda volume: np.take(volume, index, axis=axis).T
            first, second = axes[row, 2*col:2*col+2]
            first.imshow(sl(a), cmap='gray', origin='lower', vmin=low, vmax=high)
            for volume, color in ((mask_a, '#27e2e0'), (specimen_mask, '#ff9933')):
                section = sl(volume)
                if section.any() and not section.all():
                    first.contour(section, levels=[.5], colors=[color], linewidths=.7)
            aa, bb = sl(a_norm), sl(b_norm)
            ii, jj = np.indices(aa.shape)
            checker = ((ii//12 + jj//12) % 2).astype(bool)
            second.imshow(np.where(checker, aa, bb), cmap='gray', origin='lower', vmin=0, vmax=1)
            first.set_title(f'{label} {index*atlas.sample_stride}: contours', fontsize=8)
            second.set_title('Intensity checkerboard', fontsize=8)
            first.set_axis_off(); second.set_axis_off()
    fig.suptitle(f'{name}\nCyan: atlas | Orange: specimen | Right of each pair: native-grid checkerboard', fontsize=12)
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    fig.savefig(filename, dpi=130, facecolor='white'); plt.close(fig)


def threshold_previews(paths, thresholds, processor, output_dir, stride=2):
    """Preview segmentations before meshing; thresholds stay in physical units."""
    import matplotlib.pyplot as plt
    os.makedirs(output_dir, exist_ok=True)
    rows = []
    for path in paths:
        data, affine, _ = processor.load_volume(path)
        image = data[::stride, ::stride, ::stride].copy()
        del data
        positive = image[image > 0]
        low, high = np.percentile(positive, [1, 99.5]) if positive.size else (0., 1.)
        fig, axes = plt.subplots(3, len(thresholds), figsize=(3.2*len(thresholds), 9),
                                 squeeze=False, constrained_layout=True)
        for column, threshold in enumerate(thresholds):
            error = ''
            try:
                mask, info = processor.foreground_mask(image, threshold, processor.closing_voxels)
            except ValueError as exc:
                mask = image > threshold
                info = {'outer_mask_fraction': float(mask.mean())}
                error = str(exc)
            rows.append({'file': os.path.abspath(path), 'threshold': float(threshold),
                         'preview_stride': stride, 'error': error, **info})
            for row, (axis, label) in enumerate(((2, 'Axial'), (1, 'Coronal'), (0, 'Sagittal'))):
                index = image.shape[axis]//2
                gray = np.take(image, index, axis=axis).T
                section = np.take(mask, index, axis=axis).T
                ax = axes[row, column]
                ax.imshow(gray, cmap='gray', origin='lower', vmin=low, vmax=high)
                if section.any() and not section.all():
                    ax.contour(section, levels=[.5], colors=['#27e2e0' if not error else '#ff5252'], linewidths=.8)
                ax.set_title(f'{label} | T={threshold:g}\nFG={info["outer_mask_fraction"]:.1%}' + (' | INVALID' if error else ''), fontsize=10)
                ax.set_axis_off()
        fig.suptitle(os.path.basename(path) + f'\nThreshold preview stride: {stride} voxels; final meshes use full resolution', fontsize=12)
        filename = os.path.join(output_dir, sanitize(strip_volume_ext(path)) + '_threshold_preview.png')
        fig.savefig(filename, dpi=130, facecolor='white'); plt.close(fig)
        print('  wrote ' + filename)
    filename = os.path.join(output_dir, 'threshold_preview_details.json')
    with open(filename, 'w') as stream:
        json.dump(rows, stream, indent=2, allow_nan=False)
    print('  wrote ' + filename)
    return 0


def write_registration_rankings(results, output_dir, prefix, meta):
    valid = [dict(s.registration_qc, specimen=s.name, path=s.path,
                  atlas_threshold=results.atlas.threshold, specimen_threshold=s.threshold)
             for s in results.specimens if s.registration_qc]
    surface_order = sorted(valid, key=lambda r: r['symmetric_mean_surface_mm'], reverse=True)
    intensity_order = sorted([r for r in valid if r.get('ncc_fixed_atlas_roi') is not None],
                             key=lambda r: r['ncc_fixed_atlas_roi'])
    for index, row in enumerate(surface_order, 1):
        row['surface_rank'] = index
    for index, row in enumerate(intensity_order, 1):
        row['intensity_rank'] = index
    failed = [dict(meta.get('registration_qc_failures', {}).get(name, {}),
                   specimen=name, status='FAILED_REVIEW_EXTRACTION', error=error)
              for name, error in results.failures.items()]
    fields = ['surface_rank', 'intensity_rank', 'specimen', 'status',
              'symmetric_mean_surface_mm', 'symmetric_p95_surface_mm',
              'ncc_fixed_atlas_roi', 'dice', 'centroid_offset_mm', 'mask_volume_ratio',
              'atlas_threshold', 'specimen_threshold', 'qc_stride',
              'surface_samples_per_direction', 'overlay_file', 'error', 'path']
    filename = os.path.join(output_dir, prefix + '_registration_qc.csv')
    with open(filename, 'w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
        writer.writeheader(); writer.writerows(failed + surface_order)
    note = os.path.join(output_dir, prefix + '_registration_qc_README.txt')
    with open(note, 'w') as stream:
        stream.write('REGISTRATION QC SCREEN — RESIDUAL ALIGNMENT, NOT BIOLOGICAL GROWTH\n\n'
                     'CSV is sorted with extraction failures first, then largest symmetric\n'
                     'mean unsigned surface distance first. intensity_rank=1 is the lowest\n'
                     'fixed-ROI Pearson correlation. Inspect both rankings and the overlays.\n'
                     'Dice is independent outer-mask overlap; centroid offset is in mm.\n'
                     'All masks come from each image, without clipping to a shared outline.\n'
                     'NCC uses the same fixed atlas ROI for every specimen. An optional\n'
                     '--qc-mask changes only intensity scoring, never the extracted surfaces.\n'
                     'Metrics marked MEASURED_REVIEW_REQUIRED are screening measurements,\n'
                     'not PASS/FAIL decisions or proof of misregistration. No rigid/affine\n'
                     'alignment is fitted by this tool. A specimen used to build its own atlas\n'
                     'is not an independent validation reference. Surface mismatch can also\n'
                     'reflect segmentation/stain/anatomy; internal mismatch may have small\n'
                     'surface distances. Threshold previews and checkerboards are essential.\n'
                     'Do not choose thresholds by minimizing the distance score.\n')
    print('\nLargest residual surface distances (review first):')
    for row in surface_order[:5]:
        print(f"  {row['symmetric_mean_surface_mm']:.4f} mm | Dice {row['dice']:.3f} | {row['specimen']}")
    print('Lowest fixed-ROI intensity correlations (also review):')
    for row in intensity_order[:5]:
        print(f"  NCC {row['ncc_fixed_atlas_roi']:.4f} | {row['specimen']}")
    return [filename, note]


# --------------------------------------------------------------------------- #
# Threshold-only diagnostic
# --------------------------------------------------------------------------- #

def report_thresholds_only(
    atlas_path: str, specimen_paths: Sequence[str], policy: ThresholdPolicy,
    processor: MeshProcessor,
) -> int:
    """Profile every volume and print the resolved thresholds without meshing."""
    rows: List[Tuple[str, IntensityProfile, Optional[float], str]] = []

    data, _, _ = processor.load_volume(atlas_path)
    atlas_profile = processor.compute_intensity_profile(data)
    del data
    thr, src = policy.resolve_atlas(atlas_profile)
    rows.append((os.path.basename(atlas_path) + " (atlas)", atlas_profile, thr, src))

    for path in specimen_paths:
        try:
            d, _, _ = processor.load_volume(path)
            prof = processor.compute_intensity_profile(d)
            del d
            value, source = policy.resolve_specimen(prof, os.path.basename(path))
            rows.append((os.path.basename(path), prof, value, source))
        except Exception as exc:
            print(f"[error] {os.path.basename(path)}: {exc}")
            rows.append((os.path.basename(path), None, None, f"FAILED: {exc}"))

    header = (
        f"{'volume':<40}{'min':>10}{'max':>10}{'bg':>10}{'tissue':>10}"
        f"{'threshold':>12}{'frac':>8}{'%range':>8}"
    )
    print("\n" + "=" * len(header))
    print("INTENSITY LANDMARKS & RESOLVED THRESHOLDS")
    print("=" * len(header))
    print(header)
    print("-" * len(header))
    for name, prof, value, source in rows:
        short = name if len(name) <= 39 else name[:36] + "..."
        if prof is None or value is None:
            print(f"{short:<40}{'-':>10}{'-':>10}{'-':>10}{'-':>10}{'-':>12}{'-':>8}{'-':>8}")
            continue
        frac = prof.fraction_of(value)
        span = prof.dmax - prof.dmin
        pct = 100.0 * (value - prof.dmin) / span if span > 0 else float("nan")
        print(
            f"{short:<40}{prof.dmin:>10.4g}{prof.dmax:>10.4g}{prof.background:>10.4g}"
            f"{prof.foreground:>10.4g}{value:>12.4g}{frac:>8.3f}{pct:>8.1f}"
        )
    print("-" * len(header))
    for name, _, _, source in rows:
        print(f"  {name}: {source}")
    print("=" * len(header))
    print(
        "\nSanity check: 'frac' should be similar across volumes (that is the point of\n"
        "relative mode), and 'threshold' should sit sensibly inside each volume's own\n"
        "range. Wildly different '%range' values across specimens of the same group\n"
        "suggest inconsistent intensity normalisation upstream."
    )
    return 0


# --------------------------------------------------------------------------- #
# Reporting / export
# --------------------------------------------------------------------------- #

def build_stats_dict(results: DistanceResults, meta: Dict[str, object]) -> dict:
    return {
        "metadata": meta,
        "unit": "mm",
        "mm_per_voxel": results.mm_per_voxel,
        "specimen_count": results.specimen_count,
        "atlas": {
            "file": results.atlas.path,
            "vertices": int(len(results.atlas.vertices)),
            "faces": int(len(results.atlas.faces)),
            "threshold": results.atlas.threshold,
            "threshold_source": results.atlas.threshold_source,
            "intensity": results.atlas.profile.to_dict(),
            "geometry": results.atlas.geometry,
            "qc": results.atlas.qc,
            "voxel_sizes_mm": [float(v) for v in results.atlas.voxel_sizes],
        },
        "aggregate_mean_across_specimens": summarize(results.mean_mm),
        "aggregate_median_across_specimens": summarize(results.median_mm),
        "between_specimen_sd": summarize(results.sd_across_mm),
        "per_specimen": {s.name: s.stats for s in results.specimens},
        "per_specimen_thresholds": {
            s.name: {
                "threshold": s.threshold,
                "source": s.threshold_source,
                "fraction": s.profile.fraction_of(s.threshold),
                "intensity": s.profile.to_dict(),
            }
            for s in results.specimens
        },
        "per_specimen_qc": {s.name: s.qc for s in results.specimens},
        "per_specimen_registration_qc": {s.name: s.registration_qc for s in results.specimens},
        "per_specimen_geometry": {s.name: s.geometry for s in results.specimens},
        "threshold_sensitivity": {
            s.name: s.sensitivity for s in results.specimens if s.sensitivity
        },
        "failures": results.failures,
    }


def format_text_report(results: DistanceResults, meta: Dict[str, object]) -> str:
    """Human-readable fixed-width report."""
    L: List[str] = []
    rule = "=" * 100
    thin = "-" * 100

    L.append(rule)
    L.append("SIGNED SURFACE DISTANCE REPORT")
    L.append(rule)
    L.append(f"Generated        : {time.strftime('%Y-%m-%d %H:%M:%S')}")
    L.append(f"Command          : {meta.get('command', '')}")
    L.append("")
    L.append("Convention: negative = atlas vertex INSIDE specimen (specimen larger)")
    L.append("            positive = atlas vertex OUTSIDE specimen (specimen smaller)")
    L.append("All distances in millimetres unless stated otherwise.")
    L.append("")

    atlas = results.atlas
    L.append(thin)
    L.append("ATLAS")
    L.append(thin)
    L.append(f"File             : {atlas.path}")
    L.append(f"Vertices / faces : {len(atlas.vertices):,} / {len(atlas.faces):,}")
    L.append(f"Threshold        : {atlas.threshold:.6g}   [{atlas.threshold_source}]")
    L.append(f"Voxel sizes (mm) : {np.round(atlas.voxel_sizes, 5).tolist()}")
    L.append(f"mm per voxel     : {results.mm_per_voxel:.6f}  (mean of the three axes)")
    L.append(f"Threshold mode   : {meta.get('threshold_mode', 'n/a')}")
    L.append(f"Specimens used   : {results.specimen_count}")
    L.append("")

    def stat_block(title: str, stats: Dict[str, float], signed: bool = True) -> None:
        L.append(thin)
        L.append(title)
        L.append(thin)
        if not stats:
            L.append("  (no data)")
            L.append("")
            return
        L.append(f"  n vertices     : {stats['n']:,}")
        L.append(f"  mean           : {stats['mean']:+.6f}")
        L.append(f"  std            : {stats['std']:.6f}")
        L.append(f"  median         : {stats['median']:+.6f}")
        L.append(f"  RMS            : {stats['rms']:.6f}")
        L.append(f"  mean |d|       : {stats['mean_abs']:.6f}")
        L.append(f"  min / max      : {stats['min']:+.6f} / {stats['max']:+.6f}")
        L.append(
            f"  percentiles    : p05 {stats['p05']:+.6f}  p25 {stats['p25']:+.6f}  "
            f"p50 {stats['median']:+.6f}  p75 {stats['p75']:+.6f}  p95 {stats['p95']:+.6f}"
        )
        if signed:
            L.append(
                f"  sign split     : {stats['negative_pct']:.2f}% negative / "
                f"{stats['positive_pct']:.2f}% positive"
            )
        L.append("")

    stat_block("AGGREGATE - MEAN ACROSS SPECIMENS (per atlas vertex)", summarize(results.mean_mm))
    if results.specimen_count > 1:
        stat_block(
            "AGGREGATE - MEDIAN ACROSS SPECIMENS (robust to outlier specimens)",
            summarize(results.median_mm),
        )
        stat_block(
            "BETWEEN-SPECIMEN SD (per atlas vertex; high values = inconsistent region)",
            summarize(results.sd_across_mm), signed=False,
        )

    # Per-specimen statistics
    L.append(thin)
    L.append("PER-SPECIMEN STATISTICS")
    L.append(thin)
    header = (
        f"{'specimen':<34}{'mean':>10}{'std':>10}{'median':>10}"
        f"{'RMS':>10}{'p05':>10}{'p95':>10}{'%neg':>8}"
    )
    L.append(header)
    L.append("-" * len(header))
    for s in results.specimens:
        st = s.stats
        short = s.name if len(s.name) <= 33 else s.name[:30] + "..."
        L.append(
            f"{short:<34}{st['mean']:>+10.4f}{st['std']:>10.4f}{st['median']:>+10.4f}"
            f"{st['rms']:>10.4f}{st['p05']:>+10.4f}{st['p95']:>+10.4f}{st['negative_pct']:>8.1f}"
        )
    L.append("")

    # Intensity landmarks and thresholds
    L.append(thin)
    L.append("INTENSITY LANDMARKS & THRESHOLDS")
    L.append(thin)
    L.append("A shared fraction does not establish anatomical equivalence. Check the")
    L.append("threshold previews: mounting medium can be mistaken for tissue.")
    L.append("")
    ih = (
        f"{'volume':<34}{'min':>10}{'max':>10}{'bg':>10}{'tissue':>10}"
        f"{'threshold':>12}{'frac':>8}"
    )
    L.append(ih)
    L.append("-" * len(ih))

    def intensity_row(label: str, prof: IntensityProfile, thr: float) -> str:
        short = label if len(label) <= 33 else label[:30] + "..."
        return (
            f"{short:<34}{prof.dmin:>10.4g}{prof.dmax:>10.4g}{prof.background:>10.4g}"
            f"{prof.foreground:>10.4g}{thr:>12.4g}{prof.fraction_of(thr):>8.3f}"
        )

    L.append(intensity_row(atlas.name + " (atlas)", atlas.profile, atlas.threshold))
    for s in results.specimens:
        L.append(intensity_row(s.name, s.profile, s.threshold))

    fracs = [s.profile.fraction_of(s.threshold) for s in results.specimens]
    fracs = [f for f in fracs if math.isfinite(f)]
    if len(fracs) > 1 and (max(fracs) - min(fracs)) > 0.05:
        L.append("")
        L.append("  [warn] threshold fractions vary by more than 0.05 across specimens;")
        L.append("         review the extracted anatomical boundaries before interpretation.")

    scales = [s.profile.foreground for s in results.specimens if s.profile.foreground > 0]
    if scales and max(scales) / min(scales) > 1.5:
        L.append("")
        L.append(f"  [warn] specimen tissue intensity levels span {min(scales):.4g} to")
        L.append(f"         {max(scales):.4g} ({max(scales) / min(scales):.2g}x). Relative")
        L.append("         thresholding does not necessarily remove this bias; review")
        L.append("         inconsistent intensity normalisation upstream.")
    L.append("")

    L.append(thin)
    L.append("DESCRIPTIVE CLOSED-SURFACE GEOMETRY")
    L.append("Area/volume depend on threshold and surface preparation. Registered-space")
    L.append("surface differences are not biological growth/shrinkage measurements.")
    for label, geometry in [(atlas.name, atlas.geometry)] + [(x.name, x.geometry) for x in results.specimens]:
        L.append(f"  {label}: area={geometry.get('surface_area_mm2', 0):.3f} mm2; "
                 f"volume={geometry.get('enclosed_volume_mm3', 0):.3f} mm3")
    if meta.get('registration_qc'):
        L.append("")
        L.append("REGISTRATION QC: inspect *_registration_qc.csv and overlays/.")
        L.append("Surface rank 1 = largest symmetric mean unsigned surface discrepancy.")
        L.append("Intensity rank 1 = lowest correlation in a fixed atlas ROI.")
        L.append("These are review priorities, not a diagnosis of misregistration.")
        L.append("Threshold/stain/anatomical variation and self-inclusion in the atlas matter.")
    L.append("")
    # Threshold sensitivity
    sens = [s for s in results.specimens if s.sensitivity]
    if sens:
        L.append(thin)
        L.append("THRESHOLD SENSITIVITY")
        L.append(thin)
        L.append("Mean signed distance recomputed with the specimen threshold perturbed.")
        L.append("A measured effect smaller than this span is not separable from the")
        L.append("arbitrariness of the surface definition.")
        L.append("")
        sh = f"{'specimen':<34}{'mean(low)':>12}{'mean(nom)':>12}{'mean(high)':>12}{'span':>10}"
        L.append(sh)
        L.append("-" * len(sh))
        spans = []
        for s in sens:
            lo = s.sensitivity.get("low", {}).get("mean")
            hi = s.sensitivity.get("high", {}).get("mean")
            nom = s.stats["mean"]
            vals = [v for v in (lo, nom, hi) if v is not None]
            span = max(vals) - min(vals) if len(vals) > 1 else float("nan")
            spans.append(span)
            short = s.name if len(s.name) <= 33 else s.name[:30] + "..."
            L.append(
                f"{short:<34}"
                f"{(f'{lo:+.4f}' if lo is not None else 'n/a'):>12}"
                f"{nom:>+12.4f}"
                f"{(f'{hi:+.4f}' if hi is not None else 'n/a'):>12}"
                f"{span:>10.4f}"
            )
        finite_spans = [s for s in spans if math.isfinite(s)]
        if finite_spans and results.mean_mm is not None:
            cohort = float(np.mean(results.mean_mm))
            per_spec = float(np.median([abs(s.stats["mean"]) for s in results.specimens]))
            worst = max(finite_spans)
            L.append("")
            L.append(f"  Largest threshold-induced span : {worst:.4f} mm")
            L.append(f"  Cohort mean offset             : {cohort:+.4f} mm")
            L.append(f"  Median |per-specimen offset|   : {per_spec:.4f} mm")
            if worst >= abs(cohort):
                L.append("")
                L.append("  [warn] the perturbation moves the cohort mean by at least as much")
                L.append("         as the mean itself, so that aggregate magnitude is not")
                L.append("         resolved at this threshold precision.")
                if per_spec > worst:
                    L.append("         Individual specimen offsets are larger than the span and")
                    L.append("         remain well resolved - compare each against the table above.")
            elif worst >= 0.5 * per_spec:
                L.append("")
                L.append("  [note] the span is a substantial fraction of the typical per-specimen")
                L.append("         offset; report threshold choice alongside the effect size.")
        L.append("")

    # QC
    L.append(thin)
    L.append("MESH QC")
    L.append(thin)
    L.append("A surface must be closed for inside/outside (and therefore the sign of the")
    L.append("distance) to be well defined. 'open edges' counts boundary edges; anything")
    L.append("above zero means the surface has holes.")
    L.append("")
    qh = (
        f"{'volume':<34}{'vertices':>12}{'faces':>12}{'closed':>10}"
        f"{'open edges':>12}{'components':>12}"
    )
    L.append(qh)
    L.append("-" * len(qh))

    def qc_row(label: str, qc: Dict[str, object]) -> str:
        short = label if len(label) <= 33 else label[:30] + "..."
        closed = qc.get("closed", "n/a")
        closed = {True: "yes", False: "NO", "n/a": "n/a"}.get(closed, str(closed))
        return (
            f"{short:<34}{qc.get('vertices', 0):>12,}{qc.get('faces', 0):>12,}"
            f"{closed:>10}{str(qc.get('boundary_edges', 'n/a')):>12}"
            f"{str(qc.get('source_components', 'n/a')):>12}"
        )

    if atlas.qc:
        L.append(qc_row(atlas.name + " (atlas)", atlas.qc))
    for s in results.specimens:
        L.append(qc_row(s.name, s.qc))
    if any(s.qc.get("closed") is False for s in results.specimens) or (
        atlas.qc.get("closed") is False
    ):
        L.append("")
        L.append("  [warn] one or more specimen surfaces are not closed; signs near the")
        L.append("         openings are unreliable. This often means the specimen is")
        L.append("         clipped by the field of view. Consider --largest-component.")
    L.append("")

    if results.failures:
        L.append(thin)
        L.append("FAILURES")
        L.append(thin)
        for name, err in results.failures.items():
            L.append(f"  {name}: {err}")
        L.append("")

    L.append(rule)
    return "\n".join(L) + "\n"


def write_reports(
    results: DistanceResults,
    output_dir: str,
    prefix: str,
    meta: Dict[str, object],
    save_per_vertex: bool = False,
    save_vtp: bool = False,
) -> List[str]:
    os.makedirs(output_dir, exist_ok=True)
    written: List[str] = []

    txt_path = os.path.join(output_dir, f"{prefix}_report.txt")
    with open(txt_path, "w") as fh:
        fh.write(format_text_report(results, meta))
    written.append(txt_path)

    json_path = os.path.join(output_dir, f"{prefix}_stats.json")
    with open(json_path, "w") as fh:
        json.dump(build_stats_dict(results, meta), fh, indent=2, allow_nan=False)
    written.append(json_path)

    if meta.get('registration_qc'):
        written.extend(write_registration_rankings(results, output_dir, prefix, meta))

    if save_per_vertex and results.mean_mm is not None:
        csv_path = os.path.join(output_dir, f"{prefix}_per_vertex.csv")
        v = results.atlas.vertices
        cols = [
            np.arange(len(v), dtype=np.float64),
            v[:, 0], v[:, 1], v[:, 2],
            results.mean_mm, results.median_mm, results.sd_across_mm,
        ]
        names = ["vertex_id", "x_mm", "y_mm", "z_mm", "mean_mm", "median_mm", "sd_mm"]
        for s in results.specimens:
            cols.append(s.distances_mm)
            names.append(sanitize(strip_volume_ext(s.name)) + "_mm")
        np.savetxt(
            csv_path, np.column_stack(cols), delimiter=",",
            header=",".join(names), comments="", fmt="%.6g",
        )
        written.append(csv_path)

    if save_vtp and results.mean_mm is not None:
        vtp_path = os.path.join(output_dir, f"{prefix}_atlas_sd.vtp")
        arrays: Dict[str, np.ndarray] = {
            "mean_signed_distance_mm": results.mean_mm,
            "median_signed_distance_mm": results.median_mm,
            "sd_between_specimens_mm": results.sd_across_mm,
        }
        for s in results.specimens:
            arrays[sanitize(strip_volume_ext(s.name))[:60] + "_mm"] = s.distances_mm
        write_polydata_with_scalars(
            vtp_path, results.atlas.vertices, results.atlas.faces, arrays
        )
        written.append(vtp_path)

    return written


def write_polydata_with_scalars(
    path: str, vertices: np.ndarray, faces: np.ndarray, arrays: Dict[str, np.ndarray]
) -> None:
    polydata = numpy_to_polydata(vertices, faces)
    first = None
    for name, arr in arrays.items():
        vtk_arr = numpy_support.numpy_to_vtk(
            np.ascontiguousarray(arr, dtype=np.float32), deep=True
        )
        vtk_arr.SetName(name)
        polydata.GetPointData().AddArray(vtk_arr)
        first = first or name
    if first:
        polydata.GetPointData().SetActiveScalars(first)

    writer = vtk.vtkXMLPolyDataWriter()
    writer.SetFileName(path)
    writer.SetInputData(polydata)
    writer.SetDataModeToBinary()
    writer.Write()


# --------------------------------------------------------------------------- #
# Visualisation
# --------------------------------------------------------------------------- #

class Visualizer:
    """Interactive mesh visualiser with signed-distance support."""

    def __init__(self):
        self.range_modes = [
            (3.0, "3 STD"),
            (2.0, "2 STD"),
            (1.0, "1 STD"),
            (10.0, "Fixed +/-10"),
            (5.0, "Fixed +/-5"),
            (3.0, "Fixed +/-3"),
            (1.0, "Fixed +/-1"),
            (0.5, "Fixed +/-0.5"),
        ]
        self.current_mode_idx = 0
        self.unit_mode = "mm"

        self.data_mm: Optional[np.ndarray] = None
        self.data_vox: Optional[np.ndarray] = None
        self.clip_to_percentile: Optional[float] = None
        self.per_specimen_mm: Optional[List[np.ndarray]] = None
        self.specimen_labels: Optional[List[str]] = None

        self._lut_cache: Dict[Tuple[float, float], vtk.vtkLookupTable] = {}
        self._cmap = None
        self._save_callback = None
        self.selected_specimen_idx = -1
        self.mm_per_voxel = 1.0

    def visualize_results(
        self,
        results: DistanceResults,
        title: str = "Mesh Distance Heatmap",
        clip_percentile: Optional[float] = 95.0,
        save_callback=None,
    ):
        if results.mean_mm is None:
            print("Nothing to visualise.")
            return
        self._save_callback = save_callback
        self.mm_per_voxel = results.mm_per_voxel
        self.visualize_with_stats(
            results.atlas.vertices,
            results.atlas.faces,
            distances_mm=results.mean_mm,
            distances_vox=results.mean_vox,
            title=title,
            specimen_count=results.specimen_count,
            clip_percentile=clip_percentile,
            per_specimen_mm=results.per_specimen_mm,
            specimen_labels=results.specimen_names,
        )

    def visualize_with_stats(
        self,
        vertices: np.ndarray,
        faces: np.ndarray,
        distances_mm: np.ndarray,
        *,
        distances_vox: Optional[np.ndarray] = None,
        title: str = "Mesh Distance Heatmap",
        specimen_count: int = 1,
        clip_percentile: Optional[float] = None,
        per_specimen_mm: Optional[List[np.ndarray]] = None,
        specimen_labels: Optional[List[str]] = None,
    ):
        print(f"\nCreating visualization: {title}")
        print("  Blue = atlas inside specimen | White = coincident | Red = atlas outside specimen")

        self.data_mm = distances_mm
        self.data_vox = distances_vox
        self.clip_to_percentile = clip_percentile
        self.per_specimen_mm = per_specimen_mm
        self.specimen_labels = specimen_labels

        polydata = numpy_to_polydata(vertices, faces)

        locator = vtk.vtkKdTreePointLocator()
        locator.SetDataSet(polydata)
        locator.BuildLocator()

        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputData(polydata)
        mapper.SetScalarModeToUsePointData()
        mapper.SetColorModeToMapScalars()
        mapper.InterpolateScalarsBeforeMappingOn()

        actor = vtk.vtkActor()
        actor.SetMapper(mapper)

        renderer = vtk.vtkRenderer()
        renderer.AddActor(actor)
        renderer.SetBackground(0.1, 0.1, 0.1)

        render_window = vtk.vtkRenderWindow()
        render_window.AddRenderer(renderer)
        render_window.SetWindowName(title)
        render_window.SetSize(1200, 800)

        self._create_text_actors(renderer, specimen_count)
        scalar_bar = self._create_scalar_bar(renderer)

        def current_data() -> np.ndarray:
            data = self.data_mm
            if self.selected_specimen_idx >= 0 and self.per_specimen_mm:
                data = self.per_specimen_mm[self.selected_specimen_idx]
            if self.unit_mode == "vox" and self.data_vox is not None:
                return data / self.mm_per_voxel
            return data

        def unit_label() -> str:
            return "voxels" if (self.unit_mode == "vox" and self.data_vox is not None) else "mm"

        def compute_display_range(arr: np.ndarray) -> Tuple[float, float]:
            multiplier, desc = self.range_modes[self.current_mode_idx]
            max_val = multiplier if "Fixed" in desc else multiplier * (
                np.std(arr) if arr.size else 0.1
            )
            if self.clip_to_percentile is not None:
                hi = np.percentile(arr, self.clip_to_percentile)
                lo = np.percentile(arr, 100 - self.clip_to_percentile)
                max_val = min(max_val, max(abs(hi), abs(lo)))
            max_val = max(float(max_val), 1e-6)
            return -max_val, max_val

        def update_visualization():
            arr = current_data()
            if arr is None or arr.size == 0:
                return

            vtk_dist = numpy_support.numpy_to_vtk(
                np.ascontiguousarray(arr, dtype=np.float32), deep=True
            )
            vtk_dist.SetName("SignedDistances")
            polydata.GetPointData().SetScalars(vtk_dist)

            vmin, vmax = compute_display_range(arr)
            lut = self._get_lookup_table(vmin, vmax)
            mapper.SetScalarRange(vmin, vmax)
            mapper.SetLookupTable(lut)

            scalar_bar.SetLookupTable(lut)
            scalar_bar.SetTitle(f"Signed Distance ({unit_label()})")

            mode_name = self.range_modes[self.current_mode_idx][1]
            clip_note = f"; p{int(self.clip_to_percentile)} clip" if self.clip_to_percentile else ""
            self.range_text.SetInput(
                f"Range: {vmin:+.3f} to {vmax:+.3f} {unit_label()} ({mode_name}{clip_note})"
            )

            neg_pct = 100.0 * np.count_nonzero(arr < 0) / arr.size
            pos_pct = 100.0 * np.count_nonzero(arr > 0) / arr.size
            self.stats_text.SetInput(
                (f"View: {self.specimen_labels[self.selected_specimen_idx]}\n"
                 if self.selected_specimen_idx >= 0 else "View: cohort mean\n") +
                f"Mean: {arr.mean():+.3f} {unit_label()} | STD: {arr.std():.3f} | "
                f"Range: [{arr.min():+.3f}, {arr.max():+.3f}] | "
                f"Neg: {neg_pct:.1f}% | Pos: {pos_pct:.1f}% | Specimens: {specimen_count}"
            )
            render_window.Render()

        interactor = vtk.vtkRenderWindowInteractor()
        interactor.SetRenderWindow(render_window)
        interactor.SetInteractorStyle(vtk.vtkInteractorStyleTrackballCamera())

        picker = vtk.vtkCellPicker()
        picker.SetTolerance(0.0005)
        interactor.SetPicker(picker)

        def pick_at_cursor():
            x, y = interactor.GetEventPosition()
            if picker.Pick(x, y, 0, renderer):
                px, py, pz = picker.GetPickPosition()
                pid = locator.FindClosestPoint((px, py, pz))
                if pid >= 0:
                    arr = current_data()
                    val = arr[pid] if arr is not None and pid < arr.size else float("nan")
                    print(
                        f"Picked ({px:.3f}, {py:.3f}, {pz:.3f}) -> vertex {pid} "
                        f"= {val:+.4f} {unit_label()}"
                    )
                    self._plot_per_specimen_for_vertex(pid)

        def key_press_callback(obj, event):
            key = obj.GetKeySym()
            if key in ("Right", "bracketright", "Left", "bracketleft") and self.per_specimen_mm:
                direction = 1 if key in ("Right", "bracketright") else -1
                self.selected_specimen_idx = ((self.selected_specimen_idx + 1 + direction)
                                              % (len(self.per_specimen_mm) + 1)) - 1
                update_visualization()
            elif key in ("m", "M"):
                self.selected_specimen_idx = -1
                update_visualization()
            elif key == "Tab":
                self.current_mode_idx = (self.current_mode_idx + 1) % len(self.range_modes)
                print(f"Switched to: {self.range_modes[self.current_mode_idx][1]}")
                update_visualization()
            elif key in ("u", "U"):
                self.unit_mode = "vox" if (self.unit_mode == "mm" and self.data_vox is not None) else "mm"
                print(f"Switched units to: {self.unit_mode}")
                update_visualization()
            elif key in ("p", "P"):
                self.clip_to_percentile = None if self.clip_to_percentile else 95.0
                print(f"Percentile clipping: {self.clip_to_percentile or 'OFF'}")
                update_visualization()
            elif key in ("v", "V"):
                pick_at_cursor()
            elif key in ("s", "S"):
                if self._save_callback is not None:
                    for path in self._save_callback():
                        print(f"  wrote {path}")
                else:
                    print("No save callback wired up.")

        # Picking is bound to Shift+click so plain drags rotate cleanly.
        def left_button_press_callback(obj, event):
            if interactor.GetShiftKey():
                pick_at_cursor()

        interactor.AddObserver("KeyPressEvent", key_press_callback)
        interactor.AddObserver("LeftButtonPressEvent", left_button_press_callback, 1.0)

        renderer.ResetCamera()
        renderer.GetActiveCamera().Zoom(1.2)

        update_visualization()
        render_window.Render()
        interactor.Initialize()
        interactor.Start()

    @staticmethod
    def _make_text_actor(renderer, x, y, size, color) -> vtk.vtkTextActor:
        actor = vtk.vtkTextActor()
        actor.GetPositionCoordinate().SetCoordinateSystemToNormalizedViewport()
        actor.SetPosition(x, y)  # normalized -> survives window resizing
        actor.GetTextProperty().SetFontSize(size)
        actor.GetTextProperty().SetColor(*color)
        renderer.AddActor2D(actor)
        return actor

    def _create_text_actors(self, renderer, specimen_count: int):
        self.range_text = self._make_text_actor(renderer, 0.01, 0.955, 16, (1.0, 1.0, 1.0))
        self.stats_text = self._make_text_actor(renderer, 0.01, 0.905, 14, (0.9, 0.9, 0.9))
        self.stats_text.SetInput(f"Specimens: {specimen_count}")

        instructions = self._make_text_actor(renderer, 0.01, 0.850, 12, (0.7, 0.7, 0.7))
        instructions.SetInput(
            "TAB: cycle ranges | U: toggle units | P: percentile clip | "
            "S: save stats | Shift+click or V: pick vertex\n"
            "Left/Right: individual specimen | M: cohort mean"
        )

        legend = self._make_text_actor(renderer, 0.01, 0.030, 14, (1.0, 1.0, 0.8))
        legend.SetInput(
            "Blue = atlas inside specimen | White = coincident | Red = atlas outside specimen"
        )

    @staticmethod
    def _create_scalar_bar(renderer) -> vtk.vtkScalarBarActor:
        scalar_bar = vtk.vtkScalarBarActor()
        scalar_bar.SetTitle("Signed Distance (mm)")
        scalar_bar.SetNumberOfLabels(7)
        scalar_bar.SetPosition(0.86, 0.1)
        scalar_bar.SetWidth(0.1)
        scalar_bar.SetHeight(0.8)
        scalar_bar.GetTitleTextProperty().SetColor(1.0, 1.0, 1.0)
        scalar_bar.GetLabelTextProperty().SetColor(1.0, 1.0, 1.0)
        renderer.AddActor2D(scalar_bar)
        return scalar_bar

    def _get_lookup_table(self, vmin: float, vmax: float) -> vtk.vtkLookupTable:
        """Cached diverging LUT (blue -> white -> red)."""
        key = (round(vmin, 9), round(vmax, 9))
        if key in self._lut_cache:
            return self._lut_cache[key]

        if self._cmap is None:
            self._cmap = get_diverging_cmap("coolwarm")

        n = 256
        lut = vtk.vtkLookupTable()
        lut.SetNumberOfTableValues(n)
        for i in range(n):
            r, g, b, _ = self._cmap(i / (n - 1))
            lut.SetTableValue(i, float(r), float(g), float(b), 1.0)
        lut.SetRange(float(vmin), float(vmax))
        lut.Build()

        self._lut_cache[key] = lut
        return lut

    def _plot_per_specimen_for_vertex(self, vidx: int):
        """Bar chart of the signed distance at one vertex, per specimen."""
        if not self.per_specimen_mm:
            print("No per-specimen data available for plotting.")
            return

        import matplotlib.pyplot as plt

        values, labels = [], []
        for i, arr in enumerate(self.per_specimen_mm):
            if arr is None or vidx >= len(arr):
                continue
            values.append(float(arr[vidx]))
            if self.specimen_labels and i < len(self.specimen_labels):
                labels.append(self.specimen_labels[i])
            else:
                labels.append(f"Specimen {i + 1}")

        if not values:
            print("No values for this vertex.")
            return

        fig, ax = plt.subplots(figsize=(8, 4))
        x = np.arange(len(values))
        ax.bar(x, values, color=["#3b6fb0" if v < 0 else "#c0392b" for v in values])
        ax.axhline(0, color="black", linewidth=1)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
        ax.set_ylabel("Signed distance (mm)")
        ax.set_title(f"Vertex {vidx}: specimen offsets")
        fig.tight_layout()
        plt.show(block=False)
        try:
            plt.pause(0.001)  # helps macOS backends show non-blocking windows
        except Exception:
            pass


def plot_distance_histogram(
    results: DistanceResults, output_path: str, show: bool = False
) -> Optional[str]:
    """Per-specimen and pooled signed-distance histograms."""
    if not results.specimens:
        return None

    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    for s in results.specimens:
        ax1.hist(s.distances_mm, bins=60, alpha=0.45, label=s.name[:30])
    ax1.axvline(0, color="black", linestyle="--", linewidth=2, label="Zero (no change)")
    ax1.set_xlabel("Signed Distance (mm)")
    ax1.set_ylabel("Vertex Count")
    ax1.set_title("Signed Distance Distribution by Specimen")
    if results.specimen_count <= 10:
        ax1.legend(fontsize=8)
    ax1.grid(True, alpha=0.3)

    pooled = np.concatenate([s.distances_mm for s in results.specimens])
    ax2.hist(pooled, bins=60, color="purple", alpha=0.7)
    ax2.axvline(0, color="black", linestyle="--", linewidth=2, label="Zero")
    ax2.axvline(pooled.mean(), color="red", linestyle="--", label=f"Mean: {pooled.mean():+.3f} mm")
    ax2.axvline(
        np.median(pooled), color="green", linestyle="--",
        label=f"Median: {np.median(pooled):+.3f} mm",
    )
    ax2.set_xlabel("Signed Distance (mm)")
    ax2.set_ylabel("Vertex Count")
    ax2.set_title(f"Pooled Distribution ({results.specimen_count} specimens)")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    if show:
        plt.show(block=False)
    else:
        plt.close(fig)
    return output_path


# --------------------------------------------------------------------------- #
# Test data
# --------------------------------------------------------------------------- #

def create_dummy_data(seed: int = 0):
    """Create dummy NIfTI files for testing signed distances.

    The specimens are deliberately written on a different intensity scale from
    the atlas, so --test also exercises the scale-invariant thresholding path.
    """
    from scipy.ndimage import gaussian_filter

    rng = np.random.default_rng(seed)
    os.makedirs("./test_data", exist_ok=True)

    size = 120
    center = size // 2
    radius = 40
    x, y, z = np.ogrid[:size, :size, :size]

    def sphere(r: float, offset, level: float, blur: float, noise: float) -> np.ndarray:
        mask = (
            (x - center - offset[0]) ** 2
            + (y - center - offset[1]) ** 2
            + (z - center - offset[2]) ** 2
            <= r ** 2
        )
        vol = np.zeros((size, size, size), dtype=np.float32)
        vol[mask] = level
        # Soft edges + noise, so marching cubes and Otsu see a realistic histogram.
        vol = gaussian_filter(vol, sigma=blur)
        vol += rng.normal(0.0, noise * level, vol.shape).astype(np.float32)
        return np.clip(vol, 0.0, None)

    # Atlas: smoother edges and a large intensity scale, like an averaged atlas.
    nib.save(
        nib.Nifti1Image(sphere(radius, (0, 0, 0), 28.0, blur=2.0, noise=0.01), np.eye(4)),
        "./test_data/atlas.nii.gz",
    )

    # Specimens: sharper edges on a ~30x smaller scale, as after normalisation.
    for i in range(3):
        vol = sphere(
            radius + (i - 1) * 5, rng.integers(-3, 3, 3), 0.9, blur=1.0, noise=0.02
        )
        nib.save(nib.Nifti1Image(vol, np.eye(4)), f"./test_data/specimen_{i + 1}.nii.gz")

    print(
        "Created test data in ./test_data/ "
        "(atlas 0-28 with soft edges, specimens 0-0.9 with sharp edges)"
    )
    return "./test_data/atlas.nii.gz", "./test_data/"


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Enhanced Mesh Distance Comparison Tool - Signed Distances",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Inspect thresholds before committing to a long run
  %(prog)s atlas.mnc -d specimens/ --thresholds-only

  # Single specimen vs atlas (writes report + JSON to ./output)
  %(prog)s E15-5_WT_Atlas.mnc eif3g_15-5_preinit_nl_4.mnc

  # Shared landmark-fraction thresholding (inspect anatomical previews)
  %(prog)s atlas.mnc -d specimens/ --threshold-fraction 0.5

  # Whole cohort, headless, full export (SLURM-friendly)
  %(prog)s atlas.mnc -d specimens/ --no-viz --largest-component \\
      --save-per-vertex --save-vtp --histogram -o results/E15.5_eif3g

  # Check how much of the result is threshold choice
  %(prog)s atlas.mnc -d specimens/ --no-viz --threshold-sensitivity 0.1

  # Check normalized MINC heads, then rank the registered cohort
  %(prog)s atlas.mnc -d . -p 'Z_*_nl_3.mnc' \\
      --preview-thresholds 0.35 0.40 0.45 0.50 -o threshold_check
  %(prog)s atlas.mnc -d . -p 'Z_*_nl_3.mnc' --registration-qc \\
      --threshold-atlas 0.40 --threshold-specimen 0.40 --no-viz

Threshold modes:
  relative    (default) share the threshold as a fraction of each volume's own
              background/tissue landmarks; mounting medium can bias those landmarks
  atlas       reuse the atlas threshold verbatim; refuses to run when the volumes
              are not on a common intensity scale
  per-volume  independent Otsu per volume (legacy; drifts with histogram shape)
  quantile    match the atlas threshold's quantile among positive voxels
              (note: partly confounded with object size)

Signed distance interpretation:
  negative -> atlas vertex INSIDE specimen surface  (specimen larger here)
  positive -> atlas vertex OUTSIDE specimen surface (specimen smaller here)
  zero     -> surfaces coincide
        """,
    )

    parser.add_argument("atlas", nargs="?", help="Path to atlas volume (.nii/.nii.gz/.mnc)")
    parser.add_argument("specimen", nargs="?", help="Path to specimen volume (or use --directory)")

    parser.add_argument("-d", "--directory", help="Directory containing specimen volumes")
    parser.add_argument("-p", "--pattern", default="*.nii.gz",
                        help="Glob for directory processing (use '*.mnc' for MINC)")

    parser.add_argument("--threshold-atlas", type=float, help="Explicit threshold for the atlas")
    parser.add_argument("--threshold-specimen", type=float,
                        help="Explicit threshold for every specimen")
    parser.add_argument("--threshold-mode", choices=ThresholdPolicy.MODES, default="relative",
                        help="How specimen thresholds are derived (default: relative)")
    parser.add_argument("--threshold-fraction", type=float,
                        help="Shared fraction of estimated background/tissue landmarks; "
                             "inspect previews because those landmarks can represent mounting medium")
    parser.add_argument("--thresholds-only", action="store_true",
                        help="Profile the volumes, print the resolved thresholds, and exit "
                             "without extracting surfaces")
    parser.add_argument("--threshold-sensitivity", type=float, metavar="DELTA",
                        help="Re-measure each specimen with its threshold fraction perturbed "
                             "by +/-DELTA (e.g. 0.1) and report how far the result moves")

    parser.add_argument("--largest-component", action="store_true",
                        help="Keep only the largest connected surface component of each mesh "
                             "(recommended: floating debris corrupts signed distances)")
    parser.add_argument("--skip-mesh-checks", action="store_true",
                        help="Deprecated compatibility flag; signed-distance closure checks remain mandatory")

    parser.add_argument("--no-simplification", action="store_true",
                        help="Disable specimen mesh simplification")
    parser.add_argument("--simplification-threshold", type=int,
                        default=DEFAULT_SIMPLIFICATION_THRESHOLD,
                        help="Vertex count above which specimen meshes are simplified")

    parser.add_argument("-o", "--output-dir", default="./output", help="Output directory")
    parser.add_argument("--prefix", help="Filename prefix (default: derived from atlas name)")
    parser.add_argument("--save-per-vertex", action="store_true",
                        help="Also write a per-vertex CSV (one column per specimen)")
    parser.add_argument("--save-vtp", action="store_true",
                        help="Also write the atlas mesh as .vtp with distance point-arrays")
    parser.add_argument("--save-meshes", action="store_true", help="Save processed meshes as .ply")
    parser.add_argument("--histogram", action="store_true", help="Save a distance histogram PNG")

    parser.add_argument("--no-viz", action="store_true",
                        help="Skip the interactive VTK window (headless/batch mode)")
    parser.add_argument("--clip-percentile", type=float, default=95.0,
                        help="Initial percentile clamp on the colour range (0 disables)")

    parser.add_argument('--surface-mode', choices=('intensity', 'outer'), default=None,
                        help='Legacy intensity isosurface or independently segmented outer head surface; QC defaults to outer')
    parser.add_argument('--closing-voxels', type=int, default=0,
                        help='Optional 6-connected closing iterations for outer masks; default 0 (no dilation)')
    parser.add_argument('--mesh-error-mm', type=float,
                        help='Decimator absolute error control; default one quarter of smallest voxel size')
    parser.add_argument('--surface-sigma-vox', type=float, default=0.5,
                        help='Gaussian sigma of independent binary outer masks before contouring; default 0.5 voxel, no image smoothing')
    parser.add_argument('--preview-thresholds', type=float, nargs='+', metavar='T',
                        help='Write threshold previews/details and exit before meshing; e.g. 0.35 0.40 0.45 0.50')
    parser.add_argument('--threshold-map', help='JSON with atlas/default_specimen and optional specimen-name thresholds')
    parser.add_argument('--registration-qc', action='store_true',
                        help='Rank residual surface/intensity mismatch and save per-specimen checkerboards')
    parser.add_argument('--qc-stride', type=int, default=2,
                        help='Voxel stride for QC image metrics/PNGs; meshes stay full resolution (default 2)')
    parser.add_argument('--qc-samples', type=int, default=20000,
                        help='Deterministic uniform-area points per surface for symmetric QC distances')
    parser.add_argument('--qc-mask', help='Optional fixed ROI for intensity NCC only; never clips surfaces')
    parser.add_argument('--expected-specimens', type=int, help='Reject a selection with an unexpected specimen count')

    parser.add_argument("--test", action="store_true", help="Run with generated test data")
    return parser


def main() -> int:
    t_start = time.perf_counter()
    parser = build_parser(); args = parser.parse_args()
    if args.test:
        args.atlas, args.directory = create_dummy_data()
    if not args.atlas:
        parser.error('Atlas file is required (or use --test)')
    if bool(args.specimen) == bool(args.directory):
        parser.error('Supply one specimen OR --directory, not both')
    if args.threshold_fraction is not None and not (0 < args.threshold_fraction < 1):
        parser.error('--threshold-fraction must be between 0 and 1')
    if args.threshold_sensitivity is not None and not (0 < args.threshold_sensitivity < 1):
        parser.error('--threshold-sensitivity must be between 0 and 1')
    if args.closing_voxels < 0 or args.qc_stride < 1 or args.qc_samples < 100:
        parser.error('Closing must be >=0; QC stride >=1; QC samples >=100')
    if args.simplification_threshold < 4:
        parser.error('--simplification-threshold must be at least 4')
    if args.mesh_error_mm is not None and not (math.isfinite(args.mesh_error_mm) and args.mesh_error_mm > 0):
        parser.error('--mesh-error-mm must be finite and positive')
    if not math.isfinite(args.surface_sigma_vox) or args.surface_sigma_vox < 0:
        parser.error('--surface-sigma-vox must be finite and nonnegative')
    args.surface_mode = args.surface_mode or ('outer' if args.registration_qc else 'intensity')
    if args.registration_qc and args.surface_mode != 'outer':
        parser.error('--registration-qc requires --surface-mode outer')
    if args.qc_mask and not args.registration_qc:
        parser.error('--qc-mask is for --registration-qc intensity scoring only')
    if args.skip_mesh_checks:
        print('[info] Mesh closure checks remain mandatory for signed distances.')
    if not args.directory and args.pattern != '*.nii.gz':
        print('[info] -p/--pattern applies only with --directory. This is a SINGLE specimen run.')
    overrides = {}
    if args.threshold_map:
        with open(args.threshold_map) as stream:
            overrides = json.load(stream)
        if not isinstance(overrides, dict) or any(not isinstance(k, str) or isinstance(v, bool)
                or not isinstance(v, (int, float)) or not math.isfinite(v) for k, v in overrides.items()):
            parser.error('--threshold-map must be a JSON object of finite numeric thresholds')
    for value in (args.threshold_atlas, args.threshold_specimen):
        if value is not None and not math.isfinite(value):
            parser.error('Explicit thresholds must be finite')
    if args.preview_thresholds and any(not math.isfinite(x) for x in args.preview_thresholds):
        parser.error('Preview thresholds must be finite')
    paths = (collect_specimen_paths(args.directory, args.pattern, exclude=args.atlas)
             if args.directory else [args.specimen])
    paths = list(dict.fromkeys(os.path.abspath(x) for x in paths))
    if args.expected_specimens is not None and len(paths) != args.expected_specimens:
        parser.error(f'Expected {args.expected_specimens} specimens, selected {len(paths)}')
    for path in [args.atlas] + paths:
        if not os.path.isfile(path):
            parser.error('Missing image: ' + path)
    suspect = [os.path.basename(x) for x in paths
               if args.registration_qc and args.directory
               and re.search(r'(average|mask|atlas)', os.path.basename(x), flags=re.I)]
    if suspect:
        parser.error('Specimen selection includes likely averages/masks/atlases: ' + ', '.join(suspect) +
                     '. Use a specimen-specific pattern, e.g. Z_*_nl_3.mnc')
    headless = args.no_viz or args.preview_thresholds or (sys.platform.startswith('linux') and not os.environ.get('DISPLAY'))
    if headless:
        matplotlib.use('Agg')
    processor = MeshProcessor(
        simplification_threshold=float('inf') if args.no_simplification else args.simplification_threshold,
        largest_component=args.largest_component, surface_mode=args.surface_mode,
        closing_voxels=args.closing_voxels, mesh_error_mm=args.mesh_error_mm,
        surface_sigma_vox=args.surface_sigma_vox)
    policy = ThresholdPolicy(args.threshold_mode, args.threshold_atlas, args.threshold_specimen,
                             args.threshold_fraction, overrides=overrides)
    if args.preview_thresholds:
        return threshold_previews([args.atlas] + paths, args.preview_thresholds, processor,
                                  args.output_dir, stride=args.qc_stride)
    if args.thresholds_only:
        return report_thresholds_only(args.atlas, paths, policy, processor)
    print('='*72)
    print('MESH DISTANCES / REGISTRATION QC | version ' + TOOL_VERSION)
    print(f'Selected {len(paths)} specimen(s); surface mode={args.surface_mode}; threshold mode={args.threshold_mode}')
    print('Negative=atlas point inside specimen; positive=outside. Signs are not growth/shrinkage.')
    batch = BatchProcessor(processor, policy, args.registration_qc, args.qc_stride,
                           args.qc_samples, args.output_dir, args.qc_mask)
    try:
        atlas = batch.process_atlas(args.atlas)
    except Exception as exc:
        os.makedirs(args.output_dir, exist_ok=True)
        with open(os.path.join(args.output_dir, 'atlas_surface_error.json'), 'w') as stream:
            json.dump({'version': TOOL_VERSION, 'atlas': args.atlas, 'error': str(exc)}, stream, indent=2)
        print('[ATLAS EXTRACTION FAILED] ' + str(exc), file=sys.stderr)
        print('Use --preview-thresholds to choose the anatomical boundary before comparing specimens.', file=sys.stderr)
        return 2
    if args.save_meshes:
        BatchProcessor._write_ply(args.output_dir, strip_volume_ext(args.atlas), atlas.vertices, atlas.faces)
    results = batch.run_cohort(atlas, paths, args.threshold_sensitivity,
                               args.output_dir if args.save_meshes else None)
    prefix = args.prefix or f'{sanitize(strip_volume_ext(args.atlas))}_{len(paths)}spec'
    def fingerprint(path):
        st = os.stat(path)
        return {'path': os.path.realpath(path), 'bytes': st.st_size, 'mtime_ns': st.st_mtime_ns}
    meta = {'tool_version': TOOL_VERSION, 'command': ' '.join(sys.argv),
            'threshold_mode': args.threshold_mode, 'threshold_fraction': args.threshold_fraction,
            'atlas_threshold_fraction': policy.atlas_fraction, 'threshold_overrides': overrides,
            'explicit_atlas_threshold': args.threshold_atlas, 'explicit_specimen_threshold': args.threshold_specimen,
            'surface_mode': args.surface_mode, 'closing_voxels': args.closing_voxels,
            'surface_sigma_vox': args.surface_sigma_vox,
            'largest_component': args.largest_component or args.surface_mode == 'outer',
            'simplification_threshold': None if args.no_simplification else args.simplification_threshold,
            'mesh_error_mm': args.mesh_error_mm, 'registration_qc': args.registration_qc,
            'qc_stride': args.qc_stride, 'qc_samples': args.qc_samples, 'qc_mask': args.qc_mask,
            'pattern': args.pattern if args.directory else None, 'specimen_paths': paths,
            'inputs': [fingerprint(x) for x in [args.atlas] + paths],
            'registration_qc_failures': batch.qc_failures,
            'scope': 'Residual registered-space mismatch screening; not independent anatomical validation or biological growth.'}
    def save_all():
        return write_reports(results, args.output_dir, prefix, meta,
                             save_per_vertex=args.save_per_vertex, save_vtp=args.save_vtp)
    for path in save_all():
        print('  wrote ' + path)
    if results.mean_mm is None:
        print('No valid specimen surfaces; failures were recorded for review.', file=sys.stderr)
        return 2
    if args.histogram:
        plot_distance_histogram(results, os.path.join(args.output_dir, prefix+'_histogram.png'), show=not headless)
    print(f'Finished in {time.perf_counter()-t_start:.1f}s; {results.specimen_count}/{len(paths)} valid surfaces.')
    if not headless:
        title = 'Residual distance to ' + (results.specimen_names[0] if results.specimen_count == 1 else 'cohort (Left/Right: individuals)')
        Visualizer().visualize_results(results, title=title,
                                      clip_percentile=args.clip_percentile if args.clip_percentile > 0 else None,
                                      save_callback=save_all)
    return 2 if results.failures else 0


if __name__ == '__main__':
    sys.exit(main())
