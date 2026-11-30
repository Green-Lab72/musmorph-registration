#!/usr/bin/env python3
"""
Surface morphometry group statistics from registered volumes.

This is a fork-style companion to the signed-distance heatmap workflow.
It samples every registered specimen on the SAME age-matched WT atlas surface,
then writes:
  - per-specimen summary metrics
  - per-group mean/std maps
  - mutant-vs-WT per-vertex effect maps
  - Welch t-test p-values and Benjamini-Hochberg FDR q-values when n permits
  - VTK PolyData files for slide snapshots in ParaView / 3D Slicer

Recommended use:
  Keep E15.5 and E18.5 in separate runs, each with its own WT atlas.

Sign convention, default: --sign-convention outward
  value = -Open3D signed distance from atlas vertex to specimen surface
  positive = specimen surface is outward/expanded relative to WT atlas
  negative = specimen surface is inward/contracted relative to WT atlas

Raw Open3D convention is also available:
  --sign-convention open3d
  negative = atlas vertex lies inside specimen surface
  positive = atlas vertex lies outside specimen surface

Examples
--------
E15.5, individual specimens already resampled into E15.5 WT atlas space:
  python surface_morphometry_group_stats.py \
    --age E15.5 \
    --atlas /path/E15-5_WT_Atlas.nii.gz \
    --group 'WT=/path/E15_WT/*.nii.gz' \
    --group 'zfhx=/path/E15_zfhx/*.nii.gz' \
    --group 'eif3g=/path/E15_eif3g/*.nii.gz' \
    --reference-group WT \
    --out E15_5_surface_stats

E18.5:
  python surface_morphometry_group_stats.py \
    --age E18.5 \
    --atlas /path/E18_5_WT_Atlas.nii.gz \
    --group 'WT=/path/E18_WT/*.nii.gz' \
    --group 'eif3g=/path/E18_eif3g/*.nii.gz' \
    --reference-group WT \
    --out E18_5_surface_stats

Atlas-to-atlas descriptive run, no biological p-values:
  python surface_morphometry_group_stats.py \
    --age E15.5 \
    --atlas /path/E15-5_WT_Atlas.nii.gz \
    --group 'zfhx_atlas=/path/zfhx_atlas_in_E15_WT_space.nii.gz' \
    --out E15_5_atlas_to_atlas_descriptive
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
import re
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

try:
    import nibabel as nib
except Exception as exc:  # pragma: no cover
    nib = None
    _NIB_IMPORT_ERROR = exc
else:
    _NIB_IMPORT_ERROR = None

try:
    from skimage import measure
    from skimage.filters import threshold_otsu
except Exception as exc:  # pragma: no cover
    raise SystemExit("This script requires scikit-image: pip/conda install scikit-image") from exc

try:
    import open3d as o3d
except Exception as exc:  # pragma: no cover
    raise SystemExit("This script requires open3d: pip/conda install open3d") from exc

try:
    import fast_simplification
except Exception:  # pragma: no cover
    fast_simplification = None

try:
    from scipy import stats as scipy_stats
except Exception:  # pragma: no cover
    scipy_stats = None

try:
    import SimpleITK as sitk
except Exception:  # pragma: no cover
    sitk = None


DEFAULT_ATLAS_VERTICES = 400_000
DEFAULT_SPECIMEN_VERTICES = 400_000
DEFAULT_CHUNK_SIZE = 200_000


@dataclass
class VolumeRecord:
    age: str
    group: str
    path: Path


@dataclass
class MeshRecord:
    path: Path
    vertices: np.ndarray
    faces: np.ndarray
    affine: np.ndarray
    threshold: float
    mask_volume_mm3: float
    surface_area_mm2: float
    watertight: bool
    n_vertices_original: int
    n_vertices_final: int
    n_faces_final: int


@dataclass
class GroupResult:
    group: str
    paths: List[Path]
    distance_matrix: np.ndarray  # shape n_specimens x n_vertices
    specimen_summaries: List[Dict[str, object]]


def sanitize_label(label: str) -> str:
    label = label.strip()
    label = re.sub(r"[^A-Za-z0-9_.-]+", "_", label)
    return label.strip("_") or "group"


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def voxel_volume_from_affine(affine: np.ndarray) -> float:
    return float(abs(np.linalg.det(affine[:3, :3])))


def bh_fdr(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg FDR q-values. NaNs are ignored and returned as NaN."""
    p = np.asarray(p, dtype=np.float64)
    q = np.full_like(p, np.nan, dtype=np.float64)
    valid = np.isfinite(p)
    if not np.any(valid):
        return q
    pv = p[valid]
    m = len(pv)
    order = np.argsort(pv)
    ranked = pv[order]
    ranks = np.arange(1, m + 1, dtype=np.float64)
    q_ranked = ranked * m / ranks
    q_ranked = np.minimum.accumulate(q_ranked[::-1])[::-1]
    q_ranked = np.clip(q_ranked, 0.0, 1.0)
    q_valid = np.empty_like(q_ranked)
    q_valid[order] = q_ranked
    q[valid] = q_valid
    return q


def hedges_g(group: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Hedges g for group - reference, computed columnwise."""
    group = np.asarray(group, dtype=np.float64)
    ref = np.asarray(ref, dtype=np.float64)
    n1, n0 = group.shape[0], ref.shape[0]
    if n1 < 2 or n0 < 2:
        return np.full(group.shape[1], np.nan, dtype=np.float64)
    mean1 = np.nanmean(group, axis=0)
    mean0 = np.nanmean(ref, axis=0)
    var1 = np.nanvar(group, axis=0, ddof=1)
    var0 = np.nanvar(ref, axis=0, ddof=1)
    denom = n1 + n0 - 2
    pooled = np.sqrt(((n1 - 1) * var1 + (n0 - 1) * var0) / denom)
    with np.errstate(divide="ignore", invalid="ignore"):
        d = (mean1 - mean0) / pooled
    correction = 1.0 - (3.0 / (4.0 * (n1 + n0) - 9.0)) if (n1 + n0) > 2 else 1.0
    return d * correction


def welch_ttest(group: np.ndarray, ref: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Columnwise Welch t-test for group vs reference."""
    if scipy_stats is None:
        warnings.warn("scipy is not available; skipping Welch t-tests.")
        n_vertices = group.shape[1]
        return np.full(n_vertices, np.nan), np.full(n_vertices, np.nan)
    if group.shape[0] < 2 or ref.shape[0] < 2:
        n_vertices = group.shape[1]
        return np.full(n_vertices, np.nan), np.full(n_vertices, np.nan)
    t_stat, p_val = scipy_stats.ttest_ind(
        group,
        ref,
        axis=0,
        equal_var=False,
        nan_policy="omit",
    )
    return np.asarray(t_stat, dtype=np.float64), np.asarray(p_val, dtype=np.float64)


def permutation_pvalues(
    group: np.ndarray,
    ref: np.ndarray,
    n_permutations: int,
    seed: int,
) -> np.ndarray:
    """
    Two-sided label-permutation p-values for mean difference.
    Useful for small n, but can be expensive for many vertices.
    """
    if n_permutations <= 0 or group.shape[0] < 1 or ref.shape[0] < 1:
        return np.full(group.shape[1], np.nan)

    rng = np.random.default_rng(seed)
    x = np.vstack([group, ref]).astype(np.float32, copy=False)
    n_group = group.shape[0]
    obs = np.abs(np.nanmean(group, axis=0) - np.nanmean(ref, axis=0))
    counts = np.ones(group.shape[1], dtype=np.int32)  # add-one smoothing

    for _ in range(n_permutations):
        idx = rng.permutation(x.shape[0])
        g_idx = idx[:n_group]
        r_idx = idx[n_group:]
        diff = np.abs(np.nanmean(x[g_idx, :], axis=0) - np.nanmean(x[r_idx, :], axis=0))
        counts += diff >= obs

    return counts.astype(np.float64) / float(n_permutations + 1)


def scalar_pvalue(group_values: Sequence[float], ref_values: Sequence[float], permutations: int, seed: int) -> Tuple[float, float, float]:
    """Return Welch p, permutation p, and Hedges g for one scalar metric."""
    g = np.asarray(group_values, dtype=np.float64)
    r = np.asarray(ref_values, dtype=np.float64)
    g = g[np.isfinite(g)]
    r = r[np.isfinite(r)]
    if len(g) < 2 or len(r) < 2:
        return math.nan, math.nan, math.nan

    if scipy_stats is not None:
        p_welch = float(scipy_stats.ttest_ind(g, r, equal_var=False).pvalue)
    else:
        p_welch = math.nan

    # Hedges g for group - reference
    pooled = math.sqrt(((len(g) - 1) * np.var(g, ddof=1) + (len(r) - 1) * np.var(r, ddof=1)) / (len(g) + len(r) - 2))
    h = ((np.mean(g) - np.mean(r)) / pooled) if pooled > 0 else math.nan
    if math.isfinite(h):
        h *= 1.0 - (3.0 / (4.0 * (len(g) + len(r)) - 9.0))

    p_perm = math.nan
    if permutations > 0:
        rng = np.random.default_rng(seed)
        x = np.concatenate([g, r])
        n_g = len(g)
        obs = abs(np.mean(g) - np.mean(r))
        count = 1
        for _ in range(permutations):
            idx = rng.permutation(len(x))
            diff = abs(np.mean(x[idx[:n_g]]) - np.mean(x[idx[n_g:]]))
            count += diff >= obs
        p_perm = count / float(permutations + 1)

    return p_welch, p_perm, h


class ImageLoader:
    def __init__(self, threshold: Optional[float] = None):
        self.threshold = threshold

    def load(self, path: Path) -> Tuple[np.ndarray, np.ndarray]:
        """Return data in x,y,z index order and affine mapping index->world."""
        if nib is not None:
            try:
                img = nib.load(str(path))
                img = nib.as_closest_canonical(img)
                data = img.get_fdata(dtype=np.float32)
                affine = np.asarray(img.affine, dtype=np.float64)
                return data, affine
            except Exception as nib_exc:
                nib_error = nib_exc
        else:
            nib_error = _NIB_IMPORT_ERROR

        if sitk is not None:
            try:
                img = sitk.ReadImage(str(path))
                arr_zyx = sitk.GetArrayFromImage(img).astype(np.float32)
                data = np.transpose(arr_zyx, (2, 1, 0))  # x,y,z
                spacing = np.asarray(img.GetSpacing(), dtype=np.float64)
                origin = np.asarray(img.GetOrigin(), dtype=np.float64)
                direction = np.asarray(img.GetDirection(), dtype=np.float64).reshape(3, 3)
                affine = np.eye(4, dtype=np.float64)
                affine[:3, :3] = direction @ np.diag(spacing)
                affine[:3, 3] = origin
                return data, affine
            except Exception as sitk_exc:
                raise RuntimeError(
                    f"Could not load {path} with nibabel or SimpleITK. "
                    f"nibabel error={nib_error!r}; SimpleITK error={sitk_exc!r}"
                ) from sitk_exc

        raise RuntimeError(
            f"Could not load {path}. nibabel failed ({nib_error!r}) and SimpleITK is not installed. "
            "For MINC files, convert to NIfTI or install SimpleITK."
        )

    def threshold_for(self, data: np.ndarray, explicit_threshold: Optional[float] = None) -> float:
        if explicit_threshold is not None:
            return float(explicit_threshold)
        if self.threshold is not None:
            return float(self.threshold)
        positive = np.asarray(data[data > 0], dtype=np.float32)
        if positive.size == 0:
            return 0.0
        return float(threshold_otsu(positive))


class MeshProcessor:
    def __init__(self, loader: ImageLoader):
        self.loader = loader

    def volume_to_mesh(
        self,
        path: Path,
        threshold: Optional[float],
        simplify_to_vertices: Optional[int],
        label: str,
    ) -> MeshRecord:
        print(f"\n[{label}] Loading {path.name}")
        data, affine = self.loader.load(path)
        thr = self.loader.threshold_for(data, threshold)
        print(f"  shape={data.shape}, range=[{float(np.nanmin(data)):.4g}, {float(np.nanmax(data)):.4g}], threshold={thr:.4g}")

        if not np.isfinite(thr):
            raise ValueError(f"Threshold for {path} is not finite: {thr}")
        if float(np.nanmax(data)) < thr:
            raise ValueError(f"Threshold {thr} is above data max for {path}")

        verts_ijk, faces, _, _ = measure.marching_cubes(data, level=thr, spacing=(1.0, 1.0, 1.0))
        verts_h = np.c_[verts_ijk, np.ones(len(verts_ijk), dtype=np.float64)]
        verts = (affine @ verts_h.T).T[:, :3].astype(np.float64, copy=False)
        faces = faces.astype(np.int32, copy=False)
        n_orig = len(verts)
        print(f"  mesh={len(verts):,} vertices, {len(faces):,} faces")

        mask_volume = float(np.count_nonzero(data > thr) * voxel_volume_from_affine(affine))

        if simplify_to_vertices is not None and len(verts) > simplify_to_vertices:
            if fast_simplification is None:
                warnings.warn("fast_simplification not installed; leaving mesh unsimplified.")
            else:
                factor = max(min(1.0 - (simplify_to_vertices / len(verts)), 1.0), 0.0)
                print(f"  simplifying to about {simplify_to_vertices:,} vertices (factor={factor:.4f})")
                verts, faces = fast_simplification.simplify(verts, faces, factor)
                verts = np.asarray(verts, dtype=np.float64)
                faces = np.asarray(faces, dtype=np.int32)
                print(f"  simplified={len(verts):,} vertices, {len(faces):,} faces")

        surface_area, watertight = open3d_surface_area_and_watertight(verts, faces)

        return MeshRecord(
            path=path,
            vertices=verts,
            faces=faces,
            affine=affine,
            threshold=thr,
            mask_volume_mm3=mask_volume,
            surface_area_mm2=surface_area,
            watertight=watertight,
            n_vertices_original=n_orig,
            n_vertices_final=len(verts),
            n_faces_final=len(faces),
        )


def open3d_mesh(vertices: np.ndarray, faces: np.ndarray) -> "o3d.geometry.TriangleMesh":
    mesh = o3d.geometry.TriangleMesh()
    mesh.vertices = o3d.utility.Vector3dVector(np.asarray(vertices, dtype=np.float64))
    mesh.triangles = o3d.utility.Vector3iVector(np.asarray(faces, dtype=np.int32))
    mesh.remove_duplicated_vertices()
    mesh.remove_duplicated_triangles()
    mesh.remove_degenerate_triangles()
    mesh.remove_non_manifold_edges()
    mesh.compute_vertex_normals()
    try:
        mesh.orient_triangles()
    except Exception:
        pass
    return mesh


def open3d_surface_area_and_watertight(vertices: np.ndarray, faces: np.ndarray) -> Tuple[float, bool]:
    try:
        mesh = open3d_mesh(vertices, faces)
        area = float(mesh.get_surface_area())
        watertight = bool(mesh.is_watertight())
        return area, watertight
    except Exception:
        return math.nan, False


def signed_distance_to_specimen(
    atlas_vertices: np.ndarray,
    specimen_vertices: np.ndarray,
    specimen_faces: np.ndarray,
    chunk_size: int,
    sign_convention: str,
) -> np.ndarray:
    """Return signed distances at atlas vertices."""
    mesh = open3d_mesh(specimen_vertices, specimen_faces)
    mesh_t = o3d.t.geometry.TriangleMesh.from_legacy(mesh)
    scene = o3d.t.geometry.RaycastingScene()
    _ = scene.add_triangles(mesh_t)

    out = np.empty(len(atlas_vertices), dtype=np.float32)
    for start in range(0, len(atlas_vertices), chunk_size):
        stop = min(start + chunk_size, len(atlas_vertices))
        pts = o3d.core.Tensor(np.asarray(atlas_vertices[start:stop], dtype=np.float32))
        raw = scene.compute_signed_distance(pts).numpy().astype(np.float32, copy=False)
        if sign_convention == "outward":
            raw = -raw
        out[start:stop] = raw
    return out


def write_vtk_polydata(path: Path, vertices: np.ndarray, faces: np.ndarray, point_arrays: Mapping[str, np.ndarray]) -> None:
    try:
        import vtk
        from vtk.util import numpy_support
    except Exception as exc:
        warnings.warn(f"VTK is not available; could not write {path}: {exc}")
        return

    points = vtk.vtkPoints()
    points.SetData(numpy_support.numpy_to_vtk(np.asarray(vertices, dtype=np.float64), deep=True))

    cells = vtk.vtkCellArray()
    for tri_vals in np.asarray(faces, dtype=np.int64):
        tri = vtk.vtkTriangle()
        tri.GetPointIds().SetId(0, int(tri_vals[0]))
        tri.GetPointIds().SetId(1, int(tri_vals[1]))
        tri.GetPointIds().SetId(2, int(tri_vals[2]))
        cells.InsertNextCell(tri)

    poly = vtk.vtkPolyData()
    poly.SetPoints(points)
    poly.SetPolys(cells)

    for name, arr in point_arrays.items():
        arr = np.asarray(arr)
        if arr.shape[0] != vertices.shape[0]:
            warnings.warn(f"Skipping VTK array {name}: expected {vertices.shape[0]} values, got {arr.shape[0]}")
            continue
        vtk_arr = numpy_support.numpy_to_vtk(arr.astype(np.float64), deep=True)
        vtk_arr.SetName(str(name))
        poly.GetPointData().AddArray(vtk_arr)

    writer = vtk.vtkPolyDataWriter()
    writer.SetFileName(str(path))
    writer.SetInputData(poly)
    writer.Write()


def write_csv(path: Path, rows: Sequence[Mapping[str, object]], fieldnames: Optional[Sequence[str]] = None) -> None:
    if fieldnames is None:
        seen: List[str] = []
        for row in rows:
            for key in row.keys():
                if key not in seen:
                    seen.append(key)
        fieldnames = seen
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(fieldnames))
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def parse_group_specs(group_specs: Sequence[str], default_pattern: str) -> Dict[str, List[Path]]:
    groups: Dict[str, List[Path]] = {}
    for spec in group_specs:
        if "=" in spec:
            label, expr = spec.split("=", 1)
        elif ":" in spec:
            label, expr = spec.split(":", 1)
        else:
            raise ValueError(f"Group spec must look like LABEL=/path/*.nii.gz; got {spec!r}")
        label = sanitize_label(label)
        paths: List[Path] = []
        for part in expr.split(","):
            part = part.strip()
            if not part:
                continue
            p = Path(part).expanduser()
            if p.is_dir():
                matches = sorted(Path(x) for x in glob.glob(str(p / default_pattern)))
            else:
                matches = sorted(Path(x) for x in glob.glob(str(p)))
                if not matches and p.exists():
                    matches = [p]
            paths.extend(matches)
        # de-duplicate while preserving order
        unique: List[Path] = []
        seen = set()
        for p in paths:
            rp = p.resolve()
            if rp not in seen:
                seen.add(rp)
                unique.append(p)
        if not unique:
            warnings.warn(f"No files found for group {label}: {expr}")
        groups.setdefault(label, []).extend(unique)
    return groups


def read_manifest(path: Path, age_filter: Optional[str]) -> Dict[str, List[Path]]:
    groups: Dict[str, List[Path]] = {}
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        required = {"group", "path"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Manifest is missing required columns: {sorted(missing)}")
        for row in reader:
            age = row.get("age", "").strip()
            if age_filter and age and age != age_filter:
                continue
            label = sanitize_label(row["group"])
            p = Path(row["path"]).expanduser()
            groups.setdefault(label, []).append(p)
    return groups


def summarize_distances(values: np.ndarray) -> Dict[str, float]:
    values = np.asarray(values, dtype=np.float64)
    return {
        "distance_mean_mm": float(np.nanmean(values)),
        "distance_median_mm": float(np.nanmedian(values)),
        "distance_std_mm": float(np.nanstd(values, ddof=1)) if len(values) > 1 else 0.0,
        "distance_rms_mm": float(np.sqrt(np.nanmean(values ** 2))),
        "distance_abs_mean_mm": float(np.nanmean(np.abs(values))),
        "distance_p05_mm": float(np.nanpercentile(values, 5)),
        "distance_p25_mm": float(np.nanpercentile(values, 25)),
        "distance_p75_mm": float(np.nanpercentile(values, 75)),
        "distance_p95_mm": float(np.nanpercentile(values, 95)),
        "distance_min_mm": float(np.nanmin(values)),
        "distance_max_mm": float(np.nanmax(values)),
        "fraction_outward_positive": float(np.nanmean(values > 0)),
        "fraction_inward_negative": float(np.nanmean(values < 0)),
    }


def process_group(
    group: str,
    paths: Sequence[Path],
    atlas_mesh: MeshRecord,
    mesh_processor: MeshProcessor,
    threshold_specimen: Optional[float],
    specimen_simplify_to: Optional[int],
    chunk_size: int,
    sign_convention: str,
    out_dir: Path,
    use_cache: bool,
) -> GroupResult:
    rows: List[Dict[str, object]] = []
    distance_rows: List[np.ndarray] = []
    cache_dir = out_dir / "cache" / group
    ensure_dir(cache_dir)

    for idx, path in enumerate(paths, start=1):
        path = Path(path)
        print(f"\n=== Group {group}: {idx}/{len(paths)} ===")
        cache_key = sanitize_label(path.name) + f".{sign_convention}.npy"
        cache_path = cache_dir / cache_key
        meta_path = cache_dir / (cache_key + ".json")

        mesh = mesh_processor.volume_to_mesh(
            path=path,
            threshold=threshold_specimen,
            simplify_to_vertices=specimen_simplify_to,
            label=f"{group} specimen",
        )

        if use_cache and cache_path.exists():
            distances = np.load(cache_path)
            if len(distances) != len(atlas_mesh.vertices):
                warnings.warn(f"Ignoring stale cache for {path.name}: vertex count differs.")
                distances = signed_distance_to_specimen(
                    atlas_mesh.vertices, mesh.vertices, mesh.faces, chunk_size, sign_convention
                )
                np.save(cache_path, distances)
            else:
                print(f"  loaded cached distances: {cache_path}")
        else:
            print(f"  computing signed distances on {len(atlas_mesh.vertices):,} atlas vertices")
            distances = signed_distance_to_specimen(
                atlas_mesh.vertices, mesh.vertices, mesh.faces, chunk_size, sign_convention
            )
            if use_cache:
                np.save(cache_path, distances)

        summary = {
            "group": group,
            "path": str(path),
            "file": path.name,
            "threshold": mesh.threshold,
            "mask_volume_mm3": mesh.mask_volume_mm3,
            "surface_area_mm2": mesh.surface_area_mm2,
            "mesh_watertight": mesh.watertight,
            "n_vertices_original": mesh.n_vertices_original,
            "n_vertices_final": mesh.n_vertices_final,
            "n_faces_final": mesh.n_faces_final,
        }
        summary.update(summarize_distances(distances))
        rows.append(summary)
        distance_rows.append(distances.astype(np.float32, copy=False))

        if use_cache:
            with open(meta_path, "w") as f:
                json.dump(summary, f, indent=2)

    if distance_rows:
        matrix = np.vstack(distance_rows)
    else:
        matrix = np.empty((0, len(atlas_mesh.vertices)), dtype=np.float32)

    np.savez_compressed(
        out_dir / f"distances_{group}.npz",
        distances=matrix,
        paths=np.asarray([str(p) for p in paths]),
        group=np.asarray([group]),
        sign_convention=np.asarray([sign_convention]),
    )
    return GroupResult(group=group, paths=list(paths), distance_matrix=matrix, specimen_summaries=rows)


def write_group_map(out_dir: Path, age: str, atlas_mesh: MeshRecord, result: GroupResult) -> Dict[str, object]:
    group = result.group
    mat = result.distance_matrix
    n = mat.shape[0]
    if n == 0:
        return {"age": age, "group": group, "n": 0}
    mean = np.nanmean(mat, axis=0)
    std = np.nanstd(mat, axis=0, ddof=1) if n > 1 else np.zeros(mat.shape[1], dtype=np.float32)
    pos_fraction = np.nanmean(mat > 0, axis=0)
    vtk_path = out_dir / f"group_mean_{sanitize_label(age)}_{group}.vtk"
    write_vtk_polydata(
        vtk_path,
        atlas_mesh.vertices,
        atlas_mesh.faces,
        {
            "mean_outward_mm": mean,
            "std_mm": std,
            "positive_fraction": pos_fraction,
            "n_specimens": np.full(mat.shape[1], n, dtype=np.float32),
        },
    )
    return {
        "age": age,
        "group": group,
        "n": n,
        "mean_distance_mm": float(np.nanmean(mean)),
        "mean_abs_distance_mm": float(np.nanmean(np.abs(mean))),
        "mean_vertex_std_mm": float(np.nanmean(std)),
        "fraction_vertices_group_mean_positive": float(np.nanmean(mean > 0)),
        "vtk_file": str(vtk_path),
    }


def compare_to_reference(
    out_dir: Path,
    age: str,
    atlas_mesh: MeshRecord,
    ref: GroupResult,
    cmp: GroupResult,
    q_threshold: float,
    vertex_permutations: int,
    seed: int,
) -> Tuple[Dict[str, object], List[Dict[str, object]]]:
    ref_mat = ref.distance_matrix.astype(np.float64, copy=False)
    cmp_mat = cmp.distance_matrix.astype(np.float64, copy=False)
    group = cmp.group
    ref_group = ref.group

    mean_ref = np.nanmean(ref_mat, axis=0) if ref_mat.shape[0] else np.full(atlas_mesh.vertices.shape[0], np.nan)
    mean_cmp = np.nanmean(cmp_mat, axis=0) if cmp_mat.shape[0] else np.full(atlas_mesh.vertices.shape[0], np.nan)
    diff = mean_cmp - mean_ref

    t_stat, p_welch = welch_ttest(cmp_mat, ref_mat)
    p_for_q = p_welch
    p_perm = np.full_like(diff, np.nan, dtype=np.float64)
    if vertex_permutations > 0 and cmp_mat.shape[0] >= 2 and ref_mat.shape[0] >= 2:
        print(f"  running {vertex_permutations} label permutations for {group} vs {ref_group}")
        p_perm = permutation_pvalues(cmp_mat, ref_mat, vertex_permutations, seed)
        p_for_q = p_perm

    q = bh_fdr(p_for_q)
    effect_g = hedges_g(cmp_mat, ref_mat)
    significant = np.isfinite(q) & (q <= q_threshold)
    sig_diff = np.where(significant, diff, 0.0)
    signed_neglog10q = np.sign(diff) * -np.log10(np.clip(q, 1e-300, 1.0))
    signed_neglog10q[~np.isfinite(signed_neglog10q)] = 0.0

    base = f"comparison_{sanitize_label(age)}_{group}_vs_{ref_group}"
    csv_path = out_dir / f"{base}_per_vertex.csv"
    vtk_path = out_dir / f"{base}.vtk"

    write_vtk_polydata(
        vtk_path,
        atlas_mesh.vertices,
        atlas_mesh.faces,
        {
            "mean_reference_mm": mean_ref,
            "mean_group_mm": mean_cmp,
            "difference_group_minus_reference_mm": diff,
            "welch_t": t_stat,
            "p_value": p_for_q,
            "q_value": q,
            "hedges_g": effect_g,
            "significant_difference_mm": sig_diff,
            "signed_neglog10_q": signed_neglog10q,
        },
    )

    # Per-vertex CSV can be large. It is useful for auditing and downstream regional annotation.
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "vertex_id", "x", "y", "z", "mean_reference_mm", "mean_group_mm",
            "difference_group_minus_reference_mm", "welch_t", "p_welch", "p_permutation",
            "q_value", "hedges_g", "significant_q"
        ])
        for i, (xyz, mr, mg, d, t, pw, pp, qq, hg, sig) in enumerate(zip(
            atlas_mesh.vertices, mean_ref, mean_cmp, diff, t_stat, p_welch, p_perm, q, effect_g, significant
        )):
            writer.writerow([i, xyz[0], xyz[1], xyz[2], mr, mg, d, t, pw, pp, qq, hg, int(sig)])

    summary = {
        "age": age,
        "comparison": f"{group}_vs_{ref_group}",
        "group": group,
        "reference_group": ref_group,
        "n_group": cmp_mat.shape[0],
        "n_reference": ref_mat.shape[0],
        "mean_difference_mm": float(np.nanmean(diff)),
        "mean_abs_difference_mm": float(np.nanmean(np.abs(diff))),
        "max_positive_difference_mm": float(np.nanmax(diff)),
        "max_negative_difference_mm": float(np.nanmin(diff)),
        "q_threshold": q_threshold,
        "n_significant_vertices": int(np.sum(significant)),
        "pct_significant_vertices": float(100.0 * np.sum(significant) / len(diff)),
        "mean_difference_sig_vertices_mm": float(np.nanmean(diff[significant])) if np.any(significant) else math.nan,
        "mean_abs_difference_sig_vertices_mm": float(np.nanmean(np.abs(diff[significant]))) if np.any(significant) else math.nan,
        "p_source_for_q": "permutation" if vertex_permutations > 0 else "welch",
        "per_vertex_csv": str(csv_path),
        "vtk_file": str(vtk_path),
    }

    scalar_rows = scalar_metric_tests(ref, cmp, age, vertex_permutations, seed)
    return summary, scalar_rows


def scalar_metric_tests(ref: GroupResult, cmp: GroupResult, age: str, permutations: int, seed: int) -> List[Dict[str, object]]:
    metrics = [
        "mask_volume_mm3",
        "surface_area_mm2",
        "distance_mean_mm",
        "distance_median_mm",
        "distance_rms_mm",
        "distance_abs_mean_mm",
        "distance_p05_mm",
        "distance_p95_mm",
        "fraction_outward_positive",
        "fraction_inward_negative",
    ]
    rows: List[Dict[str, object]] = []
    for metric in metrics:
        ref_vals = [float(r[metric]) for r in ref.specimen_summaries if metric in r and is_number(r[metric])]
        cmp_vals = [float(r[metric]) for r in cmp.specimen_summaries if metric in r and is_number(r[metric])]
        p_welch, p_perm, h = scalar_pvalue(cmp_vals, ref_vals, permutations, seed)
        rows.append({
            "age": age,
            "comparison": f"{cmp.group}_vs_{ref.group}",
            "metric": metric,
            "n_group": len(cmp_vals),
            "n_reference": len(ref_vals),
            "group_mean": float(np.nanmean(cmp_vals)) if cmp_vals else math.nan,
            "reference_mean": float(np.nanmean(ref_vals)) if ref_vals else math.nan,
            "difference_group_minus_reference": (float(np.nanmean(cmp_vals) - np.nanmean(ref_vals)) if cmp_vals and ref_vals else math.nan),
            "hedges_g": h,
            "p_welch": p_welch,
            "p_permutation": p_perm,
        })
    return rows


def is_number(x: object) -> bool:
    try:
        return math.isfinite(float(x))
    except Exception:
        return False


def save_run_metadata(path: Path, args: argparse.Namespace, atlas_mesh: MeshRecord, groups: Mapping[str, Sequence[Path]]) -> None:
    metadata = {
        "age": args.age,
        "atlas": str(args.atlas),
        "atlas_threshold": atlas_mesh.threshold,
        "atlas_vertices_original": atlas_mesh.n_vertices_original,
        "atlas_vertices_final": atlas_mesh.n_vertices_final,
        "atlas_faces_final": atlas_mesh.n_faces_final,
        "atlas_mask_volume_mm3": atlas_mesh.mask_volume_mm3,
        "atlas_surface_area_mm2": atlas_mesh.surface_area_mm2,
        "atlas_mesh_watertight": atlas_mesh.watertight,
        "sign_convention": args.sign_convention,
        "sign_convention_note": (
            "outward: positive=specimen surface outward/expanded relative to atlas; "
            "negative=specimen surface inward/contracted relative to atlas"
            if args.sign_convention == "outward" else
            "open3d raw: negative=atlas vertex inside specimen; positive=atlas vertex outside specimen"
        ),
        "reference_group": args.reference_group,
        "q_threshold": args.q,
        "vertex_permutations": args.vertex_permutations,
        "groups": {g: [str(p) for p in paths] for g, paths in groups.items()},
        "command": " ".join(sys.argv),
    }
    with open(path, "w") as f:
        json.dump(metadata, f, indent=2)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Age-stratified surface morphometry and group statistics from registered volumes.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--age", required=True, help="Age label for this run, e.g. E15.5 or E18.5. Run ages separately.")
    parser.add_argument("--atlas", required=True, type=Path, help="Age-matched WT reference atlas volume in the same space as specimens.")
    parser.add_argument("--group", action="append", default=[], help="Group spec: LABEL=/path/*.nii.gz or LABEL=/path/to/directory. Repeat as needed.")
    parser.add_argument("--manifest", type=Path, help="Optional CSV with columns: age,group,path. --group and --manifest can be combined.")
    parser.add_argument("--reference-group", default="WT", help="Control/reference group for stats. Default: WT.")
    parser.add_argument("--compare", action="append", default=[], help="Specific group label(s) to compare to reference. Default: all non-reference groups.")
    parser.add_argument("--out", type=Path, default=Path("surface_morphometry_stats"), help="Output directory.")
    parser.add_argument("--pattern", default="*.nii*", help="Default glob for directory group specs. Use '*.mnc' for MINC.")
    parser.add_argument("--threshold-atlas", type=float, help="Explicit atlas surface threshold. Default: Otsu on positive voxels.")
    parser.add_argument("--threshold-specimen", type=float, help="Explicit specimen surface threshold. Default: Otsu on positive voxels.")
    parser.add_argument("--atlas-simplification-threshold", type=int, default=DEFAULT_ATLAS_VERTICES, help="Simplify atlas sampling mesh to this many vertices. Use 0 to disable.")
    parser.add_argument("--specimen-simplification-threshold", type=int, default=DEFAULT_SPECIMEN_VERTICES, help="Simplify specimen meshes to this many vertices. Use 0 to disable.")
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE, help="Atlas vertices per Open3D signed-distance chunk.")
    parser.add_argument("--sign-convention", choices=["outward", "open3d"], default="outward", help="Default outward makes positive=expansion and negative=contraction.")
    parser.add_argument("--q", type=float, default=0.05, help="FDR q-value threshold.")
    parser.add_argument("--vertex-permutations", type=int, default=0, help="Optional per-vertex label permutations. Expensive; default 0 uses Welch p-values.")
    parser.add_argument("--scalar-permutations", type=int, default=10000, help="Permutation count for scalar/global metrics.")
    parser.add_argument("--seed", type=int, default=12345, help="Random seed for permutations.")
    parser.add_argument("--no-cache", action="store_true", help="Do not save/reuse per-specimen distance .npy files.")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    out_dir = args.out
    ensure_dir(out_dir)

    groups: Dict[str, List[Path]] = {}
    if args.manifest:
        for label, paths in read_manifest(args.manifest, args.age).items():
            groups.setdefault(label, []).extend(paths)
    if args.group:
        for label, paths in parse_group_specs(args.group, args.pattern).items():
            groups.setdefault(label, []).extend(paths)

    groups = {sanitize_label(k): v for k, v in groups.items() if v}
    if not groups:
        raise SystemExit("No input specimens/atlases were found. Provide --group or --manifest.")

    print("=" * 80)
    print("SURFACE MORPHOMETRY GROUP STATS")
    print("=" * 80)
    print(f"Age: {args.age}")
    print(f"Atlas: {args.atlas}")
    print(f"Sign convention: {args.sign_convention}")
    if args.sign_convention == "outward":
        print("  positive = outward expansion relative to atlas; negative = inward contraction")
    else:
        print("  raw Open3D sign: negative = inside specimen; positive = outside specimen")
    print("Groups:")
    for label, paths in groups.items():
        print(f"  {label}: {len(paths)} file(s)")

    atlas_simplify = None if args.atlas_simplification_threshold == 0 else args.atlas_simplification_threshold
    specimen_simplify = None if args.specimen_simplification_threshold == 0 else args.specimen_simplification_threshold

    loader = ImageLoader()
    mesh_processor = MeshProcessor(loader)

    atlas_mesh = mesh_processor.volume_to_mesh(
        path=args.atlas,
        threshold=args.threshold_atlas,
        simplify_to_vertices=atlas_simplify,
        label="WT atlas",
    )
    save_run_metadata(out_dir / "run_metadata.json", args, atlas_mesh, groups)

    all_specimen_rows: List[Dict[str, object]] = []
    group_results: Dict[str, GroupResult] = {}
    group_summaries: List[Dict[str, object]] = []

    for group, paths in groups.items():
        result = process_group(
            group=group,
            paths=paths,
            atlas_mesh=atlas_mesh,
            mesh_processor=mesh_processor,
            threshold_specimen=args.threshold_specimen,
            specimen_simplify_to=specimen_simplify,
            chunk_size=args.chunk_size,
            sign_convention=args.sign_convention,
            out_dir=out_dir,
            use_cache=not args.no_cache,
        )
        group_results[group] = result
        all_specimen_rows.extend(result.specimen_summaries)
        group_summaries.append(write_group_map(out_dir, args.age, atlas_mesh, result))

    write_csv(out_dir / "specimen_summary.csv", all_specimen_rows)
    write_csv(out_dir / "group_summary.csv", group_summaries)

    comparison_summaries: List[Dict[str, object]] = []
    scalar_rows: List[Dict[str, object]] = []

    ref_label = sanitize_label(args.reference_group)
    if ref_label in group_results:
        compare_labels = [sanitize_label(x) for x in args.compare] if args.compare else [g for g in group_results if g != ref_label]
        for label in compare_labels:
            if label not in group_results:
                warnings.warn(f"Requested comparison group not found: {label}")
                continue
            print(f"\n=== Comparing {label} vs {ref_label} ===")
            summary, scalars = compare_to_reference(
                out_dir=out_dir,
                age=args.age,
                atlas_mesh=atlas_mesh,
                ref=group_results[ref_label],
                cmp=group_results[label],
                q_threshold=args.q,
                vertex_permutations=args.vertex_permutations,
                seed=args.seed,
            )
            comparison_summaries.append(summary)
            # Scalar permutations are usually cheap; recompute with scalar permutation count if requested.
            if args.scalar_permutations != args.vertex_permutations:
                scalars = scalar_metric_tests(group_results[ref_label], group_results[label], args.age, args.scalar_permutations, args.seed)
            scalar_rows.extend(scalars)
    else:
        print(f"\nReference group {ref_label!r} was not found. Wrote descriptive group maps only.")

    if comparison_summaries:
        write_csv(out_dir / "comparison_summary.csv", comparison_summaries)
    if scalar_rows:
        write_csv(out_dir / "scalar_metric_tests.csv", scalar_rows)

    print("\n" + "=" * 80)
    print("Done.")
    print(f"Output directory: {out_dir.resolve()}")
    print("Key outputs:")
    print("  run_metadata.json")
    print("  specimen_summary.csv")
    print("  group_summary.csv")
    if comparison_summaries:
        print("  comparison_summary.csv")
        print("  scalar_metric_tests.csv")
        print("  comparison_*.vtk files for surface heatmaps")
    else:
        print("  group_mean_*.vtk files for descriptive heatmaps")
    print("=" * 80)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
