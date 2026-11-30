#!/usr/bin/env python3
"""Numerical/CLI regression tests, stdlib unittest plus tool dependencies."""
import csv
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('mesh_qc_under_test', HERE/'enhanced_mesh_dist_tool.py')
m = importlib.util.module_from_spec(spec); sys.modules[spec.name] = m; spec.loader.exec_module(m)


def phantom():
    i, j, k = np.indices((64, 64, 64), dtype=np.float32)
    x, y, z = i-31.5, j-31.5, k-31.5
    head = (x/16)**2+(y/19)**2+(z/20)**2 < 1
    medium = (x*x+y*y < 27**2) & (np.abs(z) < 26)
    volume = np.zeros(head.shape, np.float32)
    volume[medium] = .30
    texture = .055*np.sin(.45*x)+.045*np.cos(.31*y)+.035*np.sin(.36*z)
    volume[head] = .67+texture[head]
    return volume, head


class GeometryTests(unittest.TestCase):
    def test_outer_threshold_excludes_container_and_keeps_head(self):
        image, truth = phantom()
        cylinder, _ = m.MeshProcessor.foreground_mask(image, .25)
        head, _ = m.MeshProcessor.foreground_mask(image, .4)
        self.assertGreater(cylinder.sum(), head.sum()*2)
        np.testing.assert_array_equal(head, truth)

    def test_signed_distance_and_affine_in_mm(self):
        image, _ = phantom()
        affine = np.diag([.10, .12, .15, 1.]); affine[:3, 3] = [12, -8, 3]
        proc = m.MeshProcessor(surface_mode='outer')
        v, f, _ = proc.prepare_mesh(image, .4, affine, simplify=False)
        scene, qc = proc.build_specimen_scene(v, f)
        points = nib.affines.apply_affine(affine, [[31.5,31.5,31.5],[60,31.5,31.5]])
        d = proc.query_signed_distances(scene, points)
        self.assertTrue(qc['closed']); self.assertLess(d[0], -1.4)
        self.assertGreater(d[1], 1.1); self.assertLess(d[1], 1.4)

    def test_open_mesh_signs_are_refused(self):
        image, _ = phantom(); p = m.MeshProcessor(surface_mode='outer')
        v, f, _ = p.prepare_mesh(image, .4, np.eye(4), simplify=False)
        with self.assertRaisesRegex(ValueError, 'Open/non-manifold'):
            p.build_specimen_scene(v, f[1:], quiet=True)

    def test_clipped_anatomy_is_not_capped(self):
        data = np.zeros((12,12,12)); data[:5,3:9,3:9] = 1
        with self.assertRaisesRegex(ValueError, 'image boundary'):
            m.MeshProcessor.foreground_mask(data, .5)

    def test_simplification_retains_closed_topology(self):
        image, _ = phantom()
        p = m.MeshProcessor(surface_mode='outer', simplification_threshold=700)
        v, f, _ = p.prepare_mesh(image, .4, np.diag([.1,.1,.1,1.]), simplify=False)
        small_v, small_f = p.simplify_mesh_if_needed(v, f)
        _, qc = p.clean_mesh(small_v, small_f)
        self.assertTrue(qc['closed']); self.assertLess(len(small_v), len(v))

    def test_threshold_override_precedence(self):
        image, _ = phantom(); profile = m.MeshProcessor.compute_intensity_profile(image)
        p = m.ThresholdPolicy(explicit_atlas=.4, explicit_specimen=.4,
                              overrides={'subject.mnc':.47})
        p.resolve_atlas(profile)
        self.assertEqual(p.resolve_specimen(profile,'subject.mnc')[0],.47)
        self.assertEqual(p.resolve_specimen(profile,'other.mnc')[0],.4)

    def test_geometry_mismatch_does_not_silently_realign(self):
        image, mask = phantom()
        atlas = m.VolumeMesh('',np.zeros((0,3)),np.zeros((0,3),int),np.eye(4),.4,'test',np.ones(3),None,
                             sampled_data=image,sampled_mask=mask)
        wrong = np.eye(4); wrong[0,3] = 1
        with self.assertRaisesRegex(ValueError, 'matching canonical'):
            m.registration_volume_metrics(atlas,image,mask,wrong)


class CLITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory(prefix='mesh_qc_test_')
        cls.root = Path(cls.temp.name)
        image, mask = phantom()
        affine = np.diag([.1,.1,.1,1.]); affine[:3,3] = -3.2
        cls.atlas = cls.root/'atlas.nii.gz'
        nib.save(nib.Nifti1Image(image,affine),cls.atlas)
        cls.subject_dir = cls.root/'subjects'; cls.subject_dir.mkdir()
        nib.save(nib.Nifti1Image(image.copy(),affine),cls.subject_dir/'good.nii.gz')
        shifted = ndi.shift(image, (6,0,0), order=0, prefilter=False)
        nib.save(nib.Nifti1Image(shifted,affine),cls.subject_dir/'shifted.nii.gz')
        internal = image.copy()
        # Keep the same independent outer boundary while moving internal texture.
        internal[mask] = .67 + .08*np.sin(np.indices(image.shape)[0][mask]*.47 + 1.9)
        nib.save(nib.Nifti1Image(internal,affine),cls.subject_dir/'internal.nii.gz')

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def command(self,*args,expected=0):
        r = subprocess.run([sys.executable,str(HERE/'enhanced_mesh_dist_tool.py'),*map(str,args)],
                           text=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
        self.assertEqual(r.returncode,expected, r.stdout+'\n'+r.stderr)
        return r

    def test_batch_ranks_known_translation_and_internal_mismatch(self):
        output = self.root/'qc'
        self.command(self.atlas,'-d',self.subject_dir,'-p','*.nii.gz','--registration-qc',
                     '--threshold-atlas',.4,'--threshold-specimen',.4,'--qc-samples',1000,
                     '--expected-specimens',3,'--no-viz','--save-vtp','--save-meshes','-o',output)
        data=json.loads(next(output.glob('*_stats.json')).read_text())
        qc=data['per_specimen_registration_qc']
        self.assertGreater(qc['shifted.nii.gz']['symmetric_mean_surface_mm'], .2)
        self.assertLess(qc['good.nii.gz']['symmetric_mean_surface_mm'], 1e-5)
        self.assertLess(qc['internal.nii.gz']['symmetric_mean_surface_mm'], 1e-5)
        self.assertLess(qc['internal.nii.gz']['ncc_fixed_atlas_roi'],qc['good.nii.gz']['ncc_fixed_atlas_roi']-.3)
        with next(output.glob('*_registration_qc.csv')).open() as stream:
            rows=list(csv.DictReader(stream))
        self.assertEqual(rows[0]['specimen'],'shifted.nii.gz')
        self.assertAlmostEqual(qc['shifted.nii.gz']['centroid_offset_mm'],.6,places=4)
        self.assertEqual(len(list((output/'overlays').glob('*.png'))),3)
        self.assertEqual(len(list(output.glob('*_mesh.ply'))),4)
        self.assertTrue(next(output.glob('*.vtp')).stat().st_size > 0)

    def test_preview_creates_actual_segmentation_choices(self):
        output=self.root/'preview'
        self.command(self.atlas,self.subject_dir/'good.nii.gz','--preview-thresholds',.25,.4,'-o',output)
        self.assertEqual(len(list(output.glob('*_threshold_preview.png'))),2)
        detail=json.loads((output/'threshold_preview_details.json').read_text())
        self.assertEqual(len(detail),4)
        self.assertGreater(detail[0]['outer_mask_fraction'],detail[1]['outer_mask_fraction']*2)

    def test_single_specimen_pattern_is_reported_as_unused(self):
        r=self.command(self.atlas,self.subject_dir/'good.nii.gz','-p','*.mnc','--thresholds-only')
        self.assertIn('SINGLE specimen',r.stdout)

    def test_legacy_intensity_mode_still_runs(self):
        output=self.root/'legacy'
        self.command(self.atlas,self.subject_dir/'good.nii.gz','--threshold-atlas',.4,
                     '--threshold-specimen',.4,'--no-viz','-o',output)
        data=json.loads(next(output.glob('*_stats.json')).read_text())
        self.assertEqual(data['metadata']['surface_mode'],'intensity')
        self.assertLess(abs(data['per_specimen']['good.nii.gz']['mean']),1e-5)

    def test_failed_subject_is_recorded_and_returns_nonzero(self):
        directory=self.root/'invalid';directory.mkdir(exist_ok=True)
        img=nib.load(str(self.atlas)); data=img.get_fdata(dtype=np.float32)
        data[:8,:,:]=1
        nib.save(nib.Nifti1Image(data,img.affine),directory/'clipped.nii.gz')
        output=self.root/'failed'
        self.command(self.atlas,'-d',directory,'-p','*.nii.gz','--registration-qc',
                     '--threshold-atlas',.4,'--threshold-specimen',.4,'--no-viz','-o',output,expected=2)
        stats=json.loads(next(output.glob('*_stats.json')).read_text())
        self.assertIn('clipped.nii.gz',stats['failures'])
        with next(output.glob('*_registration_qc.csv')).open() as stream:
            rows=list(csv.DictReader(stream))
        self.assertEqual(rows[0]['status'],'FAILED_REVIEW_EXTRACTION')


if __name__=='__main__':
    unittest.main(verbosity=2)
