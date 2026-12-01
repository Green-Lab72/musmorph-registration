#!/usr/bin/env python3
"""Local tests for the generated atlas shell/DAG contract. No real MINC/SLURM.

Run: python3 validation/test_atlas_constructor.py
MNC/XFM outputs are placeholders. The operational mock validates filenames,
command sequencing and shell expansion, not registration or image mathematics.
"""
import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
SOURCE = HERE if (HERE / "Atlas_Constructor.py").is_file() else HERE.parent / "deliverables/atlas_constructor"
spec = importlib.util.spec_from_file_location("constructor", SOURCE / "Atlas_Constructor.py")
constructor = importlib.util.module_from_spec(spec)
spec.loader.exec_module(constructor)

MOCK = r'''#!PYTHON
import json, os, pathlib, subprocess, sys
name = pathlib.Path(sys.argv[0]).name
a = sys.argv[1:]
log = pathlib.Path(os.environ['MOCK_LOG'])
with log.open('a') as f: f.write(json.dumps([name] + a) + '\n')
def need(p):
    p=pathlib.Path(p)
    if not p.is_file() or p.stat().st_size == 0:
        print('MOCK missing input '+str(p),file=sys.stderr);sys.exit(97)
def write(p):
    p=pathlib.Path(p)
    if not p.parent.is_dir():
        print('MOCK missing parent '+str(p.parent),file=sys.stderr);sys.exit(96)
    p.write_text('mock output\n')
if name=='python3':
    script=pathlib.Path(a[0]).name
    if script in ('atlas_preflight.py','atlas_qc.py'):
        cfg=json.loads(pathlib.Path(a[a.index('--config')+1]).read_text())
        p=pathlib.Path(cfg['project_path'])
        if script=='atlas_preflight.py':
            for s in cfg['specimens']: need(p/'Source/MNC'/(s+'.mnc'))
            need(cfg['lm_average']);need(cfg['lm_mask'])
            write(p/'Source/Masks/registration_mask.mnc')
            write(p/'Source/Masks/eroded_mask.mnc')
            write(p/'Quality/preflight.passed')
        else:
            stage=a[a.index('--stage')+1]
            if a[1]=='stage':
                s=a[a.index('--spec')+1]
                need(p/'nl/XFM'/f'{s}_nl_{stage}.xfm')
                need(p/'nl/MNC'/f'{s}_nl_{stage}.mnc')
                if os.environ.get('MOCK_QC_FAIL')=='1': sys.exit(2)
                write(p/'Quality/Jacobian'/f'{s}_NL{stage}.mock_pass')
            elif a[1]=='gate':
                for s in cfg['specimens']:need(p/'Quality/Jacobian'/f'{s}_NL{stage}.mock_pass')
                write(p/'Quality/Summary'/f'NL{stage}.passed')
        sys.exit(0)
    os.execv('PYTHON',['PYTHON']+a)
elif name=='sbatch':
    need(a[-1])
    state=log.parent/'job_counter'
    job=int(state.read_text())+1 if state.exists() else 1000
    state.write_text(str(job));print(str(job)+';mockcluster')
elif name=='squeue':
    if os.environ.get('MOCK_QUEUED')=='1':print('1000_[1-2]|PENDING')
elif name=='mincblur':
    need(a[-2]);write(a[-1]+'_blur.mnc')
elif name=='minctracc':
    if os.environ.get('MOCK_MINCTRACC_FAIL')=='1':sys.exit(93)
    need(a[-3]);need(a[-2]);need(a[a.index('-model_mask')+1])
    if '-transformation' in a:need(a[a.index('-transformation')+1])
    if '-source_mask' in a or '-debug' in a:sys.exit(95)
    write(a[-1])
elif name=='mincresample':
    need(a[a.index('-like')+1]);need(a[a.index('-transformation')+1]);need(a[-2]);write(a[-1])
elif name in ('xfmavg','xfmconcat','mincaverage'):
    for item in a[:-1]:
        if not item.startswith('-'):need(item)
    write(a[-1])
else:
    print('Unexpected mocked command '+name,file=sys.stderr);sys.exit(94)
'''.replace('PYTHON', sys.executable)


class ConstructorTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="atlas_constructor_test_")
        self.path = Path(self.temp.name)
        self.project = self.path / "project"
        self.config = self.path / "config.json"
        self.specfile = self.path / "specimens.txt"
        self.specfile.write_text("mouse_A\nmouse_B\nmouse_C")
        self.raw = dict(name="test_atlas", project_path=str(self.project),
                        specimen_list=str(self.specfile), voxel_mm=.0282233,
                        array_chunk_size=4,
                        minc_toolkit=str(self.path / "toolkit"),
                        octave_bin=str(self.path / "bin"))

    def tearDown(self):
        self.temp.cleanup()

    def load(self, **overrides):
        cfg = dict(self.raw, **overrides)
        self.config.write_text(json.dumps(cfg))
        return constructor.load_config(self.config)

    def generate(self, **overrides):
        cfg = self.load(**overrides)
        scripts = self.project / "Scripts"
        with contextlib.redirect_stdout(io.StringIO()):
            constructor.generate(cfg, scripts)
        return cfg, scripts, json.loads((scripts / "jobs.json").read_text())

    def install_mocks(self, cfg):
        binpath = self.path / "toolkit/bin"
        binpath.mkdir(parents=True)
        mock = binpath / "mock_command"
        mock.write_text(MOCK)
        mock.chmod(0o755)
        for name in ("python3", "sbatch", "squeue", "mincblur", "minctracc", "mincresample", "xfmavg", "xfmconcat", "mincaverage"):
            (binpath / name).symlink_to(mock)
        inp = self.project / "Source/MNC"
        inp.mkdir(parents=True)
        for name in cfg["specimens"] + ["LM_average", "LM_average_mask"]:
            (inp / (name + ".mnc")).write_text("mock initialized MINC\n")
        env = dict(os.environ, MOCK_LOG=str(self.path / "commands.jsonl"),
                   PATH=str(binpath) + os.pathsep + os.environ["PATH"])
        return env

    def run_shell(self, scripts, node, env, task=0, success=True):
        env = dict(env)
        if "array" in node["name"]:
            env["SLURM_ARRAY_TASK_ID"] = str(task)
        else:
            env.pop("SLURM_ARRAY_TASK_ID", None)
        result = subprocess.run(["bash", str(scripts / (node["name"] + ".sh"))],
                                text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env)
        if success:
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        else:
            self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        return result

    def commands(self):
        return [json.loads(x) for x in (self.path / "commands.jsonl").read_text().splitlines()]

    def test_specimen_final_newline_bom_comments_and_rejection(self):
        self.specfile.write_text("\ufeff# comment\n\nmouse_A  \nmouse_B")
        self.assertEqual(constructor.read_specimens(self.specfile), ["mouse_A", "mouse_B"])
        for text in ("A\nA\n", "A\n", "A_to_B\nC", "A.mnc\nB", "A\n../B", "A\nB C"):
            self.specfile.write_text(text)
            with self.subTest(text=text), self.assertRaises(ValueError):
                constructor.read_specimens(self.specfile)

    def test_config_validation_and_resolution_scaling(self):
        for override in (dict(voxel_mm=0), dict(voxel_mm=-1), dict(voxel_mm=float("nan")),
                         dict(voxel_mm=float("inf")), dict(max_nl_stage=5),
                         dict(max_nl_stage=4), dict(profile="legacy"),
                         dict(array_throttle=0), dict(array_chunk_size=1001),
                         dict(array_chunk_size=True), dict(unknown=True),
                         dict(experimental_nl4="true"), dict(project_path="/"),
                         dict(project_path="relative"), dict(project_path="/has space"),
                         dict(name="bad;name"), dict(qc={"min_fail":.1,"min_warn":.01})):
            with self.subTest(override=override), self.assertRaises((ValueError, TypeError)):
                self.load(**override)
        for spacing in (.024, .0282233):
            first = self.load(voxel_mm=spacing)
            second = self.load(voxel_mm=spacing, profile="conservative_v2_intermediate")
            self.assertEqual(first["schedule"]["nl"], second["schedule"]["nl"])
            self.assertEqual(len(first["schedule"]["nl"]), 3)
            for stage, expected in zip(first["schedule"]["nl"], (.309,.231,.154)):
                self.assertAlmostEqual(stage["step"], expected*spacing/.027)
                self.assertEqual(stage["max_def"], 1.0)
                self.assertEqual(stage["sub_lattice"], 6)
            fourth = self.load(voxel_mm=spacing, max_nl_stage=4, experimental_nl4=True,
                               profile="conservative_v2_intermediate")["schedule"]["nl"][3]
            self.assertAlmostEqual(fourth["step"], .102*spacing/.027)
            self.assertAlmostEqual(fourth["lattice"], .309*spacing/.027)

    def test_generation_matrix_bash_syntax_dag_and_pair_chunk_coverage(self):
        for spacing in (.024, .0282233):
            for max_stage in (3,4):
                for profile in ("conservative_v1", "conservative_v2_intermediate"):
                    with self.subTest(spacing=spacing, max_stage=max_stage, profile=profile):
                        self.project=self.path/f"project_{spacing}_{max_stage}_{profile}"
                        self.raw["project_path"] = str(self.project)
                        cfg,scripts,graph=self.generate(voxel_mm=spacing,max_nl_stage=max_stage,
                            experimental_nl4=max_stage==4,profile=profile)
                        for script in scripts.glob("*.sh"):
                            result=subprocess.run(["bash","-n",str(script)],capture_output=True,text=True)
                            self.assertEqual(result.returncode,0,result.stderr)
                        seen=set();pair_indices=[]
                        for node in graph:
                            self.assertTrue(set(node["depends"]).issubset(seen))
                            self.assertNotIn(node["name"],seen);seen.add(node["name"])
                            text=(scripts/(node["name"]+".sh")).read_text()
                            self.assertNotIn("-source_mask",text)
                            self.assertNotIn("-debug",text)
                            if node["name"].startswith("lsq12_pair_array"):
                                offset=int(re.search(r"INDEX=\$\(\(SLURM_ARRAY_TASK_ID \+ (\d+)\)\)",text)[1])
                                pair_indices.extend(offset+i for i in node["tasks"])
                                self.assertIn("I=$((INDEX / 3))",text)
                                self.assertIn("J=$((INDEX % 3))",text)
                        self.assertEqual(pair_indices,list(range(9)))
                        self.assertEqual({(i//3,i%3) for i in pair_indices},
                                         {(i,j) for i in range(3) for j in range(3)})
                        for stage in range(1,max_stage+1):
                            text=(scripts/f"nl_{stage}_array.sh").read_text()
                            self.assertIn('"$P/lsq12/MNC/${SPEC}_lsq12.mnc"',text)
                            self.assertIn("-nonlinear corrcoeff",text)
                            self.assertIn("-model_mask",text)
                            concat=next(line for line in text.splitlines() if line.startswith("xfmconcat"))
                            self.assertEqual(concat.count(".xfm"),3)
                            self.assertIn("${SPEC}_origtolsq12.xfm",concat)
                            self.assertIn(f"${{SPEC}}_nl_{stage}.xfm",concat)
                            if stage>1:
                                self.assertIn(f'-transformation "$P/nl/XFM/${{SPEC}}_nl_{stage-1}.xfm"',text)
                                self.assertNotIn(f'${{SPEC}}_nl_{stage-1}.mnc',text)
                            gate=next(x for x in graph if x["name"]==f"nl_{stage}_gate")
                            avg=next(x for x in graph if x["name"]==f"nl_{stage}_average")
                            self.assertEqual(avg["depends"],[gate["name"]])
                        self.assertNotIn("nl_5_array",seen)
                        self.assertEqual(graph[-1]["depends"],[f"nl_{max_stage}_average"])
                        subprocess.run(["sha256sum","--check","--status","generated.sha256"],cwd=scripts,check=True)
                        with self.assertRaises(ValueError): constructor.generate(cfg,scripts)

    def test_mocked_end_to_end_shell_and_resume_markers(self):
        cfg,scripts,graph=self.generate()
        env=self.install_mocks(cfg)
        completed=set()
        for node in graph:
            self.assertTrue(set(node["depends"]).issubset(completed))
            for task in node["tasks"]:self.run_shell(scripts,node,env,task)
            completed.add(node["name"])
        atlas=self.project/"nl/MNC/test_atlas_Atlas_NL3.mnc"
        self.assertTrue(atlas.is_symlink());self.assertTrue(atlas.is_file())
        rows=(self.project/"Quality/final_manifest.tsv").read_text().splitlines()
        self.assertEqual(len(rows),4)
        self.assertEqual(len(list((self.project/"Quality/Done").glob("*.done"))),
                         sum(len(n["tasks"]) for n in graph))
        calls=self.commands()
        pairs=[x for x in calls if x[0]=="minctracc" and "-lsq12" in x and x[-1].endswith("_lsq12_2.xfm")]
        self.assertEqual(len(pairs),9)
        self.assertEqual(len({x[-1] for x in pairs}),9)
        self.assertTrue(all("-float" in x for x in calls if x[0] in ("mincaverage","mincresample")))
        count=len(calls)
        for node in graph:
            for task in node["tasks"]:self.run_shell(scripts,node,env,task)
        self.assertEqual(len(self.commands()),count)
        (self.project/"Quality/Done/finalize.0.done").write_text("foreign run")
        result=self.run_shell(scripts,graph[-1],env,success=False)
        self.assertIn("Foreign completion marker",result.stderr)

    def test_mocked_qc_failure_and_gate_prevent_average(self):
        cfg,scripts,graph=self.generate()
        env=self.install_mocks(cfg)
        for node in graph:
            if node["name"]=="nl_1_array":break
            for task in node["tasks"]:self.run_shell(scripts,node,env,task)
        bad=next(n for n in graph if n["name"]=="nl_1_array")
        self.run_shell(scripts,bad,dict(env,MOCK_QC_FAIL="1"),success=False)
        self.assertFalse((self.project/"Quality/Done/nl_1_array.0.done").exists())
        for name in ("nl_1_gate","nl_1_average"):
            self.run_shell(scripts,next(n for n in graph if n["name"]==name),env,success=False)
        self.assertFalse((self.project/"nl/MNC/NL_1_average.mnc").exists())

    def test_arbitrary_command_failure_stops_task_before_resampling(self):
        cfg,scripts,graph=self.generate()
        env=self.install_mocks(cfg)
        self.run_shell(scripts,graph[0],env)
        result=self.run_shell(scripts,graph[1],dict(env,MOCK_MINCTRACC_FAIL="1"),success=False)
        self.assertEqual(result.returncode,93)
        self.assertFalse((self.project/"Quality/Done/lsq6_array.0.done").exists())
        self.assertFalse((self.project/"lsq6/MNC/mouse_A_lsq6.mnc").exists())
        self.assertFalse(any(x[0]=="mincresample" for x in self.commands()))

    def test_qc_dotted_names_gate_identity_status_and_input_change(self):
        module_spec=importlib.util.spec_from_file_location("qc", SOURCE/"atlas_qc.py")
        qc=importlib.util.module_from_spec(module_spec)
        module_spec.loader.exec_module(qc)
        self.specfile.write_text("mouse.1\nmouse.2")
        cfg=self.load()
        # This error path really executes stage_qc; no MINC is involved because
        # its required transform is absent. Dotted IDs must retain the full stem.
        with self.assertRaises(ValueError):qc.stage_qc(cfg,"config_digest","mouse.1",1)
        record_path=self.project/"Quality/Jacobian/mouse.1_NL1.json"
        self.assertTrue(record_path.is_file())
        self.assertEqual(json.loads(record_path.read_text())["status"],"ERROR")
        evidence=self.path/"evidence.mnc"
        evidence.write_text("mock evidence")
        paths=[]
        for s in cfg["specimens"]:
            record={k:0 for k in qc.FIELDS}
            record.update(schema=qc.SCHEMA,run_id=cfg["run_id"],config_sha256="config_digest",
                specimen=s,stage=1,profile=cfg["profile"],status="PASS",reasons=[],
                grid_inverted=False,input_fingerprints=[qc.fingerprint(evidence,digest=True)])
            path=self.project/"Quality/Jacobian"/(s+"_NL1.json")
            path.write_text(json.dumps(record));paths.append(path)
        with contextlib.redirect_stdout(io.StringIO()):qc.cohort_gate(cfg,"config_digest",1)
        marker=self.project/"Quality/Summary/NL1.passed"
        self.assertTrue(marker.is_file())
        record=json.loads(paths[0].read_text());record["status"]="WARN";paths[0].write_text(json.dumps(record))
        with self.assertRaises(RuntimeError):qc.cohort_gate(cfg,"config_digest",1)
        self.assertFalse(marker.exists())
        record["status"]="PASS";paths[0].write_text(json.dumps(record))
        with self.assertRaises(RuntimeError):qc.cohort_gate(cfg,"wrong_digest",1)
        evidence.write_text("modified mock evidence")
        with self.assertRaises(RuntimeError):qc.cohort_gate(cfg,"config_digest",1)
        self.assertFalse(marker.exists())

    def test_qc_classification_boundary_and_conservative_cutoffs(self):
        module_spec=importlib.util.spec_from_file_location("qc", SOURCE/"atlas_qc.py")
        qc=importlib.util.module_from_spec(module_spec);module_spec.loader.exec_module(qc)
        good=dict(fold_count=0,J_min=.1,low_percent=0,high_percent=0,boundary_excluded_count=0)
        settings=self.load()["qc"]
        self.assertEqual(qc.classify(good,good,settings)[0],"PASS")
        self.assertEqual(qc.classify(good,dict(good,fold_count=1,J_min=-.01),settings)[0],"FAIL")
        self.assertEqual(qc.classify(good,dict(good,J_min=.005),settings)[0],"FAIL")
        self.assertEqual(qc.classify(good,dict(good,J_min=.04),settings)[0],"WARN")
        self.assertEqual(qc.classify(dict(good,fold_count=1,J_min=-.01),good,settings)[0],"WARN")
        self.assertEqual(qc.classify(good,dict(good,boundary_excluded_count=1),settings)[0],"WARN")

    def test_mocked_submitter_dependencies_dry_run_and_resume(self):
        cfg,scripts,graph=self.generate()
        env=self.install_mocks(cfg)
        def submit(*args,ok=True,custom_env=None):
            r=subprocess.run([sys.executable,str(scripts/"submit_pipeline.py"),*args],
                capture_output=True,text=True,env=custom_env or env)
            self.assertEqual(r.returncode==0,ok,r.stdout+r.stderr)
            return r
        submit("--dry-run")
        self.assertFalse((self.project/"Quality/submissions.jsonl").exists())
        submit()
        records=[json.loads(x) for x in (self.project/"Quality/submissions.jsonl").read_text().splitlines()]
        self.assertEqual([x["name"] for x in records],[n["name"] for n in graph])
        jobs={x["name"]:x["job_id"] for x in records}
        calls=[x for x in self.commands() if x[0]=="sbatch"]
        for node,call in zip(graph,calls):
            deps=[x for x in call if x.startswith("--dependency=")]
            expected=["--dependency=afterok:"+":".join(jobs[n] for n in node["depends"])] if node["depends"] else []
            self.assertEqual(deps,expected)
        submit(ok=False)
        r=submit("--resume",ok=False,custom_env=dict(env,MOCK_QUEUED="1"))
        self.assertIn("still queued/running",r.stderr)
        done=self.project/"Quality/Done"
        # Completed prefix and one partially complete array: incomplete groups resubmit.
        for node in graph[:2]:
            for i in node["tasks"]:(done/(node["name"]+f".{i}.done")).write_text(cfg["run_id"])
        before=len([x for x in self.commands() if x[0]=="sbatch"])
        submit("--resume")
        new=[x for x in self.commands() if x[0]=="sbatch"][before:]
        self.assertEqual(len(new),len(graph)-2)
        # Dependencies on completed prefixes are omitted; future edges preserved.
        self.assertEqual(Path(new[0][-1]).stem,graph[2]["name"])
        self.assertFalse(any(x.startswith("--dependency=") for x in new[0]))
        (scripts/"common.sh").write_text((scripts/"common.sh").read_text()+"# changed\n")
        submit("--resume",ok=False)


if __name__ == "__main__":
    unittest.main(verbosity=2)
