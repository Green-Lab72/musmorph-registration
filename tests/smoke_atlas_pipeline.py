#!/usr/bin/env python3
"""Opt-in real-MINC smoke run on two tiny synthetic volumes (no Slurm).

python3 -B tests/smoke_atlas_pipeline.py --output /tmp/new-smoke-directory
This tests execution/conventions, not embryo registration quality.
"""
import argparse
from array import array
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    repo = Path(__file__).resolve().parents[1]
    module_spec = importlib.util.spec_from_file_location("atlas_pipeline", repo / "job_scripts/Atlas_Pipeline.py")
    pipeline = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(pipeline)
    sources = root / "sources"
    sources.mkdir()
    size = 40
    images = [array("f"), array("f")]
    mask = bytearray()
    for z in range(size):
        for y in range(size):
            for x in range(size):
                p = [(v-19.5)*.1 for v in (x,y,z)]
                mask.append(int(sum(v*v for v in p) < 1.7**2))
                for index, data in enumerate(images):
                    dx = p[0] - .02*index
                    value = math.exp(-((dx/.65)**2+(p[1]/.9)**2+(p[2]/1.1)**2))
                    # Move a local feature independently of the main body so
                    # affine alignment cannot explain the whole difference.
                    value += .6*math.exp(-(((dx-.5-.2*index)/.25)**2+((p[1]+.4)/.3)**2+((p[2]-.3)/.3)**2))
                    data.append(value)
    ref = array("f", ((a+b)/2 for a,b in zip(*images)))
    common = ["rawtominc", "-2", "-xstep", ".1", "-ystep", "-.1", "-zstep", ".1",
              "-xstart", "-1.95", "-ystart", "1.95", "-zstart", "-1.95",
              "-sattribute", "xspace:units=mm", "-sattribute", "yspace:units=mm", "-sattribute", "zspace:units=mm"]
    with (root / "execution.log").open("w") as log:
        for filename, data in [(sources/"A.mnc",images[0]),(sources/"B.mnc",images[1]),(root/"average.mnc",ref)]:
            subprocess.run([*common,"-float","-ofloat",str(filename),str(size),str(size),str(size)],
                           input=data.tobytes(),stdout=log,stderr=log,check=True)
        subprocess.run([*common,"-byte","-unsigned","-range","0","1","-real_range","0","1",
                        str(root/"mask.mnc"),str(size),str(size),str(size)],input=mask,stdout=log,stderr=log,check=True)
        cfg = {"run_name":"synthetic_smoke","age":"E15.5","run_root":str(root/"run"),
               "source_dir":str(sources),"initial_average":str(root/"average.mnc"),
               "registration_mask":str(root/"mask.mnc"),"minc_toolkit":"/opt/minc/1.9.18",
               "extra_path":[],"nl_stages":2,"hash_inputs":True}
        (root/"config.json").write_text(json.dumps(cfg))
        (root/"specimens.txt").write_text("A\nB")
        bundle = root/"bundle"
        pipeline.generate(root/"config.json",root/"specimens.txt",bundle)
        program = str(bundle/"atlas_pipeline.py")
        subprocess.run([sys.executable,"-B",program,"preflight","--bundle",str(bundle)],stdout=log,stderr=log,check=True)
        for phase in pipeline.phases(pipeline.validate_config(cfg),2).values():
            for task,count in phase:
                if task=="preflight": continue
                for index in range(count):
                    print(f"Running {task} {index}",flush=True)
                    subprocess.run([sys.executable,"-B",program,"execute","--bundle",str(bundle),
                                    "--task",task,"--index",str(index)],stdout=log,stderr=log,check=True)
        receipt = root/"run/state/rigid.0.json"
        before = receipt.read_bytes()
        subprocess.run([sys.executable,"-B",program,"execute","--bundle",str(bundle),
                        "--task","rigid","--index","0"],stdout=log,stderr=log,check=True)
        assert receipt.read_bytes()==before, "Completed task was unexpectedly rerun"
        # Validate the actual complete source->NL2 transform with transformtags,
        # then its inverse. This also exercises referenced displacement grids.
        nl = pipeline.read_json(root/"run/state/nl_2.0.json")
        xfm = nl["outputs"]["cumulative_xfm"]
        tags=root/"points.tag"
        tags.write_text('MNI Tag Point File\nVolumes = 1;\nPoints =\n0.1 0.2 0.3 "P";\n')
        subprocess.run(["xfminvert",xfm,str(root/"inverse.xfm")],stdout=log,stderr=log,check=True)
        subprocess.run(["transformtags","-vol1","-transformation",xfm,str(tags),str(root/"forward.tag")],stdout=log,stderr=log,check=True)
        subprocess.run(["transformtags","-vol1","-transformation",str(root/"inverse.xfm"),str(root/"forward.tag"),str(root/"roundtrip.tag")],stdout=log,stderr=log,check=True)
        points=[float(x) for x in (root/"roundtrip.tag").read_text().split("Points =")[1].split()[:3]]
        error=math.sqrt(sum((x-y)**2 for x,y in zip(points,[.1,.2,.3])))
        assert error < .01, f"Synthetic point roundtrip error {error} mm"
        for stage in (1,2):
            for index,name in enumerate(("A","B")):
                receipt=pipeline.read_json(root/f"run/state/nl_{stage}.{index}.json")
                commands=[json.loads(line)["argv"] for line in Path(receipt["commands"]).read_text().splitlines()]
                resample=next(c for c in commands if c[0]=="mincresample")
                assert resample[-2]==str(sources/(name+".mnc")), "Cumulative transform applied to a resample"
                assert all("-source_mask" not in c for c in commands)
                concat=next(c for c in commands if c[0]=="xfmconcat")
                assert len(concat)==4, "Nonlinear checkpoints double-concatenated"
        grid_stats=[]
        for index in (0,1):
            record=pipeline.read_json(root/f"run/state/nl_2.{index}.json")
            nonlinear=Path(record["outputs"]["nonlinear_xfm"])
            for component in pipeline.xfm_files(nonlinear)[1:]:
                values=[float(x) for x in pipeline.capture(["mincstats","-quiet","-min","-max",str(component)]).split()]
                assert len(values)==2 and all(math.isfinite(x) for x in values)
                grid_stats.append({"path":str(component),"min_displacement_mm":values[0],"max_displacement_mm":values[1]})
        assert any(max(abs(g['min_displacement_mm']),abs(g['max_displacement_mm']))>1e-6 for g in grid_stats), "Smoke fixture did not exercise a nonzero nonlinear field"
        log.flush()
        diagnostic_count=(root/"execution.log").read_text().count("Volume has invalid min and max voxel value")
        result={"status":"PASS_EXECUTION_SMOKE_ONLY","generator_sha256":hashlib.sha256(Path(program).read_bytes()).hexdigest(),
                "completed_tasks":len(list((root/"run/state").glob("*.json"))),
                "point_roundtrip_error_mm":error,"reused_completed_task":True,
                "nonlinear_grid_stats":grid_stats,
                "minc_invalid_range_diagnostic_count":diagnostic_count,
                "diagnostic_note":("MINC emitted range diagnostics despite zero exits; inspect log." if diagnostic_count else "No MINC invalid-range diagnostics in this run.") + " Finite images and point roundtrip checked; no anatomical/topology claim.",
                "average_receipt":str(root/"run/state/nl_average_2.0.json"),"log":str(root/"execution.log")}
        (root/"result.json").write_text(json.dumps(result,indent=2)+"\n")
        print(json.dumps(result,indent=2))


if __name__ == "__main__":
    main()
