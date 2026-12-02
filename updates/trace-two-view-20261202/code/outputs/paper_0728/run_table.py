"""Resume the Table 1 experiments, giving the local GPU to one cell at a time."""
from __future__ import annotations

import fcntl
import json
import os
from datetime import datetime
from pathlib import Path
import subprocess

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
PYTHON = str(ROOT / ".venv/bin/python")
ENV = {**os.environ, "PYTHONPATH": str(ROOT / "outputs/mlmp_comparison/compat"),
       "OMP_NUM_THREADS": "2"}
PAPER_DATA = {"pc59": OUT/"context_fallback", "pc60": OUT/"context_fallback",
              "coco_object": ROOT/"data/coco_mlmp"}


def log(text):
    print(datetime.now().isoformat(timespec="seconds"), text, flush=True)


def run(cmd, logfile):
    log("starting "+logfile)
    with (OUT/logfile).open("a") as stream:
        subprocess.run(cmd,cwd=OUT,env=ENV,stdout=stream,stderr=subprocess.STDOUT,check=True)
    subprocess.run([PYTHON,str(OUT/"table1.py")],check=True)
    log("finished "+logfile)


def run_trace(dataset):
    directory = OUT / ("paper_protocol" if dataset in PAPER_DATA else "released")
    target = directory / dataset / "summary.json"
    if target.exists():
        result = json.loads(target.read_text())
        if dataset in PAPER_DATA:
            assert Path(result["config"]["data_dir"]).resolve() == PAPER_DATA[dataset].resolve()
        if [row["seed"] for row in result["trials"]] == [0,1,2]:
            return
    cmd = [PYTHON, "-u", str(OUT/"run_recorded_trace.py"), "--dataset", dataset,
           "--data-root", str(ROOT/"data"), "--output", str(directory),
           "--trials", "3", "--seed", "0", "--workers", "2"]
    if dataset in PAPER_DATA:
        cmd.extend(["--data-dir",str(PAPER_DATA[dataset])])
    run(cmd, ("paper_" if dataset in PAPER_DATA else "")+dataset+".log")


def run_baseline(dataset,method):
    dest = OUT/"local_baselines"/dataset/method
    if all((dest/f"seed{i}.json").is_file() for i in range(3)):
        return
    run([PYTHON,"-u",str(OUT/"lower_pillow_control.py"),dataset,method],f"{dataset}_{method}.log")


def main():
    with (OUT/"table1_gpu.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        tasks = [("trace",d) for d in ("voc20","voc21","coco_cd","waterbirds_seg","pc59")]
        tasks.append(("mlmp","waterbirds_seg"))
        tasks.extend(("trace",d) for d in ("pc60","coco_object","coco_stuff"))
        tasks.extend((m,d) for d in ("coco_cd","waterbirds_seg")
                     for m in ("mlmp","tent","noadapt","tpt","clipartt","watt"))
        failed=[]
        for method,dataset in tasks:
            try:
                if method=="trace":
                    run_trace(dataset)
                else:
                    run_baseline(dataset,method)
            except (OSError,ValueError,AssertionError,subprocess.CalledProcessError) as exc:
                log(str(exc))
                failed.append((method,dataset,str(exc)))
        (OUT/"queue_outcome.json").write_text(json.dumps({"failed":failed},indent=2)+"\n")
        log("done" if not failed else f"{len(failed)} cells failed")
        if failed:
            raise SystemExit(1)


if __name__=="__main__":
    main()
