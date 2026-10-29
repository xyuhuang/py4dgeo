"""Run build_obc.ipynb for all 33 benchmark-3 datasets (reference = first observed day).

The notebook is executed once per dataset with only `DATASET` changed; its parameters (b3v4,
RUN_LABEL "b3v4") are taken from the notebook itself. Each executed copy is kept in
obc_results/runs/ so that every run can be inspected. With the first observed day as reference,
datasets that share the point clouds, the observed days and the core points produce identical
archives (M2_fast, S8_gap10 and S9_gap40 differ only in their design reference/target days):
only the first of such a group is computed, the others get copies of its archives.

Usage (from the jupyter folder):  conda run -n p4dgeo-doc python run_build_obc_all.py [n_workers]
"""
import json
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

NB_DIR = Path(__file__).resolve().parent
TEMPLATE = NB_DIR / "build_obc.ipynb"
DESIGN_DIR = Path(r"C:\rsa\research_proj\blender_project\simulation_test2\design")
OUT_DIR = NB_DIR / "obc_results"
RUN_DIR = OUT_DIR / "runs"
LOG = RUN_DIR / "run_log.txt"
N_WORKERS = int(sys.argv[1]) if len(sys.argv) > 1 else 3
TIMEOUT_S = 6 * 3600


def notebook_for(dataset):
    """Copy of the template with only the DATASET line changed."""
    nb = json.loads(TEMPLATE.read_text(encoding="utf-8"))
    cell = nb["cells"][3]
    src = "".join(cell["source"])
    head = 'DATASET = "M2_fast"'
    assert src.startswith(head), "unexpected configuration cell in build_obc.ipynb"
    cell["source"] = (f'DATASET = "{dataset}"' + src[len(head):]).splitlines(keepends=True)
    # executed next to the template: the notebook locates its inputs from the working directory
    path = NB_DIR / f"_build_obc__{dataset}.ipynb"
    path.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    return path


def log(msg):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def run(dataset):
    path = notebook_for(dataset)
    t0 = time.time()
    log(f"start {dataset}")
    p = subprocess.run(["jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace", str(path),
                        f"--ExecutePreprocessor.timeout={TIMEOUT_S}"],
                       cwd=NB_DIR, capture_output=True, text=True)
    shutil.move(str(path), RUN_DIR / f"build_obc__{dataset}.ipynb")      # keep the executed copy
    status = "ok" if p.returncode == 0 else f"FAILED (exit {p.returncode}): {p.stderr[-600:]}"
    log(f"{status} {dataset} ({(time.time() - t0) / 60:.1f} min)")
    return dataset, p.returncode == 0


def main():
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    design = json.loads((DESIGN_DIR / "design_datasets.json").read_text())
    groups = defaultdict(list)                      # identical time series -> datasets
    for d in design:
        groups[(d["folder"], tuple(d["select"]), d["corepoint_step"])].append(d["id"])
    primaries = [v[0] for v in groups.values()]
    log(f"{len(design)} datasets, {len(primaries)} distinct runs, {N_WORKERS} workers")
    with ThreadPoolExecutor(N_WORKERS) as ex:
        results = dict(ex.map(run, primaries))

    # copies for the datasets identical to a computed one (first observed day as reference)
    for members in groups.values():
        src, *dups = members
        if not dups or not results.get(src):
            continue
        for f in OUT_DIR.glob(f"{src}__ref*__b3v4__*"):
            if not f.is_file():
                continue
            for dup in dups:
                target = OUT_DIR / f.name.replace(f"{src}__", f"{dup}__", 1)
                if f.suffix == ".json":
                    meta = json.loads(f.read_text(encoding="utf-8"))
                    meta.update(dataset=dup, copied_from=src)
                    target.write_text(json.dumps(meta, indent=1), encoding="utf-8")
                else:
                    shutil.copy2(f, target)
        log(f"copied {src} archives to {', '.join(dups)}")
    failed = [k for k, ok in results.items() if not ok]
    log(f"done; failed: {failed if failed else 'none'}")


if __name__ == "__main__":
    main()
