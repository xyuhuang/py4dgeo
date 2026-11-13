"""Ground truth for the re-timed test suite (benchmark 3).

The truth depends only on (frame schedule, reference day) - not on the sensor, the noise or which
epochs a dataset keeps - so the 33 datasets need only 9 archives.  This script derives that list
from the design JSON, computes the along-normal truth with ``mesh_ray_gt`` and writes one
py4dgeo SpatiotemporalAnalysis per (schedule, reference) in exactly the format
``tam3c2_benchmark2_new.ipynb`` (benchmark 3) reads.

Core points: the 8216 mesh vertices listed by index in ``simulation_test2_corepoints.csv`` (the set
benchmark 2 used), taken on each schedule's own reference frame. All frames share xy and topology,
so every dataset gets core points with identical xy that correspond one to one, while each ray
still starts on its own reference surface.

Output (next to this file):
    design_gt/<schedule>__ref<day>.zip    corepoints, timedeltas (day - reference day), GT_n
    design_gt/<schedule>__ref<day>.npz    normals, t_reference, GT_z, n_cross, vertex indices, frames
    design_gt/summary.csv                 one row per archive
    design_gt/gt_n_vs_gt_z.png            per-block check of the two truth definitions

Run:  conda run --no-capture-output -n p4dgeo-doc python build_design_gt.py
"""

from __future__ import annotations

import csv
import json
import time
from datetime import datetime, timedelta
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import py4dgeo
import mesh_ray_gt as mrg

NB = Path(__file__).resolve().parent
DESIGN_DIR = Path(r"C:\rsa\research_proj\blender_project\simulation_test2\design")
OUT_DIR = NB / "design_gt"

# core points: mesh vertex indices (column vertex_index); x, y, z_frame6 are for reference only
COREPOINT_FILE = NB / "simulation_test2_corepoints.csv"

SCHEDULE_START = datetime(2020, 1, 1)
ONLY = None                              # None = all archives, or a list of "<schedule>__ref<day>"
OVERWRITE = False

UNC_DTYPE = [("lodetection", "<f8"), ("spread1", "<f8"), ("num_samples1", "<i8"),
             ("spread2", "<f8"), ("num_samples2", "<i8")]


# ---------------------------------------------------------------- which archives are needed
def archive_jobs():
    folders = {f["id"]: f for f in json.load((DESIGN_DIR / "design_folders.json").open())}
    datasets = json.load((DESIGN_DIR / "design_datasets.json").open())
    jobs = {}
    for d in datasets:
        f = folders[d["folder"]]
        key = (f["law"], d["ref_day"])
        job = jobs.setdefault(key, dict(law=f["law"], ref_day=d["ref_day"], days=f["days"],
                                        frames=f["frames"], schedule=f["schedule"], datasets=[]))
        assert job["frames"] == f["frames"], f"{f['law']}: two folders disagree on the frame schedule"
        job["datasets"].append(d["id"])
    for job in jobs.values():
        job["id"] = f"{job['law']}__ref{job['ref_day']}"
        job["ref_frame"] = job["frames"][job["days"].index(job["ref_day"])]
        job["datasets"].sort()
    return sorted(jobs.values(), key=lambda j: (j["law"], j["ref_day"]))


# ---------------------------------------------------------------- one archive
def build(job, vidx):
    out_zip = OUT_DIR / f"{job['id']}.zip"
    if out_zip.exists() and not OVERWRITE:
        print(f"{job['id']:22s} kept (already on disk)")
        return None

    t0 = time.time()
    ref_frame = job["ref_frame"]
    origins = mrg.origins_at(vidx, ref_frame)
    normals = mrg.pca_normals(origins, ref_frame)
    t_ref, _ = mrg.ray_hits(mrg.zgrid(ref_frame), origins, normals)
    z_ref = mrg.frame_z(ref_frame)[vidx]

    n_t = len(job["days"])
    gt_n = np.full((len(origins), n_t), np.nan)
    gt_z = np.full_like(gt_n, np.nan)
    n_cross = np.zeros(gt_n.shape, dtype=np.int32)
    done = {}
    for j, (day, frame) in enumerate(zip(job["days"], job["frames"])):
        if frame not in done:
            zt = mrg.frame_z(frame)
            t_tgt, nc = mrg.ray_hits(zt.reshape(4, mrg.GRID, mrg.GRID), origins, normals)
            done[frame] = (t_tgt - t_ref, zt[vidx] - z_ref, nc)
        gt_n[:, j], gt_z[:, j], n_cross[:, j] = done[frame]

    timedeltas = [timedelta(days=int(d - job["ref_day"])) for d in job["days"]]
    an = py4dgeo.SpatiotemporalAnalysis(str(out_zip), force=True)
    an.reference_epoch = py4dgeo.Epoch(origins, timestamp=SCHEDULE_START + timedelta(days=job["ref_day"]))
    an.corepoints = origins
    an.timedeltas = timedeltas
    an.distances = gt_n
    an.m3c2 = None
    an.uncertainties = np.full(gt_n.shape, np.nan, dtype=UNC_DTYPE)
    np.savez_compressed(out_zip.with_suffix(".npz"), normals=normals, t_reference=t_ref, gt_z=gt_z,
                        n_cross=n_cross, vertex_index=vidx, target_frames=np.array(job["frames"]),
                        days=np.array(job["days"]), reference_frame=ref_frame)

    row = dict(id=job["id"], schedule=job["schedule"], ref_day=job["ref_day"], ref_frame=ref_frame,
               n_corepoints=len(origins), n_targets=n_t, distinct_frames=len(done),
               t_ref_max_mm=float(1000 * np.nanmax(np.abs(t_ref))),
               nan_pct=float(100 * np.isnan(gt_n).mean()),
               multi_hit_pct=float(100 * (n_cross > 1).mean()),
               max_abs_gt_n_cm=float(100 * np.nanmax(np.abs(gt_n))),
               seconds=round(time.time() - t0, 1),
               datasets=" ".join(job["datasets"]))
    print(f"{job['id']:22s} {row['seconds']:5.0f} s  ref frame {ref_frame:2d}  "
          f"{len(done):2d} distinct frames  |t_ref| max {row['t_ref_max_mm']:6.1f} mm  "
          f"NaN {row['nan_pct']:.2f} %  multi-hit {row['multi_hit_pct']:.2f} %")
    job.update(gt_n=gt_n, gt_z=gt_z, origins=origins)
    return row


# ---------------------------------------------------------------- check figure
def plot_check(jobs, path):
    built = [j for j in jobs if "gt_n" in j]
    if not built:
        return
    blocks = mrg.block_of(built[0]["origins"])
    fig, axs = plt.subplots(1, len(built), figsize=(2.6 * len(built), 3.0), constrained_layout=True,
                            squeeze=False)
    for ax, job in zip(axs[0], built):
        j = int(np.nanargmax(np.nanmax(np.abs(job["gt_n"]), axis=0)))   # the target that moves most
        for name, colour in zip(mrg.BLOCK_NAMES, ("#D9661F", "#028090", "#64A0C8", "#5B6270")):
            m = blocks == name
            ax.plot(100 * job["gt_z"][m, j], 100 * job["gt_n"][m, j], ".", ms=1, color=colour,
                    label=name, rasterized=True)
        lim = 100 * np.nanmax(np.abs(job["gt_z"][:, j])) * 1.05 + 1
        ax.plot([-lim, lim], [-lim, lim], "k-", lw=0.6)
        ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal")
        ax.set_title(f"{job['id']}\nday {job['days'][j]}", fontsize=8)
        ax.set_xlabel("GT_z [cm]", fontsize=8); ax.set_ylabel("GT_n [cm]", fontsize=8)
        ax.tick_params(labelsize=7)
    axs[0][0].legend(fontsize=7, markerscale=6, loc="upper left")
    fig.suptitle("along-normal vs vertical truth; the line is y = x", fontsize=9)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    OUT_DIR.mkdir(exist_ok=True)
    jobs = archive_jobs()
    if ONLY is not None:
        jobs = [j for j in jobs if j["id"] in ONLY]
    n_ds = sum(len(j["datasets"]) for j in jobs)
    print(f"{len(jobs)} ground-truth archives for {n_ds} datasets\n")

    vidx = np.loadtxt(COREPOINT_FILE, delimiter=",", skiprows=1, usecols=0, dtype=np.int64)
    print(f"core points: {len(vidx):,} mesh vertices (from {COREPOINT_FILE.name})\n")

    rows = [r for r in (build(j, vidx) for j in jobs) if r is not None]
    if rows:
        with (OUT_DIR / "summary.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader(); w.writerows(rows)
    plot_check(jobs, OUT_DIR / "gt_n_vs_gt_z.png")

    # per-block comparison of the two truth definitions, on the target that moves most
    built = [j for j in jobs if "gt_n" in j]
    if built:
        blocks = mrg.block_of(built[0]["origins"])
        print(f"\n{'archive':22s} {'day':>4s} " + " ".join(f"{b[:5]:>13s}" for b in mrg.BLOCK_NAMES))
        print(" " * 28 + " ".join(f"{'|GTn-GTz| cm':>13s}" for _ in mrg.BLOCK_NAMES))
        for job in built:
            j = int(np.nanargmax(np.nanmax(np.abs(job["gt_n"]), axis=0)))
            cells = []
            for name in mrg.BLOCK_NAMES:
                m = blocks == name
                cells.append(f"{100 * np.nanmean(np.abs(job['gt_n'][m, j] - job['gt_z'][m, j])):13.2f}")
            print(f"{job['id']:22s} {job['days'][j]:4d} " + " ".join(cells))
    print(f"\nwritten to {OUT_DIR}")


if __name__ == "__main__":
    main()
