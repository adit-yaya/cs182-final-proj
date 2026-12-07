"""Reproduce V1 spectral summaries and add compact best-LR/batch-size results."""
import argparse
import csv
import io
import json
import zipfile
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/final-analysis/v2-report"
BEST_ARCHIVES = sorted((ROOT.parent / "Downloads").glob("best_lr-20261207T014620Z-1-*.zip"))
BATCH_ARCHIVES = sorted((ROOT.parent / "Downloads").glob("cs182-muon-batch-size-20261207T063836Z-1-*.zip"))
SEEDS = (24, 25, 26)
STEPS = (1, 6, 60, 300, 600, 1500, 3000, 4500, 6000)
CASE_STEPS = (1, 60, 1500, 6000)
LABELS = dict(ns5="NS5", pe3="PE3", pe5="PE5", tikh_0="Exact polar",
              **{f"tikh_{v}": f"Tikh λ={v}" for v in ("1e-8", "1e-4", "1e-2")})
COLORS = dict(zip(LABELS, ("#1d5786", "#c24c26", "#199e92", "#20262d",
                           "#728749", "#9e67a1", "#8c6d31")))
V1_CUT = {"ns5": .002480860233540957, "pe3": .008193073987001599,
          "pe5": .001317823050864259}
METHOD_ORDER = list(LABELS)
METHOD_NAME = LABELS
METHOD_COLOR = COLORS


def write_csv(name, rows):
    if not rows:
        return
    with (OUT / f"{name}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def summarize(rows, key, metrics):
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in key)].append(r)
    out = []
    for k, rs in groups.items():
        d = dict(zip(key, k))
        for m in metrics:
            a = np.asarray([r[m] for r in rs], dtype=float)
            d[m] = float(np.mean(a))
        out.append(d)
    return out


def aggregate_seed_values(rows, method_keys, metrics):
    """First average matrices within seed, then report mean and sample SD over seeds."""
    per_seed = summarize(rows, method_keys + ["seed"], metrics)
    write_csv("v1_by_seed", per_seed)
    groups = defaultdict(list)
    for r in per_seed:
        groups[tuple(r[k] for k in method_keys)].append(r)
    result = []
    for key, rs in groups.items():
        row = dict(zip(method_keys, key), seed_count=len(rs))
        for metric in metrics:
            vals = np.asarray([r[metric] for r in rs], dtype=float)
            row[metric + "_mean"] = float(vals.mean())
            row[metric + "_sd_seed"] = float(vals.std(ddof=1)) if len(vals) > 1 else ""
        result.append(row)
    return per_seed, result


def best_files():
    files = {}
    for archive_path in BEST_ARCHIVES:
        with zipfile.ZipFile(archive_path) as z:
            for name in z.namelist():
                parts = Path(name).parts
                if len(parts) == 4 and parts[0] == "best_lr" and parts[-1] in ("results.json", "momenta.pt"):
                    key = tuple(parts[1:])
                    files[key] = (archive_path, name)
    for p in (ROOT / "results/final-analysis/best_lr").glob("*/*/*"):
        if p.name in ("results.json", "momenta.pt"):
            key = p.relative_to(ROOT / "results/final-analysis/best_lr").parts
            files.setdefault(key, (None, p))
    return files


def read_file(ref):
    archive, item = ref
    if archive is None:
        return item.read_bytes()
    with zipfile.ZipFile(archive) as z:
        return z.read(item)


def load_best_data():
    refs = best_files()
    metadata, snapshots = {}, {}
    for (folder, seed_dir, filename), ref in sorted(refs.items()):
        if filename != "results.json":
            continue
        j = json.loads(read_file(ref))
        method = folder.split("_lr")[0] if "_lr" in folder else "adam"
        metadata[method, int(j["seed"])] = j
    expected = {(m, s) for m in [*LABELS, "adam"] for s in SEEDS}
    if set(metadata) != expected:
        raise ValueError(f"best_lr results coverage mismatch: missing={expected-set(metadata)}, extra={set(metadata)-expected}")
    for key in sorted(expected - {("adam", s) for s in SEEDS}):
        method, seed = key
        folder = next(k[0] for k in refs if k[-1] == "results.json" and k[1] == f"seed{seed}" and k[0].startswith(method + "_lr"))
        snapshots[key] = refs[folder, f"seed{seed}", "momenta.pt"]
    return metadata, snapshots


def v1_stats(metadata, snapshot_refs):
    rows, hist_acc = [], defaultdict(list)
    for (method, seed), ref in snapshot_refs.items():
        snaps = torch.load(io.BytesIO(read_file(ref)), map_location="cpu", weights_only=True)
        for s in snaps:
            x, p, y = (s[k].detach().cpu().numpy() for k in ("normalized_sv", "projection", "output_sv"))
            r = dict(method=method, seed=seed, step=int(s["step"]), layer=s["layer"],
                     median_output_sv=float(np.median(y)), below_08=float(100*np.mean(y < .8)),
                     below_02=float(100*np.mean(y < .2)), above_12=float(100*np.mean(y > 1.2)))
            input_sv = s["input_sv"].detach().cpu().numpy()
            weights = input_sv / input_sv.sum()
            output_energy = float(y @ y)
            residual_energy = max(0., output_energy - float(p @ p))
            r.update(effective_rank=float(np.exp(-np.sum(weights * np.log(weights)))),
                     normalized_polar_error=float(np.sqrt((residual_energy + float((p-1) @ (p-1))) / len(y))),
                     relative_output_norm=float(np.sqrt(output_energy / len(y))))
            if method in V1_CUT:
                low = np.abs(p) < .8
                pre = x < V1_CUT[method]
                r["pre_cross_low_response"] = float(100*np.mean(low & pre))
                r["post_cross_undershoot"] = float(100*np.mean(low & ~pre))
            else:
                r["pre_cross_low_response"] = np.nan
                r["post_cross_undershoot"] = np.nan
            rows.append(r)
            if int(s["step"]) in CASE_STEPS:
                hist_acc[method, seed, int(s["step"]), "input"].append(x.astype(np.float32))
                hist_acc[method, seed, int(s["step"]), "output"].append(y.astype(np.float32))
        del snaps
    hist_values = {key: np.concatenate(parts) for key, parts in hist_acc.items()}
    write_csv("v1_matrix_statistics", rows)
    v1metrics = ("median_output_sv", "below_08", "below_02", "above_12", "pre_cross_low_response",
                 "post_cross_undershoot", "effective_rank", "normalized_polar_error", "relative_output_norm")
    per_seed, summary = aggregate_seed_values(rows, ["method"], v1metrics)
    write_csv("v1_summary", summary)
    loss_rows = []
    for method in LABELS:
        for seed in SEEDS:
            j = metadata[method, seed]
            ns = metadata["ns5", seed]
            final = j["validation_losses"][-1]["loss"]
            baseline = ns["validation_losses"][-1]["loss"]
            loss_rows.append(dict(method=method, seed=seed, final_validation_loss=final,
                                  paired_delta_vs_ns5=final-baseline, muon_lr=j["muon_lr"],
                                  validation_sha256=j["validation_sha256"],
                                  validation_tokens=j["validation_losses"][-1]["tokens"],
                                  evaluation_batches=j["eval_batches"]))
    write_csv("best_lr_final_loss_by_seed", loss_rows)
    loss_summary = aggregate_seed_values(loss_rows, ["method"], ("final_validation_loss", "paired_delta_vs_ns5"))[1]
    write_csv("best_lr_final_loss_summary", loss_summary)
    plot_v1_summary(summary)
    plot_best_lr_training_loss(metadata)
    plot_histograms(hist_values)
    return rows, summary, hist_values


def plot_best_lr_training_loss(metadata):
    """Updated V1 training-loss figure; 25-step moving average, mean ± seed SD."""
    fig, ax = plt.subplots(figsize=(9.5, 5.2), layout="constrained")
    window=25
    for method in METHOD_ORDER:
        curves=[]
        for seed in SEEDS:
            a=np.asarray(metadata[method,seed]["losses"],dtype=float)
            curves.append(np.convolve(a,np.ones(window)/window,mode="valid"))
        curves=np.asarray(curves)
        x=np.arange(window,window+curves.shape[1])
        mean=curves.mean(axis=0); sd=curves.std(axis=0,ddof=1)
        ax.plot(x,mean,color=METHOD_COLOR[method],label=METHOD_NAME[method],lw=1.3)
        ax.fill_between(x,mean-sd,mean+sd,color=METHOD_COLOR[method],alpha=.10,lw=0)
    ax.set(xlabel="Training step",ylabel="25-step mean training loss",title="Best-LR training trajectories · mean ± seed SD")
    ax.grid(alpha=.18); ax.legend(ncol=2,fontsize=8,frameon=False)
    save(fig,"best_lr_training_loss.png")


def plot_v1_summary(summary):
    methods = [m for m in METHOD_ORDER]
    rows = {r["method"]: r for r in summary}
    fig, axes = plt.subplots(1, 4, figsize=(15, 4.5), layout="constrained")
    keys = ["median_output_sv", "below_08", "below_02", "above_12"]
    titles = ["Median output SV", "Output SV < 0.8", "Output SV < 0.2", "Output SV > 1.2"]
    for ax, key, title in zip(axes, keys, titles):
        means = [rows[m][key+"_mean"] for m in methods]
        sd = [rows[m][key+"_sd_seed"] for m in methods]
        ax.bar(np.arange(len(methods)), means, color=[METHOD_COLOR[m] for m in methods], alpha=.85)
        ax.errorbar(np.arange(len(methods)), means, yerr=sd, fmt="none", ecolor="#202020", capsize=2, lw=1)
        ax.set(title=title, xticks=np.arange(len(methods)), xticklabels=[METHOD_NAME[m] for m in methods])
        ax.tick_params(axis="x", labelrotation=45, labelsize=8)
        ax.grid(axis="y", alpha=.2)
    axes[0].set_ylabel("Per-seed mean over matrices and checkpoints")
    axes[1].set_ylabel("Percent of output directions")
    fig.suptitle("V1 spectral statistics reproduced on best_lr · bars = three-seed mean, whiskers = seed SD")
    save(fig, "v1_statistics.png")


def save(fig, name):
    fig.savefig(OUT / name, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_histograms(values):
    all_input = np.concatenate([v for (*_, kind), v in values.items() if kind == "input"])
    all_output = np.concatenate([v for (*_, kind), v in values.items() if kind == "output"])
    input_edges = np.geomspace(max(float(all_input.min()), 1e-12), float(all_input.max()) * (1 + 1e-10), 81)
    output_edges = np.linspace(min(0., float(all_output.min())), float(all_output.max()) * (1 + 1e-10), 81)
    grid_in = np.geomspace(input_edges[0], input_edges[-1], 300)
    grid_out = np.linspace(output_edges[0], output_edges[-1], 300)
    hist_rows, ecdf_rows = [], []
    compact_output = {}
    families = [("Polynomial", ["ns5", "pe3", "pe5"]),
                ("Tikhonov / polar", [m for m in METHOD_ORDER if m.startswith("tikh_")])]
    for quantity, edges, grid in (("input", input_edges, grid_in), ("output", output_edges, grid_out)):
        fig, axes = plt.subplots(4, 4, figsize=(17, 12), layout="constrained", sharex="col")
        for col, step in enumerate(CASE_STEPS):
            for family_index, (family, methods) in enumerate(families):
                hist_ax = axes[family_index*2, col]
                ecdf_ax = axes[family_index*2+1, col]
                for method in methods:
                    seed_hists = []
                    seed_cdfs = []
                    for seed in SEEDS:
                        a = values[method, seed, step, quantity]
                        counts, _ = np.histogram(a, bins=edges)
                        probs = counts / counts.sum()
                        seed_hists.append(probs)
                        seed_cdfs.append(np.searchsorted(np.sort(a), grid, side="right") / len(a))
                        for i, p in enumerate(probs):
                            hist_rows.append(dict(quantity=quantity, family=family, method=method, seed=seed,
                                                  step=step, bin_left=edges[i], bin_right=edges[i+1], fraction=p))
                        for x, p in zip(grid, seed_cdfs[-1]):
                            ecdf_rows.append(dict(quantity=quantity, family=family, method=method, seed=seed,
                                                 step=step, x=x, ecdf=float(p)))
                    mean_hist = np.mean(seed_hists, axis=0)
                    mean_cdf = np.mean(seed_cdfs, axis=0)
                    if quantity == "output" and step in (1, 6000):
                        compact_output[method, step] = (np.asarray(seed_hists), np.asarray(seed_cdfs))
                    color = METHOD_COLOR[method]
                    hist_ax.stairs(mean_hist, edges, color=color, label=METHOD_NAME[method], lw=1.5)
                    ecdf_ax.plot(grid, mean_cdf, color=color, label=METHOD_NAME[method], lw=1.5)
                    if len(SEEDS) > 1:
                        c = np.asarray(seed_cdfs)
                        ecdf_ax.fill_between(grid, c.min(axis=0), c.max(axis=0), color=color, alpha=.08, lw=0)
                hist_ax.set_title(f"Step {step}" if family_index == 0 else f"{family} · step {step}")
                hist_ax.set_ylabel(f"{family}\nFraction / bin" if col == 0 else "Fraction / bin")
                ecdf_ax.set_ylabel("ECDF")
                ecdf_ax.set_ylim(0, 1)
                for ax in (hist_ax, ecdf_ax):
                    ax.grid(alpha=.18)
                if quantity == "input":
                    for ax in (hist_ax, ecdf_ax): ax.set_xscale("log")
                else:
                    for ax in (hist_ax, ecdf_ax):
                        ax.axvline(.8, color="#666666", ls="--", lw=.9)
                        ax.axvline(1, color="#111111", ls=":", lw=.9)
                ecdf_ax.set_xlabel("Normalized input singular value" if quantity == "input" else "Output singular value")
        for famidx, (_, methods) in enumerate(families):
            axes[famidx*2, -1].legend(frameon=False, fontsize=8, loc="best")
        title = "Normalized input singular values" if quantity == "input" else "Output singular values"
        fig.suptitle(f"{title} · all matrices pooled within each seed; line = seed mean, shading = seed range")
        save(fig, f"{quantity}_hist_ecdf.png")
    for steps, name in (((1, 6000), "output_sv_steps1_6000_compact.png"),
                        ((6000,), "output_sv_step6000_compact.png")):
        fig, axes = plt.subplots(4, len(steps),
                                 figsize=(7.3, 8.2) if len(steps) == 2 else (5.5, 7.6),
                                 sharex=True, layout="constrained")
        if len(steps) == 1:
            axes = axes.reshape(4, 1)
        hist_max = max(hist.max() for hist, _ in compact_output.values())
        for family_index, (family, methods) in enumerate(families):
            for col, step in enumerate(steps):
                hist_ax, ecdf_ax = axes[family_index*2, col], axes[family_index*2+1, col]
                for method in methods:
                    seed_hists, seed_cdfs = compact_output[method, step]
                    color = METHOD_COLOR[method]
                    hist_ax.stairs(seed_hists.mean(axis=0), output_edges, color=color,
                                   label=METHOD_NAME[method], lw=1.65)
                    ecdf_ax.plot(grid_out, seed_cdfs.mean(axis=0), color=color,
                                 label=METHOD_NAME[method], lw=1.65)
                    ecdf_ax.fill_between(grid_out, seed_cdfs.min(axis=0), seed_cdfs.max(axis=0),
                                         color=color, alpha=.09, lw=0)
                for ax in (hist_ax, ecdf_ax):
                    ax.axvline(.8, color="#666666", ls="--", lw=.9)
                    ax.axvline(1., color="#222222", ls=":", lw=.9)
                    ax.set_xlim(output_edges[0], output_edges[-1])
                    ax.grid(alpha=.16)
                hist_ax.set_ylim(0, hist_max * 1.05)
                ecdf_ax.set_ylim(0, 1)
                hist_ax.set_title(f"{family} · step {step}", fontsize=9)
                hist_ax.set_ylabel("Fraction per bin" if col == 0 else "")
                ecdf_ax.set_ylabel("ECDF" if col == 0 else "")
                ecdf_ax.set_xlabel("Output singular value")
                hist_ax.legend(frameon=False, fontsize=7.3, loc="upper right")
        fig.suptitle("Batch 24 output singular values · all captured matrices pooled within seed\n"
                     "Lines = mean across seeds; ECDF shading = seed range", fontsize=11)
        save(fig, name)
    write_csv("histogram_bins", hist_rows)
    write_csv("ecdf_grid", ecdf_rows)


def collect_batch():
    runs, matrix_rows, hist_acc = {}, [], defaultdict(list)
    seen = {}
    for archive_path in BATCH_ARCHIVES:
        with zipfile.ZipFile(archive_path) as z:
            for name in z.namelist():
                if not name.endswith(("results.json", "momenta.pt")):
                    continue
                parts = Path(name).parts
                if len(parts) != 4 or parts[0] != "cs182-muon-batch-size":
                    continue
                folder, seed_dir, filename = parts[1:]
                identity = (folder, seed_dir, filename)
                info=z.getinfo(name)
                stamp=(info.CRC,info.file_size)
                # A multi-part archive may repeat directory entries; byte-identical files are harmless.
                if identity in seen:
                    if seen[identity] != stamp:
                        raise ValueError(f"Conflicting batch archive member {name}")
                    continue
                seen[identity] = stamp
                data = z.read(name)
                run = json.loads(data) if filename == "results.json" else None
                if filename == "results.json":
                    b = int(run["batch"])
                    method = folder.split("_lr")[0]
                    runs[b, method, int(run["seed"])] = run
                else:
                    folderbits = folder.split("_lr")[0]
                    b = int(folder.split("_b")[1].split("_")[0])
                    seed = int(seed_dir[4:])
                    method=folderbits
                    snaps=torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
                    if len(snaps)!=24*len(STEPS):
                        raise ValueError(f"unexpected batch capture size {(b,method,seed)}: {len(snaps)}")
                    for snap in snaps:
                        x=snap["normalized_sv"].numpy(); p=snap["projection"].numpy()
                        y=snap["output_sv"].numpy(); inp=snap["input_sv"].numpy(); rank=len(y)
                        norm2=float(y@y); residual2=max(0.,norm2-float(p@p))
                        polar2=residual2+float((p-1)@(p-1)); low=np.abs(p)<.8
                        post=np.mean(low & (x>=V1_CUT[method])) if method in V1_CUT else np.nan
                        matrix_rows.append(dict(batch=b,method=method,seed=seed,step=int(snap["step"]),layer=snap["layer"],
                            median_input_sv=float(np.median(x)),stable_rank=float((inp@inp)/(inp.max()**2)),
                            effective_rank=float(np.exp(-np.sum((inp/inp.sum())*np.log(inp/inp.sum())))),
                            output_median=float(np.median(y)),below_08=float(np.mean(y<.8)),below_02=float(np.mean(y<.2)),
            above_12=float(np.mean(y>1.2)),post_cross_undershoot=float(100*post),output_norm=float(np.sqrt(norm2)),
                            relative_output_norm=float(np.sqrt(norm2/rank)),normalized_polar_error=float(np.sqrt(polar2/rank)),
                            residual_energy_fraction=float(residual2/norm2) if norm2 else 0.,
                            top10_input_energy=float(np.sum(inp[:10]**2)/np.sum(inp**2))))
                        if int(snap["step"]) in (1,1500,6000):
                            for kind,arr in (("input",x),("output",y)):
                                hist_acc[b,method,seed,int(snap["step"]),kind].append(arr.astype(np.float32))
                    del snaps
    expected = {(b,m,s) for b in (4,96) for m in ("ns5","pe5","tikh_0","tikh_1e-8") for s in SEEDS}
    if set(runs) != expected or len(seen) != 48:
        raise ValueError(f"batch coverage missing results={expected-set(runs)}, extra={set(runs)-expected}, members={len(seen)}")
    hist_values = {key: np.concatenate(parts) for key, parts in hist_acc.items()}
    return runs, matrix_rows, hist_values


def batch_spectra(rows, hist_values):
    if len(rows) != 2*24*3*4*len(STEPS):
        raise ValueError(f"unexpected matrix row count for batch spectra: {len(rows)}")
    for r in rows:
        if r["step"] not in STEPS:
            raise ValueError("unrecognized batch capture step")
    write_csv("batch_native_matrix_statistics", rows)
    metrics = ("median_input_sv","stable_rank","effective_rank","output_median","below_08","below_02","above_12",
               "post_cross_undershoot","relative_output_norm","normalized_polar_error","residual_energy_fraction","top10_input_energy")
    seed_rows = summarize(rows, ["batch","method","seed","step"], metrics)
    write_csv("batch_native_by_seed", seed_rows)
    summary = aggregate_seed_values(seed_rows, ["batch","method","step"], metrics)[1]
    write_csv("batch_native_summary", summary)
    summary = add_batch24_summary(summary)
    write_csv("batch_spectral_summary", summary)
    plot_batch_spectra(summary)
    plot_batch_histograms(hist_values)
    return rows, seed_rows, summary


def add_batch24_summary(summary):
    """Summarize batch-24 captures from the same best-LR archive as the V1 table."""
    v1 = list(csv.DictReader((OUT / "v1_matrix_statistics.csv").open()))
    merged=[]
    for r in v1:
        if r["method"] not in ("ns5","pe5","tikh_0","tikh_1e-8"):
            continue
        merged.append(dict(batch=24,method=r["method"],seed=int(r["seed"]),step=int(r["step"]),
            effective_rank=float(r["effective_rank"]),below_08=float(r["below_08"])/100,
            normalized_polar_error=float(r["normalized_polar_error"]),
            relative_output_norm=float(r["relative_output_norm"]),
            post_cross_undershoot=float(r["post_cross_undershoot"])))
    metrics=("effective_rank","below_08","normalized_polar_error","relative_output_norm","post_cross_undershoot")
    seed=summarize(merged,["batch","method","seed","step"],metrics)
    summary24=aggregate_seed_values(seed,["batch","method","step"],metrics)[1]
    for r in summary:
        for metric in metrics:
            r[metric+"_mean"],r[metric+"_sd_seed"] = r.get(metric+"_mean",np.nan),r.get(metric+"_sd_seed",np.nan)
    return summary + summary24


def batch_losses(runs, best_meta):
    val = {}
    metadata = []
    for (batch, method, seed), r in runs.items():
        val[batch, method, seed] = {int(row["step"]): row for row in r["validation_losses"]}
        metadata.append(dict(batch=batch,method=method,seed=seed,muon_lr=r["muon_lr"],
            training_tokens=r["training_tokens"],validation_sha256=r["validation_sha256"],
            validation_tokens=r["validation_losses"][0]["tokens"],eval_batches=r["eval_batches"],
            eval_every=r["eval_every"],train_sha256=r["train_sha256"],source_sha256=json.dumps(r["source_sha256"],sort_keys=True)))
    common_methods = ("ns5", "pe5", "tikh_0", "tikh_1e-8")
    for (method, seed), r in best_meta.items():
        if method not in common_methods:
            continue
        val[24, method, seed] = {int(row["step"]): row for row in r["validation_losses"]}
        metadata.append(dict(batch=24,method=method,seed=seed,muon_lr=r["muon_lr"],
            training_tokens=r["training_tokens"],validation_sha256=r["validation_sha256"],
            validation_tokens=r["validation_losses"][0]["tokens"],eval_batches=r["eval_batches"],
            eval_every=r["eval_every"],train_sha256=r["train_sha256"],source_sha256=json.dumps(r["source_sha256"],sort_keys=True)))
    write_csv("batch_run_metadata", metadata)
    rows=[]
    for (b,m,s), trace in val.items():
        for step, obs in trace.items():
            base=val[b,"ns5",s][step]
            validation_hash = runs[b,m,s]["validation_sha256"] if b != 24 else best_meta[m,s]["validation_sha256"]
            rows.append(dict(batch=b,method=m,seed=s,step=step,tokens_seen=step*b*512,
                             loss=obs["loss"],paired_delta_vs_ns5=obs["loss"]-base["loss"],
                             validation_tokens=obs["tokens"],validation_sha256=validation_hash))
    write_csv("batch_paired_validation", rows)
    summary=[]
    group=defaultdict(list)
    for r in rows: group[r["batch"],r["method"],r["step"]].append(r)
    for (b,m,t),rs in sorted(group.items()):
        a=np.array([r["paired_delta_vs_ns5"] for r in rs])
        byseed={int(r["seed"]):float(r["paired_delta_vs_ns5"]) for r in rs}
        summary.append(dict(batch=b,method=m,step=t,tokens_seen=t*b*512,n_seeds=len(a),
            delta_mean=a.mean(),delta_sd_seed=a.std(ddof=1) if len(a)>1 else "",
            seed24=byseed.get(24,""),seed25=byseed.get(25,""),seed26=byseed.get(26,"")))
    write_csv("batch_paired_summary", summary)
    stage_rows=[]
    for b in (4,24,96):
        for m in ("pe5","tikh_0","tikh_1e-8"):
            for start,end in ((100,1500),(1500,6000)):
                per_seed=[]
                for seed in SEEDS:
                    seq=sorted((r for r in rows if r["batch"]==b and r["method"]==m and r["seed"]==seed
                                and start<=r["step"]<=end),key=lambda r:r["step"])
                    x=np.array([r["step"] for r in seq],dtype=float)
                    y=np.array([r["paired_delta_vs_ns5"] for r in seq],dtype=float)
                    per_seed.append(float(np.trapezoid(y,x)/(end-start)))
                stage_rows.append(dict(batch=b,method=m,start_step=start,end_step=end,
                    mean_delta=np.mean(per_seed),sd_seed=np.std(per_seed,ddof=1),
                    seed24=per_seed[0],seed25=per_seed[1],seed26=per_seed[2]))
    write_csv("batch_stage_paired_summary",stage_rows)
    matched=[]
    batches=(4,24,96)
    for i,b1 in enumerate(batches):
        for b2 in batches[i+1:]:
            for s in SEEDS:
                for m in ("ns5","pe5","tikh_0","tikh_1e-8"):
                    t1=set(val.get((b1,m,s),{}))
                    t2=set(val.get((b2,m,s),{}))
                    # Exact token matches, regardless of whether validation checkpoints align by step.
                    bytok1={t*b1*512:t for t in t1}
                    bytok2={t*b2*512:t for t in t2}
                    for tok in sorted(bytok1.keys()&bytok2.keys()):
                        l1=val[b1,m,s][bytok1[tok]]["loss"]
                        l2=val[b2,m,s][bytok2[tok]]["loss"]
                        h1=runs[b1,m,s]["validation_sha256"] if b1!=24 else best_meta[m,s]["validation_sha256"]
                        h2=runs[b2,m,s]["validation_sha256"] if b2!=24 else best_meta[m,s]["validation_sha256"]
                        matched.append(dict(batch_a=b1,step_a=bytok1[tok],batch_b=b2,step_b=bytok2[tok],seed=s,method=m,
                            tokens_seen=tok,loss_a=l1,loss_b=l2,validation_hash_a=h1,validation_hash_b=h2,
                            validation_hashes_match=h1==h2))
    write_csv("batch_exact_token_matches", matched)
    plot_batch_losses(rows)
    return rows, summary, matched


def plot_batch_losses(rows):
    fig,axes=plt.subplots(1,3,figsize=(15,4.5),layout="constrained",sharey=True)
    for ax,b in zip(axes,(4,24,96)):
        for m in ("pe5","tikh_0","tikh_1e-8"):
            rs=[r for r in rows if r["batch"]==b and r["method"]==m]
            steps=sorted({r["step"] for r in rs})
            mat=np.array([[next(r["paired_delta_vs_ns5"] for r in rs if r["seed"]==s and r["step"]==t) for t in steps] for s in SEEDS])
            ax.plot(steps,mat.mean(0),color={"pe5":"#199e92","tikh_0":"#20262d","tikh_1e-8":"#9e67a1"}[m],label={"pe5":"PE5","tikh_0":"Exact polar","tikh_1e-8":"Tikh λ=1e−8"}[m])
            for seedrow in mat: ax.plot(steps,seedrow,color={"pe5":"#199e92","tikh_0":"#20262d","tikh_1e-8":"#9e67a1"}[m],alpha=.14,lw=.7)
        ax.axhline(0,color=".3",lw=.8); ax.axvline(1500,color=".5",ls=":",lw=.9)
        ax.set(title=f"Batch {b}",xlabel="Training steps",xlim=(100,6000)); ax.grid(alpha=.17)
    axes[0].set_ylabel("Paired validation loss difference vs NS5\n(negative favors comparison method)")
    axes[-1].legend(fontsize=8,frameon=False)
    fig.suptitle("Within-batch paired trajectories · thin lines are seeds · batch-24 uses best-LR runs")
    save(fig,"batch_paired_loss.png")


def plot_batch_spectra(summary):
    metrics=[("effective_rank_mean","Input effective rank"),("below_08_mean","Output SV < 0.8 (fraction)"),
             ("normalized_polar_error_mean","Normalized polar error"),("post_cross_undershoot_mean","V1 post-cross undershoot")]
    steps=CASE_STEPS
    fig,axes=plt.subplots(4,4,figsize=(15,11),layout="constrained",sharex=True)
    names={"ns5":"NS5","pe5":"PE5","tikh_0":"Exact polar","tikh_1e-8":"Tikh λ=1e−8"}
    c={"ns5":"#1d5786","pe5":"#199e92","tikh_0":"#20262d","tikh_1e-8":"#9e67a1"}
    for j,(key,title) in enumerate(metrics):
        for i,t in enumerate(steps):
            ax=axes[j,i]
            for m in names:
                rr=[r for r in summary if r["method"]==m and r["step"]==t]
                rr=sorted(rr,key=lambda r:r["batch"])
                ax.plot([r["batch"] for r in rr],[r[key] for r in rr],"o-",color=c[m],label=names[m],lw=1.4,ms=3)
            if j==0: ax.set_title(f"Step {t}")
            if i==0: ax.set_ylabel(title)
            if j==3: ax.set_xlabel("Batch size")
            ax.set_xscale("log",base=2); ax.set_xticks([4,24,96],labels=["4","24","96"]); ax.grid(alpha=.16)
    axes[0,-1].legend(fontsize=7,frameon=False)
    fig.suptitle("Native spectral diagnostics by batch · equally weighted matrix means, then seed means")
    save(fig,"batch_spectral_changes.png")


def plot_batch_histograms(values):
    maps=("ns5","pe5","tikh_0","tikh_1e-8")
    steps=(1,1500,6000)
    for quantity in ("input","output"):
        all_values=np.concatenate([v for (*_,kind),v in values.items() if kind==quantity])
        if quantity=="input":
            lo=max(float(all_values.min()),1e-12); hi=float(all_values.max())*(1+1e-10)
            edges=np.geomspace(lo,hi,71); grid=np.geomspace(lo,hi,260)
        else:
            lo=min(0.,float(all_values.min())); hi=float(all_values.max())*(1+1e-10)
            edges=np.linspace(lo,hi,71); grid=np.linspace(lo,hi,260)
        fig,axes=plt.subplots(6,4,figsize=(15,13),layout="constrained",sharex="col")
        for i,t in enumerate(steps):
            for j,m in enumerate(maps):
                hax,eax=axes[2*i,j],axes[2*i+1,j]
                for b,color,label in ((4,"#c24c26","4"),(24,"#1d5786","24"),(96,"#199e92","96")):
                    hists=[]; cdfs=[]
                    for seed in SEEDS:
                        a=values[b,m,seed,t,quantity]
                        counts,_=np.histogram(a,bins=edges); hists.append(counts/counts.sum())
                        cdfs.append(np.searchsorted(np.sort(a),grid,side="right")/len(a))
                    hax.stairs(np.mean(hists,axis=0),edges,color=color,label=f"Batch {label}",lw=1.4)
                    avg=np.mean(cdfs,axis=0)
                    eax.plot(grid,avg,color=color,label=f"Batch {label}",lw=1.4)
                    cs=np.asarray(cdfs)
                    eax.fill_between(grid,cs.min(0),cs.max(0),color=color,alpha=.07,lw=0)
                if quantity=="input":
                    hax.set_xscale("log"); eax.set_xscale("log")
                else:
                    for ax in (hax,eax):
                        ax.axvline(.8,color=".45",ls="--",lw=.8); ax.axvline(1,color=".2",ls=":",lw=.8)
                if i==0: hax.set_title(METHOD_NAME[m])
                hax.set_ylabel(f"Step {t}\nFraction / bin" if j==0 else "Fraction / bin")
                eax.set_ylabel("ECDF" if j==0 else "")
                eax.set_xlabel("Normalized input SV" if quantity=="input" else "Output SV")
                for ax in (hax,eax): ax.grid(alpha=.16)
                eax.set_ylim(0,1)
        axes[0,-1].legend(frameon=False,fontsize=8)
        fig.suptitle(f"Batch-size {quantity} distributions · seed-averaged; shading shows seed range")
        save(fig,f"batch_{quantity}_hist_ecdf.png")


def main():
    global OUT, BEST_ARCHIVES, BATCH_ARCHIVES
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--best-archives",nargs="+",type=Path,default=BEST_ARCHIVES,
                        help="both best_lr export ZIP files (defaults to matching files in ../Downloads)")
    parser.add_argument("--batch-archives",nargs="+",type=Path,default=BATCH_ARCHIVES,
                        help="all batch-size export ZIP files (defaults to matching files in ../Downloads)")
    parser.add_argument("--out",type=Path,default=OUT,help="directory for tables, figures, and report")
    args=parser.parse_args()
    BEST_ARCHIVES=[p.resolve() for p in args.best_archives]
    BATCH_ARCHIVES=[p.resolve() for p in args.batch_archives]
    OUT=args.out.resolve()
    OUT.mkdir(parents=True, exist_ok=True)
    if not BEST_ARCHIVES or not BATCH_ARCHIVES:
        raise FileNotFoundError(f"Missing expected source archives: best={BEST_ARCHIVES}, batch={BATCH_ARCHIVES}")
    metadata, snapshot_refs = load_best_data()
    _, _, native_hist = v1_stats(metadata, snapshot_refs)
    runs, batch_matrix_rows, batch_hist = collect_batch()
    for (method,seed,step,kind),values in native_hist.items():
        if method in ("ns5","pe5","tikh_0","tikh_1e-8"):
            batch_hist[24,method,seed,step,kind]=values
    matrix, seeds, summary = batch_spectra(batch_matrix_rows, batch_hist)
    loss_rows, loss_summary, matched = batch_losses(runs, metadata)
    print(f"Saved V2 outputs to {OUT}")
    print(f"best_lr methods/seeds={len(metadata)}, spectral captures={len(snapshot_refs)}, batch runs={len(runs)}, batch matrix captures={len(batch_matrix_rows)}")
    print(f"batch validation rows={len(loss_rows)}, exact-token matches={len(matched)}")


if __name__ == "__main__":
    main()
