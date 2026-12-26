"""Evaluation utilities: pairing, deterministic split, PSNR/SSIM, timing, CSV export.

Ground Truth images are read ONLY here (for metrics) and in visualize.py (for figures).
Enhancement functions in methods.py never see them.

CLI (quick evaluation of the single-method ablation):
    python -m src.evaluate --limit 30
    python -m src.evaluate --check-benchmark      # consistency check vs. benchmark.py (first 100 sorted)
"""
from __future__ import annotations

import argparse
import csv
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from src import methods as M  # type: ignore
else:
    from . import methods as M

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
GT_DIR = ROOT / "data" / "reference"
N_TUNE = 150
SEED = 42
DEFAULT_WORKERS = max(1, (os.cpu_count() or 2) - 1)

METRIC_FIELDS = ["Method", "Role", "N", "Mean_PSNR", "Std_PSNR", "Mean_SSIM", "Std_SSIM",
                 "Delta_PSNR", "Delta_SSIM", "Avg_Time_ms"]


# ----------------------------------------------------------------------------------
# Data pairing and split
# ----------------------------------------------------------------------------------


def list_pairs(raw_dir: Path = RAW_DIR, gt_dir: Path = GT_DIR) -> list[str]:
    """Sorted list of file names present in both raw and reference folders."""
    raw = {f for f in os.listdir(raw_dir) if not f.startswith(".")}
    gt = {f for f in os.listdir(gt_dir) if not f.startswith(".")}
    return sorted(raw & gt)


def make_split(files: list[str], n_tune: int = N_TUNE, seed: int = SEED) -> tuple[list[str], list[str]]:
    """Deterministic shuffle (seed) of the sorted list -> (tuning, test). Each subset is re-sorted."""
    files = sorted(files)
    perm = np.random.default_rng(seed).permutation(len(files))
    shuffled = [files[i] for i in perm]
    return sorted(shuffled[:n_tune]), sorted(shuffled[n_tune:])


def load_pair(fname: str, raw_dir: Path = RAW_DIR, gt_dir: Path = GT_DIR) -> tuple[np.ndarray, np.ndarray]:
    raw_bgr = cv2.imread(str(Path(raw_dir) / fname), cv2.IMREAD_COLOR)
    gt_bgr = cv2.imread(str(Path(gt_dir) / fname), cv2.IMREAD_COLOR)
    if raw_bgr is None or gt_bgr is None:
        raise IOError(f"Cannot read pair: {fname}")
    if raw_bgr.shape != gt_bgr.shape:
        gt_bgr = cv2.resize(gt_bgr, (raw_bgr.shape[1], raw_bgr.shape[0]), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(raw_bgr, cv2.COLOR_BGR2RGB), cv2.cvtColor(gt_bgr, cv2.COLOR_BGR2RGB)


def load_raw(fname: str, raw_dir: Path = RAW_DIR) -> np.ndarray:
    return cv2.cvtColor(cv2.imread(str(Path(raw_dir) / fname), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def compute_metrics(gt: np.ndarray, out: np.ndarray) -> tuple[float, float]:
    return (float(psnr(gt, out, data_range=255)),
            float(ssim(gt, out, channel_axis=2, data_range=255)))


# ----------------------------------------------------------------------------------
# Parallel per-image evaluation
# ----------------------------------------------------------------------------------

_CTX: dict = {}


def _init_worker(raw_dir: str, gt_dir: str) -> None:
    cv2.setNumThreads(1)  # avoid oversubscription between processes
    _CTX["raw_dir"], _CTX["gt_dir"] = raw_dir, gt_dir


def _eval_one(args):
    fname, methods = args
    raw, gt = load_pair(fname, _CTX["raw_dir"], _CTX["gt_dir"])
    res = {}
    for name, steps in methods.items():
        out = M.apply_pipeline(raw, steps)  # enhancement sees the RAW image only
        res[name] = compute_metrics(gt, out)
    return fname, res


def evaluate_methods(files: list[str], methods: dict[str, list[dict]], workers: int = DEFAULT_WORKERS,
                     raw_dir: Path = RAW_DIR, gt_dir: Path = GT_DIR, desc: str = "") -> dict:
    """Returns {"files": [...], "scores": {name: {"psnr": arr, "ssim": arr}}} aligned to `files`."""
    files = list(files)
    tasks = [(f, methods) for f in files]
    results: dict[str, dict] = {}
    t0 = time.perf_counter()
    step_print = max(1, len(files) // 10)
    print(f"  [{desc}] {len(methods)} methods x {len(files)} images (workers={workers})", flush=True)

    def _collect(it):
        for i, (fname, res) in enumerate(it, 1):
            results[fname] = res
            if i % step_print == 0 or i == len(files):
                print(f"    {i}/{len(files)}  ({time.perf_counter() - t0:.1f}s)", flush=True)

    if workers <= 1:
        _init_worker(str(raw_dir), str(gt_dir))
        _collect(map(_eval_one, tasks))
    else:
        ctx = mp.get_context("spawn")
        with ctx.Pool(workers, initializer=_init_worker, initargs=(str(raw_dir), str(gt_dir))) as pool:
            _collect(pool.imap_unordered(_eval_one, tasks, chunksize=1))

    scores = {name: {"psnr": np.array([results[f][name][0] for f in files]),
                     "ssim": np.array([results[f][name][1] for f in files])} for name in methods}
    return {"files": files, "scores": scores}


def select(per_image: dict, files: list[str]) -> dict:
    """Restrict a per-image result to a subset of files."""
    idx = {f: i for i, f in enumerate(per_image["files"])}
    ii = np.array([idx[f] for f in files], dtype=int)
    return {"files": list(files),
            "scores": {n: {"psnr": s["psnr"][ii], "ssim": s["ssim"][ii]} for n, s in per_image["scores"].items()}}


def mean_scores(per_image: dict, name: str) -> tuple[float, float]:
    s = per_image["scores"][name]
    return float(np.mean(s["psnr"])), float(np.mean(s["ssim"]))


# ----------------------------------------------------------------------------------
# Timing (single core, no parallel noise)
# ----------------------------------------------------------------------------------


def timing_pass(files: list[str], methods: dict[str, list[dict]], n: int = 50, warmup: int = 3,
                raw_dir: Path = RAW_DIR) -> dict[str, float]:
    """Average enhancement time (ms/image) measured sequentially on ONE core.

    Images are pre-loaded (I/O excluded); each method is warmed up on `warmup` images first.
    """
    cv2.setNumThreads(1)
    imgs = [load_raw(f, raw_dir) for f in files[:n]]
    print(f"  [timing] {len(methods)} methods x {len(imgs)} images, single core, warmup={warmup}", flush=True)
    times = {}
    for name, steps in methods.items():
        for img in imgs[:warmup]:
            M.apply_pipeline(img, steps)
        ts = []
        for img in imgs:
            t = time.perf_counter()
            M.apply_pipeline(img, steps)
            ts.append((time.perf_counter() - t) * 1000.0)
        times[name] = float(np.mean(ts))
    return times


# ----------------------------------------------------------------------------------
# Summaries and export
# ----------------------------------------------------------------------------------


def summarize(per_image: dict, names: list[str], times_ms: dict | None = None, roles: dict | None = None,
              baseline: str = M.BASELINE_NAME) -> list[dict]:
    sc = per_image["scores"]
    bp, bs = mean_scores(per_image, baseline)
    rows = []
    for name in names:
        p, s = sc[name]["psnr"], sc[name]["ssim"]
        rows.append({
            "Method": name,
            "Role": (roles or {}).get(name, ""),
            "N": len(p),
            "Mean_PSNR": float(np.mean(p)),
            "Std_PSNR": float(np.std(p, ddof=1)) if len(p) > 1 else 0.0,
            "Mean_SSIM": float(np.mean(s)),
            "Std_SSIM": float(np.std(s, ddof=1)) if len(s) > 1 else 0.0,
            "Delta_PSNR": float(np.mean(p)) - bp,
            "Delta_SSIM": float(np.mean(s)) - bs,
            "Avg_Time_ms": (times_ms or {}).get(name, float("nan")),
        })
    return rows


def _fmt_val(k: str, v):
    if isinstance(v, float):
        if np.isnan(v):
            return ""
        if "SSIM" in k:
            return f"{v:.4f}"
        if k in ("Avg_Time_ms",):
            return f"{v:.2f}"
        return f"{v:.3f}"
    return v


def write_csv(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = fields or list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: _fmt_val(k, r.get(k, "")) for k in fields})


def write_per_image_csv(path: Path, per_image: dict, split_of: dict[str, str], names: list[str]) -> None:
    rows = []
    for i, f in enumerate(per_image["files"]):
        r = {"File": f, "Split": split_of.get(f, "")}
        for n in names:
            r[f"{n}|PSNR"] = f"{per_image['scores'][n]['psnr'][i]:.4f}"
            r[f"{n}|SSIM"] = f"{per_image['scores'][n]['ssim'][i]:.5f}"
        rows.append(r)
    write_csv(path, rows)


def rows_to_markdown(rows: list[dict], fields: list[str]) -> str:
    head = "| " + " | ".join(fields) + " |"
    sep = "|" + "|".join("---" if f in ("Method", "Role", "Family", "Stage", "Note") else "---:" for f in fields) + "|"
    body = ["| " + " | ".join(str(_fmt_val(f, r.get(f, ""))) for f in fields) + " |" for r in rows]
    return "\n".join([head, sep, *body])


def print_table(rows: list[dict], fields: list[str] | None = None) -> None:
    fields = fields or ["Method", "Mean_PSNR", "Std_PSNR", "Mean_SSIM", "Std_SSIM", "Delta_PSNR", "Delta_SSIM", "Avg_Time_ms"]
    widths = {f: max(len(f), *(len(str(_fmt_val(f, r.get(f, "")))) for r in rows)) for f in fields}
    print("  " + " | ".join(f.ljust(widths[f]) if f == "Method" else f.rjust(widths[f]) for f in fields))
    print("  " + "-+-".join("-" * widths[f] for f in fields))
    for r in rows:
        print("  " + " | ".join(str(_fmt_val(f, r.get(f, ""))).ljust(widths[f]) if f == "Method"
                                else str(_fmt_val(f, r.get(f, ""))).rjust(widths[f]) for f in fields))


# ----------------------------------------------------------------------------------
# Consistency check against benchmark.py (first 100 sorted images)
# ----------------------------------------------------------------------------------

BENCHMARK_REF = {  # values reported by benchmark.py, LIMIT=100, sorted order
    "Baseline_Raw": (15.748, 0.7277),
    "RGB_HistEq": (16.720, 0.7845),
    "Lab_L_HistEq": (16.733, 0.7671),
    "RGB_CS(1,99)": (21.395, 0.8587),
    "Lab_Gamma(0.80)": (15.288, 0.7210),
    "CS(1,99)+Gamma(0.85)": (21.053, 0.8661),
}


def check_benchmark(workers: int = DEFAULT_WORKERS) -> bool:
    files = list_pairs()[:100]
    single = M.single_methods()
    methods = {k: single[k] for k in BENCHMARK_REF if k in single}
    methods["CS(1,99)+Gamma(0.85)"] = [M.step("cs", low=1.0, high=99.0), M.step("lab_gamma", gamma=0.85)]
    res = evaluate_methods(files, methods, workers, desc="benchmark check")
    ok = True
    print(f"\n  {'Method':<22} | {'PSNR new':>9} | {'PSNR ref':>9} | {'SSIM new':>8} | {'SSIM ref':>8} | OK")
    for name, (rp, rs) in BENCHMARK_REF.items():
        p, s = mean_scores(res, name)
        good = abs(p - rp) < 0.01 and abs(s - rs) < 0.0006
        ok &= good
        print(f"  {name:<22} | {p:>9.3f} | {rp:>9.3f} | {s:>8.4f} | {rs:>8.4f} | {'yes' if good else 'NO'}")
    print(f"\n  Benchmark consistency: {'PASSED' if ok else 'FAILED'}")
    return ok


# ----------------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------------


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Evaluate single classical methods on the UIEB split.")
    ap.add_argument("--limit", type=int, default=None, help="Use at most N images per subset (tuning/test).")
    ap.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    ap.add_argument("--check-benchmark", action="store_true", help="Compare with benchmark.py (first 100 sorted).")
    args = ap.parse_args(argv)

    if args.check_benchmark:
        sys.exit(0 if check_benchmark(args.workers) else 1)

    tune, test = make_split(list_pairs())
    if args.limit:
        tune, test = tune[: args.limit], test[: args.limit]
    methods = M.single_methods()
    res = evaluate_methods(tune + test, methods, args.workers, desc="single methods")
    for label, files in (("TEST", test), ("FULL", tune + test)):
        print(f"\n== {label} ({len(files)} images) ==")
        print_table(summarize(select(res, files), list(methods)))


if __name__ == "__main__":
    main()
