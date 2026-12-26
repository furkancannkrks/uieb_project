"""Presentation-quality figures (300 DPI) for the UIEB classical enhancement study.

Ground Truth is read here ONLY for display and metric annotation.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from . import evaluate as E  # noqa: E402
from . import methods as M  # noqa: E402

DPI = 300
plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "figure.titlesize": 12,
    "axes.spines.top": False, "axes.spines.right": False, "savefig.bbox": "tight",
})

ROLE_COLORS = {
    "Baseline": "#9e9e9e",
    "Single": "#64b5f6",
    "Backbone": "#1e88e5",
    "Family-best": "#81c784",
    "Greedy": "#ffb74d",
    "Candidate": "#ce93d8",
    "FINAL": "#e53935",
}
CH_COLORS = ("#d62728", "#2ca02c", "#1f77b4")


def _pretty(name: str) -> str:
    return name.replace(" -> ", " → ")


def _role_color(role: str) -> str:
    for key in ("FINAL", "Greedy", "Candidate", "Family-best", "Backbone", "Baseline", "Single"):
        if key in role:
            return ROLE_COLORS[key]
    return ROLE_COLORS["Single"]


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    print(f"  saved {path}")


# ----------------------------------------------------------------------------------
# 1) Metric comparison
# ----------------------------------------------------------------------------------


def plot_metrics_comparison(rows: list[dict], path: Path, subset_label: str) -> None:
    rows = list(rows)
    names = [_pretty(r["Method"]) for r in rows]
    colors = [_role_color(r["Role"]) for r in rows]
    y = np.arange(len(rows))
    base = next(r for r in rows if r["Method"] == M.BASELINE_NAME)

    fig, axes = plt.subplots(1, 2, figsize=(13, 0.42 * len(rows) + 1.8), sharey=True)
    for ax, key, unit in ((axes[0], "PSNR", "dB"), (axes[1], "SSIM", "")):
        means = np.array([r[f"Mean_{key}"] for r in rows])
        stds = np.array([r[f"Std_{key}"] for r in rows])
        ax.barh(y, means, xerr=stds, color=colors, edgecolor="black", linewidth=0.5,
                error_kw=dict(ecolor="#333333", capsize=2.5, lw=0.8))
        ax.axvline(base[f"Mean_{key}"], color="#555555", ls="--", lw=0.9, label="Baseline (Raw)")
        for yi, m, s in zip(y, means, stds):
            ax.text(m + s + (0.25 if key == "PSNR" else 0.006), yi,
                    f"{m:.2f}" if key == "PSNR" else f"{m:.3f}", va="center", fontsize=7.5)
        ax.set_xlabel(f"Mean {key} {('(' + unit + ')') if unit else ''}  ± std")
        ax.set_title(f"{key}")
        lo = min(means - stds)
        hi = max(means + stds) + (3.5 if key == "PSNR" else 0.06)
        ax.set_xlim(max(0, lo - (2 if key == "PSNR" else 0.05)), hi if key == "PSNR" else min(hi, 1.06))
        ax.grid(axis="x", alpha=0.3)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(names, fontsize=8)
    axes[0].invert_yaxis()
    used = []
    for r in rows:
        c = _role_color(r["Role"])
        lbl = next((k for k, v in ROLE_COLORS.items() if v == c), "")
        if lbl not in [u[0] for u in used]:
            used.append((lbl, c))
    fig.suptitle(f"UIEB – Classical methods, PSNR / SSIM vs. Ground Truth ({subset_label})")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.legend(handles=[Patch(color=c, label=l) for l, c in used], loc="lower center", ncol=len(used),
               fontsize=8, frameon=False, bbox_to_anchor=(0.5, 0.0))
    _save(fig, path)


# ----------------------------------------------------------------------------------
# 2) Ablation staircase
# ----------------------------------------------------------------------------------


def plot_ablation(stages: list[dict], path: Path, subset_label: str) -> None:
    """stages: [{"label", "psnr", "ssim", "kind"}], kind in base|step|final|rejected."""
    kind_color = {"base": "#9e9e9e", "step": "#1e88e5", "final": "#e53935", "rejected": "#ce93d8"}
    x = np.arange(len(stages))
    labels = [s["label"] for s in stages]
    fig, axes = plt.subplots(1, 2, figsize=(max(10, 1.9 * len(stages) * 2), 4.8))
    for ax, key, fmt in ((axes[0], "psnr", "{:.2f} dB"), (axes[1], "ssim", "{:.4f}")):
        vals = np.array([s[key] for s in stages])
        cols = [kind_color[s["kind"]] for s in stages]
        hatches = ["//" if s["kind"] == "rejected" else "" for s in stages]
        bars = ax.bar(x, vals, color=cols, edgecolor="black", linewidth=0.6)
        for b, h in zip(bars, hatches):
            b.set_hatch(h)
        main = [i for i, s in enumerate(stages) if s["kind"] != "rejected"]
        ax.plot(x[main], vals[main], color="#333333", marker="o", ms=3, lw=1)
        span = vals.max() - vals.min()
        for i, v in enumerate(vals):
            txt = fmt.format(v)
            if i > 0:
                ref = vals[main[main.index(i) - 1]] if i in main else vals[main[-1]]
                d = v - ref
                txt += f"\n({d:+.2f})" if key == "psnr" else f"\n({d:+.4f})"
            steep_next = (i in main and main.index(i) + 1 < len(main)
                          and vals[main[main.index(i) + 1]] - v > 0.25 * span)
            tx = i - 0.06 if steep_next else i
            ha = "right" if steep_next else "center"
            ax.text(tx, v + span * 0.035, txt, ha=ha, va="bottom", fontsize=7.5)
        ax.set_ylim(vals.min() - span * 0.35, vals.max() + span * 0.36)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=7.5, rotation=20, ha="right")
        ax.set_ylabel("Mean PSNR (dB)" if key == "psnr" else "Mean SSIM")
        ax.set_title(key.upper())
        ax.grid(axis="y", alpha=0.3)
    handles = [Patch(color=kind_color["base"], label="Baseline"),
               Patch(color=kind_color["step"], label="Accepted stage"),
               Patch(color=kind_color["final"], label="Final pipeline")]
    if any(s["kind"] == "rejected" for s in stages):
        handles.append(Patch(facecolor=kind_color["rejected"], hatch="//", edgecolor="black",
                             label="Best multi-stage candidate (rejected on tuning)"))
    fig.suptitle(f"Pipeline ablation: Baseline → CS → … → Final ({subset_label}); deltas vs. previous stage")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.legend(handles=handles, loc="lower center", ncol=len(handles),
               fontsize=8, frameon=False, bbox_to_anchor=(0.5, 0.0))
    _save(fig, path)


# ----------------------------------------------------------------------------------
# 3) RGB HE vs Lab-L HE
# ----------------------------------------------------------------------------------


def _hist_lines(ax, img, title=None, ymax=None):
    for c, col, nm in zip(range(3), CH_COLORS, "RGB"):
        h = cv2.calcHist([img], [c], None, [256], [0, 256]).ravel()
        h = h / h.sum()
        ax.plot(h, color=col, lw=1)
        ax.fill_between(np.arange(256), h, color=col, alpha=0.18)
        ax.axvline(img[:, :, c].mean(), color=col, ls=":", lw=0.8)
    ax.set_xlim(0, 255)
    if ymax:
        ax.set_ylim(0, ymax)
    ax.set_xlabel("Intensity")
    ax.set_yticks([])
    if title:
        ax.set_title(title, fontsize=9)


def pick_rgb_lab_example(files: list[str]) -> str:
    """Raw-only criterion: image where RGB-HE shifts the chroma (Lab a/b) the most vs. Lab-L-HE."""
    best, best_v = files[0], -1.0
    for f in files:
        raw = E.load_raw(f)
        h, w = raw.shape[:2]
        if not (1.2 <= w / h <= 1.9):
            continue
        small = cv2.resize(raw, (256, int(256 * h / w)), interpolation=cv2.INTER_AREA)
        ab_rgb = cv2.cvtColor(M.rgb_hist_eq(small), cv2.COLOR_RGB2LAB)[:, :, 1:].astype(np.float32)
        ab_lab = cv2.cvtColor(M.lab_l_hist_eq(small), cv2.COLOR_RGB2LAB)[:, :, 1:].astype(np.float32)
        v = float(np.abs(ab_rgb.mean((0, 1)) - ab_lab.mean((0, 1))).sum())
        if v > best_v:
            best, best_v = f, v
    return best


def plot_rgb_vs_lab(fname: str, path: Path) -> None:
    raw, gt = E.load_pair(fname)
    outs = [("Raw", raw), ("RGB HistEq (per channel)", M.rgb_hist_eq(raw)),
            ("CIE Lab L-only HistEq", M.lab_l_hist_eq(raw)), ("Ground Truth", gt)]
    fig, axes = plt.subplots(2, 4, figsize=(15, 6.2), gridspec_kw={"height_ratios": [1.6, 1]})
    ymax = 0
    for _, im in outs:
        for c in range(3):
            h = cv2.calcHist([im], [c], None, [256], [0, 256]).ravel()
            ymax = max(ymax, np.percentile(h / h.sum(), 99.5))
    for j, (title, im) in enumerate(outs):
        if j in (1, 2):
            p, s = E.compute_metrics(gt, im)
            title += f"\nPSNR {p:.2f} dB | SSIM {s:.3f}"
        elif j == 0:
            p, s = E.compute_metrics(gt, im)
            title += f"\nPSNR {p:.2f} dB | SSIM {s:.3f}"
        axes[0, j].imshow(im)
        axes[0, j].set_title(title, fontsize=9)
        axes[0, j].axis("off")
        lab = cv2.cvtColor(im, cv2.COLOR_RGB2LAB).astype(np.float32)
        _hist_lines(axes[1, j], im, ymax=ymax * 1.15,
                    title=f"mean a*={lab[..., 1].mean() - 128:+.1f}, b*={lab[..., 2].mean() - 128:+.1f}")
    axes[1, 0].legend(handles=[Patch(color=c, label=n) for c, n in zip(CH_COLORS, ("R", "G", "B"))],
                      fontsize=7.5, loc="upper right")
    fig.suptitle(f"RGB vs. CIE Lab (L) histogram equalization – colour shift ({fname}); dotted = channel means")
    fig.tight_layout()
    _save(fig, path)


# ----------------------------------------------------------------------------------
# 4) Best / median / failure cases
# ----------------------------------------------------------------------------------


def select_cases(per_image_test: dict, final_name: str) -> dict[str, list[str]]:
    sc = per_image_test["scores"]
    delta = sc[final_name]["psnr"] - sc[M.BASELINE_NAME]["psnr"]
    order = np.argsort(delta)  # ascending
    files = per_image_test["files"]
    n = len(order)
    mid = n // 2
    return {
        "best": [files[i] for i in order[::-1][:3]],
        "median": [files[i] for i in order[max(0, mid - 1): mid + 1]],
        "failure": [files[i] for i in order[:2]],
    }


def plot_cases(fnames: list[str], final_steps: list[dict], path: Path, title: str, vmax: float = 80.0) -> None:
    n = len(fnames)
    fig, axes = plt.subplots(n, 4, figsize=(16.5, 3.4 * n), squeeze=False, layout="constrained")
    for i, f in enumerate(fnames):
        raw, gt = E.load_pair(f)
        out = M.apply_pipeline(raw, final_steps)
        pr, sr = E.compute_metrics(gt, raw)
        pf, sf = E.compute_metrics(gt, out)
        diff = np.abs(gt.astype(np.float32) - out.astype(np.float32)).mean(axis=2)
        panels = [(raw, f"Raw  ({f})\nPSNR {pr:.2f} dB | SSIM {sr:.3f}"),
                  (out, f"Final output\nPSNR {pf:.2f} dB ({pf - pr:+.2f}) | SSIM {sf:.3f} ({sf - sr:+.3f})"),
                  (gt, "Ground Truth (reference)")]
        for j, (im, t) in enumerate(panels):
            axes[i, j].imshow(im)
            axes[i, j].set_title(t, fontsize=8.5)
            axes[i, j].axis("off")
        hm = axes[i, 3].imshow(diff, cmap="inferno", vmin=0, vmax=vmax)
        axes[i, 3].set_title(f"|GT − Final| heatmap (mean over RGB)\nMAE = {diff.mean():.1f}", fontsize=8.5)
        axes[i, 3].axis("off")
    cb = fig.colorbar(hm, ax=axes[:, 3], fraction=0.035, pad=0.02, shrink=0.9)
    cb.set_label("absolute error (0–255)")
    fig.suptitle(title)
    _save(fig, path)


# ----------------------------------------------------------------------------------
# 5) Histogram shift
# ----------------------------------------------------------------------------------


def pick_histogram_example(best_candidates: list[str]) -> str:
    """Among good cases, choose the one with the weakest raw red channel (raw-only criterion)."""
    def red_ratio(f):
        raw = E.load_raw(f).astype(np.float32)
        return raw[..., 0].mean() / (raw[..., 1:].mean() + 1e-6)
    return min(best_candidates, key=red_ratio)


def plot_histogram_shift(fname: str, final_steps: list[dict], path: Path) -> None:
    raw, gt = E.load_pair(fname)
    out = M.apply_pipeline(raw, final_steps)
    trio = [("Raw", raw), ("Final output", out), ("Ground Truth", gt)]
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 6.6), gridspec_kw={"height_ratios": [1.4, 1]})
    ymax = 0
    for _, im in trio:
        for c in range(3):
            h = cv2.calcHist([im], [c], None, [256], [0, 256]).ravel()
            ymax = max(ymax, np.percentile(h / h.sum(), 99.5))
    for j, (t, im) in enumerate(trio):
        if j < 2:
            p, s = E.compute_metrics(gt, im)
            t += f"\nPSNR {p:.2f} dB | SSIM {s:.3f}"
        axes[0, j].imshow(im)
        axes[0, j].set_title(t, fontsize=9)
        axes[0, j].axis("off")
        means = im.reshape(-1, 3).mean(0)
        _hist_lines(axes[1, j], im, ymax=ymax * 1.15,
                    title=f"mean R={means[0]:.0f}  G={means[1]:.0f}  B={means[2]:.0f}")
    axes[1, 0].legend(handles=[Patch(color=c, label=n) for c, n in zip(CH_COLORS, ("R", "G", "B"))],
                      fontsize=8, loc="upper right")
    fig.suptitle(f"R-G-B histogram shift ({fname}): red channel absorbed by water is re-expanded")
    fig.tight_layout()
    _save(fig, path)
