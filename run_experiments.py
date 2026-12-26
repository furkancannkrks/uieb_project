"""End-to-end experiment runner for the UIEB classical enhancement study.

    python run_experiments.py                 # full run (tuning 150 / test 740 / full 890)
    python run_experiments.py --limit 30      # smoke test (30 tuning + 30 test images)

Protocol (no data leakage, no overfitting):
  * Sorted file list -> deterministic shuffle (seed=42) -> 150 tuning / 740 held-out test.
  * All parameter choices (CS percentiles, family variants, greedy forward selection)
    use ONLY the tuning subset. Test / full metrics are computed afterwards, once.
  * Enhancement functions only receive the raw image; GT is used for metrics/figures.
  * Avg_Time_ms comes from a separate single-core timing pass (50 test images, warmup).
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np

from src import evaluate as E
from src import methods as M
from src import visualize as V

ROOT = Path(__file__).resolve().parent

# Greedy acceptance rule (tuning subset, relative to the current pipeline)
PSNR_GAIN, SSIM_TOL = 0.05, -0.002     # rule 1: dPSNR >= +0.05 dB and dSSIM >= -0.002
SSIM_GAIN, PSNR_TOL = 0.003, -0.05     # rule 2: dSSIM >= +0.003 and dPSNR >= -0.05 dB
MAX_EXTRA_STEPS = 3


def score_j(p: float, s: float) -> float:
    """Ranking score: PSNR and SSIM in units of the acceptance thresholds (0.05 dB ~ 0.003 SSIM)."""
    return p / PSNR_GAIN + s / SSIM_GAIN


def passes_rule(dp: float, ds: float) -> bool:
    return (dp >= PSNR_GAIN and ds >= SSIM_TOL) or (ds >= SSIM_GAIN and dp >= PSNR_TOL)


def fam_short(s: dict) -> str:
    return M.step_label(s)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--limit", type=int, default=None, help="Max images per subset (smoke test).")
    ap.add_argument("--workers", type=int, default=E.DEFAULT_WORKERS)
    ap.add_argument("--out", type=str, default=None, help="Output dir (default: results or results_limitN).")
    ap.add_argument("--timing-n", type=int, default=50)
    ap.add_argument("--skip-figures", action="store_true")
    args = ap.parse_args()

    t_start = time.perf_counter()
    out_dir = Path(args.out) if args.out else ROOT / ("results" if not args.limit else f"results_limit{args.limit}")
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ split
    all_files = E.list_pairs()
    tune, test = E.make_split(all_files, E.N_TUNE, E.SEED)
    if args.limit:
        tune, test = tune[: args.limit], test[: args.limit]
    full = sorted(tune + test)
    split_of = {f: "tuning" for f in tune} | {f: "test" for f in test}
    E.write_csv(out_dir / "split.csv", [{"File": f, "Split": split_of[f]} for f in full])
    print(f"Pairs: {len(all_files)} | tuning: {len(tune)} | test: {len(test)} | full: {len(full)} "
          f"(seed={E.SEED}) -> {out_dir}")

    grid_rows: list[dict] = []
    cache: dict[str, tuple[float, float]] = {}       # pipeline key -> (mean PSNR, mean SSIM) on tuning
    steps_of: dict[str, list[dict]] = {}             # pipeline key -> steps
    tune_res_all: dict[str, dict] = {}

    def run_tuning(methods: dict[str, list[dict]], desc: str) -> dict:
        res = E.evaluate_methods(tune, methods, args.workers, desc=desc)
        for name, steps in methods.items():
            cache[M.pipeline_key(steps)] = E.mean_scores(res, name)
            steps_of[M.pipeline_key(steps)] = steps
        tune_res_all.update(res["scores"])
        return res

    def grid_row(stage, family, name, steps, res, ref_name=None, ref_ps=None, base_ps=None, passes=None,
                 selected=False):
        p, s = E.mean_scores(res, name)
        sc = res["scores"][name]
        row = {"Stage": stage, "Family": family, "Method": name,
               "Position": " ".join(filter(None, (M.describe_step_position(st) for st in steps))),
               "N": len(sc["psnr"]), "Mean_PSNR": p, "Std_PSNR": float(np.std(sc["psnr"], ddof=1)),
               "Mean_SSIM": s, "Std_SSIM": float(np.std(sc["ssim"], ddof=1)),
               "Delta_PSNR": p - base_ps[0], "Delta_SSIM": s - base_ps[1],
               "Ref_Method": ref_name or "", "dPSNR_vs_Ref": (p - ref_ps[0]) if ref_ps else float("nan"),
               "dSSIM_vs_Ref": (s - ref_ps[1]) if ref_ps else float("nan"),
               "Score_J": score_j(p, s),
               "Passes_Rule": "" if passes is None else ("yes" if passes else "no"),
               "Selected": "yes" if selected else ""}
        grid_rows.append(row)
        return row

    # ------------------------------------------------------------------ stage A + B1: singles + CS grid
    print("\n[Tuning 1] single methods + CS percentile grid")
    singles = M.single_methods()
    cs_pipes = {M.pipeline_label(p): p for p in M.cs_grid()}
    res1 = run_tuning({**singles, **{k: v for k, v in cs_pipes.items() if k not in singles}}, "tuning-1")
    base_ps = E.mean_scores(res1, M.BASELINE_NAME)
    cs_best_name = max(cs_pipes, key=lambda n: score_j(*E.mean_scores(res1, n)))
    cs_star = cs_pipes[cs_best_name]
    for name, steps in singles.items():
        grid_row("A_single", "Single", name, steps, res1, base_ps=base_ps)
    for name, steps in cs_pipes.items():
        grid_row("B1_cs_grid", "CS percentiles", name, steps, res1, base_ps=base_ps,
                 selected=(name == cs_best_name))
    cs_ps = E.mean_scores(res1, cs_best_name)
    print(f"  -> CS* = {cs_best_name}  (PSNR {cs_ps[0]:.3f}, SSIM {cs_ps[1]:.4f})")

    # ------------------------------------------------------------------ stage B2: families on top of CS*
    print("\n[Tuning 2] add-on families on top of CS*")
    fam_methods, fam_of = {}, {}
    for fam, steps in M.family_steps().items():
        for st in steps:
            pipe = M.insert_step(cs_star, st)
            name = M.pipeline_label(pipe)
            fam_methods[name] = pipe
            fam_of[name] = (fam, st)
    res2 = run_tuning(fam_methods, "tuning-2")
    fam_best: dict[str, dict] = {}
    for fam in M.family_steps():
        names = [n for n in fam_methods if fam_of[n][0] == fam]
        best = max(names, key=lambda n: score_j(*E.mean_scores(res2, n)))
        fam_best[fam] = fam_of[best][1]
        for n in names:
            dp, ds = np.subtract(E.mean_scores(res2, n), cs_ps)
            grid_row("B2_family", fam, n, fam_methods[n], res2, cs_best_name, cs_ps, base_ps,
                     passes_rule(dp, ds), selected=(n == best))
        print(f"  -> best {fam:<10}: {M.pipeline_label(M.insert_step(cs_star, fam_best[fam]))}")

    # ------------------------------------------------------------------ stage C: greedy forward selection
    print("\n[Tuning 3] greedy forward selection")
    current, cur_ps = list(cs_star), cs_ps
    remaining = list(fam_best)
    accepted_chain: list[tuple[str, list[dict]]] = []
    greedy_log = []
    for rnd in range(1, MAX_EXTRA_STEPS + 1):
        if not remaining:
            break
        cands = {fam: M.insert_step(current, fam_best[fam]) for fam in remaining}
        to_eval = {M.pipeline_label(p): p for p in cands.values() if M.pipeline_key(p) not in cache}
        res_r = run_tuning(to_eval, f"greedy-r{rnd}") if to_eval else None
        cur_name = M.pipeline_label(current)
        scored = []
        for fam, pipe in cands.items():
            name = M.pipeline_label(pipe)
            p, s = cache[M.pipeline_key(pipe)]
            dp, ds = p - cur_ps[0], s - cur_ps[1]
            ok = passes_rule(dp, ds)
            scored.append((fam, pipe, name, p, s, dp, ds, ok))
        winners = [c for c in scored if c[7]]
        pick = max(winners, key=lambda c: score_j(c[3], c[4])) if winners else None
        for fam, pipe, name, p, s, dp, ds, ok in scored:
            sc = tune_res_all[name]
            grid_rows.append({"Stage": f"C_greedy_r{rnd}", "Family": fam, "Method": name,
                              "Position": " ".join(filter(None, (M.describe_step_position(st) for st in pipe))),
                              "N": len(sc["psnr"]), "Mean_PSNR": p, "Std_PSNR": float(np.std(sc["psnr"], ddof=1)),
                              "Mean_SSIM": s, "Std_SSIM": float(np.std(sc["ssim"], ddof=1)),
                              "Delta_PSNR": p - base_ps[0], "Delta_SSIM": s - base_ps[1],
                              "Ref_Method": cur_name, "dPSNR_vs_Ref": dp, "dSSIM_vs_Ref": ds,
                              "Score_J": score_j(p, s), "Passes_Rule": "yes" if ok else "no",
                              "Selected": "yes" if pick and pick[2] == name else ""})
            greedy_log.append({"Round": rnd, "Family": fam, "Candidate": name, "dPSNR": dp, "dSSIM": ds,
                               "Accepted": "yes" if pick and pick[2] == name else ("passes" if ok else "no")})
            print(f"  r{rnd} {fam:<10} dPSNR={dp:+.3f} dSSIM={ds:+.4f} rule={'PASS' if ok else 'fail'}  {name}")
        if not pick:
            print("  -> no candidate passes the rule; stop.")
            break
        current, cur_ps = pick[1], (pick[3], pick[4])
        remaining.remove(pick[0])
        accepted_chain.append((pick[0], current))
        print(f"  -> accepted {pick[0]}: {pick[2]}")

    final_steps = current
    final_name = M.pipeline_label(final_steps)
    multi = [(k, v) for k, v in cache.items() if len(steps_of[k]) > 1]
    best_multi_steps = steps_of[max(multi, key=lambda kv: score_j(*kv[1]))[0]]
    print(f"\nFINAL pipeline: {final_name}")
    E.write_csv(out_dir / "tuning_grid.csv", grid_rows)

    # ------------------------------------------------------------------ final evaluation set
    eval_methods: dict[str, list[dict]] = {}
    roles: dict[str, list[str]] = {}
    key_to_name: dict[str, str] = {}

    def add(name, steps, role):
        k = M.pipeline_key(steps)
        if k in key_to_name:
            roles[key_to_name[k]].append(role)
            return key_to_name[k]
        key_to_name[k] = name
        eval_methods[name] = steps
        roles[name] = [role]
        return name

    for name, steps in singles.items():
        add(name, steps, "Baseline" if name == M.BASELINE_NAME else "Single")
    cs_star_name = add(cs_best_name, cs_star, "Backbone (CS*)")
    fam_best_names = {fam: add(M.pipeline_label(M.insert_step(cs_star, st)), M.insert_step(cs_star, st),
                               f"Family-best ({fam})") for fam, st in fam_best.items()}
    chain_names = [add(M.pipeline_label(p), p, f"Greedy step {i}") for i, (_, p) in enumerate(accepted_chain, 1)]
    final_eval_name = add(final_name, final_steps, "FINAL")
    rejected_name = None
    if not accepted_chain and best_multi_steps is not None:
        rejected_name = add(M.pipeline_label(best_multi_steps), best_multi_steps, "Candidate (best multi-stage, rejected)")
    roles_str = {k: "; ".join(v) for k, v in roles.items()}

    print(f"\n[Evaluation] {len(eval_methods)} methods on full set ({len(full)} images)")
    res_full = E.evaluate_methods(full, eval_methods, args.workers, desc="full")
    res_test = E.select(res_full, test)

    print(f"\n[Timing] single core, {min(args.timing_n, len(test))} test images")
    times = E.timing_pass(test, eval_methods, n=args.timing_n)

    names = list(eval_methods)
    rows_test = E.summarize(res_test, names, times, roles_str)
    rows_full = E.summarize(res_full, names, times, roles_str)
    rows_tune = E.summarize(E.select(res_full, tune), names, times, roles_str)
    E.write_csv(out_dir / f"metrics_test_{len(test)}.csv", rows_test, E.METRIC_FIELDS)
    E.write_csv(out_dir / f"metrics_full_{len(full)}.csv", rows_full, E.METRIC_FIELDS)
    E.write_per_image_csv(out_dir / f"per_image_full_{len(full)}.csv", res_full, split_of, names)
    with open(out_dir / "final_pipeline.json", "w", encoding="utf-8") as fh:
        json.dump({"name": final_eval_name, "steps": final_steps, "cs_star": cs_star,
                   "family_best": fam_best, "accepted_chain": [p for _, p in accepted_chain],
                   "best_multi_stage_candidate": best_multi_steps, "seed": E.SEED,
                   "n_tune": len(tune), "n_test": len(test)}, fh, indent=2)

    print(f"\n== TEST ({len(test)}) ==")
    E.print_table(rows_test)
    print(f"\n== FULL ({len(full)}) ==")
    E.print_table(rows_full)

    # ------------------------------------------------------------------ figures
    cases, hist_file, rgblab_file = {}, None, None
    stages = []
    if not args.skip_figures:
        print("\n[Figures]")
        lbl_test = f"held-out test, n={len(test)}"
        V.plot_metrics_comparison([r | {"Role": roles_str[r["Method"]]} for r in rows_test],
                                  fig_dir / "metrics_comparison.png", lbl_test)

        def st(label, name, kind):
            p, s = E.mean_scores(res_test, name)
            return {"label": label, "psnr": p, "ssim": s, "kind": kind, "method": name}

        stages.append(st("Raw (baseline)", M.BASELINE_NAME, "base"))
        if cs_star_name != "RGB_CS(1,99)":
            stages.append(st("RGB CS (1,99)\ndefault", "RGB_CS(1,99)", "step"))
        stages.append(st(f"CS* {cs_star_name.replace('RGB_CS', '')}\n(tuned backbone)", cs_star_name,
                         "final" if not accepted_chain else "step"))
        for i, ((fam, pipe), nm) in enumerate(zip(accepted_chain, chain_names), 1):
            lab = "+ " + M.step_label(fam_best[fam]) + (f"\n({M.describe_step_position(fam_best[fam])})"
                                                        if fam == "Denoise" else "")
            stages.append(st(lab + ("\n= FINAL" if i == len(accepted_chain) else ""), nm,
                             "final" if i == len(accepted_chain) else "step"))
        if rejected_name:
            stages.append(st("Best multi-stage\ncandidate:\n" + rejected_name.split(" -> ", 1)[-1].replace(" -> ", "\n"),
                             rejected_name, "rejected"))
        V.plot_ablation(stages, fig_dir / "ablation_pipeline.png", lbl_test)

        rgblab_file = V.pick_rgb_lab_example(test)
        V.plot_rgb_vs_lab(rgblab_file, fig_dir / "rgb_vs_lab_histeq.png")

        cases = V.select_cases(res_test, final_eval_name)
        V.plot_cases(cases["best"], final_steps, fig_dir / "best_cases.png",
                     f"Best cases (largest PSNR gain, test set) – Final: {V._pretty(final_eval_name)}")
        V.plot_cases(cases["median"], final_steps, fig_dir / "median_cases.png",
                     f"Median cases (test set) – Final: {V._pretty(final_eval_name)}")
        V.plot_cases(cases["failure"], final_steps, fig_dir / "failure_cases.png",
                     f"Failure cases (lowest PSNR change, test set) – Final: {V._pretty(final_eval_name)}")
        sc = res_test["scores"]
        delta = sc[final_eval_name]["psnr"] - sc[M.BASELINE_NAME]["psnr"]
        top10 = [res_test["files"][i] for i in np.argsort(delta)[::-1][:10]]
        hist_file = V.pick_histogram_example(top10)
        V.plot_histogram_shift(hist_file, final_steps, fig_dir / "histogram_shift.png")

    # ------------------------------------------------------------------ summary.md
    write_summary(out_dir, args, tune, test, full, grid_rows, greedy_log, cs_best_name, fam_best, cs_star,
                  final_eval_name, rejected_name, rows_test, rows_full, rows_tune, res_test, cases,
                  hist_file, rgblab_file, roles_str)
    if not args.limit:
        update_readme(rows_test, rows_full, final_eval_name)
    print(f"\nDone in {time.perf_counter() - t_start:.1f}s -> {out_dir}")


# ======================================================================================
# Reporting
# ======================================================================================

TABLE_FIELDS = ["Method", "Role", "Mean_PSNR", "Std_PSNR", "Mean_SSIM", "Std_SSIM",
                "Delta_PSNR", "Delta_SSIM", "Avg_Time_ms"]
GRID_FIELDS = ["Method", "Position", "Mean_PSNR", "Mean_SSIM", "dPSNR_vs_Ref", "dSSIM_vs_Ref", "Passes_Rule", "Selected"]


def _r(rows, name):
    return next(r for r in rows if r["Method"] == name)


def write_summary(out_dir, args, tune, test, full, grid_rows, greedy_log, cs_best_name, fam_best, cs_star,
                  final_name, rejected_name, rows_test, rows_full, rows_tune, res_test, cases, hist_file,
                  rgblab_file, roles_str):
    L = []
    base_t, fin_t = _r(rows_test, M.BASELINE_NAME), _r(rows_test, final_name)
    base_f, fin_f = _r(rows_full, M.BASELINE_NAME), _r(rows_full, final_name)
    sc = res_test["scores"]
    dpsnr = sc[final_name]["psnr"] - sc[M.BASELINE_NAME]["psnr"]
    dssim = sc[final_name]["ssim"] - sc[M.BASELINE_NAME]["ssim"]

    L.append("# UIEB – Klasik Görüntü İyileştirme: Sonuç Özeti\n")
    if args.limit:
        L.append(f"> [!WARNING]\n> Bu bir **duman testi** çıktısıdır (`--limit {args.limit}`); sayılar temsili değildir.\n")
    L.append("## Deney protokolü\n")
    L.append(f"- Veri: UIEB (Li et al., IEEE TIP 2019), eşleşen ham/GT çiftleri: {len(full)}.")
    L.append(f"- Bölme: sıralı dosya listesi → `seed={E.SEED}` ile deterministik karıştırma → "
             f"**{len(tune)} tuning** / **{len(test)} held-out test** (`split.csv`).")
    L.append("- Tüm parametre seçimleri yalnızca tuning alt kümesinde yapıldı; iyileştirme fonksiyonları GT görmez.")
    L.append(f"- Greedy forward selection kuralı (mevcut pipeline'a göre, tuning): "
             f"(ΔPSNR ≥ +{PSNR_GAIN} dB **ve** ΔSSIM ≥ {SSIM_TOL}) **veya** "
             f"(ΔSSIM ≥ +{SSIM_GAIN} **ve** ΔPSNR ≥ {PSNR_TOL} dB); en fazla {MAX_EXTRA_STEPS} ek adım. "
             f"Aday sıralaması: J = PSNR/{PSNR_GAIN} + SSIM/{SSIM_GAIN}.")
    L.append(f"- `Avg_Time_ms`: ayrı tek çekirdek zamanlama geçişi (`cv2.setNumThreads(1)`, "
             f"{min(args.timing_n, len(test))} test görseli, warmup sonrası, I/O hariç).")
    L.append("- Delta sütunları aynı alt kümedeki Baseline (Raw) ortalamasına göredir. Std = örneklem std (ddof=1).\n")

    L.append(f"## Önerilen Final Pipeline\n\n**`{final_name}`**\n")
    L.append(f"- Held-out test ({len(test)}): PSNR **{fin_t['Mean_PSNR']:.3f} dB** "
             f"(Δ {fin_t['Delta_PSNR']:+.3f}), SSIM **{fin_t['Mean_SSIM']:.4f}** (Δ {fin_t['Delta_SSIM']:+.4f}).")
    L.append(f"- Tüm set ({len(full)}): PSNR **{fin_f['Mean_PSNR']:.3f} dB** (Δ {fin_f['Delta_PSNR']:+.3f}), "
             f"SSIM **{fin_f['Mean_SSIM']:.4f}** (Δ {fin_f['Delta_SSIM']:+.4f}).")
    L.append(f"- Test görsellerinin %{100 * np.mean(dpsnr > 0):.1f}'inde PSNR, %{100 * np.mean(dssim > 0):.1f}'inde "
             f"SSIM Raw'a göre arttı.")
    if rejected_name:
        L.append(f"- Hiçbir ek adım tuning'de kuralı geçemedi → Final = CS*. En iyi çok aşamalı aday "
                 f"(reddedildi): `{rejected_name}`.")
    L.append("")

    L.append(f"## Held-out test sonuçları (n = {len(test)})\n")
    L.append(E.rows_to_markdown(rows_test, TABLE_FIELDS) + "\n")
    L.append(f"## Tüm set sonuçları (n = {len(full)})\n")
    L.append(E.rows_to_markdown(rows_full, TABLE_FIELDS) + "\n")
    L.append(f"<details><summary>Tuning alt kümesi (n = {len(tune)}) – aynı yöntemler</summary>\n")
    L.append(E.rows_to_markdown(rows_tune, TABLE_FIELDS[:-1]) + "\n\n</details>\n")

    L.append(f"## Parametre taraması (tuning, n = {len(tune)})\n")
    L.append("### Contrast Stretching yüzdelikleri\n")
    L.append(E.rows_to_markdown([r for r in grid_rows if r["Stage"] == "B1_cs_grid"],
                                ["Method", "Mean_PSNR", "Mean_SSIM", "Delta_PSNR", "Delta_SSIM", "Score_J", "Selected"]) + "\n")
    for fam in M.family_steps():
        L.append(f"### CS* + {fam}{' (HSV S kanalı)' if fam == 'Saturation' else ''}\n")
        L.append(E.rows_to_markdown([r for r in grid_rows if r["Stage"] == "B2_family" and r["Family"] == fam],
                                    GRID_FIELDS) + "\n")
    L.append("### Greedy forward selection kaydı\n")
    L.append(E.rows_to_markdown(greedy_log, ["Round", "Family", "Candidate", "dPSNR", "dSSIM", "Accepted"])
             .replace("dPSNR |", "ΔPSNR |").replace("dSSIM |", "ΔSSIM |") + "\n")

    # ---------------- automatic technical findings
    L.append("## Teknik bulgular\n")
    g = {r["Method"]: r for r in rows_test}
    he = {k: g[k] for k in ("RGB_HistEq", "Lab_L_HistEq", "HSV_V_HistEq")}
    cs1 = g["RGB_CS(1,99)"]
    L.append(f"1. **Kanal bazlı RGB Contrast Stretching en güçlü tekil yöntemdir** "
             f"(test: {cs1['Mean_PSNR']:.2f} dB / {cs1['Mean_SSIM']:.4f}; Raw: {base_t['Mean_PSNR']:.2f} dB / "
             f"{base_t['Mean_SSIM']:.4f}). Her kanalın kendi yüzdeliklerine göre gerilmesi, suyun bastırdığı kırmızı "
             f"kanalı açarak aynı anda kontrast artırımı ve basit beyaz dengesi sağlar.")
    L.append(f"2. **Histogram eşitleme**: RGB-HE {he['RGB_HistEq']['Mean_PSNR']:.2f} dB / {he['RGB_HistEq']['Mean_SSIM']:.4f}, "
             f"Lab-L-HE {he['Lab_L_HistEq']['Mean_PSNR']:.2f} dB / {he['Lab_L_HistEq']['Mean_SSIM']:.4f}, "
             f"HSV-V-HE {he['HSV_V_HistEq']['Mean_PSNR']:.2f} dB / {he['HSV_V_HistEq']['Mean_SSIM']:.4f}. "
             "Lab/HSV yalnızca parlaklığı eşitler, mavi-yeşil renk kaymasını (a*/b*, H) korur; RGB-HE ise kanalları "
             "bağımsız eşitleyerek renk dengesini düzeltir ama histogramı zorla düzleştirdiği için aşırı doygunluk/gürültü "
             "üretir. CS bu iki ucun arasında doğrusal ve daha 'nazik' bir eşlemedir.")
    gam = [r for r in grid_rows if r["Stage"] == "B2_family" and r["Family"] == "Gamma"]
    if gam:
        gtxt = ", ".join(f"γ={r['Method'].split('Lab_Gamma(')[1][:4]}: {r['dPSNR_vs_Ref']:+.3f} dB / {r['dSSIM_vs_Ref']:+.4f}"
                         for r in gam)
        L.append(f"3. **Gamma (CS* sonrası, tuning, CS*'ye göre Δ)**: {gtxt}. γ<1 orta tonları aydınlatır, γ>1 "
                 "koyulaştırır. UIEB referansları ortalamada ham görüntülerden daha aydınlık olduğundan γ>1 belirgin "
                 "biçimde kaybettirir; γ çok küçüldüğünde ise (ör. 0.85) global ton GT'nin ortalamasını aşar ve PSNR "
                 "(piksel bazlı MSE) düşerken SSIM (yapı/kontrast terimleri, ortalama farkına daha az duyarlı) aynı "
                 "kalabilir veya artabilir – ön testte görülen PSNR↓/SSIM↑ ayrışmasının sebebi budur.")
    den = [r for r in grid_rows if r["Stage"] == "B2_family" and r["Family"] == "Denoise"]
    if den:
        dtxt = "; ".join(f"{r['Method'].split(' -> ')[0] if 'before' in r['Position'] else r['Method'].split(' -> ')[-1]}"
                         f" ({r['Position']}): {r['dPSNR_vs_Ref']:+.3f} dB / {r['dSSIM_vs_Ref']:+.4f}" for r in den)
        n_pass = sum(1 for r in den if r["Passes_Rule"] == "yes")
        best_d = max(den, key=lambda r: r["Score_J"])
        if n_pass == 0:
            verdict = "Hiçbir gürültü giderme varyantı CS*'yi ve seçim eşiklerini geçemedi (özellikle SSIM belirgin düştü)."
        else:
            verdict = f"{n_pass} varyant seçim eşiğini geçti."
        L.append(
            f"4. **Denoising (CS öncesi vs. sonrası, tuning, CS*'ye göre Δ)**: {dtxt}. {verdict} "
            "Gürültü gidermenin kaybettirmesinin iki temel teknik nedeni vardır: "
            "(a) UIEB ham görüntülerindeki ana bozulma sensör gürültüsü değil, suyun dalga boyuna bağlı renk soğurulması "
            "ve kontrast kaybıdır; dolayısıyla Gaussian, Median ve NLM gibi uzamsal yumuşatma filtreleri gürültü yerine "
            "gerçek doku detaylarını (kum, mercan, bitki) bulanıklaştırarak özellikle SSIM'in yapı terimini düşürür; "
            "(b) UIEB referansları (GT) fiziksel çekim değil, 12 farklı iyileştirme algoritmasının (ör. Dive+) "
            "insan seçimli çıktılarıdır ve bazı GT'lerdeki `Dive+` filigranı fark haritalarında (`|GT − Çıktı|`) lokal hata "
            "olarak görünmektedir. "
            f"Aile içi en az kaybettiren varyant `{best_d['Method']}` ({best_d['Position']}) olmuştur; CS öncesi yumuşatma, "
            "ham görüntüde dinamik aralığı çok dar olan (özellikle kırmızı) kanallarda sabit filtre gücünün göreli olarak "
            "daha fazla detay silmesi ve ardından gelen germenin bu kaybı büyütmesi nedeniyle daha zararlıdır."
        )
    sat = [r for r in grid_rows if r["Stage"] == "B2_family" and r["Family"] == "Saturation"]
    shp = [r for r in grid_rows if r["Stage"] == "B2_family" and r["Family"] == "Sharpen"]
    if sat and shp:
        L.append("5. **HSV doygunluk** (S×k): " + ", ".join(
            f"{r['Method'].split('HSV_Sat(')[1][:5]}: {r['dPSNR_vs_Ref']:+.3f} dB / {r['dSSIM_vs_Ref']:+.4f}" for r in sat)
            + ". **Laplacian keskinleştirme**: " + ", ".join(
            f"{r['Method'].split('Lab_Laplacian(')[1][:6]}: {r['dPSNR_vs_Ref']:+.3f} dB / {r['dSSIM_vs_Ref']:+.4f}"
            for r in shp) + ". Keskinleştirme yüksek frekanslı gürültüyü de büyüttüğü için piksel tabanlı metriklerde "
            "kazanç sınırlıdır.")
    homo, gam08 = g["Lab_Homomorphic_v2"], g["Lab_Gamma(0.80)"]
    L.append(f"6. **Düzeltilmiş Homomorphic (Lab L, γL=0.9, γH=1.2, ortalama/std hizalama)**: "
             f"{homo['Mean_PSNR']:.2f} dB / {homo['Mean_SSIM']:.4f} (Δ {homo['Delta_PSNR']:+.3f} dB / "
             f"{homo['Delta_SSIM']:+.4f}). Ön testteki çöküş (13.90 dB) NORM_MINMAX'ın uç değerlere göre tüm aralığı "
             "yeniden ölçeklemesinden kaynaklanıyordu; ortalama/std hizalamasıyla bu bozulma giderildi. Buna rağmen "
             "yöntem Raw'ın çok üstüne çıkamaz, çünkü: (i) yalnızca L kanalını işler, UIEB'deki asıl hata kaynağı olan "
             "mavi-yeşil **renk kaymasına** (a*/b*) dokunmaz; (ii) aydınlatma/yansıma ayrıştırması lokal kontrastı "
             "artırır ama global ton/dinamik aralık sorununu çözmez; (iii) ortalama/std hizalaması bilinçli olarak "
             "global parlaklığı Raw'da tutar. Benzer şekilde tek başına Lab Gamma "
             f"({gam08['Mean_PSNR']:.2f} dB) de renk kaymasını düzeltmediği için Raw'ın altında kalır.")
    L.append(f"7. **Final pipeline** test setinde Raw'a göre ortalama {fin_t['Delta_PSNR']:+.2f} dB PSNR ve "
             f"{fin_t['Delta_SSIM']:+.4f} SSIM kazandırır. Tuning ve held-out test ortalamaları: "
             f"{_r(rows_tune, final_name)['Mean_PSNR']:.2f} dB vs. {fin_t['Mean_PSNR']:.2f} dB "
             f"(fark {fin_t['Mean_PSNR'] - _r(rows_tune, final_name)['Mean_PSNR']:+.2f} dB; tek bir parametre seti "
             "seçildiği için bu fark alt küme içeriği kaynaklıdır, Raw'daki fark ile birlikte okunmalıdır: "
             f"Raw tuning {_r(rows_tune, M.BASELINE_NAME)['Mean_PSNR']:.2f} dB vs. test {base_t['Mean_PSNR']:.2f} dB). "
             "Başarısız örnekler (`failure_cases.png`) tipik olarak ham görüntünün zaten GT'ye yakın olduğu (yüksek "
             "Raw PSNR) veya GT'nin yerel/uzamsal değişen bir renk düzeltmesi içerdiği sahnelerdir; tek bir global, "
             "kanal bazlı doğrusal eşleme bu durumda aşırı kontrast ya da yanlış renk dengesi üretir. GT'lerin bir "
             "kısmında görülen 'Dive+' filigranı, referansların gerçek ölçüm değil, iyileştirme yazılımı çıktısı "
             "olduğunu da hatırlatır.")
    L.append("")
    if cases:
        L.append("## Görseller (`figures/`)\n")
        L.append("| Dosya | İçerik |\n|---|---|")
        L.append("| `metrics_comparison.png` | Test setinde tüm yöntemlerin PSNR/SSIM bar grafiği (± std) |")
        L.append("| `ablation_pipeline.png` | Baseline → CS → kabul edilen adımlar → Final aşamalı grafik |")
        L.append(f"| `rgb_vs_lab_histeq.png` | RGB-HE vs. Lab-L-HE renk kayması + RGB histogramları (`{rgblab_file}`) |")
        L.append(f"| `best_cases.png` | En yüksek PSNR artışı: {', '.join(f'`{f}`' for f in cases['best'])} |")
        L.append(f"| `median_cases.png` | Ortanca: {', '.join(f'`{f}`' for f in cases['median'])} |")
        L.append(f"| `failure_cases.png` | En düşük PSNR değişimi: {', '.join(f'`{f}`' for f in cases['failure'])} |")
        L.append(f"| `histogram_shift.png` | Raw / Final / GT R-G-B histogramları (`{hist_file}`) |")
        L.append("")
    (out_dir / "summary.md").write_text("\n".join(L), encoding="utf-8")
    print(f"  saved {out_dir / 'summary.md'}")


def update_readme(rows_test, rows_full, final_name):
    readme = ROOT / "README.md"
    if not readme.exists():
        return
    fields = ["Method", "Mean_PSNR", "Std_PSNR", "Mean_SSIM", "Std_SSIM", "Delta_PSNR", "Delta_SSIM", "Avg_Time_ms"]
    block = (f"**Final pipeline:** `{final_name}`\n\n"
             f"Held-out test (n = {rows_test[0]['N']}):\n\n{E.rows_to_markdown(rows_test, fields)}\n\n"
             f"Full set (n = {rows_full[0]['N']}):\n\n{E.rows_to_markdown(rows_full, fields)}\n")
    txt = readme.read_text(encoding="utf-8")
    new = re.sub(r"(<!-- RESULTS_START -->).*?(<!-- RESULTS_END -->)", lambda m: f"{m.group(1)}\n{block}\n{m.group(2)}",
                 txt, flags=re.S)
    readme.write_text(new, encoding="utf-8")
    print("  README.md results table updated")


if __name__ == "__main__":
    main()
