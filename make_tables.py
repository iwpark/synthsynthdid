"""LaTeX tables and number macros for the report, generated from results_t1/*.json (config.RESULTS) so
every number in the PDF traces back to a result file. Usage: python make_tables.py"""
import glob, json, os
import numpy as np

import neural_attn_np as attn
from baselines import metrics
from config import test_set, RESULTS, TABLES
from methods import MAIN, MAIN_PREFIX, VARIANTS_T1, load_runs

OUT = TABLES
R = lambda n: json.load(open(f"{RESULTS}/{n}.json"))
VA, VB = (VARIANTS_T1[k] for k in "ab")
ROWS = ["DiD", "SC", "ASCM", "SyncTwin", "SDID", "Milestone (GRU-dist)", "+ time attention", "+ pairwise inputs",
        "+ donor self-attn", VA, VB]
NICE = {"ASCM": "Augmented SC", "SyncTwin": "SyncTwin (simplified)",
        "Milestone (GRU-dist)": "GRU-distance baseline",
        VA: "(a) $T_1{=}12$ only", VB: "(b) varied $T_1$"}
# Table 1 builds the final model one component at a time
ABL = {VA: "\\quad + mixed shapes (a)", VB: "\\quad + varied $T_1$ (b) = \\emph{Attn-SDID}"}
# Table 2 names
P99 = {VA: "Attn-SDID, $T_1{=}12$ only (a)", MAIN: "\\emph{Attn-SDID}"}


def write_tabular(name, head, rows):
    """A complete tabular environment, so the report can \\input it directly."""
    with open(f"{OUT}/{name}.tex", "w") as fh:
        fh.write(head + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")


def cell(v, key, best=None):
    if isinstance(v[key], dict):
        s = f"{v[key]['mean']:.3f}\\tiny{{$\\pm${v[key]['sd']:.3f}}}"
        x = v[key]["mean"]
    else:
        s, x = f"{v[key]:.3f}", v[key]
    if best is not None and abs(abs(x) - best) < 5e-4:
        s = "\\textbf{" + s.split("\\tiny")[0] + "}" + ("\\tiny" + s.split("\\tiny")[1] if "\\tiny" in s else "")
    return s, x


def val(v, key):
    return v[key]["mean"] if isinstance(v[key], dict) else v[key]


def main_table(macros):
    r = R("main")
    regs = ["standard", "high_noise", "nonlinear"]
    best = {(g, k): min(abs(val(r[g][m], k)) for m in ROWS if m in r[g])
            for g in regs for k in ["att_rmse", "att_bias", "path_rmse"]}
    lines = []
    for m in ROWS:
        if m in ("Milestone (GRU-dist)",):
            lines.append("\\midrule")
        cells = []
        for g, keys in [("standard", ["att_rmse", "att_bias", "path_rmse"]),
                        ("high_noise", ["att_rmse"]), ("nonlinear", ["att_rmse"])]:
            for k in keys:
                cells.append(cell(r[g][m], k, best[(g, k)] if k != "att_bias" else None)[0])
        name = ABL.get(m, NICE.get(m, m))
        if m.startswith("+"):
            name = "\\quad " + m
        lines.append(name + " & " + " & ".join(cells) + " \\\\")
    head = ("\\begin{tabular}{lccccc}\n\\toprule\n"
            " & \\multicolumn{3}{c}{Standard (training regime)} & High noise & Nonlinear \\\\\n"
            "\\cmidrule(lr){2-4}\\cmidrule(lr){5-5}\\cmidrule(lr){6-6}\n"
            "Method & Effect RMSE & Bias & Path RMSE & Effect RMSE & Effect RMSE \\\\\n\\midrule\n")
    write_tabular("main", head, lines)

    for g, tag in [("standard", "Std"), ("high_noise", "Noise"), ("nonlinear", "Nonlin")]:
        for m, mt in [("SDID", "Sdid"), ("SC", "Sc"), ("DiD", "Did"), (MAIN, "Ours"),
                      ("Milestone (GRU-dist)", "Mile"), ("+ donor self-attn", "Full"),
                      ("ASCM", "Ascm"), ("SyncTwin", "Sync")]:
            macros[f"rmse{mt}{tag}"] = f"{val(r[g][m], 'att_rmse'):.2f}"
            macros[f"bias{mt}{tag}"] = f"{val(r[g][m], 'att_bias'):.2f}"
        for m, mt in [(MAIN, "Ours"), ("Milestone (GRU-dist)", "Mile"), ("+ donor self-attn", "Full")]:
            d = r[g][m]["mse_diff_vs_sdid"]
            macros[f"dmse{mt}{tag}"] = f"{d['mean']:+.3f}".replace("-", "$-$")
            macros[f"dmseSe{mt}{tag}"] = f"{d['se']:.3f}"
            macros[f"dmseZ{mt}{tag}"] = f"{abs(d['mean']) / d['se']:.1f}"
            macros[f"effN{mt}{tag}"] = f"{r[g][m]['eff_donors']['mean']:.1f}"
            macros[f"tv{mt}{tag}"] = f"{r[g][m]['tv_to_sdid']['mean']:.2f}"
            macros[f"lastFive{mt}{tag}"] = f"{100 * r[g][m]['lambda_mass_last5']['mean']:.0f}"
            gain = 100 * (1 - val(r[g][m], "att_rmse") / r[g]["SDID"]["att_rmse"])
            macros[f"gain{mt}{tag}"] = f"{gain:.0f}"
        for m, mt in [("ASCM", "Ascm"), ("SyncTwin", "Sync")]:
            d = r[g][m]["mse_diff_vs_sdid"]
            macros[f"dmse{mt}{tag}"] = f"{d['mean']:+.3f}".replace("-", "$-$")
            macros[f"dmseSe{mt}{tag}"] = f"{d['se']:.3f}"
            gain = 100 * (1 - r[g][m]["att_rmse"] / r[g]["SDID"]["att_rmse"])
            macros[f"gain{mt}{tag}"] = f"{gain:.0f}"
        macros[f"effNSdid{tag}"] = f"{r[g]['SDID']['eff_donors']:.1f}"
        macros[f"lastFiveSdid{tag}"] = f"{100 * r[g]['SDID']['lambda_mass_last5']:.0f}"


def prop99_table(macros):
    r = R("prop99")
    spd = R("speed")["prop99_analysis"]
    rows = list(dict.fromkeys(["DiD", "SC", "ASCM", "SyncTwin", "SDID", VA, MAIN]))
    timekey = {MAIN: "Attn-SDID"}
    lines = []
    for m in rows:
        v = r["methods"][m]
        bd = r["backdating"]["methods"].get(m)
        t = spd.get(timekey.get(m, m))
        # the placebo SE and the placebo-in-space RMSE are shown as one column; this
        # is only honest if they agree at the printed precision, so check it
        assert f"{v['placebo_se']:.1f}" == f"{v['placebo_rmse']:.1f}", m
        lines.append(" & ".join([
            P99.get(m, NICE.get(m, m)), f"$-${abs(v['att']):.1f}", f"{v['placebo_se']:.1f}",
            f"{bd['rmse']:.1f}" if bd else "n/a",
            f"{t * 1e3:.0f}" if t is not None else ("--" if m.startswith("Attn") else "$<$1")]) + " \\\\")
    head = ("\\begin{tabular}{lcccc}\n\\toprule\n"
            "Method & CA effect & Placebo SE = in-space RMSE & Backdating RMSE"
            " & Time (ms) \\\\\n\\midrule\n")
    write_tabular("prop99", head, lines)
    for m, mt in [("SDID", "Sdid"), ("SC", "Sc"), ("DiD", "Did"), (MAIN, "Ours"),
                  ("Milestone (GRU-dist)", "Mile"), ("+ donor self-attn", "Full"),
                  ("ASCM", "Ascm"), ("SyncTwin", "Sync")]:
        v = r["methods"][m]
        macros[f"caAtt{mt}"] = f"$-${abs(v['att']):.1f}"
        macros[f"caSe{mt}"] = f"{v['placebo_se']:.1f}"
        macros[f"caPlc{mt}"] = f"{v['placebo_rmse']:.1f}"
        if m in r["backdating"]["methods"]:
            macros[f"caBack{mt}"] = f"{r['backdating']['methods'][m]['rmse']:.1f}"


def prop99_weight_macros(macros):
    r = R("prop99")
    states = r["states"][1:]
    for key, mt in [("SDID", "Sdid"), (MAIN, "Ours")]:
        w = np.array(r["weights"][key])
        lam = np.array(r["weights"][key + "_lambda"] if key == MAIN else r["weights"]["SDID_lambda"])
        macros[f"caEffN{mt}"] = f"{1 / (w ** 2).sum():.1f}"
        macros[f"caLastThree{mt}"] = f"{100 * lam[-3:].sum():.0f}"
        for st, tag in [("Nevada", "Nv"), ("New Hampshire", "Nh")]:
            macros[f"caW{tag}{mt}"] = f"{w[states.index(st)]:.2f}"


def coverage_macros(macros):
    c = R("coverage")
    macros["covN"] = str(c["n_panels"])
    for g, tag in [("standard", "Std"), ("high_noise", "Noise"), ("nonlinear", "Nonlin")]:
        for m, mt in [("SDID", "Sdid"), ("SC", "Sc"), ("DiD", "Did"), (MAIN, "Ours"),
                      ("Milestone (GRU-dist)", "Mile"), ("ASCM", "Ascm"), ("SyncTwin", "Sync")]:
            v = c["results"][g][m]
            macros[f"cov{mt}{tag}"] = f"{100 * v['coverage']:.0f}"
            macros[f"len{mt}{tag}"] = f"{v['ci_length']:.2f}"


def sig2(x):
    """Round to two significant figures, with thousands separators."""
    from math import floor, log10
    return f"{round(x, -int(floor(log10(abs(x)))) + 1):,.0f}"


def speed_macros(macros):
    s = R("speed")
    b1, b1k = s["batch"]["1"], s["batch"]["1000"]
    for m, mt in [("SC", "Sc"), ("SDID", "Sdid"), ("Attn-SDID", "Ours"), ("ASCM", "Ascm"),
                  ("SyncTwin", "Sync")]:
        macros[f"msOne{mt}"] = f"{b1[m] * 1e3:.2f}" if m == "Attn-SDID" else f"{b1[m] * 1e3:.1f}"
        macros[f"msBatch{mt}"] = f"{b1k[m] * 1e3:.2f}" if b1k[m] < 0.01 else f"{b1k[m] * 1e3:.0f}"
        big = s['donors']['300'][m] * 1e3
        macros[f"msBig{mt}"] = f"{big:.1f}" if m == "Attn-SDID" else f"{big:.0f}"
    macros["speedupBatch"] = f"{b1k['SDID'] / b1k['Attn-SDID']:.0f}"
    macros["speedupBig"] = f"{s['donors']['300']['SDID'] / s['donors']['300']['Attn-SDID']:.0f}"
    macros["trainMin"] = f"{s['train_seconds_per_seed'] / 60:.0f}"
    macros["breakEven"] = sig2(s['train_seconds_per_seed'] / (b1k['SDID'] - b1k['Attn-SDID']))
    macros["breakEvenOne"] = sig2(s['train_seconds_per_seed'] / (b1['SDID'] - b1['Attn-SDID']))
    macros["speedupOne"] = f"{b1['SDID'] / b1['Attn-SDID']:.0f}"
    pa = s["prop99_analysis"]
    macros["anaSdid"] = f"{pa['SDID'] * 1e3:.0f}"
    macros["anaOurs"] = f"{pa['Attn-SDID'] * 1e3:.0f}"
    macros["anaSync"] = f"{pa['SyncTwin']:.1f}"


def hyper_table(macros):
    """Hyperparameter variants of the full model, standard test set, seed 0 only."""
    d = test_set("standard")
    y0 = d["y0_post"][:, 0]
    variants = [("attn-full", "$d=16$, $\\mu=0$ (default)"), ("attn-full-h8", "$d=8$"),
                ("attn-full-h32", "$d=32$"), ("attn-full-mu0.5", "$\\mu=0.5$ (pre-fit term)")]
    lines = []
    for prefix, name in variants:
        runs = load_runs(prefix)
        if not runs:
            continue
        m = metrics(attn.predict(runs[0], d["y0_pre"], d["y0_post"])[0], y0)
        n_par = sum(v.size for v in runs[0].values())
        js = json.load(open(f"runs/{prefix}_seed0.json"))
        best_val = min(h[2] for h in js["history"])
        macros["hyperVal" + {"attn-full": "Default", "attn-full-h8": "Small", "attn-full-h32": "Big",
                             "attn-full-mu0.5": "Mu"}[prefix]] = f"{best_val:.4f}"
        lines.append(f"{name} & {n_par:,} & {len(js['history'])} & {js['seconds'] / 60:.0f} & "
                     f"{best_val:.4f} & {m['att_rmse']:.3f} & {m['path_rmse']:.3f} \\\\")
    head = ("\\begin{tabular}{lcccccc}\n\\toprule\n"
            " & & & & Validation & \\multicolumn{2}{c}{Test} \\\\\n"
            "\\cmidrule(lr){5-5}\\cmidrule(lr){6-7}\n"
            "Variant & Params & Epochs & Minutes & Best MSE & Effect RMSE & Path RMSE \\\\\n"
            "\\midrule\n")
    write_tabular("hyper", head, lines)


def check_macros(macros):
    c = R("checks")
    for g, tag in [("standard", "Std"), ("high_noise", "Noise"), ("nonlinear", "Nonlin")]:
        for key, kt in [("ascm_fe", "Ascm"), ("ascm_nofe", "AscmNofe")]:
            v = c["sim"][g][key]
            d = v["ours_minus_ascm_sq"]
            macros[f"vs{kt}{tag}"] = f"{d['mean']:+.3f}".replace("-", "$-$")
            macros[f"vsSe{kt}{tag}"] = f"{d['se']:.3f}"
            macros[f"vsZ{kt}{tag}"] = f"{abs(d['mean']) / d['se']:.1f}"
        macros[f"rmseAscmNofe{tag}"] = f"{c['sim'][g]['ascm_nofe']['att_rmse']:.2f}"
    p = c["prop99"]
    macros["caAttAscmNofe"] = f"$-${abs(p['ascm_nofe_att']):.1f}"
    for key, kt in [("in_space_ours_minus_sdid_sq", "InSpace"), ("backdating_ours_minus_sdid_sq", "Back")]:
        macros[f"pd{kt}"] = f"{p[key]['mean']:+.1f}".replace("-", "$-$")
        macros[f"pdSe{kt}"] = f"{p[key]['se']:.1f}"
    # how far the FE choice moves ASCM's simulated error
    gap = max(abs(c["sim"][g]["ascm_fe"]["att_rmse"] - c["sim"][g]["ascm_nofe"]["att_rmse"])
              for g in c["sim"])
    macros["ascmFeGap"] = f"{gap:.2f}"


def calibration_macros(macros):
    cov = R("coverage")["results"]
    main = R("main")
    ratio = lambda g, m: cov[g][m]["mean_se"] / cov[g][m]["att_rmse"]
    for m, mt in [(MAIN, "Ours"), ("SDID", "Sdid"), ("DiD", "Did")]:
        macros[f"seRatio{mt}Std"] = f"{ratio('standard', m):.2f}"
    nl = [ratio("nonlinear", m) for m in cov["nonlinear"]]
    macros["seRatioNonlinLo"], macros["seRatioNonlinHi"] = f"{min(nl):.2f}", f"{max(nl):.2f}"
    v = main["standard"][MAIN]
    macros["biasShareOursStd"] = f"{100 * v['att_bias']['mean'] ** 2 / v['att_rmse']['mean'] ** 2:.0f}"
    macros["rmseOursStdThree"] = f"{v['att_rmse']['mean']:.3f}"
    macros["ensOursStdThree"] = f"{v['ensemble']['att_rmse']:.3f}"


WORD = {0.25: "Quarter", 0.5: "Half", 1.0: "One", 1.5: "OneHalf", 0.0: "Zero", 2.0: "Two",
        6: "Six", 10: "Ten", 19: "Nineteen", 30: "Thirty", 40: "Forty", 20: "Twenty",
        38: "ThirtyEight", 60: "Sixty"}


def sweep_macros(macros):
    """Effect RMSE relative to SDID in the sweeps: ratio (2 d.p.) and |% difference| (0 d.p.)."""
    sw = R("sweeps")["sweeps"]
    worse = [row[m]["att_rmse"] / row["SDID"]["att_rmse"] for ax in sw.values()
             for row in ax.values() for m in ["DiD", "SC", "SyncTwin"]]
    macros["swWorseLo"] = f"{np.floor(10 * min(worse)) / 10:.1f}"     # rounded outward
    macros["swWorseHi"] = f"{np.ceil(10 * max(worse)) / 10:.1f}"
    axes = {"noise_sd": "Noise", "select": "Sel", "t_pre": "Tpre", "n_donors": "Ndon"}
    for axis, rows in sw.items():
        for v, row in rows.items():
            for m, mt in [(MAIN, "Ours"), ("ASCM", "Ascm")]:
                r = row[m]["att_rmse"] / row["SDID"]["att_rmse"]
                key = f"{axes[axis]}{WORD[float(v)]}"
                macros[f"swRatio{mt}{key}"] = f"{r:.2f}"
                macros[f"swPct{mt}{key}"] = f"{abs(100 * (r - 1)):.0f}"


def extra_macros(macros):
    """Numbers for the varied-T1 study and text clarifications."""
    m = R("main")
    zs = [abs(m[g][MAIN]["mse_diff_vs_sdid"]["mean"]) / m[g][MAIN]["mse_diff_vs_sdid"]["se"]
          for g in ["standard", "high_noise", "nonlinear"]]
    macros["dmseZOursMin"] = f"{np.floor(10 * min(zs)) / 10:.1f}"     # "at least" -> round down
    gains = [100 * (1 - m[g][MAIN]["att_rmse"]["mean"] / m[g]["SDID"]["att_rmse"])
             for g in ["standard", "high_noise", "nonlinear"]]
    macros["gainOursMin"], macros["gainOursMax"] = f"{min(gains):.0f}", f"{max(gains):.0f}"
    for name, tag in [("+ time attention", "Time"), ("+ pairwise inputs", "Pair")]:
        for g_, gt in [("standard", "Std"), ("high_noise", "Noise"), ("nonlinear", "Nonlin")]:
            macros[f"rmse{tag}{gt}Three"] = f"{m[g_][name]['att_rmse']['mean']:.3f}"
    # the reported models have no horizon terms
    g = max(r["max_rel_error"] for r in R("gradcheck")["checks"] if not r["horizon"])
    e = int(np.floor(np.log10(g)))
    macros["gradErr"] = f"{np.ceil(g / 10 ** e * 10) / 10:.1f}{{\\times}}10^{{{e}}}"   # rounded up
    c = R("checks")
    pv = c["prop99_variants"]
    for name, tag in [(VA, "A"), (VB, "B")]:
        v = pv[name]
        macros[f"bdRmse{tag}"] = f"{v['backdating_rmse']:.1f}"
        macros[f"bdShort{tag}"] = f"{v['t1_3to5']['rmse']:.1f}"
        macros[f"bdLong{tag}"] = f"{v['t1_7to9']['rmse']:.1f}"
        macros[f"bdMid{tag}"] = f"{v['t1_6']['rmse']:.1f}"
        d = v["backdating_minus_sdid_sq"]
        macros[f"pdBack{tag}"] = f"{d['mean']:+.1f}".replace("-", "$-$")
        macros[f"pdSeBack{tag}"] = f"{d['se']:.1f}"
        for lab, key in [("Short", "t1_3to5"), ("Long", "t1_7to9")]:
            d = v[key]["minus_sdid_sq"]
            macros[f"pdBack{lab}{tag}"] = f"{d['mean']:+.1f}".replace("-", "$-$")
            macros[f"pdSeBack{lab}{tag}"] = f"{d['se']:.1f}"
    macros["bdShortSdid"] = f"{pv[VA]['t1_3to5']['rmse_sdid']:.1f}"
    macros["bdLongSdid"] = f"{pv[VA]['t1_7to9']['rmse_sdid']:.1f}"
    macros["bdMidSdid"] = f"{pv[VA]['t1_6']['rmse_sdid']:.1f}"
    d = c["prop99"]["backdating_b_minus_a_sq"]
    macros["pdBackBA"] = f"{d['mean']:+.1f}".replace("-", "$-$")
    macros["pdSeBackBA"] = f"{d['se']:.1f}"
    vt = R("varied_t1")
    for name, tag in [("SDID", "Sdid"), (VA, "A"), (VB, "B")]:
        macros[f"vtShort{tag}"] = f"{vt['methods'][name]['by_t1_bin']['3-5']['att_rmse']:.3f}"
    for k, tag in [("b_minus_a_sq", "BA")]:
        macros[f"vtDiff{tag}"] = f"{vt[k]['mean']:+.3f}".replace("-", "$-$")
        macros[f"vtDiffSe{tag}"] = f"{vt[k]['se']:.3f}"
    sel = R("selection")["variants"]
    for v, tag in [("a", "A"), ("b", "B")]:
        h = [json.load(open(f"runs/{sel[v]['prefix']}_seed{s}.json"))["history"] for s in range(3)]
        macros[f"epochsMin{tag}"] = str(min(len(x) for x in h))
        macros[f"epochsMax{tag}"] = str(max(len(x) for x in h))
        last = [x[-1] for x in h]
        macros[f"finalTrain{tag}"] = f"{np.mean([x[1] for x in last]):.3f}"
        macros[f"finalVal{tag}"] = f"{np.mean([x[2] for x in last]):.3f}"
        first = [x[0] for x in h]
        macros[f"firstTrain{tag}"] = f"{np.mean([x[1] for x in first]):.3f}"
        macros[f"firstVal{tag}"] = f"{np.mean([x[2] for x in first]):.3f}"


def selection_macros(macros):
    s = R("selection")
    for v, tag in [("a", "A"), ("b", "B")]:
        r = s["variants"][v]
        macros[f"valTone{tag}"] = f"{r['val_varied_t1']['mean']:.4f}"
        macros[f"valToneSd{tag}"] = f"{r['val_varied_t1']['sd']:.4f}"
        macros[f"valTwelve{tag}"] = f"{r['val_t1_12']['mean']:.4f}"
        macros[f"nParams{tag}"] = f"{r['seeds'][0]['n_params']:,}"
    macros["nParamsOurs"] = f"{s['variants'][s['chosen']]['seeds'][0]['n_params']:,}"
    lines = []
    for v, name in [("a", VA), ("b", VB)]:
        r = s["variants"][v]
        lines.append(f"{NICE[name]} & {r['val_varied_t1']['mean']:.4f}\\tiny{{$\\pm${r['val_varied_t1']['sd']:.4f}}}"
                     f" & {r['val_t1_12']['mean']:.4f}\\tiny{{$\\pm${r['val_t1_12']['sd']:.4f}}} \\\\")
    head = ("\\begin{tabular}{lcc}\n\\toprule\n"
            "Variant & Val.\\ MSE, varied $T_1$ & Val.\\ MSE, $T_1=12$ \\\\\n\\midrule\n")
    write_tabular("selection", head, lines)


def varied_t1_table(macros):
    r = R("varied_t1")
    bins = list(r["methods"]["SDID"]["by_t1_bin"])
    lines = []
    for name in ["SDID", VA, VB]:
        v = r["methods"][name]
        cells = [f"{v['att_rmse']['mean']:.3f}"]
        d = v.get("mse_diff_vs_sdid")
        cells.append(f"{d['mean']:+.3f} ({d['se']:.3f})".replace("-", "$-$") if d else "--")
        cells += [f"{v['by_t1_bin'][b]['att_rmse']:.3f}" for b in bins]
        lines.append(NICE.get(name, name) + " & " + " & ".join(cells) + " \\\\")
        tag = {"SDID": "Sdid", VA: "A", VB: "B"}[name]
        macros[f"vtRmse{tag}"] = f"{v['att_rmse']['mean']:.3f}"
        if d:
            macros[f"vtDmse{tag}"] = f"{d['mean']:+.3f}".replace("-", "$-$")
            macros[f"vtDmseSe{tag}"] = f"{d['se']:.3f}"
    head = ("\\begin{tabular}{lcc" + "c" * len(bins) + "}\n\\toprule\n"
            " & & & \\multicolumn{" + str(len(bins)) + "}{c}{Effect RMSE by $T_1$} \\\\\n"
            "\\cmidrule(lr){4-" + str(3 + len(bins)) + "}\n"
            "Method & Effect RMSE & $\\Delta$MSE (SE) & " + " & ".join(b.replace("-", "--") for b in bins)
            + " \\\\\n\\midrule\n")
    write_tabular("varied_t1", head, lines)


def backdating_year_table(macros):
    c = R("checks")["prop99_variants"]
    sd = c[VA]["by_year"]
    lines = []
    for i, row in enumerate(sd):
        cells = [str(row["fake_year"]), str(row["t0"]), str(row["t1"]), f"{row['rmse_sdid']:.1f}"]
        for name in [VA, VB]:
            y = c[name]["by_year"][i]
            d = y["minus_sdid_sq"]
            cells.append(f"{y['rmse']:.1f}")
            cells.append(f"{d['mean']:+.1f} ({d['se']:.1f})".replace("-", "$-$"))
        lines.append(" & ".join(cells) + " \\\\")
    lines.append("\\midrule")
    cells = ["All", "10--16", "3--9", f"{np.sqrt(np.mean([r['rmse_sdid'] ** 2 for r in sd])):.1f}"]
    for name in [VA, VB]:
        d = c[name]["backdating_minus_sdid_sq"]
        cells += [f"{c[name]['backdating_rmse']:.1f}", f"{d['mean']:+.1f} ({d['se']:.1f})".replace("-", "$-$")]
    lines.append(" & ".join(cells) + " \\\\")
    head = ("\\begin{tabular}{ccccrcrc}\n\\toprule\n"
            " & & & SDID & \\multicolumn{2}{c}{(a) $T_1=12$} & \\multicolumn{2}{c}{(b) varied $T_1$} \\\\\n"
            "\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}\n"
            "Fake start & $T_0$ & $T_1$ & RMSE & RMSE & $\\Delta$MSE (SE) & RMSE & $\\Delta$MSE (SE) \\\\\n\\midrule\n")
    write_tabular("backdating_by_year", head, lines)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    macros = {}
    for f in [extra_macros, sweep_macros, selection_macros, varied_t1_table, backdating_year_table, main_table, prop99_table, prop99_weight_macros, check_macros, calibration_macros, coverage_macros, speed_macros, hyper_table]:
        try:
            f(macros)
            print("ok", f.__name__)
        except (FileNotFoundError, KeyError) as e:
            print("skipped", f.__name__, "-", repr(e))
    with open(f"{OUT}/numbers.tex", "w") as fh:
        for k, v in sorted(macros.items()):
            fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
    print(len(macros), "macros")
