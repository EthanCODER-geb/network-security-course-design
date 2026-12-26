"""C06: aggregate preregistered results, build figures and descriptive error cases."""
from __future__ import annotations

import json
import math
import sys
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
ROOT = PROJECT.parents[2]
sys.path.insert(0, str(ROOT / ".tools/python-c05"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve


RESULTS = PROJECT / "results"
FIG = PROJECT / "报告/figures"
FIG.mkdir(parents=True, exist_ok=True)
SCHEME_ZH = {"random_row": "随机按行", "domain_group": "Domain分组"}
COLORS = {"random_row": "#3B6EA8", "domain_group": "#D45D4C"}
plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "DejaVu Sans"], "axes.unicode_minus": False,
    "font.size": 10.5, "axes.titlesize": 11.5, "axes.labelsize": 10.5,
    "figure.dpi": 180, "savefig.dpi": 180, "axes.spines.top": False, "axes.spines.right": False,
})

PRIMARY = ["phishing_precision", "phishing_recall", "phishing_f1", "legitimate_fpr"]
AUX = ["phishing_pr_auc_average_precision", "roc_auc", "accuracy"]


def main() -> int:
    df = pd.read_csv(RESULTS / "main_metrics.csv")
    assert len(df) == 6, f"Expected six completed runs, got {len(df)}"
    assert set(df.scheme) == set(SCHEME_ZH) and all((df.groupby("scheme").size()) == 3)
    (RESULTS / "aggregation_metadata.json").write_text(json.dumps({
        "aggregated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "input": "results/main_metrics.csv", "runs": len(df),
        "std_ddof": 1, "note": "描述性统计；不据此调参或选择种子。"
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    summary_rows = []
    for metric in PRIMARY + AUX:
        for scheme in ["random_row", "domain_group"]:
            x = df.loc[df.scheme == scheme, metric].astype(float)
            summary_rows.append({
                "metric": metric, "scheme": scheme, "n_seeds": len(x),
                "mean": x.mean(), "std_sample": x.std(ddof=1), "min": x.min(), "max": x.max(),
                "range": x.max() - x.min(), "values": ";".join(f"{v:.8f}" for v in x),
            })
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(RESULTS / "summary_metrics.csv", index=False, encoding="utf-8", lineterminator="\n")

    diffs = []
    for seed in sorted(df.seed.unique()):
        r = df[(df.seed == seed) & (df.scheme == "random_row")].iloc[0]
        g = df[(df.seed == seed) & (df.scheme == "domain_group")].iloc[0]
        row = {"seed": int(seed)}
        for m in PRIMARY + AUX:
            row[f"random_minus_group_{m}"] = float(r[m] - g[m])
            row[f"random_over_group_{m}"] = float(r[m] / g[m]) if g[m] != 0 else float("nan")
        row["random_seen_rows"] = int(r.test_rows_seen_domain)
        row["random_seen_phishing"] = int(r.test_seen_domain_phishing)
        row["random_seen_legitimate"] = int(r.test_seen_domain_legitimate)
        row["random_test_phishing_rate"] = float(r.test_phishing_rate)
        row["group_test_phishing_rate"] = float(g.test_phishing_rate)
        row["test_rate_diff"] = float(r.test_phishing_rate - g.test_phishing_rate)
        row["random_false_positives"] = int(r.fp)
        row["group_false_positives"] = int(g.fp)
        row["random_false_negatives"] = int(r.fn)
        row["group_false_negatives"] = int(g.fn)
        diffs.append(row)
    pd.DataFrame(diffs).to_csv(RESULTS / "paired_differences.csv", index=False, encoding="utf-8", lineterminator="\n")

    comp_cols = ["scheme", "seed", "n_train", "n_test", "train_phishing", "train_legitimate",
                 "test_phishing", "test_legitimate", "test_phishing_rate", "train_unique_domains",
                 "test_unique_domains", "domain_intersection_count", "test_rows_seen_domain",
                 "test_rows_seen_domain_rate", "test_seen_domain_phishing", "test_seen_domain_legitimate",
                 "test_rows_unseen_domain", "test_unseen_domain_phishing", "test_unseen_domain_legitimate",
                 "tn", "fp", "fn", "tp"]
    df[comp_cols].to_csv(RESULTS / "split_and_confusion.csv", index=False, encoding="utf-8", lineterminator="\n")
    # Machine-readable table used to ensure report values are sourced, not transcribed from memory.
    df[["run_id", "scheme", "seed"] + PRIMARY + AUX].to_csv(RESULTS / "report_metric_values.csv", index=False, encoding="utf-8", lineterminator="\n")

    # Figure 1: class composition of each actual test split (all three seeds shown).
    fig, ax = plt.subplots(figsize=(7.2, 3.5))
    x = np.arange(len(df))
    colors_cls = ["#E9A178", "#6FA8A3"]
    ax.bar(x, df.test_phishing, color=colors_cls[0], width=0.68, label="钓鱼（原始label=0）")
    ax.bar(x, df.test_legitimate, bottom=df.test_phishing, color=colors_cls[1], width=0.68, label="正常（原始label=1）")
    for i, r in df.reset_index(drop=True).iterrows():
        ax.text(i, r.test_phishing / 2, f"{r.test_phishing:,}\n({r.test_phishing_rate:.1%})", ha="center", va="center", color="#6B2D10", fontsize=8.6)
        ax.text(i, r.test_phishing + r.test_legitimate / 2, f"{r.test_legitimate:,}\n({1-r.test_phishing_rate:.1%})", ha="center", va="center", color="white", fontsize=8.8)
    ax.set_xticks(x, [f"{SCHEME_ZH[s]}\nseed={seed}" for s, seed in zip(df.scheme, df.seed)], fontsize=9)
    ax.set_ylabel("测试样本数")
    ax.set_ylim(0, 56000)
    ax.grid(axis="y", alpha=.16, linestyle="--")
    ax.set_title("图1  各次实验的测试集类别构成")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=2, frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "fig1_test_composition.png", bbox_inches="tight")
    plt.close(fig)

    # Figure 2: test rows from domains seen in training versus unseen domains.
    fig, ax = plt.subplots(figsize=(8.4, 3.9))
    x = np.arange(len(df))
    seen = df.test_rows_seen_domain.to_numpy()
    unseen = df.test_rows_unseen_domain.to_numpy()
    ax.bar(x, unseen, color="#8FB9A8", width=0.68, label="训练未见Domain的测试行")
    ax.bar(x, seen, bottom=unseen, color="#D97757", width=0.68, label="训练已见Domain的测试行")
    for i, r in df.reset_index(drop=True).iterrows():
        ax.text(i, r.test_rows_unseen_domain / 2, f"{r.test_rows_unseen_domain:,}", ha="center", va="center", color="#173D34", fontsize=8.5)
        if r.test_rows_seen_domain > 0:
            ax.text(i, r.test_rows_unseen_domain + r.test_rows_seen_domain + 750,
                    f"已见 {r.test_rows_seen_domain:,}\n钓 {r.test_seen_domain_phishing:,} / 正 {r.test_seen_domain_legitimate:,}",
                    ha="center", va="bottom", fontsize=8.1, color="#8A2C1D")
        else:
                    ax.text(i, r.test_rows_unseen_domain + 900, "已见 0", ha="center", va="bottom", fontsize=8.5, color="#2F5D50")
    ax.set_xticks(x, [f"{SCHEME_ZH[s]}\nseed={seed}" for s, seed in zip(df.scheme, df.seed)], fontsize=9)
    ax.set_ylabel("测试样本数")
    ax.set_ylim(0, 58000)
    ax.set_title("图2  测试集中的已见域名记录与未见域名记录")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=2, frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "fig2_domain_overlap.png", bbox_inches="tight")
    plt.close(fig)

    # Figure 3: point ranges avoid truncated bars; line/whiskers = mean ± one sample SD.
    fig, axes = plt.subplots(2, 2, figsize=(8.6, 5.9))
    titles = [("phishing_precision", "钓鱼精确率（越高越好）"), ("phishing_recall", "钓鱼召回率（越高越好）"),
              ("phishing_f1", "钓鱼F1（越高越好）"), ("legitimate_fpr", "正常样本误报率（越低越好）")]
    for ax, (metric, title) in zip(axes.ravel(), titles):
        for j, scheme in enumerate(["random_row", "domain_group"]):
            vals = df.loc[df.scheme == scheme, metric].to_numpy(dtype=float) * (100 if metric == "legitimate_fpr" else 1)
            mean, sd = float(vals.mean()), float(vals.std(ddof=1))
            ax.errorbar(j + 0.12, mean, yerr=sd, fmt="D", markersize=6.5, color=COLORS[scheme],
                        capsize=5, elinewidth=1.6, capthick=1.4, zorder=4)
            ax.scatter(np.full(len(vals), j - 0.10) + np.linspace(-0.035, 0.035, len(vals)), vals,
                       color="white", edgecolor=COLORS[scheme], s=31, zorder=5, linewidth=1.2)
        lo = min(np.min(df.loc[df.scheme == s, metric].astype(float) * (100 if metric == "legitimate_fpr" else 1)) for s in SCHEME_ZH)
        hi = max(np.max(df.loc[df.scheme == s, metric].astype(float) * (100 if metric == "legitimate_fpr" else 1)) for s in SCHEME_ZH)
        span = max(hi - lo, 0.03 if metric == "legitimate_fpr" else 0.001)
        ax.set_ylim(lo - span * .55, hi + span * .75)
        ax.set_xticks([0, 1], ["随机按行", "Domain分组"])
        ax.set_xlim(-0.45, 1.45)
        ax.set_title(title)
        if metric == "legitimate_fpr":
            ax.set_ylabel("误报率（%）")
            ax.text(0.5, 0.06, "两组三次均为 0.000%", transform=ax.transAxes, ha="center", fontsize=8.3, color="#52606D")
        else:
            ax.set_ylabel("指标值")
        ax.grid(axis="y", alpha=.18, linestyle="--")
    fig.suptitle("图3  主指标：菱形为均值、误差线为样本标准差、空心点为三个种子", y=.995, fontsize=11.5)
    fig.tight_layout()
    fig.savefig(FIG / "fig3_primary_metrics.png", bbox_inches="tight")
    plt.close(fig)

    # Figure 4: PR curves for preregistered first seed, using saved held-out scores only.
    fig, ax = plt.subplots(figsize=(6.6, 4.35))
    for scheme in ["random_row", "domain_group"]:
        pred = pd.read_csv(RESULTS / "runs" / f"{scheme}-seed42/predictions.csv")
        precision, recall, _ = precision_recall_curve(pred.y_true_phishing, pred.score_phishing)
        ap = float(df.loc[(df.scheme == scheme) & (df.seed == 42), "phishing_pr_auc_average_precision"].iloc[0])
        ax.plot(recall, precision, color=COLORS[scheme], lw=2.0, label=f"{SCHEME_ZH[scheme]}（AP={ap:.4f}）")
    ax.set_xlim(0, 1.01); ax.set_ylim(0, 1.015)
    ax.set_xlabel("钓鱼类召回率"); ax.set_ylabel("钓鱼类精确率")
    ax.grid(alpha=.22, linestyle="--")
    ax.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#D9E2EC")
    ax.set_title("图4  seed=42测试集的精确率–召回率曲线（阈值无关）")
    fig.tight_layout()
    fig.savefig(FIG / "fig4_precision_recall.png", bbox_inches="tight")
    plt.close(fig)

    # Error analysis, explicitly descriptive and only for the first preregistered seed.
    audited = pd.read_csv(PROJECT / "data/audited_urls.csv", dtype=str, keep_default_na=False)
    error_summary = {}
    report_examples = []
    for scheme in ["random_row", "domain_group"]:
        pred = pd.read_csv(RESULTS / "runs" / f"{scheme}-seed42/predictions.csv")
        joined = pred.merge(audited[["URL", "Domain"]], left_on="row_index", right_index=True, how="left", validate="one_to_one")
        assert joined["URL"].notna().all()
        joined["url_length"] = joined["URL"].str.len()
        joined["error_type"] = np.select(
            [(joined.y_true_phishing == 0) & (joined.y_pred_phishing == 1),
             (joined.y_true_phishing == 1) & (joined.y_pred_phishing == 0)], ["FP", "FN"], default="correct")
        fp = joined[joined.error_type == "FP"].sort_values(["score_phishing", "row_index"], ascending=[False, True])
        fn = joined[joined.error_type == "FN"].sort_values(["score_phishing", "row_index"], ascending=[True, True])
        join_log = []
        for tag, part in [("FP", fp), ("FN", fn)]:
            for _, rr in part.iterrows():
                url = str(rr.URL)
                defanged = url.replace("://", "[:]//").replace(".", "[.]")
                join_log.append({"run_id": f"{scheme}-seed42", "error_type": tag, "row_index": int(rr.row_index),
                                 "score_phishing": float(rr.score_phishing), "label_original": int(rr.label_original),
                                 "domain": rr.Domain, "url_length": int(rr.url_length), "url_raw": url, "url_defanged": defanged})
                if len(report_examples) < 80 and ((scheme == "domain_group" and len([e for e in report_examples if e["scheme"] == scheme and e["error_type"] == tag]) < 4) or
                                                    (scheme == "random_row" and len([e for e in report_examples if e["scheme"] == scheme and e["error_type"] == tag]) < 2)):
                    report_examples.append({"scheme": scheme, "error_type": tag, "row_index": int(rr.row_index),
                                             "score_phishing": float(rr.score_phishing), "domain": rr.Domain,
                                             "url_length": int(rr.url_length), "url_defanged": defanged})
        pd.DataFrame(join_log).to_csv(RESULTS / f"errors-{scheme}-seed42.csv", index=False, encoding="utf-8", lineterminator="\n")
        stats = {}
        for typ in ["correct", "FP", "FN"]:
            part = joined[joined.error_type == typ]
            stats[typ] = {"count": int(len(part)), "share_of_test": float(len(part) / len(joined)),
                          "url_length_median": float(part.url_length.median()) if len(part) else None,
                          "url_length_mean": float(part.url_length.mean()) if len(part) else None,
                          "url_length_p95": float(part.url_length.quantile(.95)) if len(part) else None,
                          "score_median": float(part.score_phishing.median()) if len(part) else None}
        error_summary[scheme] = stats
    pd.DataFrame(report_examples).to_csv(RESULTS / "error_examples_seed42.csv", index=False, encoding="utf-8", lineterminator="\n")
    # Top coefficients are descriptive of the fitted linear baseline, not causal explanations.
    coef = pd.read_csv(RESULTS / "runs/domain_group-seed42/coefficients.csv")
    coef.sort_values("coef", ascending=False).head(15).to_csv(RESULTS / "top_phishing_features_domain_seed42.csv", index=False, encoding="utf-8", lineterminator="\n")
    coef.sort_values("coef", ascending=True).head(15).to_csv(RESULTS / "top_legitimate_features_domain_seed42.csv", index=False, encoding="utf-8", lineterminator="\n")
    (RESULTS / "error_summary_seed42.json").write_text(json.dumps(error_summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(summary.to_string(index=False, float_format=lambda v: f"{v:.6f}"))
    print("\nPaired differences:")
    print(pd.DataFrame(diffs).to_string(index=False))
    print("\nError summary:")
    print(json.dumps(error_summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
