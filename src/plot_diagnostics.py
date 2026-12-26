"""Plot completed post-hoc diagnostics; never changes the preregistered results."""
from __future__ import annotations

import json
import sys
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

RES = PROJECT / "results"
FIG = PROJECT / "报告/figures"
FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "DejaVu Sans"], "axes.unicode_minus": False,
    "font.size": 10.5, "axes.titlesize": 11.5, "axes.labelsize": 10.5,
    "figure.dpi": 180, "savefig.dpi": 180, "axes.spines.top": False, "axes.spines.right": False,
})


def main() -> int:
    cue = json.loads((RES / "diagnostics/surface_cues.json").read_text(encoding="utf-8"))
    pat = pd.DataFrame(cue["patterns"])
    order = ["https_with_www", "https_without_www", "non_https_with_www", "non_https_without_www"]
    labels = ["HTTPS + www", "HTTPS、无 www", "非 HTTPS + www", "非 HTTPS、无 www"]
    colors = ["#4C8C7A", "#8FBFB1", "#D97757", "#F1B89D"]

    fig, ax = plt.subplots(figsize=(8.4, 3.2))
    for row, cls, y, name in [(0, "phishing", 1, "钓鱼 URL"), (1, "legitimate", 0, "正常 URL")]:
        left = 0.0
        for key, label, color in zip(order, labels, colors):
            share = float(pat.query("`class` == @cls and surface_pattern == @key").class_share.iloc[0]) * 100
            if share <= 0:
                continue
            ax.barh(y, share, left=left, height=.52, color=color, edgecolor="white", linewidth=.8)
            if share >= 8:
                ax.text(left + share / 2, y, f"{share:.2f}%", ha="center", va="center",
                        color="#17252A" if color in ("#8FBFB1", "#F1B89D") else "white", fontsize=10)
            left += share
    ax.set_yticks([1, 0], ["钓鱼 URL\n(n=100,520)", "正常 URL\n(n=134,850)"])
    ax.set_xlim(0, 100)
    ax.set_xlabel("各真实类别内部的 URL 表面形式占比（%）")
    ax.set_title("图5  全量审计：正常类全部为 HTTPS+www，钓鱼类混合四种表面形式")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in colors]
    ax.legend(handles, labels, ncol=4, loc="upper center", bbox_to_anchor=(.5, -.26), frameon=False, fontsize=8.8)
    fig.tight_layout()
    fig.savefig(FIG / "fig5_surface_cues.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)

    raw = pd.read_csv(RES / "main_metrics.csv")
    norm = pd.read_csv(RES / "diagnostics/surface_normalized/metrics.csv")
    assert len(raw) == len(norm) == 6
    specs = [
        ("phishing_recall", "钓鱼召回率", 100, "越高越好"),
        ("phishing_f1", "钓鱼 F1", 100, "越高越好"),
        ("legitimate_fpr", "正常样本误报率", 100, "越低越好"),
    ]
    schemes = ["random_row", "domain_group"]
    colors_scheme = {"random_row": "#3B6EA8", "domain_group": "#D45D4C"}
    names = {"random_row": "随机按行", "domain_group": "Domain 分组"}
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.65))
    for ax, (metric, title, scale, direction) in zip(axes, specs):
        for i, scheme in enumerate(schemes):
            a = raw.loc[raw.scheme == scheme, metric].to_numpy(float) * scale
            b = norm.loc[norm.scheme == scheme, metric].to_numpy(float) * scale
            for j in range(3):
                ax.plot([i - .16, i + .16], [a[j], b[j]], color=colors_scheme[scheme], alpha=.48, lw=.8, zorder=1)
            ax.scatter(np.full(3, i - .16), a, s=31, facecolors="white", edgecolors=colors_scheme[scheme], linewidths=1.35, zorder=6)
            ax.scatter(np.full(3, i + .16), b, s=30, color=colors_scheme[scheme], marker="D", zorder=6)
            ax.hlines([a.mean(), b.mean()], i - .27, i + .27, colors="#263238", linewidth=1.45, zorder=4)
            ax.plot([i - .16, i + .16], [a.mean(), b.mean()], color="#263238", lw=1.45, zorder=4)
        allv = np.r_[raw[metric].to_numpy(float), norm[metric].to_numpy(float)] * scale
        lo, hi = float(allv.min()), float(allv.max())
        span = max(hi - lo, .01)
        ax.set_ylim(max(0, lo - span * .28), hi + span * .30)
        ax.set_xticks([0, 1], ["随机按行", "Domain 分组"])
        ax.set_xlim(-.48, 1.48)
        ax.set_title(f"{title}\n（{direction}）")
        ax.set_ylabel("百分比（%）")
        ax.grid(axis="y", alpha=.16, linestyle="--")
    from matplotlib.lines import Line2D
    handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="white", markeredgecolor="#455A64", markersize=6, label="主实验：原始表面形式"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor="#455A64", markeredgecolor="#455A64", markersize=6, label="探索诊断：表面形式规范化"),
        Line2D([0], [0], color="#263238", lw=1.45, label="黑色短线及连线：三次种子均值"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, -.065), ncol=3, frameon=False, fontsize=8.7)
    fig.suptitle("图6  表面线索规范化后的探索性压力测试：性能明显回落", y=1.015, fontsize=12.2)
    fig.tight_layout()
    fig.savefig(FIG / "fig6_shortcut_sensitivity.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("WROTE fig5_surface_cues.png, fig6_shortcut_sensitivity.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
