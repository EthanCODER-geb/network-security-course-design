"""Post-hoc diagnostic: quantify simple URL-surface cues and a rule baseline.

This script is exploratory. It does not modify the frozen main protocol,
the main predictions, or the selected seeds. No URL is opened or fetched.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from urllib.parse import urlsplit

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
ROOT = PROJECT.parents[2]
sys.path.insert(0, str(ROOT / ".tools/python-c05"))

import pandas as pd

DATA = PROJECT / "data/audited_urls.csv"
OUT = PROJECT / "results/diagnostics"
OUT.mkdir(parents=True, exist_ok=True)


def cues(url: str) -> tuple[bool, bool]:
    """Use only literal, case-insensitive scheme and leading-www cues."""
    parsed = urlsplit(url.strip())
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").lower()
    return scheme == "https", host.startswith("www.")


def confusion(y_true: list[int], y_pred: list[int]) -> dict:
    tp = sum(t == 1 and p == 1 for t, p in zip(y_true, y_pred))
    fp = sum(t == 0 and p == 1 for t, p in zip(y_true, y_pred))
    fn = sum(t == 1 and p == 0 for t, p in zip(y_true, y_pred))
    tn = sum(t == 0 and p == 0 for t, p in zip(y_true, y_pred))
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    f1 = 2 * precision * recall / (precision + recall)
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "phishing_precision": precision, "phishing_recall": recall,
        "phishing_f1": f1, "legitimate_fpr": fp / (fp + tn),
        "accuracy": (tp + tn) / len(y_true),
    }


def main() -> None:
    df = pd.read_csv(DATA, dtype=str, keep_default_na=False, encoding="utf-8")
    y = (df["label"].astype(int) == 0).astype(int).tolist()
    flags = [cues(url) for url in df["URL"]]
    names = {
        (True, True): "https_with_www",
        (True, False): "https_without_www",
        (False, True): "non_https_with_www",
        (False, False): "non_https_without_www",
    }
    rows = []
    for yi, label in [(1, "phishing"), (0, "legitimate")]:
        total = sum(v == yi for v in y)
        for flag, name in names.items():
            k = sum(v == yi and f == flag for v, f in zip(y, flags))
            rows.append({"class": label, "surface_pattern": name, "count": k,
                         "class_share": k / total, "population_share": k / len(y)})
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "surface_pattern_by_class.csv", index=False, encoding="utf-8", lineterminator="\n")

    # Deliberately simple one-line heuristic chosen after observing class shares:
    # predict legitimate iff the literal prefix cues are https and leading www.
    rule_pred = [0 if (is_https and has_www) else 1 for is_https, has_www in flags]
    result = {
        "status": "post-hoc exploratory diagnostic; not a preregistered main model",
        "rows": len(df),
        "phishing": sum(y),
        "legitimate": len(y) - sum(y),
        "patterns": rows,
        "transparent_rule": "predict legitimate iff scheme == https and hostname starts with www., otherwise phishing",
        "rule_confusion_phishing_positive": confusion(y, rule_pred),
        "interpretation_boundary": (
            "A high score from surface cues is evidence of shortcut learnability in this dataset, "
            "not evidence that all legitimate sites use HTTPS+www or that phishing sites can be "
            "recognized by prefixes in deployment. The rule was constructed after looking at the data."
        ),
    }
    (OUT / "surface_cues.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"rule": result["transparent_rule"], "metrics": result["rule_confusion_phishing_positive"]}, ensure_ascii=False, indent=2))
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
