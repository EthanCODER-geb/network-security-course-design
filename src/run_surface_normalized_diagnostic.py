"""Post-hoc stress test: remove literal scheme/https and leading-www shortcuts.

The six saved main splits and the frozen vectorizer/classifier settings are
reused. Both training and test URL strings are normalized before fitting.
This exploratory ablation is stored separately and never replaces main results.
No URL is opened or fetched.
"""
from __future__ import annotations

import gc
import json
import sys
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
ROOT = PROJECT.parents[2]
sys.path.insert(0, str(ROOT / ".tools/python-c05"))

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score

CFG = json.loads((PROJECT / "config/experiment.json").read_text(encoding="utf-8"))
DATA = PROJECT / "data/audited_urls.csv"
MAIN = PROJECT / "results"
OUT = MAIN / "diagnostics/surface_normalized"
(OUT / "runs").mkdir(parents=True, exist_ok=True)


def normalize_surface(url: str) -> str:
    """Unify http/https and remove one leading www. from the authority."""
    s = url.strip()
    low = s.lower()
    if low.startswith("https://"):
        s = "http://" + s[len("https://"):]
    elif low.startswith("http://"):
        s = "http://" + s[len("http://"):]
    if s.startswith("http://"):
        rest = s[len("http://"):]
        if rest.lower().startswith("www."):
            rest = rest[4:]
        s = "http://" + rest
    return s


def emit(text: str) -> None:
    line = f"[{datetime.now().astimezone().isoformat(timespec='seconds')}] {text}"
    print(line, flush=True)
    with (OUT / "diagnostic.log").open("a", encoding="utf-8", newline="\n") as f:
        f.write(line + "\n")


def main() -> int:
    df = pd.read_csv(DATA, dtype=str, keep_default_na=False, encoding="utf-8")
    y_all = (df["label"].astype(int) == 0).astype(np.int8).to_numpy()
    urls = [normalize_surface(url) for url in df["URL"]]
    assert len(urls) == len(df) == 235370
    rows = []
    emit("START post-hoc surface-normalized diagnostic; original splits reused")
    for scheme in ["random_row", "domain_group"]:
        for seed in CFG["splits"]["seeds"]:
            start = time.monotonic()
            run_id = f"{scheme}-seed{seed}"
            split = np.load(MAIN / "splits" / f"{run_id}.npz")
            train_idx, test_idx = split["train_idx"], split["test_idx"]
            train_urls = [urls[i] for i in train_idx.tolist()]
            test_urls = [urls[i] for i in test_idx.tolist()]
            y_train, y_test = y_all[train_idx], y_all[test_idx]
            vec = TfidfVectorizer(
                analyzer=CFG["features"]["analyzer"],
                ngram_range=tuple(CFG["features"]["ngram_range"]),
                lowercase=CFG["features"]["lowercase"], min_df=CFG["features"]["min_df"],
                max_df=CFG["features"]["max_df"], sublinear_tf=CFG["features"]["sublinear_tf"],
                norm=CFG["features"]["norm"],
            )
            X_train = vec.fit_transform(train_urls)
            X_test = vec.transform(test_urls)
            model = LogisticRegression(
                solver=CFG["classifier"]["solver"], l1_ratio=0.0, alpha=1.0 / CFG["classifier"]["C"],
                class_weight=CFG["classifier"]["class_weight"], max_iter=CFG["classifier"]["max_iter"],
                tol=CFG["classifier"]["tol"], random_state=seed,
            )
            model.fit(X_train, y_train)
            score = model.predict_proba(X_test)[:, 1]
            pred = (score >= CFG["classifier"]["decision_threshold"]).astype(np.int8)
            tn, fp, fn, tp = [
                int(((y_test == a) & (pred == b)).sum())
                for a, b in [(0, 0), (0, 1), (1, 0), (1, 1)]
            ]
            precision = tp / (tp + fp) if tp + fp else float("nan")
            recall = tp / (tp + fn) if tp + fn else float("nan")
            f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
            row = {
                "run_id": run_id, "scheme": scheme, "seed": seed, "diagnostic": "surface_normalized",
                "n_train": len(train_idx), "n_test": len(test_idx), "tn": tn, "fp": fp, "fn": fn, "tp": tp,
                "phishing_precision": precision, "phishing_recall": recall, "phishing_f1": f1,
                "legitimate_fpr": fp / (fp + tn),
                "phishing_pr_auc_average_precision": float(average_precision_score(y_test, score)),
                "roc_auc": float(roc_auc_score(y_test, score)),
                "accuracy": float(accuracy_score(y_test, pred)),
                "features": int(X_train.shape[1]), "nnz_train": int(X_train.nnz), "nnz_test": int(X_test.nnz),
                "total_seconds": round(time.monotonic() - start, 3),
                "solver_n_iter": int(np.asarray(model.n_iter_).ravel()[0]),
                "decision_threshold": CFG["classifier"]["decision_threshold"],
            }
            run_dir = OUT / "runs" / run_id
            run_dir.mkdir(exist_ok=True)
            (run_dir / "metrics.json").write_text(json.dumps(row, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            pd.DataFrame({
                "row_index": test_idx.astype(np.int64), "y_true_phishing": y_test.astype(int),
                "score_phishing": score.astype(np.float32), "y_pred_phishing": pred.astype(int),
            }).to_csv(run_dir / "predictions.csv", index=False, encoding="utf-8", lineterminator="\n")
            pd.DataFrame({"feature": vec.get_feature_names_out(), "coef": model.coef_.ravel()}).to_csv(
                run_dir / "coefficients.csv", index=False, encoding="utf-8", lineterminator="\n")
            rows.append(row)
            pd.DataFrame(rows).to_csv(OUT / "metrics.csv", index=False, encoding="utf-8", lineterminator="\n")
            emit(f"RESULT {run_id} precision={precision:.6f} recall={recall:.6f} f1={f1:.6f} fpr={fp/(fp+tn):.6f} ap={row['phishing_pr_auc_average_precision']:.6f} total_s={row['total_seconds']:.2f}")
            del vec, X_train, X_test, model, score, pred
            gc.collect()
    data = pd.DataFrame(rows)
    summary = data.groupby("scheme").agg(
        n_seeds=("seed", "nunique"), recall_mean=("phishing_recall", "mean"),
        recall_std=("phishing_recall", lambda x: x.std(ddof=1)),
        f1_mean=("phishing_f1", "mean"), f1_std=("phishing_f1", lambda x: x.std(ddof=1)),
        fpr_mean=("legitimate_fpr", "mean"), ap_mean=("phishing_pr_auc_average_precision", "mean"),
        roc_auc_mean=("roc_auc", "mean"), accuracy_mean=("accuracy", "mean"),
    ).reset_index()
    summary.to_csv(OUT / "summary.csv", index=False, encoding="utf-8", lineterminator="\n")
    (OUT / "README.txt").write_text(
        "Post-hoc exploratory diagnostic. Not preregistered; not a replacement for main results.\n"
        "Transform applied to training and test strings before TfidfVectorizer: "
        "unify http/https to http://; remove one literal leading www. from the authority.\n"
        "All other characters unchanged. Existing six main split index files reused. "
        "Same vectorizer and logistic-regression settings as frozen config.\n", encoding="utf-8")
    emit("DONE runs=6")
    print(summary.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
