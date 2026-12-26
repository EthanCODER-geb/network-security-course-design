"""Independent integrity checks for the six frozen main runs."""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
ROOT = PROJECT.parents[2]
sys.path.insert(0, str(ROOT / ".tools/python-c05"))

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score

CFG = json.loads((PROJECT / "config/experiment.json").read_text(encoding="utf-8"))
DATA = PROJECT / "data/audited_urls.csv"
RESULTS = PROJECT / "results"


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    df = pd.read_csv(DATA, dtype=str, keep_default_na=False, encoding="utf-8")
    y = (df["label"].astype(int) == 0).astype(np.int8).to_numpy()
    domains = df["Domain"].to_numpy()
    n = len(df)
    metrics = pd.read_csv(RESULTS / "main_metrics.csv")
    rows = []
    for scheme in ["random_row", "domain_group"]:
        for seed in CFG["splits"]["seeds"]:
            run_id = f"{scheme}-seed{seed}"
            z = np.load(RESULTS / "splits" / f"{run_id}.npz")
            tr, te = z["train_idx"], z["test_idx"]
            assert len(tr) + len(te) == n
            assert len(np.unique(tr)) == len(tr) and len(np.unique(te)) == len(te)
            assert not np.intersect1d(tr, te).size
            assert np.array_equal(np.sort(np.concatenate([tr, te])), np.arange(n))
            tr_dom, te_dom = set(domains[tr]), set(domains[te])
            overlap = len(tr_dom & te_dom)
            seen_mask = np.fromiter((d in tr_dom for d in domains[te]), dtype=bool, count=len(te))
            if scheme == "domain_group":
                assert overlap == 0 and not seen_mask.any()
            p = pd.read_csv(RESULTS / "runs" / run_id / "predictions.csv")
            assert np.array_equal(p["row_index"].to_numpy(), te)
            assert np.array_equal(p["y_true_phishing"].to_numpy(), y[te])
            yp = p["y_pred_phishing"].to_numpy()
            score = p["score_phishing"].to_numpy(dtype=float)
            assert np.array_equal(yp, (score >= CFG["classifier"]["decision_threshold"]).astype(int))
            tn = int(((y[te] == 0) & (yp == 0)).sum())
            fp = int(((y[te] == 0) & (yp == 1)).sum())
            fn = int(((y[te] == 1) & (yp == 0)).sum())
            tp = int(((y[te] == 1) & (yp == 1)).sum())
            prec, rec = tp / (tp + fp), tp / (tp + fn)
            f1 = 2 * prec * rec / (prec + rec)
            m = json.loads((RESULTS / "runs" / run_id / "metrics.json").read_text(encoding="utf-8"))
            for key, value in {
                "tn": tn, "fp": fp, "fn": fn, "tp": tp, "n_train": len(tr), "n_test": len(te),
                "domain_intersection_count": overlap, "test_rows_seen_domain": int(seen_mask.sum()),
                "phishing_precision": prec, "phishing_recall": rec, "phishing_f1": f1,
                "legitimate_fpr": fp / (fp + tn),
            }.items():
                assert np.isclose(m[key], value, rtol=0, atol=1e-12), (run_id, key, m[key], value)
            for key, value in {
                "phishing_pr_auc_average_precision": average_precision_score(y[te], score),
                "roc_auc": roc_auc_score(y[te], score), "accuracy": accuracy_score(y[te], yp),
            }.items():
                assert np.isclose(m[key], value, rtol=0, atol=2e-7), (run_id, key, m[key], value)
            assert len(metrics[metrics["run_id"] == run_id]) == 1
            rows.append({
                "run_id": run_id, "rows_total": n, "train": len(tr), "test": len(te),
                "domain_overlap": overlap, "seen_rows": int(seen_mask.sum()),
                "seen_phishing": int(y[te][seen_mask].sum()),
                "seen_legitimate": int((1 - y[te][seen_mask]).sum()),
                "confusion_matches": True, "metrics_match": True,
            })
    # The saved seed-42 grouped artifact must reproduce its stored test scores.
    artifact = joblib.load(PROJECT / "artifacts/domain-group-seed42.joblib")
    run_id = "domain_group-seed42"
    z = np.load(RESULTS / "splits" / f"{run_id}.npz")
    te = z["test_idx"]
    test_urls = df["URL"].iloc[te].tolist()
    reproduced = artifact["classifier"].predict_proba(artifact["vectorizer"].transform(test_urls))[:, 1]
    stored = pd.read_csv(RESULTS / "runs" / run_id / "predictions.csv")["score_phishing"].to_numpy(dtype=float)
    max_diff = float(np.max(np.abs(reproduced - stored)))
    assert max_diff < 1e-6, max_diff
    out = {
        "verified_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "all_assertions_passed": True,
        "n_runs": len(rows),
        "data_sha256": digest(DATA),
        "config_sha256": digest(PROJECT / "config/experiment.json"),
        "run_checks": rows,
        "saved_artifact_reproduction": {
            "run_id": run_id, "max_abs_score_difference_vs_float32_csv": max_diff,
            "predictions_identical_at_threshold": bool(np.array_equal((reproduced >= 0.5).astype(int), (stored >= 0.5).astype(int))),
        },
    }
    (RESULTS / "verification.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pd.DataFrame(rows).to_csv(RESULTS / "verified_split_counts.csv", index=False, encoding="utf-8", lineterminator="\n")
    print(json.dumps({"all_assertions_passed": True, "n_runs": len(rows), "max_abs_artifact_score_difference": max_diff}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
