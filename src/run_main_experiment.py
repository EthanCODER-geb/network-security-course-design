"""C05 preregistered main experiment: offline URL-only baseline, six fits.

Run from any directory with the bundled/configured Python 3.14:
    python -X utf8 src/run_main_experiment.py
No code in this file opens a network connection or follows a URL.
"""
from __future__ import annotations

import gc
import hashlib
import json
import os
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
ROOT = PROJECT.parents[2]
sys.path.insert(0, str(ROOT / ".tools/python-c05"))

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split


DATA = PROJECT / "data/audited_urls.csv"
CONFIG = PROJECT / "config/experiment.json"
RESULTS = PROJECT / "results"
MODELS = PROJECT / "artifacts"
for directory in [RESULTS / "runs", RESULTS / "splits", MODELS]:
    directory.mkdir(parents=True, exist_ok=True)
LOG = RESULTS / "experiment.log"


def emit(text: str) -> None:
    line = f"[{datetime.now().astimezone().isoformat(timespec='seconds')}] {text}"
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8", newline="\n") as f:
        f.write(line + "\n")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> int:
    warnings.filterwarnings("ignore", category=FutureWarning)
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    emit("START main experiment; config SHA-256=" + sha256(CONFIG))
    df = pd.read_csv(DATA, dtype=str, keep_default_na=False, encoding="utf-8")
    assert list(df.columns) == ["FILENAME", "URL", "Domain", "label"], df.columns
    assert len(df) == cfg["population"]["expected_rows"]
    assert df["URL"].nunique() == len(df)
    labels = df["label"].astype(int).to_numpy()
    # Classifier target: 1 = phishing (original label 0), 0 = legitimate (original label 1).
    y = (labels == int(cfg["population"]["positive_class"])).astype(np.int8)
    assert int(y.sum()) == cfg["population"]["expected_phishing_label0"]
    assert int((1 - y).sum()) == cfg["population"]["expected_legitimate_label1"]
    urls = df["URL"].astype(str).tolist()
    domains = df["Domain"].astype(str).to_numpy()
    n = len(df)
    emit(f"LOAD rows={n} phishing={int(y.sum())} legitimate={int((1-y).sum())} unique_domains={df.Domain.nunique()} pandas={pd.__version__} sklearn={sklearn.__version__}")
    env = {
        "python": sys.version, "pandas": pd.__version__, "numpy": np.__version__,
        "sklearn": sklearn.__version__, "joblib": joblib.__version__,
        "logical_cpu_count": os.cpu_count(), "config_sha256": sha256(CONFIG),
        "data_sha256": sha256(DATA),
    }
    (RESULTS / "environment.json").write_text(json.dumps(env, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    seeds = cfg["splits"]["seeds"]
    scheme_order = ["random_row", "domain_group"]
    index_by_seed: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for seed in seeds:
        train_idx, test_idx = train_test_split(
            np.arange(n), test_size=cfg["splits"]["test_fraction"],
            random_state=seed, stratify=y,
        )
        assert not set(train_idx.tolist()) & set(test_idx.tolist())
        assert len(train_idx) + len(test_idx) == n
        index_by_seed[seed] = (np.sort(train_idx), np.sort(test_idx))
        np.savez_compressed(RESULTS / "splits" / f"random_row-seed{seed}.npz",
                            train_idx=np.sort(train_idx), test_idx=np.sort(test_idx))
        splitter = GroupShuffleSplit(n_splits=1, test_size=cfg["splits"]["test_fraction"], random_state=seed)
        tr, te = next(splitter.split(np.arange(n), y, groups=domains))
        assert not set(tr.tolist()) & set(te.tolist())
        assert len(tr) + len(te) == n
        assert not set(domains[tr].tolist()) & set(domains[te].tolist())
        np.savez_compressed(RESULTS / "splits" / f"domain_group-seed{seed}.npz",
                            train_idx=np.sort(tr), test_idx=np.sort(te))
        index_by_seed[(seed, "domain_group")] = (np.sort(tr), np.sort(te))

    metric_rows = []
    for scheme in scheme_order:
        for seed in seeds:
            started = time.monotonic()
            run_id = f"{scheme}-seed{seed}"
            run_dir = RESULTS / "runs" / run_id
            run_dir.mkdir(parents=True, exist_ok=True)
            if scheme == "domain_group":
                train_idx, test_idx = index_by_seed[(seed, "domain_group")]
            else:
                train_idx, test_idx = index_by_seed[seed]
            train_domains = set(domains[train_idx].tolist())
            test_domains = set(domains[test_idx].tolist())
            intersection = train_domains & test_domains
            seen_mask = np.fromiter((d in train_domains for d in domains[test_idx]), dtype=bool, count=len(test_idx))
            if scheme == "domain_group":
                assert len(intersection) == 0 and not seen_mask.any()
            emit(f"RUN {run_id} train_rows={len(train_idx)} test_rows={len(test_idx)} seen_test_rows={int(seen_mask.sum())}")
            train_urls = [urls[i] for i in train_idx.tolist()]
            test_urls = [urls[i] for i in test_idx.tolist()]
            y_train, y_test = y[train_idx], y[test_idx]

            vec = TfidfVectorizer(
                analyzer=cfg["features"]["analyzer"],
                ngram_range=tuple(cfg["features"]["ngram_range"]),
                lowercase=cfg["features"]["lowercase"],
                min_df=cfg["features"]["min_df"],
                max_df=cfg["features"]["max_df"],
                sublinear_tf=cfg["features"]["sublinear_tf"],
                norm=cfg["features"]["norm"],
            )
            t = time.monotonic()
            X_train = vec.fit_transform(train_urls)
            fit_vec = time.monotonic() - t
            t = time.monotonic()
            X_test = vec.transform(test_urls)
            transform_vec = time.monotonic() - t
            assert X_train.shape[0] == len(train_idx) and X_test.shape[0] == len(test_idx)
            emit(f"  VECTOR fit_s={fit_vec:.2f} transform_s={transform_vec:.2f} features={X_train.shape[1]} nnz_train={X_train.nnz} nnz_test={X_test.nnz}")
            model = LogisticRegression(
                solver=cfg["classifier"]["solver"], l1_ratio=0.0,
                # sklearn 1.10 uses alpha = 1/C; preregistered C=1.0 -> alpha=1.0.
                alpha=1.0 / cfg["classifier"]["C"], class_weight=cfg["classifier"]["class_weight"],
                max_iter=cfg["classifier"]["max_iter"], tol=cfg["classifier"]["tol"],
                random_state=seed,
            )
            t = time.monotonic()
            model.fit(X_train, y_train)
            fit_model = time.monotonic() - t
            t = time.monotonic()
            score = model.predict_proba(X_test)[:, 1]
            pred = (score >= cfg["classifier"]["decision_threshold"]).astype(np.int8)
            predict_s = time.monotonic() - t
            tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel().tolist()
            precision = tp / (tp + fp) if tp + fp else float("nan")
            recall = tp / (tp + fn) if tp + fn else float("nan")
            f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
            fpr = fp / (fp + tn) if fp + tn else float("nan")
            specificity = tn / (tn + fp) if tn + fp else float("nan")
            test_labels_orig = labels[test_idx]
            test_seen_y = y_test[seen_mask]
            row = {
                "run_id": run_id, "scheme": scheme, "seed": seed,
                "n_total": n, "n_train": len(train_idx), "n_test": len(test_idx),
                "train_phishing": int(y_train.sum()), "train_legitimate": int((1 - y_train).sum()),
                "test_phishing": int(y_test.sum()), "test_legitimate": int((1 - y_test).sum()),
                "test_phishing_rate": float(y_test.mean()),
                "train_unique_domains": len(train_domains), "test_unique_domains": len(test_domains),
                "domain_intersection_count": len(intersection),
                "domains_only_train": len(train_domains - test_domains),
                "domains_only_test": len(test_domains - train_domains),
                "test_rows_seen_domain": int(seen_mask.sum()),
                "test_rows_seen_domain_rate": float(seen_mask.mean()),
                "test_seen_domain_phishing": int(test_seen_y.sum()),
                "test_seen_domain_legitimate": int((1 - test_seen_y).sum()),
                "test_rows_unseen_domain": int((~seen_mask).sum()),
                "test_unseen_domain_phishing": int(y_test[~seen_mask].sum()),
                "test_unseen_domain_legitimate": int((1 - y_test[~seen_mask]).sum()),
                "tn": tn, "fp": fp, "fn": fn, "tp": tp,
                "phishing_precision": precision, "phishing_recall": recall, "phishing_f1": f1,
                "specificity": specificity, "legitimate_fpr": fpr,
                "accuracy": float(accuracy_score(y_test, pred)),
                "phishing_pr_auc_average_precision": float(average_precision_score(y_test, score)),
                "roc_auc": float(roc_auc_score(y_test, score)),
                "features": int(X_train.shape[1]), "nnz_train": int(X_train.nnz), "nnz_test": int(X_test.nnz),
                "vectorizer_fit_seconds": round(fit_vec, 3), "vectorizer_transform_seconds": round(transform_vec, 3),
                "model_fit_seconds": round(fit_model, 3), "predict_seconds": round(predict_s, 3),
                "total_seconds": round(time.monotonic() - started, 3),
                "solver_n_iter": int(np.asarray(model.n_iter_).ravel()[0]),
                "decision_threshold": cfg["classifier"]["decision_threshold"],
                "model_intercept": float(model.intercept_[0]),
            }
            metric_rows.append(row)
            (run_dir / "metrics.json").write_text(json.dumps(row, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            pd.DataFrame({
                "row_index": test_idx.astype(np.int64), "label_original": test_labels_orig.astype(int),
                "y_true_phishing": y_test.astype(int), "score_phishing": score.astype(np.float32),
                "y_pred_phishing": pred.astype(int), "correct": (pred == y_test).astype(int),
            }).to_csv(run_dir / "predictions.csv", index=False, encoding="utf-8", lineterminator="\n")
            pd.DataFrame({"feature": vec.get_feature_names_out(), "coef": model.coef_.ravel()}).to_csv(
                run_dir / "coefficients.csv", index=False, encoding="utf-8", lineterminator="\n"
            )
            if seed == 42 and scheme == "domain_group":
                joblib.dump({"vectorizer": vec, "classifier": model, "run_id": run_id, "config": cfg},
                            MODELS / "domain-group-seed42.joblib", compress=3)
            emit(f"RESULT {run_id} precision={precision:.6f} recall={recall:.6f} f1={f1:.6f} fpr={fpr:.6f} ap={row['phishing_pr_auc_average_precision']:.6f} roc_auc={row['roc_auc']:.6f} fit_s={fit_model:.2f} total_s={row['total_seconds']:.2f}")
            pd.DataFrame(metric_rows).to_csv(RESULTS / "main_metrics_partial.csv", index=False, encoding="utf-8", lineterminator="\n")
            del vec, X_train, X_test, model, score, pred
            gc.collect()
            pd.DataFrame(metric_rows).to_csv(RESULTS / "main_metrics.csv", index=False, encoding="utf-8", lineterminator="\n")
    done = pd.DataFrame(metric_rows)
    done.to_csv(RESULTS / "main_metrics.csv", index=False, encoding="utf-8", lineterminator="\n")
    emit(f"DONE runs={len(done)} total_seconds={done.total_seconds.sum():.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
