"""C04: audit the original UCI CSV. Never resolves, opens, or requests any URL."""
from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
ROOT = PROJECT.parents[2]
sys.path.insert(0, str(ROOT / ".tools/python-c05"))
import pandas as pd


RAW = ROOT / "自动化/证据/课程设计/01-数据与协议/raw/PhiUSIIL_Phishing_URL_Dataset.csv"
OUT = PROJECT / "results"
OUT.mkdir(parents=True, exist_ok=True)
(PROJECT / "data").mkdir(parents=True, exist_ok=True)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    df = pd.read_csv(RAW, usecols=["FILENAME", "URL", "Domain", "label"],
                     dtype=str, keep_default_na=False, encoding="utf-8-sig")
    df["label_int"] = pd.to_numeric(df["label"], errors="coerce")
    summary = {
        "audited_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "raw_path": str(RAW),
        "raw_bytes": RAW.stat().st_size,
        "raw_sha256": sha256(RAW),
        "rows": int(len(df)),
        "selected_columns": list(df.columns[:3]) + ["label"],
        "label_value_counts": {str(k): int(v) for k, v in Counter(df["label"]).items()},
        "label_numeric_summary": {
            "min": float(df["label_int"].min()), "max": float(df["label_int"].max()),
            "missing_or_nonnumeric": int(df["label_int"].isna().sum()),
        },
        "empty_url_rows": int((df["URL"] == "").sum()),
        "empty_domain_rows": int((df["Domain"] == "").sum()),
        "raw_unique_url_literal": int(df["URL"].nunique()),
        "raw_unique_domain_literal": int(df["Domain"].nunique()),
        "raw_url_duplicate_extra_rows": int(df.duplicated("URL").sum()),
        "raw_rows_with_duplicated_url": int(df.duplicated("URL", keep=False).sum()),
        "raw_domain_duplicate_extra_rows": int(df.duplicated("Domain").sum()),
    }
    # Exact literal duplicates only: no normalization, case folding or stripping.
    grouped = df.groupby("URL", sort=False)["label_int"].agg(["size", "nunique", "min", "max"])
    conflicts = grouped[grouped["nunique"] > 1]
    summary["duplicate_url_groups"] = int((grouped["size"] > 1).sum())
    summary["conflicting_label_url_groups"] = int(len(conflicts))
    summary["conflicting_label_rows"] = int(df["URL"].isin(conflicts.index).sum())
    summary["duplicate_group_sizes"] = {str(k): int(v) for k, v in Counter(grouped.loc[grouped["size"] > 1, "size"]).items()}
    summary["example_conflicting_label_groups"] = [
        {"url_sha256_prefix": hashlib.sha256(u.encode("utf-8")).hexdigest()[:16],
         "rows": int(r["size"]), "distinct_labels": int(r["nunique"])}
        for u, r in conflicts.head(10).iterrows()
    ]
    # Candidate cleaned population: discard every URL literal in a conflicting-label group.
    clean = df.loc[~df["URL"].isin(conflicts.index)].drop_duplicates("URL", keep="first").reset_index(drop=True)
    summary["candidate_dedup_rows"] = int(len(clean))
    summary["candidate_dedup_removed_rows"] = int(len(df) - len(clean))
    summary["candidate_dedup_label_counts"] = {str(int(k)): int(v) for k, v in clean["label_int"].value_counts().sort_index().items()}
    summary["candidate_dedup_unique_domain_literal"] = int(clean["Domain"].nunique())
    clean[["FILENAME", "URL", "Domain", "label"]].to_csv(
        PROJECT / "data/audited_urls.csv", index=False, encoding="utf-8", lineterminator="\n"
    )
    out = OUT / "data_audit.json"
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
