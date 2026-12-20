from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve


def compute_auroc_and_fpr95(labels: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    """Threshold-free AUROC and operating-point FPR@95TPR (from OSR lecture notes)."""
    if len(np.unique(labels)) < 2:
        return {"auroc": float("nan"), "fpr95": float("nan")}
    auroc = float(roc_auc_score(labels, scores))
    fpr, tpr, _ = roc_curve(labels, scores)
    idx = int(np.searchsorted(tpr, 0.95, side="left"))
    fpr95 = float(fpr[min(idx, len(fpr) - 1)])
    return {"auroc": auroc, "fpr95": fpr95}


def evaluate_auroc_table(records: pd.DataFrame, score_columns: list[str]) -> pd.DataFrame:
    """Evaluate AUROC and FPR@95 overall, per dataset, and per labeled vulnerability."""
    rows: list[dict[str, object]] = []
    for col in score_columns:
        valid = records.dropna(subset=[col, "is_hacked"])
        if valid.empty:
            continue
        overall = compute_auroc_and_fpr95(valid["is_hacked"].to_numpy(), valid[col].to_numpy())
        rows.append({"scope": "overall", "group": "all", "detector": col, "n": len(valid), **overall})

        for ds_name, grp in valid.groupby("dataset"):
            m = compute_auroc_and_fpr95(grp["is_hacked"].to_numpy(), grp[col].to_numpy())
            rows.append({"scope": "dataset", "group": str(ds_name), "detector": col, "n": len(grp), **m})

        clean = valid[valid["is_hacked"] == 0]
        for vuln, v_grp in valid[valid["is_hacked"] == 1].groupby("vulnerability"):
            if clean.empty:
                continue
            sub = pd.concat([clean, v_grp], ignore_index=True)
            m = compute_auroc_and_fpr95(sub["is_hacked"].to_numpy(), sub[col].to_numpy())
            rows.append({"scope": "vulnerability", "group": str(vuln), "detector": col, "n": len(sub), **m})

    return pd.DataFrame(rows)
