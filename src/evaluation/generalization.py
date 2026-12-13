"""Cross-dataset generalisation gap: Kvasir-SEG (in-distribution test) vs CVC-ClinicDB (external)."""
import pandas as pd

METRICS = ("dice", "iou", "precision", "recall")


def generalization_table(internal: dict, external: dict) -> pd.DataFrame:
    """internal / external: {model_name: summary dict with METRICS keys}.
    gap_abs = internal - external (positive = worse on the external set);
    gap_rel_% = 100 * gap_abs / internal."""
    rows = []
    for model in internal:
        if model not in external:
            continue
        for k in METRICS:
            i, e = internal[model][k], external[model][k]
            rows.append({"model": model, "metric": k, "kvasir_test": i, "cvc_external": e,
                         "gap_abs": i - e, "gap_rel_%": 100.0 * (i - e) / i if i else float("nan")})
    return pd.DataFrame(rows)
