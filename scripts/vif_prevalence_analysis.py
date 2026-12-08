"""Local-only diagnostics for the prespecified random-state-42 split.

The output comprises aggregate feature diagnostics and hypothetical
prevalence scenarios only; raw records and predictions are not exported.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repository", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    sys.path.insert(0, str(args.repository))
    from src.utils.data import load_plr_table
    from src.utils.features import extract_plr_features

    args.out.mkdir(parents=True, exist_ok=True)
    sequences, labels, row_ids = load_plr_table(str(args.data))
    assert len(labels) == 1063 and np.sum(labels == 1) == 523
    tr, te = train_test_split(np.arange(len(labels)), test_size=0.2,
                              stratify=labels, random_state=42)
    metadata = json.loads((args.reference / "run_metadata.json").read_text(encoding="utf-8"))
    predictions = pd.read_csv(args.reference / "test_predictions.csv")
    if not (np.array_equal(predictions["row_id"].to_numpy(), row_ids[te]) and
            np.array_equal(predictions["y_true"].to_numpy(), labels[te])):
        raise ValueError("Current data/split does not match archived test prediction records")

    features, names = extract_plr_features(sequences[tr])
    x = SimpleImputer(strategy="median").fit_transform(features)
    selector = VarianceThreshold(threshold=0.0).fit(x)
    kept = [n for n, yes in zip(names, selector.get_support()) if yes]
    if kept != metadata["retained_features"]:
        raise ValueError("Retained feature names do not match the archived workflow")
    x = selector.transform(x).astype(np.float64)
    z = (x - x.mean(axis=0)) / x.std(axis=0)
    if not np.isfinite(z).all():
        raise ValueError("Non-finite values after standardization")
    rows = []
    for i, name in enumerate(kept):
        design = np.delete(z, i, axis=1)
        coefficients = np.linalg.lstsq(design, z[:, i], rcond=None)[0]
        residual_fraction = float(np.sum((z[:, i] - design @ coefficients) ** 2) /
                                  np.sum(z[:, i] ** 2))
        vif = np.inf if residual_fraction <= 1e-12 else max(1.0, 1.0 / residual_fraction)
        rows.append({"feature": name, "vif": vif, "residual_fraction": residual_fraction})
    pd.DataFrame(rows).sort_values("vif", ascending=False).to_csv(
        args.out / "vif_training.csv", index=False)
    singular = np.linalg.svd(z, compute_uv=False)
    print("VIF: training n", len(tr), "features", len(kept), "rank", np.linalg.matrix_rank(z),
          "infinite", sum(np.isinf(row["vif"]) for row in rows),
          "smallest singular value", singular[-1], flush=True)

    prevalence = [0.01, 0.05, 0.10, 0.20, 0.50]
    y = predictions["y_true"].to_numpy()
    prob = predictions["calibrated_probability"].to_numpy()
    metrics = pd.read_csv(args.reference / "test_metrics.csv").set_index("decision_rule")
    results = []
    for rule in ("calibrated_probability_0.5", "training_oof_youden_threshold"):
        threshold = float(metrics.loc[rule, "threshold"])
        predicted = prob >= threshold
        tp = int(np.sum(predicted & (y == 1)))
        fn = int(np.sum(~predicted & (y == 1)))
        tn = int(np.sum(~predicted & (y == 0)))
        fp = int(np.sum(predicted & (y == 0)))
        sensitivity = tp / (tp + fn)
        specificity = tn / (tn + fp)
        assert np.isclose(sensitivity, metrics.loc[rule, "sensitivity"])
        assert np.isclose(specificity, metrics.loc[rule, "specificity"])
        for pi in prevalence:
            ppv = sensitivity * pi / (sensitivity * pi + (1 - specificity) * (1 - pi))
            npv = specificity * (1 - pi) / (specificity * (1 - pi) + (1 - sensitivity) * pi)
            results.append({"rule": rule, "threshold": threshold, "prevalence": pi,
                            "sensitivity": sensitivity, "specificity": specificity,
                            "ppv": ppv, "npv": npv,
                            "positive_fraction": sensitivity*pi+(1-specificity)*(1-pi),
                            "tp_per_10000": 10000*pi*sensitivity,
                            "fp_per_10000": 10000*(1-pi)*(1-specificity),
                            "fn_per_10000": 10000*pi*(1-sensitivity),
                            "tn_per_10000": 10000*(1-pi)*specificity,
                            "heldout_tp": tp, "heldout_fn": fn, "heldout_tn": tn,
                            "heldout_fp": fp})
    pd.DataFrame(results).to_csv(args.out / "prevalence_scenarios.csv", index=False)
    # Under an illustrative pure prior-probability shift, convert a 0.5
    # cutoff on the prevalence-adjusted posterior to a cutoff on the
    # existing case-control-scale probability. This is not a validated
    # clinical recalibration or an optimized clinical threshold.
    reference_prevalence = float(np.mean(labels[tr]))
    adjusted = []
    for pi in prevalence:
        odds_multiplier = (pi / (1.0-pi)) / (reference_prevalence / (1.0-reference_prevalence))
        cutoff = 1.0 / (1.0 + odds_multiplier)
        predicted = prob >= cutoff
        tp = int(np.sum(predicted & (y == 1)))
        fn = int(np.sum(~predicted & (y == 1)))
        tn = int(np.sum(~predicted & (y == 0)))
        fp = int(np.sum(predicted & (y == 0)))
        se = tp / (tp + fn)
        sp = tn / (tn + fp)
        ppv_denom = se*pi + (1-sp)*(1-pi)
        npv_denom = sp*(1-pi) + (1-se)*pi
        adjusted.append({"prevalence": pi, "reference_prevalence": reference_prevalence,
                         "original_probability_cutoff": cutoff, "sensitivity": se,
                         "specificity": sp, "ppv": se*pi/ppv_denom if ppv_denom else np.nan,
                         "npv": sp*(1-pi)/npv_denom if npv_denom else np.nan,
                         "heldout_tp": tp, "heldout_fn": fn, "heldout_tn": tn, "heldout_fp": fp})
    pd.DataFrame(adjusted).to_csv(args.out / "prior_adjusted_cutoff_scenarios.csv", index=False)
    print("Validated archived participant order, labels, thresholds and confusion matrices.", flush=True)
    print(pd.DataFrame(results)[["rule", "prevalence", "ppv", "npv"]].to_string(index=False))


if __name__ == "__main__":
    main()
