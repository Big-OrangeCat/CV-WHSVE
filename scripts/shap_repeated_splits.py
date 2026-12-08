"""Reconstruct archived nested final ensembles and check split-wise SHAP stability.

Before explaining a reconstructed model, its held-out raw probabilities must
match the archived probabilities. Only aggregate feature importances and
verification summaries are saved; records and individual explanations stay
private. The attribution method differs from the original fixed-split figure.
"""
import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.base import clone
from sklearn.model_selection import train_test_split


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repository", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seeds", nargs="+", type=int, default=list(range(42, 133, 10)))
    p.add_argument("--verify-only", action="store_true")
    p.add_argument("--background-size", type=int, default=10)
    p.add_argument("--explain-size", type=int, default=30)
    args = p.parse_args()
    sys.path.insert(0, str(args.repository))
    from src.utils.data import load_plr_table
    from src.utils.features import extract_plr_features
    from src.cv_whsve.model_pool import build_candidate_models
    if not args.verify_only:
        import shap

    x, y, ids = load_plr_table(str(args.data))
    features, names = extract_plr_features(x)
    args.out.mkdir(parents=True, exist_ok=True)
    print(f"Extracted {len(names)} candidates for {len(y)} records", flush=True)
    frames, verification = [], []
    for seed in args.seeds:
        if (args.archive / f"seed_{seed}").exists():
            ref = args.archive / f"seed_{seed}"
        elif seed == 42:
            ref = args.archive / "corrected_deterministic_seed42"
        else:
            matches = [p / f"seed_{seed}" for p in
                       (args.archive / "corrected_deterministic_partA", args.archive / "corrected_deterministic_partB")
                       if (p / f"seed_{seed}").exists()]
            if len(matches) != 1:
                raise FileNotFoundError(f"Expected exactly one archived run for seed {seed}")
            ref = matches[0]
        meta = json.loads((ref / "run_metadata.json").read_text(encoding="utf-8"))
        pred_ref = pd.read_csv(ref / "test_predictions.csv")
        tr, te = train_test_split(np.arange(len(y)), test_size=.2, stratify=y, random_state=seed)
        if not (np.array_equal(pred_ref["row_id"], ids[te]) and np.array_equal(pred_ref["y_true"], y[te])):
            raise ValueError(f"Seed {seed}: records differ from archive")
        weights = meta["final_weights"]
        candidates = build_candidate_models(seed, profile="full")
        models = {}
        for name in meta["final_models"]:
            start = time.monotonic()
            models[name] = clone(candidates[name]).fit(features[tr], y[tr])
            print(f"Seed {seed}: fitted {name} in {time.monotonic()-start:.1f}s", flush=True)
        def predict(values):
            return sum(weights[name] * models[name].predict_proba(values)[:, 1] for name in weights)
        reconstructed = predict(features[te])
        delta = np.abs(reconstructed - pred_ref["raw_ensemble_probability"].to_numpy())
        max_delta = float(delta.max())
        print(f"Seed {seed}: maximum archived raw-probability difference {max_delta:.10g}", flush=True)
        if max_delta > 1e-6:
            raise ValueError(f"Seed {seed}: could not reproduce archived ensemble probabilities")
        verification.append({"seed": seed, "max_raw_probability_difference": max_delta})
        if args.verify_only:
            continue
        # Select records without using outcomes: these are descriptive model
        # explanations, not model-selection or clinical-performance estimates.
        rng = np.random.default_rng(seed)
        bg = rng.choice(tr, size=min(args.background_size, len(tr)), replace=False)
        cases = rng.choice(te, size=min(args.explain_size, len(te)), replace=False)
        explainer = shap.Explainer(predict, features[bg], algorithm="permutation", feature_names=names, seed=seed)
        start = time.monotonic()
        explanation = explainer(features[cases], max_evals=2 * len(names) + 1)
        vals = np.asarray(explanation.values)
        retained = set(meta["retained_features"])
        frame = pd.DataFrame({"seed": seed, "feature": names,
                              "mean_abs_shap": np.abs(vals).mean(axis=0),
                              "mean_signed_shap": vals.mean(axis=0)})
        frame = frame[frame["feature"].isin(retained)].copy()
        frame["rank"] = frame["mean_abs_shap"].rank(ascending=False, method="average")
        frames.append(frame)
        frame.to_csv(args.out / f"aggregate_importance_seed_{seed}.csv", index=False)
        print(f"Seed {seed}: SHAP finished in {time.monotonic()-start:.1f}s", flush=True)
    pd.DataFrame(verification).to_csv(args.out / "reconstruction_checks.csv", index=False)
    if args.verify_only:
        return
    all_frames = pd.concat(frames, ignore_index=True)
    all_frames.to_csv(args.out / "all_seed_feature_importances.csv", index=False)
    pairs = []
    for a, b in itertools.combinations(args.seeds, 2):
        fa = all_frames[all_frames.seed == a].set_index("feature")
        fb = all_frames[all_frames.seed == b].set_index("feature")
        common = fa.index.intersection(fb.index)
        if len(common) != 41:
            raise ValueError(f"Seed pair {a}/{b} does not have 41 shared retained features")
        rho = float(spearmanr(fa.loc[common, "rank"], fb.loc[common, "rank"]).statistic)
        top_a = set(fa.nsmallest(5, "rank").index)
        top_b = set(fb.nsmallest(5, "rank").index)
        pairs.append({"seed_a": a, "seed_b": b, "spearman_rho": rho,
                      "top5_overlap_count": len(top_a & top_b)})
    pd.DataFrame(pairs).to_csv(args.out / "pairwise_stability.csv", index=False)
    if pairs:
        pp = pd.DataFrame(pairs)
        print("Rank correlation median/range", pp.spearman_rho.median(), pp.spearman_rho.min(), pp.spearman_rho.max())
        print("Top-five overlap median/range", pp.top5_overlap_count.median(), pp.top5_overlap_count.min(), pp.top5_overlap_count.max())


if __name__ == "__main__":
    main()
