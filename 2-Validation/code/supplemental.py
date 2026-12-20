"""Structure-only cluster holdouts and controlled incremental Ridge comparisons."""

import hashlib
import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from rdkit import DataStructs
from rdkit.ML.Cluster import Butina
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

from modeling import PREDICTIONS, VALIDATION
from descriptors import COMPOSITION, SIZE
from modeling import ALPHAS, COMBINED, OUT, ROOT, fit_spec, load_data
from modeling import make_estimator, specifications, split_folds, summarize
from descriptors import PROPERTIES


def fingerprint_clusters(X, fingerprint_columns, cutoff=0.45):
    bits = X[fingerprint_columns].to_numpy(dtype=np.uint8)
    fps = [DataStructs.CreateFromBitString("".join(map(str, row))) for row in bits]
    similarity = np.eye(len(bits))
    for i in range(len(bits)):
        similarity[i, :i] = DataStructs.BulkTanimotoSimilarity(fps[i], fps[:i])
        similarity[:i, i] = similarity[i, :i]
    distances = [1.0 - similarity[i, j] for i in range(len(bits)) for j in range(i)]
    clusters = Butina.ClusterData(distances, len(bits), cutoff, isDistData=True, reordering=True)
    groups = np.empty(len(bits), dtype=int)
    for label, members in enumerate(clusters):
        groups[list(members)] = label
    return groups, similarity


def main():
    protocol = json.loads((ROOT / "2-Validation/validation/protocol.json").read_text())
    supplement = json.loads((ROOT / "2-Validation/validation/supplemental_protocol.json").read_text())
    cohort, X, fp = load_data()
    groups, similarity = fingerprint_clusters(X, fp)
    cluster_table = cohort[["record_id", "drug"]].copy()
    cluster_table["cluster"] = groups
    cluster_table.to_csv(VALIDATION / "fingerprint_clusters.csv", index=False)
    all_specs = specifications(fp, protocol["seed"])
    alpha_grid = {"regressor__model__alpha": ALPHAS}
    for name, columns in [("size_plus_topology_ridge", SIZE + COMBINED),
                          ("composition_plus_topology_ridge", list(dict.fromkeys(COMPOSITION + COMBINED)))]:
        all_specs[name] = (make_estimator(columns, Ridge()), alpha_grid, columns)
    comparisons = ["mean", "size_ridge", "size_polynomial_ridge", "composition_ridge",
                   "fingerprint_ridge", "topology_selected_ridge",
                   "size_plus_topology_ridge", "composition_plus_topology_ridge"]
    incremental = comparisons[-2:]
    predictions, choices, similarity_rows = [], [], []
    started = datetime.now(timezone.utc).isoformat()
    with threadpool_limits(limits=1):
        for endpoint in PROPERTIES:
            y = cohort[endpoint].to_numpy(float)
            for mode, repeats, grouping, names in [
                ("random_nested", protocol["outer_repeats"], cohort.identity_group.to_numpy(), incremental),
                ("scaffold_nested", 1, cohort.scaffold.to_numpy(), incremental),
                ("cluster_nested", 1, groups, comparisons),
            ]:
                structural = mode != "random_nested"
                for repeat in range(repeats):
                    seed = protocol["seed"] + repeat
                    for fold, (train, test) in enumerate(split_folds(X, grouping, 5, seed, structural)):
                        assert not set(grouping[train]) & set(grouping[test])
                        if endpoint == PROPERTIES[0] and mode == "cluster_nested":
                            for index in test:
                                similarity_rows.append({"record_id": cohort.iloc[index].record_id,
                                                        "fold": fold,
                                                        "nearest_train_Tanimoto": float(similarity[index, train].max())})
                        for name in names:
                            estimator, params = fit_spec(all_specs[name], X.iloc[train], y[train],
                                                         grouping[train], seed + fold + 101, structural, 3)
                            predicted = estimator.predict(X.iloc[test])
                            for index, value in zip(test, predicted):
                                predictions.append({"property": endpoint, "validation": mode,
                                                    "repeat": repeat, "fold": fold, "model": name,
                                                    "record_id": cohort.iloc[index].record_id,
                                                    "drug": cohort.iloc[index].drug, "observed": y[index],
                                                    "predicted": float(value)})
                            choices.append({"property": endpoint, "validation": mode, "repeat": repeat,
                                            "fold": fold, "model": name, "params": params,
                                            "train_ids": cohort.iloc[train].record_id.tolist(),
                                            "test_ids": cohort.iloc[test].record_id.tolist()})
            print(f"Completed supplemental comparisons: {endpoint}", flush=True)
    supplement_predictions = pd.DataFrame(predictions)
    supplement_predictions.to_csv(PREDICTIONS / "supplemental_oof_predictions.csv", index=False)
    pd.DataFrame(similarity_rows).to_csv(OUT / "cluster_holdout_similarities.csv", index=False)
    (VALIDATION / "supplemental_outer_fits.json").write_text(json.dumps(choices, indent=2), encoding="utf-8")
    original = pd.read_csv(PREDICTIONS / "oof_predictions.csv")
    combined = pd.concat([original, supplement_predictions], ignore_index=True)
    if combined.duplicated(["property", "validation", "repeat", "model", "record_id"]).any():
        raise AssertionError("Repeated held-out predictions after merging supplemental models")
    # The shared summarizer creates matched primary comparisons for all three schemes.
    summarize(combined, protocol)
    incremental_rows = []
    rng = np.random.default_rng(protocol["seed"] + 401)
    for (endpoint, mode), rows in combined.groupby(["property", "validation"]):
        errors = rows.assign(error=(rows.observed - rows.predicted).abs()).groupby(["record_id", "model"]).error.mean().unstack()
        for augmented, baseline in [("size_plus_topology_ridge", "size_ridge"),
                                    ("size_plus_topology_ridge", "size_polynomial_ridge"),
                                    ("composition_plus_topology_ridge", "composition_ridge")]:
            difference = (errors[augmented] - errors[baseline]).to_numpy()
            bootstrap = difference[rng.integers(0, len(difference), size=(2000, len(difference)))].mean(axis=1)
            incremental_rows.append({"property": endpoint, "validation": mode, "model": augmented,
                                     "baseline": baseline, "MAE_difference": difference.mean(),
                                     "conditional_bootstrap_95_low": np.quantile(bootstrap, 0.025),
                                     "conditional_bootstrap_95_high": np.quantile(bootstrap, 0.975),
                                     "interval_scope": "conditional on fitted OOF predictions; not refit CV uncertainty"})
    pd.DataFrame(incremental_rows).to_csv(OUT / "incremental_comparisons.csv", index=False)
    source = ROOT / "2-Validation/code/supplemental.py"
    manifest = {"status": "completed", "started_utc": started,
                "completed_utc": datetime.now(timezone.utc).isoformat(), "protocol": supplement,
                "n": len(cohort), "n_clusters": len(np.unique(groups)),
                "cluster_sizes": pd.Series(groups).value_counts().tolist(),
                "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest()}
    (OUT / "supplemental_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
