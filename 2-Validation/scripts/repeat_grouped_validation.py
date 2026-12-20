from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

revision = Path(__file__).resolve().parents[2]
(revision / "derived").mkdir(exist_ok=True)
project = revision
sys.path.insert(0, str(project / "2-Validation/code"))
from modeling import ALPHAS, COMBINED, fit_spec, load_data, make_estimator, metrics
from descriptors import COMPOSITION

out = revision / "derived"
results = project / "2-Validation/predictions"
cohort, features, _ = load_data()
clusters = pd.read_csv(project / "2-Validation/validation/fingerprint_clusters.csv").set_index("record_id").cluster
groups = {"scaffold_nested": cohort.scaffold, "cluster_nested": cohort.record_id.map(clusters)}
assert all(g.notna().all() for g in groups.values())
original = pd.concat([pd.read_csv(results / f) for f in
                      ["oof_predictions.csv", "supplemental_oof_predictions.csv"]])
keys = ["property", "validation", "model"]
ref = pd.read_csv(project / "2-Validation/results/performance_per_repeat.csv").set_index(keys + ["repeat"])
rows = []
for (endpoint, scheme, model), part in original[original.validation.isin(groups)].groupby(keys):
    assert len(part) == part.record_id.nunique() == 66 and part.fold.nunique() == 5
    pooled = metrics(part.observed, part.predicted)
    for k, v in pooled.items():
        assert np.isclose(ref.loc[(endpoint, scheme, model, 0), k], v)
    gr = dict(zip(cohort.record_id, groups[scheme]))
    for fold, test in part.groupby("fold"):
        testgroups = set(test.record_id.map(gr))
        assert testgroups.isdisjoint(part[part.fold != fold].record_id.map(gr))
        rows.append(dict(endpoint=endpoint, scheme=scheme, model=model, fold=fold+1,
                         compounds=len(test), groups=len(testgroups),
                         **metrics(test.observed, test.predicted)))
folds = pd.DataFrame(rows)
folds.to_csv(out / "Table D1 - Original grouped folds.csv", index=False)

cx = cohort.Complexity
baseline = "composition_ridge"
augmented = "composition_plus_topology_ridge"
specs = {}
for name, cols in [(baseline, COMPOSITION), (augmented, COMPOSITION + COMBINED)]:
    specs[name] = (make_estimator(cols, Ridge()), {"regressor__model__alpha": ALPHAS}, cols)
predictions, summaries = [], []
with threadpool_limits(limits=1):
    for scheme, grouping in groups.items():
        signatures = set()
        for seed in range(1001, 1011):
            splits = list(GroupKFold(5, shuffle=True, random_state=seed).split(features, groups=grouping))
            signature = tuple(sorted(tuple(sorted(test)) for _, test in splits))
            assert signature not in signatures
            signatures.add(signature)
            fitted = {name: np.full(len(cx), np.nan) for name in specs}
            for fold, (train, test) in enumerate(splits, 1):
                assert set(grouping.iloc[train]).isdisjoint(grouping.iloc[test])
                for name, spec in specs.items():
                    model, params = fit_spec(spec, features.iloc[train], cx.iloc[train],
                                             grouping.iloc[train], seed, structural=True, inner_folds=3)
                    pred = model.predict(features.iloc[test])
                    fitted[name][test] = pred
                    for idx, value in zip(test, pred):
                        predictions.append((scheme, seed, fold, cohort.record_id[idx], grouping[idx],
                                            name, params["regressor__model__alpha"], cx[idx], value))
            scores = {name:metrics(cx, pred)["MAE"] for name, pred in fitted.items()}
            summaries.append(dict(scheme=scheme, seed=seed, baseline_MAE=scores[baseline],
                                  augmented_MAE=scores[augmented], difference=scores[augmented]-scores[baseline]))
pd.DataFrame(predictions, columns=["scheme","seed","fold","record_id","group","model","alpha",
                                   "observed_CX","predicted_CX"]).to_csv(
    revision / "derived" / "repeated_grouped_cx.csv", index=False)
repeats = pd.DataFrame(summaries)
repeats.to_csv(out / "Table D2 - Repeated grouped CX comparisons.csv", index=False)
cx_folds = folds[folds.endpoint == "Complexity"].pivot(index=["scheme","fold"],columns="model",values="MAE")
print((cx_folds[augmented]-cx_folds[baseline]).round(3))
print(repeats.groupby("scheme").difference.agg(["min","median","max"]))
