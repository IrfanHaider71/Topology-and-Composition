"""Prespecified nested QSPR comparisons, uncertainty, and null experiments."""

import argparse
import hashlib
import json
import math
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import false_discovery_control
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import VarianceThreshold
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, GroupKFold, KFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.svm import SVR
from threadpoolctl import threadpool_limits
from xgboost import XGBRegressor

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "1-Descriptor/code"))
from descriptors import COMPOSITION, DEGREE, DISTANCE, ROOT, SIZE
from descriptors import PROPERTIES

OUT = ROOT / "2-Validation/results"
PREDICTIONS = ROOT / "2-Validation/predictions"
VALIDATION = ROOT / "2-Validation/validation"
ALPHAS = [0.1, 10.0, 1000.0]
COMBINED = DEGREE + DISTANCE


class FeatureSelector(TransformerMixin, BaseEstimator):
    def __init__(self, columns):
        self.columns = columns

    def fit(self, X, y=None):
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        return X.loc[:, self.columns].to_numpy(dtype=float)


def make_estimator(columns, model):
    pipeline = Pipeline([
        ("select", FeatureSelector(columns)), ("variance", VarianceThreshold()),
        ("scale", StandardScaler()), ("model", model),
    ])
    return TransformedTargetRegressor(regressor=pipeline, transformer=StandardScaler())


def specifications(fingerprint_columns, seed):
    alpha_grid = {"regressor__model__alpha": ALPHAS}
    polynomial = make_estimator(SIZE, Ridge())
    polynomial.regressor.steps.insert(3, ("polynomial", PolynomialFeatures(include_bias=False)))
    return {
        "mean": (DummyRegressor(), {}, SIZE),
        "size_ridge": (make_estimator(SIZE, Ridge()), alpha_grid, SIZE),
        "size_polynomial_ridge": (polynomial, {**alpha_grid, "regressor__polynomial__degree": [1, 2, 3]}, SIZE),
        "composition_ridge": (make_estimator(COMPOSITION, Ridge()), alpha_grid, COMPOSITION),
        "fingerprint_ridge": (make_estimator(fingerprint_columns, Ridge()), alpha_grid, fingerprint_columns),
        "degree_ridge": (make_estimator(DEGREE, Ridge()), alpha_grid, DEGREE),
        "distance_ridge": (make_estimator(DISTANCE, Ridge()), alpha_grid, DISTANCE),
        "combined_ridge": (make_estimator(COMBINED, Ridge()), alpha_grid, COMBINED),
        "topology_selected_ridge": (make_estimator(COMBINED, Ridge()), {
            **alpha_grid, "regressor__select__columns": [DEGREE, DISTANCE, COMBINED],
        }, COMBINED),
        "combined_ols": (make_estimator(COMBINED, LinearRegression()), {}, COMBINED),
        "combined_svr": (make_estimator(COMBINED, SVR()), {"regressor__model__C": [1.0, 10.0, 100.0]}, COMBINED),
        "combined_rf": (make_estimator(COMBINED, RandomForestRegressor(n_estimators=150, random_state=seed, n_jobs=1)), {
            "regressor__model__max_depth": [3, None], "regressor__model__min_samples_leaf": [2, 4],
        }, COMBINED),
        "combined_xgb": (make_estimator(COMBINED, XGBRegressor(n_estimators=120, learning_rate=0.05, subsample=0.9, colsample_bytree=0.9, objective="reg:squarederror", random_state=seed, n_jobs=1)), {
            "regressor__model__max_depth": [2, 3], "regressor__model__reg_lambda": [1.0, 10.0],
        }, COMBINED),
    }


def split_folds(X, groups, n_splits, seed, structural=False):
    if len(np.unique(groups)) < n_splits:
        raise ValueError("Insufficient independent groups for requested validation")
    if structural or len(np.unique(groups)) < len(groups):
        cv = GroupKFold(n_splits=n_splits, shuffle=not structural, random_state=None if structural else seed)
        return list(cv.split(X, groups=groups))
    return list(KFold(n_splits=n_splits, shuffle=True, random_state=seed).split(X))


def fit_spec(spec, X, y, groups, seed, structural=False, inner_folds=3):
    estimator, grid, _ = spec
    if not grid:
        return clone(estimator).fit(X, y), {}
    folds = split_folds(X, groups, inner_folds, seed, structural)
    search = GridSearchCV(estimator, grid, cv=folds, scoring="neg_mean_absolute_error", n_jobs=1, error_score="raise")
    search.fit(X, y)
    return search.best_estimator_, search.best_params_


def metrics(y, predicted):
    return {"MAE": float(mean_absolute_error(y, predicted)), "RMSE": float(math.sqrt(mean_squared_error(y, predicted))), "R2": float(r2_score(y, predicted))}


def domain_measure(X_train, X_test):
    scaler = StandardScaler().fit(X_train[COMBINED])
    a, b = scaler.transform(X_train[COMBINED]), scaler.transform(X_test[COMBINED])
    train_dist = cdist(a, a)
    np.fill_diagonal(train_dist, np.inf)
    k = min(3, len(a) - 1)
    reference = np.sort(train_dist, axis=1)[:, :k].mean(axis=1)
    threshold = float(np.quantile(reference, 0.95))
    query = np.sort(cdist(b, a), axis=1)[:, :k].mean(axis=1)
    return query, query <= threshold, threshold


def conformal_quantile(residuals, coverage):
    rank = math.ceil((len(residuals) + 1) * coverage)
    return float(np.sort(residuals)[rank - 1]) if rank <= len(residuals) else math.inf


def split_conformal(spec, X_train, y_train, groups_train, X_test, seed, protocol, structural):
    unique_groups = np.unique(groups_train)
    proper_groups, calibration_groups = train_test_split(unique_groups, test_size=protocol["interval_calibration_fraction"], random_state=seed)
    proper = np.flatnonzero(np.isin(groups_train, proper_groups))
    calibration = np.flatnonzero(np.isin(groups_train, calibration_groups))
    if len(np.unique(groups_train[proper])) < protocol["inner_folds"]:
        return None
    estimator, _ = fit_spec(spec, X_train.iloc[proper], y_train[proper], groups_train[proper], seed, structural, protocol["inner_folds"])
    residuals = np.abs(y_train[calibration] - estimator.predict(X_train.iloc[calibration]))
    q = conformal_quantile(residuals, protocol["interval_nominal_coverage"])
    center = estimator.predict(X_test)
    return center - q, center + q, len(calibration)


def load_data():
    cohort = pd.read_csv(ROOT / "1-Descriptor/data/compounds.csv").sort_values("record_id").reset_index(drop=True)
    if len(cohort) < 30:
        raise ValueError("Insufficient audited compounds for the proposed experiments")
    descriptors = pd.read_csv(ROOT / "1-Descriptor/features/descriptors.csv").set_index("record_id")
    X = descriptors.loc[cohort.record_id].reset_index(drop=True)
    stored = np.load(ROOT / "1-Descriptor/features/fingerprints.npz")
    by_id = {key: bits for key, bits in zip(stored["record_ids"], stored["bits"])}
    fingerprint_columns = [f"fp_{i}" for i in range(2048)]
    fingerprints = pd.DataFrame(np.stack([by_id[key] for key in cohort.record_id]), columns=fingerprint_columns)
    X = pd.concat([X, fingerprints], axis=1)
    return cohort, X, fingerprint_columns


def coefficient_rows(estimator, endpoint, mode, repeat, fold):
    pipeline = estimator.regressor_
    selected = np.array(pipeline.named_steps["select"].columns)
    names = selected[pipeline.named_steps["variance"].get_support()]
    standardized = pipeline.named_steps["model"].coef_.ravel()
    raw = standardized * estimator.transformer_.scale_[0] / pipeline.named_steps["scale"].scale_
    return [{"property": endpoint, "validation": mode, "repeat": repeat, "fold": fold, "descriptor": name, "standardized_coefficient": float(a), "raw_coefficient": float(b)} for name, a, b in zip(names, standardized, raw)]


def run_comparisons(cohort, X, specifications_, protocol):
    predictions, choices, intervals, coefficients, domains, importance = [], [], [], [], [], []
    for endpoint in PROPERTIES:
        y = cohort[endpoint].to_numpy(float)
        for mode, repeats, group_column in [("random_nested", protocol["outer_repeats"], "identity_group"), ("scaffold_nested", 1, "scaffold")]:
            groups = cohort[group_column].to_numpy()
            structural = mode == "scaffold_nested"
            for repeat in range(repeats):
                seed = protocol["seed"] + repeat
                outer = split_folds(X, groups, protocol["outer_folds"], seed, structural)
                for fold, (train, test) in enumerate(outer):
                    if set(groups[train]) & set(groups[test]):
                        raise AssertionError("Group leakage across outer test split")
                    for name, spec in specifications_.items():
                        estimator, params = fit_spec(spec, X.iloc[train], y[train], groups[train], seed + fold + 101, structural, protocol["inner_folds"])
                        predicted = estimator.predict(X.iloc[test])
                        for index, value in zip(test, predicted):
                            predictions.append({"property": endpoint, "validation": mode, "repeat": repeat, "fold": fold, "model": name, "record_id": cohort.iloc[index].record_id, "drug": cohort.iloc[index].drug, "observed": y[index], "predicted": float(value)})
                        choices.append({"property": endpoint, "validation": mode, "repeat": repeat, "fold": fold, "model": name, "n_train": len(train), "n_test": len(test), "params": params, "train_R2": float(r2_score(y[train], estimator.predict(X.iloc[train]))), "train_ids": cohort.iloc[train].record_id.tolist(), "test_ids": cohort.iloc[test].record_id.tolist()})
                        if name != "topology_selected_ridge":
                            continue
                        coefficients.extend(coefficient_rows(estimator, endpoint, mode, repeat, fold))
                        distances, inside, threshold = domain_measure(X.iloc[train], X.iloc[test])
                        for index, dist, within in zip(test, distances, inside):
                            domains.append({"property": endpoint, "validation": mode, "repeat": repeat, "fold": fold, "record_id": cohort.iloc[index].record_id, "knn_distance": dist, "training_threshold": threshold, "inside_domain": bool(within)})
                        bounds = split_conformal(spec, X.iloc[train], y[train], groups[train], X.iloc[test], seed + fold + 2001, protocol, structural)
                        if bounds is not None:
                            lower, upper, ncal = bounds
                            for index, lo, hi in zip(test, lower, upper):
                                intervals.append({"property": endpoint, "validation": mode, "repeat": repeat, "fold": fold, "record_id": cohort.iloc[index].record_id, "observed": y[index], "lower": lo, "upper": hi, "calibration_n": ncal, "covered": bool(lo <= y[index] <= hi)})
                        if repeat == 0:
                            selected = estimator.regressor_.named_steps["select"].columns
                            test_X = X.iloc[test][selected].copy()
                            base_error = mean_absolute_error(y[test], estimator.predict(test_X))
                            rng = np.random.default_rng(seed + fold + 9001)
                            for column in selected:
                                changes = []
                                for _ in range(5):
                                    shuffled = test_X.copy()
                                    shuffled[column] = rng.permutation(shuffled[column].to_numpy())
                                    changes.append(mean_absolute_error(y[test], estimator.predict(shuffled)) - base_error)
                                importance.append({"property": endpoint, "validation": mode, "fold": fold, "descriptor": column, "heldout_MAE_increase": float(np.mean(changes))})
        pd.DataFrame(predictions).to_csv(PREDICTIONS / "oof_predictions.csv", index=False)
        print(f"Completed nested comparisons: {endpoint}", flush=True)
    pd.DataFrame(intervals).to_csv(OUT / "conformal_intervals.csv", index=False)
    pd.DataFrame(coefficients).to_csv(OUT / "ridge_coefficients.csv", index=False)
    pd.DataFrame(domains).to_csv(OUT / "applicability_domain.csv", index=False)
    pd.DataFrame(importance).to_csv(OUT / "heldout_permutation_importance.csv", index=False)
    (VALIDATION / "outer_fits.json").write_text(json.dumps(choices, indent=2), encoding="utf-8")
    summarize(pd.DataFrame(predictions), protocol)


def summarize(predictions, protocol):
    per_repeat = []
    for (endpoint, mode, repeat, model), rows in predictions.groupby(["property", "validation", "repeat", "model"]):
        if rows.record_id.duplicated().any():
            raise AssertionError("Duplicate OOF prediction within an evaluation repeat")
        per_repeat.append({"property": endpoint, "validation": mode, "repeat": repeat, "model": model, "n": len(rows), **metrics(rows.observed, rows.predicted)})
    per_repeat = pd.DataFrame(per_repeat)
    per_repeat.to_csv(OUT / "performance_per_repeat.csv", index=False)
    summary = per_repeat.groupby(["property", "validation", "model"]).agg(n=("n", "first"), MAE=("MAE", "mean"), MAE_repeat_SD=("MAE", "std"), RMSE=("RMSE", "mean"), R2=("R2", "mean"), R2_repeat_SD=("R2", "std")).reset_index()
    summary.to_csv(OUT / "performance_summary.csv", index=False)
    comparisons = []
    rng = np.random.default_rng(protocol["seed"])
    for (endpoint, mode), rows in predictions.groupby(["property", "validation"]):
        errors = rows.assign(error=(rows.observed - rows.predicted).abs()).groupby(["record_id", "model"]).error.mean().unstack()
        for baseline in ("mean", "size_ridge", "size_polynomial_ridge", "composition_ridge", "fingerprint_ridge"):
            differences = (errors["topology_selected_ridge"] - errors[baseline]).to_numpy()
            samples = rng.integers(0, len(differences), size=(protocol["bootstrap_replicates"], len(differences)))
            boot = differences[samples].mean(axis=1)
            comparisons.append({"property": endpoint, "validation": mode, "baseline": baseline, "MAE_difference_topology_minus_baseline": differences.mean(), "conditional_bootstrap_95_low": np.quantile(boot, 0.025), "conditional_bootstrap_95_high": np.quantile(boot, 0.975), "interval_scope": "conditional on fitted OOF predictions; not refit CV uncertainty"})
    pd.DataFrame(comparisons).to_csv(OUT / "baseline_comparisons.csv", index=False)


def nested_primary_prediction(X, y, groups, folds, spec, seed, inner_folds):
    predicted = np.empty(len(y))
    for fold, (train, test) in enumerate(folds):
        fitted, _ = fit_spec(spec, X.iloc[train], y[train], groups[train], seed + fold + 101, False, inner_folds)
        predicted[test] = fitted.predict(X.iloc[test])
    return predicted


def permutation_worker(index, X, y, groups, folds, spec, seed, inner_folds):
    with threadpool_limits(limits=1):
        shuffled = np.random.default_rng(seed + 10000 + index).permutation(y)
        predicted = nested_primary_prediction(X, shuffled, groups, folds, spec, seed, inner_folds)
        return index, float(r2_score(shuffled, predicted))


def run_permutations(cohort, X, spec, protocol, workers):
    # Null repetitions repeat family selection and tuning, not just the final fit.
    groups = cohort.identity_group.to_numpy()
    folds = split_folds(X, groups, protocol["outer_folds"], protocol["seed"])
    X = X[COMBINED]
    rows, nulls = [], []
    for endpoint in PROPERTIES:
        y = cohort[endpoint].to_numpy(float)
        observed = float(r2_score(y, nested_primary_prediction(X, y, groups, folds, spec, protocol["seed"], protocol["inner_folds"])))
        scores = []
        generator = joblib.Parallel(n_jobs=workers, return_as="generator_unordered")(
            joblib.delayed(permutation_worker)(i, X, y, groups, folds, spec, protocol["seed"], protocol["inner_folds"]) for i in range(protocol["permutations"])
        )
        for index, score in generator:
            scores.append(score)
            nulls.append({"property": endpoint, "permutation": index, "OOF_R2": score})
            if len(scores) % 33 == 0:
                print(f"Randomization {endpoint}: {len(scores)}/{protocol['permutations']}", flush=True)
        pvalue = (1 + sum(score >= observed for score in scores)) / (len(scores) + 1)
        rows.append({"property": endpoint, "observed_OOF_R2": observed, "n_permutations": len(scores), "null_R2_mean": np.mean(scores), "p_value": pvalue, "procedure": "nested family-selected Ridge"})
        pd.DataFrame(nulls).to_csv(OUT / "permutation_null_scores.csv", index=False)
    table = pd.DataFrame(rows)
    table["BH_adjusted_p"] = false_discovery_control(table.p_value.to_numpy(), method="bh")
    table.to_csv(OUT / "randomization_tests.csv", index=False)


def run_eda(cohort, X):
    cohort[PROPERTIES].describe().T.to_csv(OUT / "property_descriptive_statistics.csv")
    cohort[PROPERTIES].corr().to_csv(OUT / "property_pearson_correlations.csv")
    cohort[PROPERTIES].corr(method="spearman").to_csv(OUT / "property_spearman_correlations.csv")
    X[SIZE + COMBINED].corr(method="spearman").to_csv(OUT / "descriptor_spearman_correlations.csv")
    records = []
    for endpoint in PROPERTIES:
        for descriptor in SIZE + COMBINED:
            records.append({"property": endpoint, "descriptor": descriptor, "pearson": np.corrcoef(cohort[endpoint], X[descriptor])[0, 1], "spearman": pd.Series(cohort[endpoint]).corr(X[descriptor], method="spearman")})
    pd.DataFrame(records).to_csv(OUT / "descriptor_property_correlations.csv", index=False)
    direct = cohort[["record_id", "drug", "Molecular weight", "Heavy Atom Count", "rdkit_molecular_weight", "graph_heavy_atoms", "pubchem_molecular_weight"]].copy()
    direct["mass_error_rdkit"] = direct.rdkit_molecular_weight - direct["Molecular weight"]
    direct["atom_count_error"] = direct.graph_heavy_atoms - direct["Heavy Atom Count"]
    direct.to_csv(OUT / "deterministic_structure_references.csv", index=False)


def manifest(cohort, protocol, started, status):
    import importlib.metadata

    versions = {name: importlib.metadata.version(name) for name in ("rdkit", "networkx", "scikit-learn", "xgboost", "numpy", "pandas", "scipy", "matplotlib", "openpyxl")}
    source_files = [
        *sorted((ROOT / "2-Validation/code").glob("*.py")),
        *sorted(VALIDATION.glob("*protocol.json")),
        *sorted((ROOT / "1-Descriptor/code").glob("*.py")),
        *sorted((ROOT / "1-Descriptor/data").iterdir()),
        *sorted((ROOT / "1-Descriptor/features").iterdir()),
    ]
    value = {"status": status, "started_utc": started, "updated_utc": datetime.now(timezone.utc).isoformat(), "python": platform.python_version(), "versions": versions, "protocol": protocol, "primary_n": len(cohort), "primary_ids": cohort.record_id.tolist(), "n_identity_groups": cohort.identity_group.nunique(), "n_scaffold_groups": cohort.scaffold.nunique(), "sha256": {path.relative_to(ROOT).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest() for path in source_files}}
    (OUT / "run_manifest.json").write_text(json.dumps(value, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["comparisons", "permutations", "all"], default="all")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    protocol = json.loads((ROOT / "2-Validation/validation/protocol.json").read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    started = datetime.now(timezone.utc).isoformat()
    cohort, X, fp = load_data()
    specs = specifications(fp, protocol["seed"])
    manifest(cohort, protocol, started, "running_" + args.stage)
    print(f"Primary cohort {len(cohort)}, {cohort.scaffold.nunique()} scaffold groups; stage={args.stage}", flush=True)
    with threadpool_limits(limits=1):
        if args.stage in ("comparisons", "all"):
            run_eda(cohort, X)
            run_comparisons(cohort, X, specs, protocol)
        if args.stage in ("permutations", "all"):
            run_permutations(cohort, X, specs["topology_selected_ridge"], protocol, args.workers)
    manifest(cohort, protocol, started, "completed_" + args.stage)
    print("Completed requested stage", flush=True)


if __name__ == "__main__":
    main()
