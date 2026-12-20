import hashlib
import json
import math
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from rdkit import Chem
from scipy.stats import false_discovery_control
from sklearn.base import clone
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from modeling import PREDICTIONS, VALIDATION
from descriptors import DEGREE, DISTANCE, molecule_features
from modeling import (COMBINED, OUT, ROOT, conformal_quantile, domain_measure,
                      fit_spec, load_data, metrics, specifications, split_conformal)


DEST = ROOT / "supporting_materials" / "mathematical_analysis"
PRIMARY = "topology_selected_ridge"
PART_B = ["Molar volume", "Enthalpy of vaporization", "Boiling Point",
          "Flash Point", "Molar refractivity", "Polarizability", "Complexity",
          "Surface tension"]
ABBR = dict(zip(PART_B, ["MV", "EV", "BP", "FP", "MR", "POL", "CX", "ST"]))


def frozen_hashes():
    paths = [p for folder in (OUT, PREDICTIONS, VALIDATION)
             for p in folder.iterdir() if p.suffix in {".csv", ".json"}]
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in paths}


def error_decomposition(errors):
    errors = np.asarray(errors, dtype=float)
    bias = errors.mean()
    mse = np.mean(errors ** 2)
    variance = np.mean((errors - bias) ** 2)
    assert np.isclose(mse, bias ** 2 + variance, rtol=1e-12, atol=1e-12)
    assert np.mean(np.abs(errors)) <= np.sqrt(mse) + 1e-12
    return bias, mse, variance


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    before = frozen_hashes()
    protocol = json.loads((ROOT / "2-Validation/validation/protocol.json").read_text())
    cohort, X, fp = load_data()
    n = len(cohort)
    ids = {key: i for i, key in enumerate(cohort.record_id)}
    oof = pd.concat([pd.read_csv(PREDICTIONS / "oof_predictions.csv"),
                     pd.read_csv(PREDICTIONS / "supplemental_oof_predictions.csv")], ignore_index=True)
    assert not oof.duplicated(["property", "validation", "repeat", "model", "record_id"]).any()
    all_metrics = []
    for keys, rows in oof.groupby(["property", "validation", "repeat", "model"]):
        assert len(rows) == n
        values = metrics(rows.observed, rows.predicted)
        sy = rows.observed.std(ddof=1)
        residual = rows.predicted.to_numpy() - rows.observed.to_numpy()
        bias, mse, variance = error_decomposition(residual)
        assert np.isclose(values["R2"], 1 - n / (n - 1) * (values["RMSE"] / sy) ** 2)
        all_metrics.append(dict(zip(["property", "validation", "repeat", "model"], keys),
                                **values, bias=bias, residual_variance=variance, mse=mse))
    metrics_frame = pd.DataFrame(all_metrics)
    reference = pd.read_csv(OUT / "performance_per_repeat.csv")
    key_columns = ["property", "validation", "repeat", "model"]
    checked = reference.merge(metrics_frame, on=key_columns, suffixes=("_saved", "_audit"), validate="one_to_one")
    for column in ["MAE", "RMSE", "R2"]:
        assert np.allclose(checked[column + "_saved"], checked[column + "_audit"], rtol=1e-10, atol=1e-10)
    summary = pd.read_csv(OUT / "performance_summary.csv")
    aggregated = metrics_frame.groupby(["property", "validation", "model"])[["MAE", "RMSE", "R2"]].mean()
    assert np.allclose(summary.set_index(["property", "validation", "model"])[["MAE", "RMSE", "R2"]].sort_index(), aggregated.sort_index())
    metrics_frame.to_csv(DEST / "recomputed_metrics.csv", index=False)

    graph_checks = []
    for index, row in cohort.iterrows():
        mol = Chem.MolFromSmiles(row.standard_smiles)
        values = molecule_features(mol)
        for name, value in values.items():
            assert np.isclose(value, X.iloc[index][name], rtol=1e-11, atol=1e-9)
        graph = nx.Graph()
        graph.add_nodes_from(range(mol.GetNumAtoms()))
        graph.add_edges_from((b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds())
        degree = dict(graph.degree())
        sums = dict(nx.all_pairs_shortest_path_length(graph))
        assert sum(degree.values()) == 2 * values["edges"]
        assert sum(degree[u] + degree[v] for u, v in graph.edges()) == values["zagreb1"]
        assert sum(sum(degree[v] for v in graph.neighbors(u)) for u in graph) == values["zagreb1"]
        assert sum(sum(d.values()) for d in sums.values()) == 2 * values["wiener"]
        assert values["hyper_zagreb"] == values["forgotten"] + 2 * values["zagreb2"]
        assert values["vertices"] == row["Heavy Atom Count"]
        graph_checks.append(row.record_id)
    ranks = {name: int(np.linalg.matrix_rank(StandardScaler().fit_transform(X[columns])))
             for name, columns in [("degree", DEGREE), ("distance", DISTANCE), ("combined", COMBINED)]}

    fits = json.loads((VALIDATION / "outer_fits.json").read_text()) + json.loads((VALIDATION / "supplemental_outer_fits.json").read_text())
    specs = specifications(fp, protocol["seed"])
    coefficient_records = pd.read_csv(OUT / "ridge_coefficients.csv")
    intervals = pd.read_csv(OUT / "conformal_intervals.csv")
    domains = pd.read_csv(OUT / "applicability_domain.csv")
    assert np.array_equal(intervals.covered.to_numpy(),
                          ((intervals.observed >= intervals.lower) & (intervals.observed <= intervals.upper)).to_numpy())
    assert (intervals.lower <= intervals.upper).all()
    coverage_reference = pd.read_csv(ROOT / "3-Results/tables/uncertainty_summary.csv").set_index(["property", "validation"])
    for keys, rows in intervals.groupby(["property", "validation"]):
        reference_row = coverage_reference.loc[keys]
        widths = rows.upper - rows.lower
        assert len(rows) == reference_row.n_predictions
        assert np.isclose(rows.covered.mean(), reference_row.empirical_coverage)
        assert np.isclose(widths.median(), reference_row.median_width)
        assert np.isclose(widths.mean(), reference_row.mean_width)
    assert conformal_quantile(np.arange(13), .9) == 12
    spectral, max_prediction_difference, max_svd_difference = [], 0.0, 0.0
    checked_selection, checked_intervals = 0, 0
    for fit in fits:
        if fit["model"] != PRIMARY:
            continue
        train = np.array([ids[x] for x in fit["train_ids"]])
        test = np.array([ids[x] for x in fit["test_ids"]])
        y = cohort[fit["property"]].to_numpy(float)
        estimator = clone(specs[PRIMARY][0]).set_params(**fit["params"]).fit(X.iloc[train], y[train])
        mask = ((oof["property"] == fit["property"]) & (oof.validation == fit["validation"])
                & (oof.repeat == fit["repeat"]) & (oof.fold == fit["fold"]) & (oof.model == PRIMARY))
        recorded = oof.loc[mask].set_index("record_id").loc[cohort.iloc[test].record_id].predicted.to_numpy()
        difference = np.max(np.abs(estimator.predict(X.iloc[test]) - recorded))
        max_prediction_difference = max(max_prediction_difference, float(difference))
        assert np.allclose(estimator.predict(X.iloc[test]), recorded, rtol=1e-9, atol=1e-7)
        pipeline = estimator.regressor_
        z = pipeline[:-1].transform(X.iloc[train])
        zy = estimator.transformer_.transform(y[train].reshape(-1, 1)).ravel()
        u, singular, vt = np.linalg.svd(z, full_matrices=False)
        penalty = fit["params"]["regressor__model__alpha"]
        beta = vt.T @ ((singular / (singular ** 2 + penalty)) * (u.T @ zy))
        error = np.max(np.abs(beta - pipeline.named_steps["model"].coef_))
        max_svd_difference = max(max_svd_difference, float(error))
        assert np.allclose(beta, pipeline.named_steps["model"].coef_, atol=1e-8, rtol=1e-8)
        xscale = pipeline.named_steps["scale"]
        selected = np.array(pipeline.named_steps["select"].columns)[pipeline.named_steps["variance"].get_support()]
        ys = estimator.transformer_.scale_[0]
        raw_beta = ys * beta / xscale.scale_
        intercept = estimator.transformer_.mean_[0] + ys * pipeline.named_steps["model"].intercept_ - xscale.mean_ @ raw_beta
        native_prediction = intercept + X.iloc[test][selected].to_numpy() @ raw_beta
        assert np.allclose(native_prediction, recorded, rtol=1e-9, atol=1e-7)
        family = "degree" if list(pipeline.named_steps["select"].columns) == DEGREE else "distance" if list(pipeline.named_steps["select"].columns) == DISTANCE else "combined"
        spectral.append({"property": fit["property"], "validation": fit["validation"], "repeat": fit["repeat"], "fold": fit["fold"], "family": family,
                         "alpha": penalty, "predictors": z.shape[1], "matrix_rank": int(np.linalg.matrix_rank(z)),
                         "slope_effective_df": float(np.sum(singular ** 2 / (singular ** 2 + penalty)))})
        if fit["validation"] == "cluster_nested":
            continue
        cmask = ((coefficient_records["property"] == fit["property"]) & (coefficient_records.validation == fit["validation"])
                 & (coefficient_records.repeat == fit["repeat"]) & (coefficient_records.fold == fit["fold"]))
        saved = coefficient_records.loc[cmask].set_index("descriptor").loc[selected]
        assert np.allclose(saved.standardized_coefficient, beta, rtol=1e-8, atol=1e-8)
        assert np.allclose(saved.raw_coefficient, raw_beta, rtol=1e-8, atol=1e-8)
        # Four representative folds independently rerun the implemented inner rule.
        representative = fit["fold"] == 0 and fit["repeat"] == 0 and (
            (fit["validation"] == "random_nested" and fit["property"] in ["Complexity", "Surface tension", "Molar refractivity"])
            or (fit["validation"] == "scaffold_nested" and fit["property"] == "Complexity"))
        if representative:
            structural = fit["validation"] == "scaffold_nested"
            groups = cohort["scaffold" if structural else "identity_group"].to_numpy()[train]
            seed = protocol["seed"]
            _, selected_params = fit_spec(specs[PRIMARY], X.iloc[train], y[train], groups, seed + 101, structural, 3)
            assert selected_params == fit["params"]
            checked_selection += 1
            lower, upper, ncal = split_conformal(specs[PRIMARY], X.iloc[train], y[train], groups,
                                               X.iloc[test], seed + 2001, protocol, structural)
            imask = ((intervals["property"] == fit["property"]) & (intervals.validation == fit["validation"])
                     & (intervals.repeat == fit["repeat"]) & (intervals.fold == fit["fold"]))
            saved = intervals.loc[imask].set_index("record_id").loc[cohort.iloc[test].record_id]
            assert np.allclose(saved.lower, lower) and np.allclose(saved.upper, upper)
            assert (saved.calibration_n == ncal).all()
            checked_intervals += 1
            distances, inside, threshold = domain_measure(X.iloc[train], X.iloc[test])
            dmask = ((domains["property"] == fit["property"]) & (domains.validation == fit["validation"])
                     & (domains.repeat == fit["repeat"]) & (domains.fold == fit["fold"]))
            saved = domains.loc[dmask].set_index("record_id").loc[cohort.iloc[test].record_id]
            assert np.allclose(saved.knn_distance, distances)
            assert np.array_equal(saved.inside_domain, inside)
            assert np.allclose(saved.training_threshold, threshold)
    pd.DataFrame(spectral).to_csv(DEST / "ridge_spectral_diagnostics.csv", index=False)

    # Reproduce the original RNG ordering for both conditional bootstrap tables.
    errors = oof.assign(error=(oof.predicted - oof.observed).abs())
    baselines = pd.read_csv(OUT / "baseline_comparisons.csv")
    increments = pd.read_csv(OUT / "incremental_comparisons.csv")
    for seed, table, contrasts in [
        (protocol["seed"], baselines, [(PRIMARY, b) for b in ["mean", "size_ridge", "size_polynomial_ridge", "composition_ridge", "fingerprint_ridge"]]),
        (protocol["seed"] + 401, increments, [("size_plus_topology_ridge", "size_ridge"), ("size_plus_topology_ridge", "size_polynomial_ridge"), ("composition_plus_topology_ridge", "composition_ridge")])]:
        rng = np.random.default_rng(seed)
        for (endpoint, mode), rows in errors.groupby(["property", "validation"]):
            paired = rows.groupby(["record_id", "model"]).error.mean().unstack()
            for augmented, baseline in contrasts:
                differences = (paired[augmented] - paired[baseline]).to_numpy()
                boot = differences[rng.integers(0, n, size=(2000, n))].mean(axis=1)
                row = table[(table["property"] == endpoint) & (table.validation == mode) & (table.baseline == baseline)]
                if "model" in table:
                    row = row[row.model == augmented]
                assert len(row) == 1
                observed_delta = row.iloc[0].get("MAE_difference", row.iloc[0].get("MAE_difference_topology_minus_baseline"))
                assert np.isclose(observed_delta, differences.mean())
                assert np.allclose(row[["conditional_bootstrap_95_low", "conditional_bootstrap_95_high"]].iloc[0], np.quantile(boot, [.025, .975]))
    nulls = pd.read_csv(OUT / "permutation_null_scores.csv")
    randomization = pd.read_csv(OUT / "randomization_tests.csv")
    exceedances = []
    for row in randomization.itertuples():
        b = int((nulls.loc[nulls["property"] == row.property, "OOF_R2"] >= row.observed_OOF_R2).sum())
        assert np.isclose((b + 1) / 100, row.p_value)
        exceedances.append({"property": row.property, "exceedances": b})
    assert np.allclose(false_discovery_control(randomization.p_value.to_numpy(), method="bh"), randomization.BH_adjusted_p)

    error_rows, contrast_rows = [], []
    primary = oof[(oof.model == PRIMARY) & (oof.validation == "random_nested")]
    for endpoint in PART_B:
        rows = primary[primary["property"] == endpoint]
        e = (rows.predicted - rows.observed).to_numpy()
        bias, mse, variance = error_decomposition(e)
        sy = cohort[endpoint].std(ddof=1)
        r = metrics_frame[(metrics_frame["property"] == endpoint) & (metrics_frame.validation == "random_nested") & (metrics_frame.model == PRIMARY)]
        s = summary[(summary["property"] == endpoint) & (summary.validation == "random_nested")].set_index("model")
        squared = np.sort(e ** 2)[::-1]
        tail_n = math.ceil(.1 * len(e))
        # Independently check mean-repeat R2 uses mean squared, not mean RMSE squared.
        assert np.isclose(s.loc[PRIMARY, "R2"], 1 - n / (n - 1) * r.mse.mean() / sy ** 2)
        error_rows.append({"property": endpoint, "abbreviation": ABBR[endpoint], "prediction_instances": len(e),
                           "bias_over_sy": bias / sy, "pooled_rmse_over_sy": np.sqrt(mse) / sy,
                           "bias_fraction_mse_percent": 100 * bias ** 2 / mse,
                           "rmse_to_mae": np.sqrt(mse) / np.mean(np.abs(e)),
                           "top_10_percent_instances": tail_n,
                           "top_10_percent_squared_error_share_percent": 100 * squared[:tail_n].sum() / squared.sum()})
        contrast_rows.append({"property": endpoint, "abbreviation": ABBR[endpoint],
                              "primary_MAE": s.loc[PRIMARY, "MAE"], "size_MAE": s.loc["size_polynomial_ridge", "MAE"],
                              "composition_MAE": s.loc["composition_ridge", "MAE"],
                              "topology_vs_size_MAE_reduction_percent": 100 * (1 - s.loc[PRIMARY, "MAE"] / s.loc["size_polynomial_ridge", "MAE"]),
                              "composition_vs_topology_MAE_reduction_percent": 100 * (1 - s.loc["composition_ridge", "MAE"] / s.loc[PRIMARY, "MAE"])})
    pd.DataFrame(error_rows).to_csv(DEST / "primary_error_decomposition.csv", index=False)
    pd.DataFrame(contrast_rows).to_csv(DEST / "relative_performance_differences.csv", index=False)
    cx = []
    for mode in ["random_nested", "scaffold_nested", "cluster_nested"]:
        s = summary[(summary["property"] == "Complexity") & (summary.validation == mode)].set_index("model")
        base, augmented = s.loc["composition_ridge"], s.loc["composition_plus_topology_ridge"]
        cx.append({"validation": mode, "MAE_reduction_percent": 100 * (1 - augmented.MAE / base.MAE),
                   "squared_error_reduction_percent": 100 * (1 - (1 - augmented.R2) / (1 - base.R2))})
    pd.DataFrame(cx).to_csv(DEST / "complexity_error_reductions.csv", index=False)
    average_residual = primary.groupby(["property", "record_id"])[["observed", "predicted"]].mean()
    for endpoint in PART_B:
        a = average_residual.loc[endpoint]
        assert np.mean(abs(a.predicted - a.observed)) <= summary.query("property == @endpoint and validation == 'random_nested' and model == @PRIMARY").MAE.iloc[0] + 1e-10
    assert before == frozen_hashes(), "Original experimental files changed during audit"
    audit = {"status": "passed", "eligible_graphs_verified": len(graph_checks), "descriptor_ranks": ranks,
             "metric_vectors_recomputed": len(metrics_frame), "primary_fits_reconstructed": len(spectral),
             "max_prediction_difference": max_prediction_difference, "max_svd_coefficient_difference": max_svd_difference,
             "representative_inner_selections_rerun": checked_selection, "representative_conformal_domain_checks": checked_intervals,
             "saved_conformal_intervals_verified": len(intervals),
             "conditional_bootstrap_contrasts_reproduced": len(baselines) + len(increments),
             "permutation_exceedances": exceedances, "original_experimental_files_unchanged": True,
             "original_result_sha256": before,
             "audit_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (DEST / "verification.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in audit.items() if k != "original_result_sha256"}, indent=2))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
