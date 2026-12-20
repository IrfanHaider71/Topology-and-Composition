import numpy as np
from matplotlib import cbook, mlab


def residual_points(oof, endpoint, model="topology_selected_ridge"):
    rows = oof[(oof.model == model) & (oof.validation == "random_nested") &
               (oof["property"] == endpoint)]
    if rows.empty or not np.isfinite(rows[["observed", "predicted"]]).all().all():
        raise ValueError(f"Missing or nonfinite predictions for {endpoint}")
    grouped = rows.groupby("record_id", sort=True)
    if not (grouped.size() == 3).all() or not (grouped["repeat"].nunique() == 3).all():
        raise ValueError(f"Expected three held-out repeats per record for {endpoint}")
    if not (grouped["observed"].nunique() == 1).all():
        raise ValueError(f"Reported values vary between repeats for {endpoint}")
    points = grouped[["observed", "predicted"]].mean()
    points["residual"] = points.predicted - points.observed
    return points


def residual_geometry(errors):
    errors = np.asarray(errors, dtype=float)
    if errors.ndim != 1 or not len(errors) or not np.isfinite(errors).all():
        raise ValueError("Residuals must be a nonempty finite vector")
    # Match the selected preview: Matplotlib's default Gaussian KDE and bandwidth.
    constant = np.ptp(errors) == 0
    if constant:
        xs, ys = np.array([]), np.array([])
    else:
        stats = cbook.violin_stats(errors, lambda x, y: mlab.GaussianKDE(x)(y))[0]
        widths = .375 * stats["vals"] / stats["vals"].max()
        xs = np.r_[-widths, widths[::-1], -widths[:1]]
        ys = np.r_[stats["coords"], stats["coords"][::-1], stats["coords"][:1]]
    box = cbook.boxplot_stats(errors, whis=1.5)[0]
    low, high = min(errors.min(), 0), max(errors.max(), 0)
    pad = .10 * (high - low) if high > low else max(abs(low) * .1, 1)
    return {"violin_x": xs, "violin_y": ys, "box": box,
            "jitter": np.random.default_rng(20261011).uniform(-.13, .13, len(errors)),
            "ylim": (low - pad, high + pad)}
