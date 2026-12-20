"""Run from the extracted reproducibility archive using standard-library Python."""
import csv
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median, stdev

if not __debug__:
    raise RuntimeError("Run the verifier without Python optimization (-O).")

root = Path(__file__).resolve().parent
research = root
results = root / "2-Validation/results"
prediction_dir = root / "2-Validation/predictions"
validation = root / "2-Validation/validation"


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


hashes = json.loads((root / "SHA256.json").read_text())
for name, checksum in hashes.items():
    assert hashlib.sha256((root / name).read_bytes()).hexdigest() == checksum, name
curated = read(root / "1-Descriptor/data/compounds.csv")
values = {r["record_id"]: r for r in curated}
assert len(curated) == len(values) == 66
assert all(r["standard_smiles"] and r["standard_inchikey"] for r in curated)
clusters = {r["record_id"]: r["cluster"] for r in read(validation / "fingerprint_clusters.csv")}
fits = {}
predictions = defaultdict(dict)
for prefix in ("", "supplemental_"):
    for fit in json.loads((validation / (prefix + "outer_fits.json")).read_text()):
        key = tuple(str(fit[k]) for k in ("property", "validation", "repeat", "model", "fold"))
        train, test = set(fit["train_ids"]), set(fit["test_ids"])
        assert train.isdisjoint(test) and train | test == values.keys()
        assert key not in fits and isinstance(fit["params"], dict)
        groups = clusters if key[1] == "cluster_nested" else {
            rid: rec["scaffold" if key[1] == "scaffold_nested" else "identity_group"]
            for rid, rec in values.items()}
        assert {groups[i] for i in train}.isdisjoint(groups[i] for i in test)
        fits[key] = test
    for r in read(prediction_dir / (prefix + "oof_predictions.csv")):
        key = tuple(r[k] for k in ("property", "validation", "repeat", "model", "fold"))
        rid = r["record_id"]
        assert rid in fits[key] and rid not in predictions[key[:-1]]
        y = float(r["observed"])
        assert y == float(values[rid][key[0]])
        predictions[key[:-1]][rid] = (y, float(r["predicted"]))
metrics = read(results / "performance_per_repeat.csv")
assert len(predictions) == len(metrics) == 680
for row in metrics:
    key = tuple(row[k] for k in ("property", "validation", "repeat", "model"))
    assert predictions[key].keys() == values.keys()
    pairs = predictions[key].values()
    errors = [p-y for y,p in pairs]
    mse = mean(e*e for e in errors)
    avg = mean(y for y,p in pairs)
    scores = (mean(map(abs,errors)), math.sqrt(mse), 1-mse/mean((y-avg)**2 for y,p in pairs))
    for label, score in zip(("MAE","RMSE","R2"),scores):
        assert math.isclose(score,float(row[label]),rel_tol=1e-9,abs_tol=1e-9), (key,label)
cx = [r for r in metrics if r["property"]=="Complexity" and r["validation"]=="random_nested"]
base, aug = (mean(float(r["MAE"]) for r in cx if r["model"]==model)
             for model in ("composition_ridge","composition_plus_topology_ridge"))
print(f"Verified {len(hashes)} file hashes, {len(fits)} outer fits, {len(metrics)} "
      f"complete metric vectors and {sum(map(len,predictions.values()))} predictions.")
print(f"Matched random-validation CX: baseline {base:.3f}, augmented {aug:.3f}, reduction {100*(1-aug/base):.2f}%.")

