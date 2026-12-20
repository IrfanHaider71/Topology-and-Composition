import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean

revision = Path(__file__).resolve().parents[2]
(revision / "derived").mkdir(exist_ok=True)
original = revision
with (revision / "1-Descriptor/data/endpoint_provenance.csv").open(encoding="utf-8-sig") as f:
    provenance = {(r["property"], r["record_id"]): r for r in csv.DictReader(f)}
models = {"topology_selected_ridge", "composition_ridge", "composition_plus_topology_ridge"}
errors = defaultdict(dict)
for filename in ("oof_predictions.csv", "supplemental_oof_predictions.csv"):
    with (original / "2-Validation/predictions" / filename).open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            endpoint, rid = row["property"], row["record_id"]
            if (endpoint, rid) not in provenance or row["model"] not in models:
                continue
            assert float(row["observed"]) == float(provenance[endpoint, rid]["modelling_value"])
            group = (endpoint, row["validation"], row["model"], row["repeat"])
            error = abs(float(row["predicted"]) - float(row["observed"]))
            if rid in errors[group]:
                assert errors[group][rid] == error
            errors[group][rid] = error
scores = defaultdict(list)
for (endpoint, scheme, model, repeat), residuals in errors.items():
    assert len(residuals) == 66
    verified = [err for rid, err in residuals.items()
                if provenance[endpoint, rid]["audit_outcome"] == "Value and form match"]
    scores[endpoint, scheme, model].append((len(verified), mean(residuals.values()), mean(verified)))
assert len(scores) == 63
with (revision / "derived" / "Table C2 - Saved prediction sensitivity.csv").open(
    "w", encoding="utf-8-sig", newline=""
) as f:
    writer = csv.writer(f)
    writer.writerow(["endpoint", "scheme", "model", "repeats", "full_n", "verified_n",
                     "full_MAE", "verified_MAE"])
    for group, repeats in sorted(scores.items()):
        sizes, full, verified = zip(*repeats)
        assert len(set(sizes)) == 1
        writer.writerow([*group, len(repeats), 66, sizes[0], mean(full), mean(verified)])
