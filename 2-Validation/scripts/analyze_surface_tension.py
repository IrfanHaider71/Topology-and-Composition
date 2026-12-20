from pathlib import Path
import pandas as pd

revision = Path(__file__).resolve().parents[2]
(revision / "derived").mkdir(exist_ok=True)
archive = revision
supp = revision / "derived"
audit = pd.read_csv(revision / "1-Descriptor/data/endpoint_provenance.csv").query("property == 'Surface tension'")
assert len(audit) == audit.record_id.nunique() == 66
models = ["topology_selected_ridge", "composition_ridge", "composition_plus_topology_ridge"]
raw = pd.concat([pd.read_csv(archive / "2-Validation/predictions" / name) for name in
                 ["oof_predictions.csv", "supplemental_oof_predictions.csv"]])
pred = raw[(raw.property == "Surface tension") & raw.model.isin(models)].merge(
    audit, on="record_id", validate="many_to_one")
assert (pred.observed == pred.modelling_value).all()
assert not pred.duplicated(["validation", "model", "repeat", "record_id"]).any()
assert len(pred) == 3 * 66 * 5
pred["signed_error"] = pred.predicted - pred.observed
pred["absolute_error"] = pred.signed_error.abs()
keys = ["validation", "model", "record_id", "compound", "audit_outcome", "modelling_value",
        "record_value"]
compounds = pred.groupby(keys, as_index=False).agg(mean_signed_error=("signed_error","mean"),
    mean_absolute_error=("absolute_error","mean"), predictions=("predicted","size"))
compounds.to_csv(supp / "Table E1 - Surface tension compound errors.csv", index=False)

scores = []
for (scheme, model, repeat), block in pred.groupby(["validation","model","repeat"]):
    for sample, frame in [("Full", block), ("Verified",block[block.audit_outcome=="Value and form match"])]:
        assert len(frame) == (66 if sample == "Full" else 64)
        r2 = 1 - frame.signed_error.pow(2).sum() / (frame.observed-frame.observed.mean()).pow(2).sum()
        scores.append((scheme,model,repeat,sample,len(frame),frame.absolute_error.mean(),r2))
scores = pd.DataFrame(scores,columns=["scheme","model","repeat","sample","n","MAE","R2"])
summary = scores.groupby(["scheme","model","sample","n"],as_index=False)[["MAE","R2"]].mean()
summary.to_csv(supp / "Table E2 - Surface tension scoring sensitivity.csv",index=False)
print(summary[summary.model==models[0]].to_string(index=False))
print(compounds[(compounds.validation=="random_nested") & (compounds.model==models[0])]
      .nlargest(5,"mean_absolute_error")[["compound","audit_outcome","mean_signed_error","mean_absolute_error"]])
