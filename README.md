# Topology and Composition

Code and data for *Predictive Modelling of Molecular Properties of Antidiabetic Compounds Using Topological and Composition-Enriched Descriptors*, by Irfan Haider and coauthors.

**Journal:** Journal of Molecular Graphics and Modelling

The study examines what molecular topology adds to size and composition in the prediction of ten database-reported attributes of sixty-six antidiabetic compounds.

## Repository layout

| Path | Contents |
| --- | --- |
| 1-Descriptor/code | Graph construction and descriptor functions |
| 1-Descriptor/data | Frozen modelling dataset, canonical isomeric SMILES, and provenance |
| 1-Descriptor/features | Descriptor matrix and archived 2,048-bit Morgan fingerprints |
| 2-Validation/code | Model fitting, evaluation and mathematical audit |
| 2-Validation/validation | Protocols, fingerprint cluster membership, outer train/test IDs and fitted hyperparameters |
| 2-Validation/predictions | Main and supplemental out-of-fold predictions and grouped complexity sensitivity predictions |
| 2-Validation/results | Metrics, model comparisons, applicability diagnostics, uncertainty and randomization results |
| 2-Validation/scripts | Provenance scoring, surface-tension diagnostics and repeated grouped validation |
| 3-Results/code | Statistical figures, molecular-graph illustration and Figure S1 |
| 3-Results/tables | Main results, interval summaries and reference coordinates for Figure S1 |

## Data and provenance

Study IDs D001–D066 connect the files. The modelling CSV uses the same inputs as the manuscript. The provenance CSV gives the values used for modelling and the matching database records, with units, methods and conditions where documented. The timestamps in the PubChem metadata identify structure queries. The ChemSpider dates identify the later property checks. To join predictions to saved fits, use property, validation scheme, repeat, model and fold.

## Evidence for source and validation checks

- **Endpoint provenance and scoring sensitivity.** The [record audit](1-Descriptor/data/endpoint_provenance.csv) contains all 462 compound–attribute pairs, including the modelled value, audited prediction, form match, displayed unit, available conditions and verification date. The [verified-pair scoring table](2-Validation/results/Table%20C2%20-%20Saved%20prediction%20sensitivity.csv) compares full-panel and verified-subset MAE with the same held-out predictions. Reproduce it with [score_verified_endpoints.py](2-Validation/scripts/score_verified_endpoints.py).
- **Structural group allocation.** The [outer-fold table](2-Validation/results/Table%20D1%20-%20Original%20grouped%20folds.csv) gives test-set sizes, group counts and fold-level metrics. The [repeated grouped comparison](2-Validation/results/Table%20D2%20-%20Repeated%20grouped%20CX%20comparisons.csv) gives paired complexity MAEs for ten allocations per scheme. The [compound-level predictions](2-Validation/predictions/repeated_grouped_cx.csv) provide seed and group memberships. Reproduce the tables with [repeat_grouped_validation.py](2-Validation/scripts/repeat_grouped_validation.py).
- **Surface tension.** The [compound-level error table](2-Validation/results/Table%20E1%20-%20Surface%20tension%20compound%20errors.csv) links signed and absolute errors to the audited records. The [scoring sensitivity table](2-Validation/results/Table%20E2%20-%20Surface%20tension%20scoring%20sensitivity.csv) reports MAE and R² for the full and verified samples. Reproduce both with [analyze_surface_tension.py](2-Validation/scripts/analyze_surface_tension.py).
- **Compound data and reproducibility.** Join [compounds.csv](1-Descriptor/data/compounds.csv) and [descriptors.csv](1-Descriptor/features/descriptors.csv) by study ID for the structures, property values and graph sizes. Property units follow manuscript Table 1 and the displayed units in the record audit. The [validation settings](2-Validation/validation/) and [held-out predictions](2-Validation/predictions/) provide the complete train/test assignments, selected settings, outcomes and compound predictions.

The three sensitivity scripts write CSVs to the local `derived/` directory. Compare those files with the named reference CSVs under `2-Validation/results/`. Use `python -B verify.py` to check the tracked data and saved out-of-fold results.

## Reproduce the analysis

Run these commands from the repository root with Python 3.12. Use a separate copy for the optional refits, which write to the results, predictions and validation directories.

    python -B verify.py
    python -m pip install -r requirements.txt
    python -B 1-Descriptor/check_features.py
    python -B 2-Validation/code/mathematical_audit.py
    python -B 2-Validation/scripts/score_verified_endpoints.py
    python -B 2-Validation/scripts/analyze_surface_tension.py
    python -B 2-Validation/scripts/repeat_grouped_validation.py
    python -B 3-Results/code/molecular_graph_figure.py
    python -B 3-Results/code/publication_figures.py

The verifier checks file integrity and recalculates metrics from all saved out-of-fold predictions. The audit, sensitivity scripts, and figure scripts write outputs to supporting_materials/, derived/, and figures/, respectively.

To rerun nested comparisons and generate the response-randomization results, use the commands below in the separate copy. The permutation stage may take substantially longer than the deterministic checks.

    python -B 2-Validation/code/modeling.py --stage all
    python -B 2-Validation/code/supplemental.py

The outer-fit JSON records and protocols document fixed memberships, group definitions, the search settings, and the selected hyperparameters. Figure S1's reference coordinates are provided in 3-Results/tables/s1_curve_coordinates.csv. Font libraries and plotting environments can affect rendering.

## Scientific contribution

Molecular size and composition can explain much of the apparent predictive power of topological indices. This study measures that contribution directly by comparing 20 degree-, neighbourhood-, and distance-based indices with size-only models, a composition-enriched structural baseline (CEB), and one radius-two Morgan fingerprint configuration. Matched Ridge models also measure the gain from adding topology to the CEB.

The 66-compound panel distinguishes two directly calculable structural checks, molecular weight and heavy-atom count, from the computed PubChem complexity score and seven ChemSpider physicochemical attributes.

- **Descriptor verification.** The structure checks reproduce the molecular graphs, topological indices, and archived Morgan fingerprints from canonical isomeric SMILES.
- **Controlled model comparison.** Matched held-out predictions quantify the effects of descriptor choice and the incremental contribution of topology. The repository records the split memberships, fitted settings, and 44,880 out-of-fold predictions.
- **Structural validation.** Repeated nested cross-validation estimates performance within the panel. Scaffold and fingerprint-cluster holdouts test performance when structurally related compounds are grouped.
- **Uncertainty and applicability.** Split-conformal intervals, applicability-domain diagnostics, and paired bootstrap contrasts characterize held-out errors. The bootstrap contrasts condition on saved predictions.
- **Source and sensitivity checks.** The provenance audit documents property values and molecular forms. Additional scripts evaluate agreement with the audited records, surface-tension errors, and the stability of the complexity comparison across alternative group splits.

The clearest incremental result concerns **computed complexity**. Under repeated random validation, adding topology to the CEB reduced MAE from **44.169 to 34.573 (21.73%)** and increased out-of-fold R² from **0.887 to 0.930**. The seven physicochemical attributes offered no comparable evidence of a general incremental gain. Performance on an independent compound panel remains unknown.

## License & Usage Policy

Copyright © 2026 Irfan Haider and coauthors.

This repository is provided **solely for transparency and peer review**. Reviewers may inspect and run the code to evaluate the manuscript. Any other use, reproduction, redistribution, or modification requires prior written permission. See [USAGE_NOTICE.txt](USAGE_NOTICE.txt) for the full terms.

## Contact

**First author:** Irfan Haider | [irfanhaider@mail.dlut.edu.cn](mailto:irfanhaider@mail.dlut.edu.cn)

