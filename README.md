# Topology and Composition

Reproducibility materials for *Predictive Modelling of Molecular Properties of Antidiabetic Compounds Using Topological and Composition-Based Descriptors*.

The study compares twenty topological indices against molecular size, a composition-enriched structural baseline (CEB), and a Morgan fingerprint benchmark. The dataset contains 66 compounds and ten attributes. Molecular weight and heavy-atom count are structural checks. PubChem complexity is a computed structural benchmark. The seven physicochemical targets come from ChemSpider. In repeated random validation, adding topology to the CEB reduced MAE for complexity by 21.73%. The physicochemical targets provided no comparable evidence of a general improvement over the CEB.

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

Study IDs D001–D066 connect the files. The modelling CSV uses the same inputs as the manuscript. The provenance CSV gives the values used for modelling and the matching database records, with units, methods and conditions where documented. The timestamps in the PubChem metadata identify structure queries. The ChemSpider dates identify the later property checks. To join predictions to saved fits, use property, validation scheme, repeat, model and fold.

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
