"""Recompute stored graph features and Morgan bits from canonical isomeric SMILES."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator

folder = Path(__file__).resolve().parent
sys.path.insert(0, str(folder / "code"))
from descriptors import molecule_features

features = pd.read_csv(folder / "features/descriptors.csv").set_index("record_id")
fingerprints = np.load(folder / "features/fingerprints.npz")
positions = dict(zip(fingerprints["record_ids"], range(len(features))))
generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
for row in pd.read_csv(folder / "data/compounds.csv").itertuples(index=False):
    mol = Chem.MolFromSmiles(row.standard_smiles)
    assert Chem.MolToInchiKey(mol) == row.standard_inchikey
    for name, value in molecule_features(mol).items():
        np.testing.assert_allclose(features.loc[row.record_id, name], value, rtol=1e-10, atol=1e-10)
    np.testing.assert_array_equal(generator.GetFingerprintAsNumPy(mol), fingerprints["bits"][positions[row.record_id]])
print("Verified structures, descriptors and Morgan fingerprints for all 66 compounds.")
