import hashlib
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from matplotlib.patches import Circle
from rdkit import Chem
from rdkit.Chem import rdDepictor, rdMolDescriptors

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "1-Descriptor/code"))
from descriptors import molecule_features
from descriptors import ROOT

STEM = '00_trelagliptin_graph'
INK = '#000000'


def example():
    source = ROOT / "1-Descriptor/data/trelagliptin_structure.json"
    record = json.loads(source.read_text())
    audit = pd.read_csv(ROOT / "1-Descriptor/data/compounds.csv").set_index("record_id").loc["D012"]
    molecule = Chem.RemoveHs(Chem.MolFromSmiles(record['SMILES']))
    assert Chem.MolToSmiles(Chem.MolFromSmiles(record['SMILES'])) == audit.standard_smiles
    assert Chem.MolToInchiKey(molecule) == record['InChIKey'] == audit.standard_inchikey
    assert Chem.MolToSmiles(molecule) == audit.standard_smiles
    assert molecule.GetNumAtoms() == 26 and molecule.GetNumBonds() == 28
    assert rdMolDescriptors.CalcMolFormula(molecule) == record['MolecularFormula'] == 'C18H20FN5O2'
    record = dict(record, canonical_smiles=audit.standard_smiles)
    calculated = molecule_features(molecule)
    stored = pd.read_csv(ROOT / '1-Descriptor/features/descriptors.csv').set_index('record_id').loc['D012']
    for name, value in calculated.items():
        np.testing.assert_allclose(value, stored[name], rtol=1e-12, atol=1e-12)
    Chem.Kekulize(molecule, clearAromaticFlags=True)
    rdDepictor.Compute2DCoords(molecule)
    positions = np.array([[molecule.GetConformer().GetAtomPosition(i).x,
                           molecule.GetConformer().GetAtomPosition(i).y]
                          for i in range(molecule.GetNumAtoms())])
    # Schematic layout follows the supplied reference; atom and bond identities stay fixed.
    reference_positions = [
        (178,59), (153,72), (130,58), (131,31), (106,71), (104,99),
        (128,113), (153,99), (178,113), (129,139), (151,152), (151,177),
        (175,191), (198,177), (198,152), (175,139), (224,139), (127,191),
        (103,205), (81,112), (80,138), (57,151), (33,138), (33,112),
        (56,98), (10,96)]
    positions = (np.asarray(reference_positions, dtype=float) - [117,118]) / [20,-20]
    vertices = [{'id': a.GetIdx()+1, 'element': a.GetSymbol(), 'hydrogens': a.GetTotalNumHs(),
                 'xy': positions[a.GetIdx()].tolist()} for a in molecule.GetAtoms()]
    edges = []
    for bond in molecule.GetBonds():
        ring = next((r for r in molecule.GetRingInfo().AtomRings()
                     if bond.GetBeginAtomIdx() in r and bond.GetEndAtomIdx() in r), None)
        edges.append({'id': bond.GetIdx()+1, 'u': bond.GetBeginAtomIdx()+1,
                      'v': bond.GetEndAtomIdx()+1, 'bond_order': bond.GetBondTypeAsDouble(),
                      'ring_center': positions[list(ring)].mean(axis=0).tolist() if ring else None})
    graph = nx.Graph([(e['u'], e['v']) for e in edges])
    assert nx.is_connected(graph) and graph.number_of_edges() == molecule.GetNumBonds()
    return record, vertices, edges, source


def geometry(edge, lookup):
    a, b = np.array(lookup[edge['u']]['xy']), np.array(lookup[edge['v']]['xy'])
    direction = b-a
    normal = np.array([-direction[1], direction[0]]) / np.linalg.norm(direction)
    return a, b, normal


def bond_segments(edge, lookup, chemical):
    a, b, normal = geometry(edge, lookup)
    if not chemical or edge['bond_order'] == 1:
        return [(a, b)]
    assert edge['bond_order'] == 2
    if edge['ring_center'] is not None:
        inward = normal if np.dot(np.array(edge['ring_center'])-(a+b)/2, normal) > 0 else -normal
        return [(a, b), (a+.17*(b-a)+.16*inward, b-.17*(b-a)+.16*inward)]
    return [(a-.065*normal, b-.065*normal), (a+.065*normal, b+.065*normal)]


def layout(vertices):
    positions = np.array([v['xy'] for v in vertices])
    low, high = positions.min(axis=0), positions.max(axis=0)
    return (low[0]-.5, high[0]+4.0, low[1]-.5, high[1]+.5)


def shaded_node(ax, x, y):
    ax.add_patch(Circle((x, y), .23, facecolor='#0000ff', edgecolor='none', zorder=3))
    # Nested vector discs create an upper-left highlight inside the blue rim.
    blue = np.array([.18, .18, 1.0])
    for fraction in np.linspace(1.0, .015, 96):
        light = (1.0 - fraction) ** .65
        color = blue + (1.0 - blue) * light
        center = (x - .06 * (1.0 - fraction), y + .073 * (1.0 - fraction))
        ax.add_patch(Circle(center, .18 * fraction, facecolor=color,
                            edgecolor='none', zorder=4))


def main():
    record, vertices, edges, source_file = example()
    lookup = {v['id']: v for v in vertices}
    left, right, bottom, top = layout(vertices)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'svg.fonttype': 'none', 'pdf.fonttype': 42})
    fig, ax = plt.subplots(figsize=(3.2, 3.2*(top-bottom)/(right-left)))
    fig.subplots_adjust(left=.015, right=.985, bottom=.025, top=.985)
    for edge in edges:
        for p, q in bond_segments(edge, lookup, False):
            ax.plot([p[0],q[0]], [p[1],q[1]], color=INK, linewidth=1.25, zorder=1)
    for atom in vertices:
        x, y = atom['xy']
        shaded_node(ax, x, y)
    legend_x = min(v['xy'][0] for v in vertices) + 1.4
    legend_y = bottom + 1.65
    shaded_node(ax, legend_x, legend_y+.45)
    ax.plot([legend_x-.3, legend_x+.3], [legend_y-.45]*2, color=INK, linewidth=1.25)
    for y, label in [(legend_y+.45, 'Vertex'), (legend_y-.45, 'Edge')]:
        ax.text(legend_x+.5, y, label, fontsize=8, va='center', color=INK)
    ax.set_xlim(left,right)
    ax.set_ylim(bottom,top)
    ax.set_aspect('equal')
    ax.axis('off')
    directory = ROOT / 'figures'
    directory.mkdir(exist_ok=True)
    for suffix in ['pdf','svg','png']:
        fig.savefig(directory / f'{STEM}.{suffix}', dpi=450, facecolor='white')
    plt.close(fig)
    print("Verified the Trelagliptin graph: 26 vertices and 28 edges.")


if __name__ == '__main__':
    main()
