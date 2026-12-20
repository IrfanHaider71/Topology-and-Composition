"""Explicit hydrogen-suppressed graph descriptors and structure QC."""

import json
import math
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import Descriptors, GraphDescriptors, rdFingerprintGenerator
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds import MurckoScaffold

ROOT = Path(__file__).resolve().parents[2]
SIZE = ["vertices", "edges"]
DEGREE = ["zagreb1", "zagreb2", "randic", "abc", "ga", "harmonic", "sum_connectivity", "forgotten", "hyper_zagreb", "sombor", "reduced_sombor", "neighbor_zagreb1", "neighbor_zagreb2"]
DISTANCE = ["wiener", "harary", "hyper_wiener", "eccentric_connectivity", "degree_distance", "gutman", "balaban_j"]
COMPOSITION = [*SIZE, "n_C", "n_N", "n_O", "n_S", "n_F", "n_Cl", "n_Br", "n_P", "formal_charge", "aromatic_atoms", "ring_count"]


def graph_indices(graph):
    if not nx.is_connected(graph) or graph.number_of_nodes() < 2:
        raise ValueError("Indices require a connected graph with at least two atoms")
    degrees = dict(graph.degree())
    pairs = [(degrees[u], degrees[v]) for u, v in graph.edges()]
    neighbors = {u: sum(degrees[v] for v in graph.neighbors(u)) for u in graph}
    output = {
        "vertices": len(graph), "edges": graph.number_of_edges(),
        "zagreb1": sum(d * d for d in degrees.values()),
        "zagreb2": sum(a * b for a, b in pairs),
        "randic": sum(1 / math.sqrt(a * b) for a, b in pairs),
        "abc": sum(math.sqrt((a + b - 2) / (a * b)) for a, b in pairs),
        "ga": sum(2 * math.sqrt(a * b) / (a + b) for a, b in pairs),
        "harmonic": sum(2 / (a + b) for a, b in pairs),
        "sum_connectivity": sum(1 / math.sqrt(a + b) for a, b in pairs),
        "forgotten": sum(d ** 3 for d in degrees.values()),
        "hyper_zagreb": sum((a + b) ** 2 for a, b in pairs),
        "sombor": sum(math.hypot(a, b) for a, b in pairs),
        "reduced_sombor": sum(math.hypot(a - 1, b - 1) for a, b in pairs),
        "neighbor_zagreb1": sum(d * d for d in neighbors.values()),
        "neighbor_zagreb2": sum(neighbors[u] * neighbors[v] for u, v in graph.edges()),
    }
    distances = dict(nx.all_pairs_shortest_path_length(graph))
    vertices = list(graph)
    unordered = [(u, v, distances[u][v]) for i, u in enumerate(vertices) for v in vertices[i + 1:]]
    output.update({
        "wiener": sum(d for _, _, d in unordered),
        "harary": sum(1 / d for _, _, d in unordered),
        "hyper_wiener": sum(d + d * d for _, _, d in unordered) / 2,
        "eccentric_connectivity": sum(degrees[u] * max(distances[u].values()) for u in graph),
        "degree_distance": sum((degrees[u] + degrees[v]) * d for u, v, d in unordered),
        "gutman": sum(degrees[u] * degrees[v] * d for u, v, d in unordered),
    })
    return output


def molecule_features(mol):
    graph = nx.Graph()
    graph.add_nodes_from(range(mol.GetNumAtoms()))
    graph.add_edges_from((b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds())
    output = graph_indices(graph)
    output["balaban_j"] = GraphDescriptors.BalabanJ(mol, dMat=Chem.GetDistanceMatrix(mol, useBO=False))
    for element in ("C", "N", "O", "S", "F", "Cl", "Br", "P"):
        output["n_" + element] = sum(a.GetSymbol() == element for a in mol.GetAtoms())
    output.update({
        "formal_charge": Chem.GetFormalCharge(mol),
        "aromatic_atoms": sum(a.GetIsAromatic() for a in mol.GetAtoms()),
        "ring_count": mol.GetRingInfo().NumRings(),
    })
    return output


PROPERTIES = ['Molar volume', 'Molecular weight', 'Heavy Atom Count', 'Enthalpy of vaporization', 'Boiling Point', 'Flash Point', 'Molar refractivity', 'Polarizability', 'Complexity', 'Surface tension']
