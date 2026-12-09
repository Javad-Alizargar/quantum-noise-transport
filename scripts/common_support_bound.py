"""Check the equal-support extension and evaluate its capture continuity bound."""
from pathlib import Path
import csv
import hashlib
import json

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DESIGN = ROOT / 'results/strong_witness/design/locked_design.json'
VALIDATION = ROOT / 'results/strong_witness/design/finite_noise_validation.csv'
OUT = ROOT / 'results/paper_strengthening/common_support.json'


def main():
    locked = json.loads(DESIGN.read_text())
    rotation = np.asarray(locked['interior_rotation'])
    if rotation.shape == (2, 2):
        expanded = np.eye(4)
        expanded[1:3, 1:3] = rotation
        rotation = expanded
    np.testing.assert_allclose(rotation.T @ rotation, np.eye(4), atol=2e-14)
    perturbation = np.zeros((4, 4))
    epsilon = 1e-4
    for i, j in ((0, 2), (1, 3)):
        perturbation[i, j] = perturbation[j, i] = epsilon
    base = np.asarray(locked['hamiltonian_original'])
    rotated = np.asarray(locked['hamiltonian_rotated'])
    np.testing.assert_allclose(rotation @ base @ rotation.T, rotated, atol=2e-14)
    shifted = base + perturbation
    shifted_rotated = rotation @ shifted @ rotation.T
    mask = np.triu(np.ones_like(base, dtype=bool), 1)
    supports = [abs(h) > 1e-10 for h in (shifted, shifted_rotated)]
    np.testing.assert_array_equal(supports[0][mask], supports[1][mask])
    edges = list(zip(*np.where(mask & supports[0])))
    if len(edges) != 5 or (0, 3) in edges:
        raise ValueError('Expected every edge except the direct port-to-port edge')
    bound = 200 * locked['horizon'] * np.linalg.norm(perturbation, ord=2)
    rms = 0.35
    with VALIDATION.open(newline='', encoding='utf-8') as stream:
        primary = {row['network']: row for row in csv.DictReader(stream)
                   if float(row['rms']) == rms}
    margins = [float(primary['original']['mc_lo_pp']), -float(primary['rotated']['mc_hi_pp'])]
    if min(margins) <= bound:
        raise ValueError('Reported numerical sign margins do not clear the continuity bound')
    report = dict(rms_in_nominal_hopping_units=rms, epsilon_in_nominal_hopping_units=epsilon,
                  edges_one_based=[[int(i+1), int(j+1)] for i, j in edges],
                  spectrum_and_port_equivalence='Exact between perturbed pair by the same interior conjugation',
                  contrast_shift_bound_pp=bound, original_nominal_signed_interval_limits_pp=margins,
                  conservative_signed_margins_pp=[m - bound for m in margins],
                  contrast_bound='For each spectrum, probability change <= T ||E||op under the absorbing-state extension. Add both bounds for the test-minus-control contrast.',
                  original_matrix=shifted.tolist(), rotated_matrix=shifted_rotated.tolist(),
                  inputs={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (DESIGN, VALIDATION)})
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(f'Equal five-edge support with {bound:.3f} pp bound per contrast')


if __name__ == '__main__':
    main()
