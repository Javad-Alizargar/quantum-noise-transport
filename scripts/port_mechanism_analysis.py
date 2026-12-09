"""Resolve the locked sign reversal by transition, spectral band, and noise channel."""

import csv
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from spectral_response import _coherent_step


ROOT = Path(__file__).resolve().parents[1]
DESIGN = ROOT / 'results/strong_witness/design/locked_design.json'
OUTPUT = ROOT / 'results/acceptance_revision/mechanism'


def write_rows(path, rows):
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def commutator(operator, density):
    return -1j * (operator @ density - density @ operator)


def channel_response(design, operators, steps):
    """Integrate the ordered capture kernel for unit noise in each given operator."""
    hamiltonian = np.asarray(design['hamiltonian_original'])
    source, sink = design['source'], design['sink']
    dt = design['horizon'] / steps
    a, b = _coherent_step(hamiltonian, design['loss'], design['kappa'], sink, dt)
    propagator = np.empty((steps + 1, *hamiltonian.shape), dtype=complex)
    capture = np.zeros_like(propagator)
    propagator[0] = np.eye(len(hamiltonian))
    for i in range(steps):
        propagator[i + 1] = a @ propagator[i]
        capture[-2 - i] = b + a.conj().T @ capture[-1 - i] @ a
    amplitude = propagator[:, :, source]
    density = amplitude[:, :, None] * amplitude[:, None, :].conj()
    density_kick = commutator(operators, density[:, None])
    # The Hilbert--Schmidt adjoint of the generator -i[O,.] is its negative.
    capture_kick = -commutator(operators, capture[:, None])
    kernel = np.zeros((steps + 1, len(operators)))
    for lag in range(steps):
        transfer = propagator[lag]
        intermediate = transfer @ density_kick[:steps + 1 - lag] @ transfer.conj().T
        integrand = np.einsum('tnij,tnij->tn', capture_kick[lag:].conj(), intermediate).real
        kernel[lag] = dt * (integrand.sum(axis=0) - (integrand[0] + integrand[-1]) / 2)
    times = np.arange(steps + 1) * dt
    cosine = np.cos(np.outer(times, design['frequencies']))
    line_coefficients = np.trapz(kernel[:, :, None] * cosine[:, None], times, axis=0)
    return line_coefficients.reshape(len(operators), -1, design['lines_per_band']).mean(axis=2)


def identify_bridge(eigenvectors, pair, operator):
    eigenbasis = eigenvectors.T @ operator @ eigenvectors
    selected_elements = np.zeros_like(eigenbasis)
    a, b = pair
    selected_elements[a, b] = eigenbasis[a, b]
    selected_elements[b, a] = eigenbasis[b, a]
    return eigenvectors @ selected_elements @ eigenvectors.T


def main():
    design = json.loads(DESIGN.read_text(encoding='utf-8'))
    hamiltonian = np.asarray(design['hamiltonian_original'])
    rotation = np.asarray(design['interior_rotation'])
    np.testing.assert_allclose(rotation.T @ rotation, np.eye(4), atol=2e-14)
    np.testing.assert_allclose(rotation @ hamiltonian @ rotation.T, design['hamiltonian_rotated'], atol=2e-14)
    energies, vectors = np.linalg.eigh(hamiltonian)
    rotated_vectors = rotation @ vectors
    source, sink = design['source'], design['sink']
    weights = [abs(basis)**2 for basis in (vectors, rotated_vectors)]
    np.testing.assert_allclose(weights[0][[source, sink]], weights[1][[source, sink]], atol=2e-14)

    sites = len(energies)
    e_rows, t_rows = [], []
    for device, occupations in zip(('original', 'rotated'), weights):
        for i, energy in enumerate(energies):
            participation = occupations[:, i]
            e_rows.append(dict(device=device, state=i+1, energy_over_Jstar=energy,
                               **{f'occupation_site_{j+1}': participation[j] for j in range(sites)},
                               participation_ratio=1/np.sum(participation**2)))
        for i, j in combinations(range(sites), 2):
            participation = occupations[:, i] * occupations[:, j]
            t_rows.append(dict(device=device, lower_state=i+1, upper_state=j+1,
                               gap_over_Jstar=energies[j]-energies[i],
                               **{f'squared_projector_site_{k+1}': participation[k] for k in range(sites)},
                               summed_interior_squared_projectors=np.sum(participation[1:3]),
                               summed_all_squared_projectors=np.sum(participation)))

    p1, p2, p3, p4 = np.array([np.diag(v) for v in np.eye(4)])
    common_interior = p2 + p3
    interior_difference = p2 - p3
    rotated_difference = rotation.T @ interior_difference @ rotation
    angle = design['interior_rotation_radians']
    interior_exchange = np.zeros((4, 4))
    interior_exchange[1, 2] = interior_exchange[2, 1] = 1
    np.testing.assert_allclose(rotated_difference,
                               np.cos(2*angle)*interior_difference - np.sin(2*angle)*interior_exchange,
                               atol=2e-14)
    bridge_original, bridge_rotated = [identify_bridge(vectors, (1, 2), op)
                                       for op in (interior_difference, rotated_difference)]
    operators = np.array([p1, p4, common_interior, interior_difference, rotated_difference,
                          bridge_original, bridge_rotated, interior_difference-bridge_original,
                          rotated_difference-bridge_rotated])
    test = np.array(design['band_masses']['test'])
    control = np.array(design['band_masses']['control'])
    delta = test - control
    np.testing.assert_allclose(delta.sum(), 0, atol=2e-14)
    np.testing.assert_allclose(delta @ design['band_centers'], 0, atol=2e-14)
    names = ('source', 'sink', 'interior_common', 'original_differential', 'rotated_differential',
             'original_bridge_alone', 'rotated_bridge_alone', 'original_bridge_removed', 'rotated_bridge_removed')
    refinements = {}
    for n_steps in (512, 1024):
        unweighted = channel_response(design, operators, n_steps)
        # Both interior channels divide the power of unit-variance independent site noise by two.
        unweighted[2:] /= 2
        invariant = unweighted[:3].sum(axis=0)
        original = invariant + unweighted[3]
        rotated = invariant + unweighted[4]
        spectra = np.array([original, rotated])
        if n_steps == 512:
            np.testing.assert_allclose(spectra, design['weak_band_response'], atol=2e-12, rtol=0)
            np.testing.assert_allclose(spectra @ delta, design['weak_linear_difference'], atol=2e-12, rtol=0)
        refinements[n_steps] = dict(spectral_contrasts=(spectra @ delta).tolist(),
                                   contributions=dict(zip(names, (unweighted @ delta).tolist())),
                                   invariant=(invariant @ delta).item())
        if n_steps == 512:
            b_rows = [dict(band_center_over_Jstar=center, test_mass=test[i], control_mass=control[i],
                           change_in_mass=delta[i], original_response=original[i], rotated_response=rotated[i],
                           original_contribution=delta[i]*original[i], rotated_contribution=delta[i]*rotated[i],
                           invariant_contribution=delta[i]*invariant[i],
                           original_differential_contribution=delta[i]*unweighted[3, i],
                           rotated_differential_contribution=delta[i]*unweighted[4, i])
                      for i, center in enumerate(design['band_centers'])]

    OUTPUT.mkdir(parents=True, exist_ok=True)
    write_rows(OUTPUT/'eigenstate_participation.csv', e_rows)
    write_rows(OUTPUT/'transition_projectors.csv', t_rows)
    write_rows(OUTPUT/'band_capture_contributions.csv', b_rows)
    summaries = {}
    for key, indices in {'primary_enriched_1_to_2': [2, 3], 'high_enriched_6p5_to_7p5': [13, 14],
                         'remaining_depleted': [k for k in range(len(delta)) if delta[k] < 0]}.items():
        summaries[key] = dict(power_reallocation=float(delta[indices].sum()), **{
            device: sum(b_rows[k][f'{device}_contribution'] for k in indices) for device in ('original', 'rotated')})
    report = dict(design_sha256=sha256(DESIGN.read_bytes()).hexdigest(),
                  locked_units='Jstar angular frequencies; response per unit squared RMS in units of Jstar',
                  weak_result_by_time_steps=refinements, band_contrast_decomposition=summaries,
                  differential_basis='Q=P2-P3 in original frame, U†QU=cos(2 theta)Q-sin(2 theta)(|2><3|+|3><2|)',
                  bridge_removal_definition='Remove only the 2↔3 eigenbasis matrix element of the differential operator. Its effect on the full kernel includes interference with the other matrix elements.',
                  note='Each band contribution is the band response multiplied by test-minus-control band power. Single-channel perturbations are diagnostic decompositions of the locked weak kernel.')
    (OUTPUT/'mechanism_audit.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
