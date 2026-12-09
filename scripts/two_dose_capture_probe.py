"""Compare dose extrapolation with fresh direct finite-noise contrast estimates."""
from pathlib import Path
import csv
import hashlib
import json

import numpy as np

from matched_spectral_transfer import antithetic_average, integrate_basis, line_phases, propagate


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / 'protocols/two_dose_capture_probe.json'
DESIGN = ROOT / 'results/strong_witness/design/locked_design.json'
FMO = ROOT / 'results/matched_spectral_transfer/witness/audit.json'
OUT = ROOT / 'results/paper_strengthening/two_dose'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def moments(samples):
    return float(np.mean(samples)), float(np.std(samples, ddof=1) / np.sqrt(len(samples)))


def sample(draws, matrices, doses, spectra, model, dt):
    signed = np.concatenate((draws, -draws))
    basis = integrate_basis(np.asarray(model['frequencies']), round(model['horizon'] / dt), dt)
    pairs = np.empty((len(matrices), len(doses), len(spectra), len(draws)))
    balance = 0.0
    for arm, bands in enumerate(spectra):
        phases = line_phases(signed, np.asarray(bands), basis, model['lines_per_band'])
        for i, matrix in enumerate(matrices):
            for j, dose in enumerate(doses):
                capture, error = propagate(matrix, model['sink'], dt, model['horizon'],
                                           model['kappa'], model['loss'], phases, dose)
                pairs[i, j, arm] = antithetic_average(capture)
                balance = max(balance, error)
    return pairs, balance


def simulate_case(name, matrices, spectra, weak, model, protocol, seeds):
    matrices = np.asarray(matrices)
    cal_doses = np.asarray(protocol['calibration_rms'])
    test_doses = np.asarray(protocol['evaluation_rms'])
    draw_shape = (protocol['walkers_per_arm'] // 2, matrices.shape[1], 2 * len(model['frequencies']))
    stages = [np.random.default_rng(seed).standard_normal(draw_shape) for seed in seeds]
    outcomes = []
    diagnostics = []
    for draws, doses in zip(stages, (cal_doses, test_doses)):
        result, balance = sample(draws, matrices, doses, spectra, model, model['dt'])
        fine, fine_balance = sample(draws[:512], matrices, doses, spectra, model, model['dt'] / 2)
        contrast = result[:, :, 0] - result[:, :, 1]
        fine_contrast = fine[:, :, 0] - fine[:, :, 1]
        diagnostics.append({'rms': doses.tolist(),
                            'max_probability_balance_error': max(balance, fine_balance),
                            'paired_halving_change_pp': (100 * (fine_contrast - contrast[:, :, :512]).mean(axis=2)).tolist()})
        outcomes.append((result, contrast))
    (cal, cal_delta), (test, test_delta) = outcomes
    z1, z2 = cal_doses**2
    rows = []
    for i, label in enumerate(('original', 'rotated')):
        cal_p = cal[i].mean(axis=2)
        cal_var = (cal_p * (1 - cal_p)).sum(axis=1)
        for j, rms in enumerate(test_doses):
            z = rms**2
            single = z / z1
            weights = z * np.array([(z2-z)/z1, (z-z1)/z2]) / (z2-z1)
            direct, direct_se = moments(test_delta[i, j])
            test_p = test[i, j].mean(axis=1)
            test_var = np.sum(test_p * (1 - test_p))
            methods = [('known-H quadratic', np.full(cal_delta.shape[2], z * weak[i]), np.nan),
                       ('single dose', single * cal_delta[i, 0], single**2 * cal_var[0] / test_var),
                       ('two doses', weights @ cal_delta[i], (np.abs(weights) @ np.sqrt(cal_var))**2 / test_var)]
            for method, samples, budget in methods:
                forecast, forecast_se = moments(samples)
                error_se = np.hypot(forecast_se, direct_se)
                effective_weights = {'known-H quadratic': (0., 0.), 'single dose': (single, 0.), 'two doses': weights}[method]
                rows.append(dict(case=name, network=label, rms=rms, method=method,
                                 direct_pp=100*direct, direct_mc_halfwidth_pp=196*direct_se,
                                 forecast_pp=100*forecast, forecast_mc_halfwidth_pp=196*forecast_se,
                                 forecast_error_pp=100*(forecast-direct), error_mc_halfwidth_pp=196*error_se,
                                 sign_agreement=bool(np.sign(forecast) == np.sign(direct)),
                                 equal_variance_ideal_shot_ratio=budget, weight_low=effective_weights[0],
                                 weight_high=effective_weights[1], direct_capture_test=test_p[0],
                                 direct_capture_control=test_p[1], cal_low_test=cal_p[0, 0],
                                 cal_low_control=cal_p[0, 1], cal_high_test=cal_p[1, 0],
                                 cal_high_control=cal_p[1, 1]))
    print(f'Finished {name}', flush=True)
    return rows, diagnostics


def main():
    protocol, model, fmo = map(read, (PROTOCOL, DESIGN, FMO))
    flat = fmo['witnesses']['flat']
    for expected, actual in ((0, model['source']), (3, model['sink']), (12, model['horizon']),
                             (0.025, model['dt']), (model['dt'], fmo['scored_time_step'])):
        np.testing.assert_allclose(expected, actual)
    signals = [([model['hamiltonian_original'], model['hamiltonian_rotated']],
                [model['band_masses']['test'], model['band_masses']['control']], model['weak_linear_difference']),
               ([flat['hamiltonians_in_common_scale'][key] for key in ('original', 'rotated')],
                [fmo['spectra']['fmo'], fmo['spectra']['flat']], flat['refined_weak_coefficients'])]
    train = np.random.SeedSequence(protocol['calibration_seed']).spawn(len(signals))
    test = np.random.SeedSequence(protocol['evaluation_seed']).spawn(len(signals))
    combined = []
    report = dict(inputs={str(path.relative_to(ROOT).as_posix()): hashlib.sha256(path.read_bytes()).hexdigest()
                          for path in (PROTOCOL, DESIGN, FMO)}, cases={})
    for name, signal, train_seed, test_seed in zip(('designed', 'FMO versus flat'), signals, train, test):
        rows, diagnostics = simulate_case(name, *signal, model, protocol, (train_seed, test_seed))
        combined.extend(rows)
        report['cases'][name] = diagnostics
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / 'dose_forecasts.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=combined[0])
        writer.writeheader()
        writer.writerows(combined)
    (OUT / 'diagnostics.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
