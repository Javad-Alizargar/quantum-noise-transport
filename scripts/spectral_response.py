"""Finite-time weak-noise response of a lossy excitation network.

For independent, zero-mean, stationary diagonal noises of common variance
sigma**2 and unit autocorrelation C, the leading change in mean capture is
sigma**2 * integral(K(tau) * C(tau), tau=0..T). In the ordered second-order
time integral, K(tau) pairs the noise kicks at times t and t+tau with the
coherent intervening propagation and all remaining opportunity for capture.
"""

import numpy as np
from scipy.linalg import expm


def _coherent_step(hamiltonian, loss, kappa, sink, dt):
    """Return the coherent amplitude propagator and integrated capture effect."""
    sites = len(hamiltonian)
    capture = np.zeros((sites, sites), dtype=complex)
    capture[sink, sink] = kappa
    generator = -1j * hamiltonian - (loss * np.eye(sites) + capture) / 2

    # The off-diagonal block, multiplied by G^dagger, equals
    # integral(G(t)^dagger @ capture @ G(t), t=0..dt).
    augmented = np.zeros((2 * sites, 2 * sites), dtype=complex)
    augmented[:sites, :sites] = -generator.conj().T
    augmented[:sites, sites:] = capture
    augmented[sites:, sites:] = generator
    transition = expm(augmented * dt)
    propagator = transition[sites:, sites:]
    effect = propagator.conj().T @ transition[:sites, sites:]
    return propagator, effect


def _kernel(hamiltonian, start, sink, loss, kappa, horizon, steps):
    dt = horizon / steps
    sites = len(hamiltonian)
    propagator, step_effect = _coherent_step(hamiltonian, loss, kappa, sink, dt)
    propagators = np.empty((steps + 1, sites, sites), dtype=complex)
    effects = np.empty_like(propagators)
    propagators[0] = np.eye(sites)
    effects[-1] = 0
    adjoint = propagator.conj().T
    for step in range(steps):
        propagators[step + 1] = propagator @ propagators[step]
        effects[-2 - step] = step_effect + adjoint @ effects[-1 - step] @ propagator

    amplitudes = propagators[:, :, start]
    density = amplitudes[:, :, None] * amplitudes.conj()[:, None, :]
    projectors = np.eye(sites)
    kicks = -1j * (projectors[:, :, None] - projectors[:, None, :])
    first_kicks = kicks[None] * density[:, None]
    capture_weights = effects.conj()[:, None] * kicks[None]

    # At lag `lag`, integrate over the first kick time t in [0, T-lag*dt].
    # Each kick on one site is paired with a later one on the same site.
    kernel = np.zeros(steps + 1)
    for lag in range(steps):
        between = propagators[lag]
        propagated = (between @ first_kicks[: steps + 1 - lag]) @ between.conj().T
        integrand = np.einsum("tsij,tsij->t", capture_weights[lag:], propagated).real
        kernel[lag] = dt * (integrand.sum() - (integrand[0] + integrand[-1]) / 2)
    return float(effects[0, start, start].real), np.linspace(0, horizon, steps + 1), kernel


def capture_response(hamiltonian, start, sink, loss, kappa, horizon, frequencies,
                     steps=256, *, bandwidths=None):
    """Return coherent capture and the leading noise correction coefficients.

    The Hermitian `hamiltonian` is in angular-frequency units. `start` and
    `sink` are zero-based sites. `loss` (all sites) and `kappa` (capture at the
    sink) are population loss rates. No noise-induced dissipation is added.

    `frequencies` are the angular frequencies of cosine autocorrelations,
    each of which has unit value at zero time. Optional `bandwidths` give
    full angular widths for uniform mixtures of cosines centered at those
    frequencies. This integrates the within-band covariance analytically.
    The returned second-order coefficients are per unit variance at each
    independent site, not per unit variance summed across all sites. A
    weighted average represents a mixture with weights summing to one.

    The coherent capture is computed by matrix exponentiation. The two
    time integrals for the weak-noise coefficients use nested composite
    trapezoid quadrature. Increase `steps` to resolve the fastest dynamics
    and compare with a finer result when selecting a spectrum.
    """
    hamiltonian = np.asarray(hamiltonian, dtype=complex)
    frequencies = np.atleast_1d(np.asarray(frequencies, dtype=float))
    if (hamiltonian.ndim != 2 or hamiltonian.shape[0] != hamiltonian.shape[1]
            or not np.all(np.isfinite(hamiltonian))
            or not np.allclose(hamiltonian, hamiltonian.conj().T, rtol=1e-12, atol=1e-12)):
        raise ValueError("hamiltonian must be a finite Hermitian square matrix")
    if any(not isinstance(site, (int, np.integer)) or not 0 <= site < len(hamiltonian)
           for site in (start, sink)):
        raise ValueError("start and sink must index sites")
    if (not np.all(np.isfinite([loss, kappa, horizon])) or loss < 0 or kappa < 0
            or horizon <= 0 or not isinstance(steps, (int, np.integer)) or steps < 2):
        raise ValueError("use nonnegative rates, a positive horizon, and at least two steps")
    if frequencies.ndim != 1 or not np.all(np.isfinite(frequencies) & (frequencies >= 0)):
        raise ValueError("frequencies must be finite and nonnegative")
    if bandwidths is not None:
        widths = np.broadcast_to(np.asarray(bandwidths, dtype=float), frequencies.shape)
        if not np.all(np.isfinite(widths) & (widths >= 0) & (widths <= 2 * frequencies)):
            raise ValueError("bandwidths must be finite and keep every band nonnegative")

    coherent, lag, kernel = _kernel(hamiltonian, start, sink, loss, kappa, horizon, steps)
    covariance = np.cos(lag[:, None] * frequencies[None, :])
    if bandwidths is not None:
        covariance *= np.sinc(lag[:, None] * widths[None, :] / (2 * np.pi))
    response = np.trapz(kernel[:, None] * covariance, x=lag, axis=0)
    return coherent, response
