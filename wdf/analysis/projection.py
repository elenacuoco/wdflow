"""Whitened data projected on the whitened quadratures of a waveform, and the
coherence of what two detectors project.

In noise whitened to unit variance, a waveform known up to its amplitude and
its phase is a combination of two quadratures (the waveform and the same
waveform a quarter of a turn later). The least-squares combination is its
estimate in the data, and the energy of that estimate, ``rho^2``, is the
statistic of the projection. `project_quadratures` gives both at every shift of
the waveform within a range, `best_pair_shift` chooses the shifts of two
detectors together, within the delay the pair allows, `shifted_projection`
is the estimate at a shift, and `shift_probability` how the data distribute the
arrival among the shifts.

`coherence` is the network correlation of two energies and their cross energy
X, ``cc = 2 X / (E_A + E_B)``, and the ranking ``rho_c = sqrt(X cc)``: the
statistic of the coherent path search (`wdf.analysis.coherent_paths`), whose
energies are those of the cells of a path. `pair_coherence` computes it on two
time series. `wdf.analysis.track_coincidence.waveform_coherence` is another
quantity: the correlation of the two analytic signals over the geometric mean
of their energies, free of a common phase and of the amplitude ratio.

A delay between two detectors is the arrival in the first minus the arrival in
the second, positive when the first arrives later, as the `dt_s` of the network
stage. The `lag` of `wdf.analysis.coherent_paths` is the samples the second is
read later: the opposite sign.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np


class Projection(NamedTuple):
    """`project_quadratures`: the projection at every shift.

    :param energy: ``rho^2`` of the projection, one value per shift.
    :param coefficients: ``(quadratures, shifts)``, the least-squares
        coefficients.
    :param shifts: the shifts, samples; positive: the waveform moved later.
    """

    energy: np.ndarray
    coefficients: np.ndarray
    shifts: np.ndarray


class PairShift(NamedTuple):
    """`best_pair_shift`: the shifts kept in two detectors.

    :param first: index of the shift in the first detector's projection.
    :param second: index of the shift in the second's.
    :param energy: the sum of the two energies there.
    :param lag_s: first minus second arrival, s.
    """

    first: int
    second: int
    energy: float
    lag_s: float


class PairCoherence(NamedTuple):
    """`pair_coherence`: two series against each other.

    :param energy_first: sum of the squares of the first series.
    :param energy_second: the same of the second.
    :param cross: X, the largest absolute cross-correlation within the lags.
    :param cc: ``2 X / (E_A + E_B)``.
    :param rho_c: ``sqrt(X cc)``.
    :param lag_s: lag of X, first minus second, s.
    :param sign: sign of the cross-correlation there.
    """

    energy_first: float
    energy_second: float
    cross: float
    cc: float
    rho_c: float
    lag_s: float
    sign: int


def coherence(cross, energy_first, energy_second):
    """The network correlation and the coherent ranking of two detectors.

    ``cc = 2 X / (E_A + E_B)`` is 1 for the same signal in both and 0 for a
    transient in one; ``rho_c = sqrt(X cc)``. Numbers or arrays.

    :param cross: X, the coherent energy (not negative).
    :param energy_first: E_A.
    :param energy_second: E_B.
    :return: tuple -- (cc, rho_c).
    """
    cc = 2 * cross / np.maximum(energy_first + energy_second, 1e-12)
    return cc, np.sqrt(cross * cc)


def shifted(series, shift):
    """A series moved by `shift` samples, later when positive, zeros entering.

    :param series: the samples.
    :param shift: samples.
    :return: numpy.ndarray -- the same size.
    """
    series = np.asarray(series)
    shift, n = int(shift), series.size
    out = np.zeros_like(series)
    if abs(shift) >= n:
        return out
    if shift >= 0:
        out[shift:] = series[:n - shift]
    else:
        out[:shift] = series[-shift:]
    return out


def project_quadratures(data, quadratures, max_shift):
    """The least-squares projection of whitened data on the quadratures of a
    waveform, at every shift within ``+-max_shift`` samples.

    With ``v`` the products of the data with the shifted quadratures and ``G``
    their products with each other, the coefficients are ``G^-1 v`` and the
    energy ``v G^-1 v``: the square of the matched-filter signal-to-noise ratio
    maximised over the amplitude and the phase. ``G`` is taken at zero shift:
    the quadratures must fall to zero well inside the stretch, or `max_shift`
    be small against it. Quadratures that do not span two dimensions (one of
    them null, or the two proportional) are projected on what they span.

    :param data: whitened samples, unit variance in noise.
    :param quadratures: ``(m, n)``, whitened as the data, on the same samples.
    :param max_shift: largest shift, samples.
    :return: Projection.
    :raises ValueError: if the quadratures and the data differ in length.
    """
    from scipy.signal import fftconvolve

    x = np.asarray(data, dtype=float)
    w = np.atleast_2d(np.asarray(quadratures, dtype=float))
    n, k = x.size, int(max_shift)
    if w.shape[1] != n:
        raise ValueError(f"the quadratures hold {w.shape[1]} samples, the data {n}")
    if not 0 <= k < n:
        raise ValueError(f"max_shift {k} must lie in [0, {n})")
    products = np.stack([fftconvolve(x, q[::-1], "full")[n - 1 - k:n + k] for q in w])
    coefficients = np.linalg.pinv(w @ w.T, hermitian=True) @ products
    return Projection(np.sum(products * coefficients, 0), coefficients, np.arange(-k, k + 1))


def shifted_projection(quadratures, projection, index):
    """The estimate of the waveform at one shift of a projection.

    :param quadratures: those given to `project_quadratures`.
    :type projection: Projection
    :param index: index of the shift.
    :return: numpy.ndarray -- the samples, on those of the data.
    """
    w = np.atleast_2d(np.asarray(quadratures, dtype=float))
    return shifted(projection.coefficients[:, index] @ w, projection.shifts[index])


def shift_probability(projection):
    """The probability of every shift of a projection, given the waveform.

    In unit-variance Gaussian noise the likelihood of a shift, its two
    coefficients integrated over with a flat prior, is proportional to
    ``exp(rho^2 / 2)``. All the shifts are taken as equally likely before the
    data. The parameters of the waveform are held fixed: where they are
    uncertain, the arrival is less known than this. With a weak signal several
    separate shifts share the probability, those of the noise among them.

    :type projection: Projection
    :return: numpy.ndarray -- one value per shift, of unit sum.
    """
    half = 0.5 * np.asarray(projection.energy, dtype=float)
    weight = np.exp(half - half.max())
    return weight / weight.sum()


def best_pair_shift(first, second, offset_s, rate, max_lag_s):
    """The shifts of two detectors with the largest total energy, among those
    whose delay stays within `max_lag_s`.

    :type first: Projection
    :type second: Projection
    :param offset_s: arrival in the first minus arrival in the second with
        neither waveform shifted, s.
    :param rate: Hz.
    :param max_lag_s: largest delay between the two, s: the light travel time
        (`wdf.analysis.detectors.light_travel_time`) and the caller's margin.
    :return: PairShift.
    :raises ValueError: if no pair of shifts has a delay that small.
    """
    lag = float(offset_s) + first.shifts[:, None] / rate - second.shifts[None, :] / rate
    total = np.where(np.abs(lag) <= max_lag_s + 1e-9, first.energy[:, None] + second.energy[None, :], -np.inf)
    i, j = np.unravel_index(int(np.argmax(total)), total.shape)
    if not np.isfinite(total[i, j]):
        raise ValueError(f"no pair of shifts brings the delay {offset_s} s within {max_lag_s} s")
    return PairShift(int(i), int(j), float(total[i, j]), float(lag[i, j]))


def pair_coherence(first, second, rate, max_lag_s):
    """The coherent quantities of two series that begin at the same time.

    X is the largest absolute cross-correlation at a lag within
    ``+-max_lag_s``, on whole samples.

    :param first: samples of the first detector.
    :param second: samples of the second, as many.
    :param rate: Hz.
    :param max_lag_s: largest lag, s.
    :return: PairCoherence.
    :raises ValueError: if the series differ in length.
    """
    from scipy.signal import fftconvolve

    a, b = np.asarray(first, dtype=float), np.asarray(second, dtype=float)
    if a.size != b.size or not a.size:
        raise ValueError(f"the series hold {a.size} and {b.size} samples")
    limit = min(int(np.floor(max_lag_s * rate + 1e-9)), a.size - 1)
    products = fftconvolve(b, a[::-1], "full")[a.size - 1 - limit:a.size + limit]
    best = int(np.argmax(np.abs(products)))
    cross, energies = float(np.abs(products[best])), (float(a @ a), float(b @ b))
    cc, rho_c = coherence(cross, *energies)
    return PairCoherence(*energies, cross, float(cc), float(rho_c), (limit - best) / float(rate),
                         int(np.sign(products[best])))
