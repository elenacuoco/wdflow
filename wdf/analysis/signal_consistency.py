"""Whether whitened data agree with the waveform projected on them, band by band
of frequency.

`wdf.analysis.projection` gives the energy a waveform of free amplitude and
phase finds in the data. A transient of another shape gives energy too, but not
shared among the frequencies as the waveform's. `equal_power_edges` cuts the
band where the waveform has equal shares of its expected ``rho^2``, and
`band_chi_squared` compares what every band finds with what the whole
projection expects there. `reweighted_snr` lowers an SNR by a chi-squared above
its expected value.

With ``w`` the two whitened quadratures, ``x`` the data and ``w_j`` the part of
``w`` in band ``j``, the products ``v_j = w_j x`` have in white noise of unit
variance the covariance ``G_j = w_j w_j^T``, and are independent from band to
band. Their sums ``v`` and ``G`` are those of
`wdf.analysis.projection.project_quadratures`, ``c = G^-1 v`` its coefficients,
``rho^2 = v G^-1 v`` its energy. The waveform expects ``G_j c`` in band ``j``:

    ``chi2 = sum_j (v_j - G_j c)^T G_j^-1 (v_j - G_j c)
    = sum_j v_j^T G_j^-1 v_j - rho^2``

which is the energy found by projecting the data on each band alone, less that
of the projection on the whole. ``p`` bands of two products less the two fitted
coefficients leave ``2 (p - 1)`` degrees of freedom, and in Gaussian noise chi2
is independent of ``rho``, whatever the amplitude and the phase of a signal of
that waveform. With ``z = G^-1/2 v`` read as a complex number, ``|z| = rho``;
for two quadratures of the same spectrum a quarter of a turn apart and equal
shares, ``G_j = G / p`` and

    ``chi2 = p sum_j |z_j - z / p|^2``,

the usual form. The general one is computed: it needs neither condition.

A signal ``s`` of another shape makes chi2 non-central: the non-centrality is
the chi2 of ``s`` alone, without noise, and grows as the square of its
amplitude. It is never larger than the energy of ``s`` the projection leaves.

At the shift of the largest energy one more number has been fitted. The
expected value is then lower, by the part of the variance of the waveform's
frequency (weighted with its power) that is between the bands: less than one.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np

from wdf.analysis.projection import shifted


class BandChiSquared(NamedTuple):
    """`band_chi_squared`: the data against the waveform in bands.

    :param chi2: the chi-squared.
    :param dof: its degrees of freedom, ``2 (p - 1)`` for two quadratures.
    :param edges: ``p + 1`` frequencies, Hz.
    :param outputs: ``(p,)`` complex, the output ``z_j`` of every band; their
        sum has the SNR of the projection as modulus.
    :param shares: ``(p,)``, the share of the expected ``rho^2`` of every band.
    :param snr: the SNR of the projection on the frequencies between the edges.
    """

    chi2: float
    dof: int
    edges: np.ndarray
    outputs: np.ndarray
    shares: np.ndarray
    snr: float


# The spectra of the rows of a real array and the weight of every frequency in a product of two of them.
# The sum over the frequencies of weight * Re(conj(a) b) is the product of the samples (Parseval).
def _spectra(rows):
    """The one-sided spectra of the rows and the weights of their products."""
    n = rows.shape[-1]
    weight = np.full(n // 2 + 1, 2.0 / n)
    weight[0] = 1.0 / n
    if n % 2 == 0:
        weight[-1] = 1.0 / n
    return np.fft.rfft(rows), weight


# The inverse square root of a symmetric positive matrix, on the dimensions it spans.
# It turns the products with two quadratures into two outputs of unit variance.
def _inverse_root(gram):
    """The pseudo-inverse of the symmetric square root of `gram`."""
    values, vectors = np.linalg.eigh(gram)
    spanned = values > values.max(initial=0.0) * len(values) * np.finfo(float).eps
    return (vectors[:, spanned] / np.sqrt(values[spanned])) @ vectors[:, spanned].T


# The frequencies that cut a waveform of free amplitude and phase in bands of equal expected rho^2.
# Every edge falls half-way between two frequencies of the transform of the stretch.
def equal_power_edges(quadratures, bands, rate, limits=None):
    """The edges of the bands that hold equal shares of the ``rho^2`` a
    waveform is expected to give, averaged over its phase.

    The shares are equal to within the power at one frequency of the transform
    of the stretch, ``rate / n`` apart.

    :param quadratures: ``(m, n)``, whitened, as `project_quadratures` takes them.
    :param bands: number of bands.
    :param rate: Hz.
    :param limits: ``(lowest, highest)`` frequency, Hz; None: from zero to half
        the rate.
    :return: numpy.ndarray -- ``bands + 1`` frequencies, Hz.
    :raises ValueError: if the waveform has no power between the limits, or too
        few frequencies for the bands.
    """
    w = np.atleast_2d(np.asarray(quadratures, dtype=float))
    n, bands = w.shape[1], int(bands)
    if bands < 1:
        raise ValueError(f"{bands} bands")
    low, high = (0.0, 0.5 * rate) if limits is None else (float(v) for v in limits)
    spectrum, weight = _spectra(w)
    f = np.arange(weight.size) * float(rate) / n
    spectrum = spectrum * ((f >= low) & (f <= high))
    gram = np.real((spectrum.conj() * weight) @ spectrum.T)
    power = weight * np.sum(np.abs(_inverse_root(gram) @ spectrum) ** 2, 0)
    if not power.sum() > 0:
        raise ValueError(f"the waveform has no power between {low} and {high} Hz")
    below = np.concatenate([[0.0], np.cumsum(power)]) / power.sum()
    cuts = [int(np.argmin(np.abs(below - j / bands))) for j in range(1, bands)]
    edges = np.array([low, *((k - 0.5) * float(rate) / n for k in cuts), high])
    if np.any(np.diff(edges) <= 0):
        raise ValueError(f"the power of the waveform is on too few frequencies for {bands} bands")
    return edges


# The chi-squared of the data against a waveform of free amplitude and phase, between bands of frequency.
# Derived in the docstring of the module; the products are taken on the frequencies of the stretch.
def band_chi_squared(data, quadratures, rate, bands, shift=0):
    """The chi-squared between the bands of the projection of whitened data on
    the quadratures of a waveform, at one shift.

    It is ``sum_j (v_j - G_j c)^T G_j^-1 (v_j - G_j c)``, for equal bands of two
    quadratures a quarter of a turn apart ``p sum_j |z_j - z / p|^2`` (see the
    module), with ``2 (p - 1)`` degrees of freedom in Gaussian noise, with or
    without a signal of that waveform. The products of the whole waveform are
    those of `project_quadratures` when the quadratures fall to zero inside
    the stretch, moved by the shift too.

    :param data: whitened samples, unit variance in noise.
    :param quadratures: ``(m, n)``, one or two, whitened as the data, on the
        same samples.
    :param rate: Hz.
    :param bands: number of bands of equal expected ``rho^2``
        (`equal_power_edges`), or their edges, Hz, increasing: only the
        frequencies between the first and the last are used.
    :param shift: samples, the waveform moved later when positive: that of the
        projection.
    :return: BandChiSquared.
    :raises ValueError: if the quadratures and the data differ in length or
        the quadratures are more than two, or the edges do not increase.
    """
    x = np.asarray(data, dtype=float)
    w = np.atleast_2d(np.asarray(quadratures, dtype=float))
    if w.shape[0] > 2:
        raise ValueError(f"{w.shape[0]} quadratures: the output of a band is a complex number, two at most")
    if w.shape[1] != x.size:
        raise ValueError(f"the quadratures hold {w.shape[1]} samples, the data {x.size}")
    w = np.stack([shifted(q, shift) for q in w])
    edges = equal_power_edges(w, bands, rate) if np.ndim(bands) == 0 else np.asarray(bands, dtype=float)
    if edges.size < 2 or np.any(np.diff(edges) <= 0):
        raise ValueError(f"the edges {edges} do not increase")
    spectrum, weight = _spectra(w)
    found = _spectra(x)[0]
    f = np.arange(weight.size) * float(rate) / x.size
    band = np.where(f == edges[-1], edges.size - 2, np.searchsorted(edges, f, side="right") - 1)
    inside = [band == j for j in range(edges.size - 1)]
    products = np.stack([np.real((spectrum[:, k].conj() * weight[k]) @ found[k]) for k in inside])
    grams = np.stack([np.real((spectrum[:, k].conj() * weight[k]) @ spectrum[:, k].T) for k in inside])
    gram, root = grams.sum(0), _inverse_root(grams.sum(0))
    coefficients = root @ root @ products.sum(0)
    outputs = products @ root
    left = products - grams @ coefficients
    chi2 = sum(float(np.sum((_inverse_root(g) @ r) ** 2)) for g, r in zip(grams, left))
    rank = [int(np.linalg.matrix_rank(g, hermitian=True)) for g in (*grams, gram)]
    shares = np.einsum("jab,ab->j", grams, root @ root) / max(rank[-1], 1)
    outputs = outputs[:, 0] + 1j * (outputs[:, 1] if w.shape[0] == 2 else 0.0)
    return BandChiSquared(chi2, sum(rank[:-1]) - rank[-1], edges, outputs, shares, float(np.abs(outputs.sum())))


# An SNR lowered when the chi-squared is above its degrees of freedom, the same below.
# The two numbers of the form are asked of the caller: they are a choice of a search.
def reweighted_snr(snr, chi2, dof, exponent, root):
    """An SNR lowered by the reduced chi-squared ``r = chi2 / dof``:
    ``snr ((1 + r^exponent) / 2)^(-1 / root)`` where ``r > 1``, ``snr``
    elsewhere. Numbers or arrays.

    For a large ``r`` it falls as ``r^(-exponent / root)``. The chi2 of a
    transient of another shape grows as ``snr^2``: with ``exponent / root``
    one half its reweighted SNR stops growing with its amplitude.

    :param snr: the SNR of the projection.
    :param chi2: `band_chi_squared`.
    :param dof: its degrees of freedom, above zero.
    :param exponent: power of the reduced chi-squared.
    :param root: root of the mean of that power and one.
    :return: the reweighted SNR.
    """
    reduced = np.maximum(np.asarray(chi2, dtype=float) / dof, 1.0)
    return snr * (0.5 * (1.0 + reduced ** exponent)) ** (-1.0 / root)
