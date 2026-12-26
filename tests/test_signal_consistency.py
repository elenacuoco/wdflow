"""The chi-squared between the frequency bands of a projection
(wdf.analysis.signal_consistency)."""
import numpy as np
import pytest

from wdf.analysis import projection as pj
from wdf.analysis import signal_consistency as sc
from wdf.config.constants import SOLAR_MASS_S

RATE, N, BANDS, DRAWS = 512.0, 1024, 6, 4000
DOF = 2 * (BANDS - 1)


# A sweep that ends in the stretch, and the same a quarter of a turn later, of unit norm.
# The frequency grows as that of an inspiral of the given chirp mass (solar masses) up to `top`.
def chirp(mass=20.0, top=150.0, end=1.5):
    ahead = np.maximum(end - np.arange(N) / RATE, 1.0 / RATE)
    f = np.minimum((256.0 / 5.0 * ahead) ** (-3.0 / 8.0) * (mass * SOLAR_MASS_S) ** (-5.0 / 8.0) / np.pi, top)
    phase, t = 2 * np.pi * np.cumsum(f) / RATE, np.arange(N) / RATE
    size = f ** (2.0 / 3.0) * np.clip((t - 0.2) / 0.3, 0, 1) * np.clip((end - t) / 0.03, 0, 1)
    w = np.stack([size * np.cos(phase), size * np.sin(phase)])
    return w / np.linalg.norm(w, axis=1, keepdims=True)


# A sine-Gaussian of unit norm, centred where the sweep passes at its frequency or elsewhere.
# It stands for a transient of another shape than the waveform.
def burst(centre=1.45, frequency=100.0, width=0.01):
    t = np.arange(N) / RATE - centre
    s = np.exp(-0.5 * (t / width) ** 2) * np.cos(2 * np.pi * frequency * t)
    return s / np.linalg.norm(s)


# The chi-squared of a signal in many noise realisations.
# Returned with the SNR of every one.
def realisations(signal, w, seed, draws=DRAWS):
    rng = np.random.default_rng(seed)
    got = [sc.band_chi_squared(signal + rng.standard_normal(N), w, RATE, BANDS) for _ in range(draws)]
    return np.array([g.chi2 for g in got]), np.array([g.snr for g in got])


# Mean and variance of a non-central chi-squared, and four standard errors of each over the realisations.
# The fourth central moment 12 (k + 4 l) + 3 var^2 gives the error of the variance.
def check_moments(chi2, dof, noncentrality=0.0):
    variance = 2 * (dof + 2 * noncentrality)
    fourth = 48 * (dof + 4 * noncentrality) + 3 * variance ** 2
    assert np.mean(chi2) == pytest.approx(dof + noncentrality, abs=4 * np.sqrt(variance / chi2.size))
    assert np.var(chi2) == pytest.approx(variance, abs=4 * np.sqrt((fourth - variance ** 2) / chi2.size))


@pytest.mark.parametrize("snr", [0.0, 5.0, 30.0])
def test_noise_with_or_without_the_waveform_gives_the_central_chi_squared(snr):
    from scipy.stats import chi2 as law, kstest

    w = chirp()
    chi2, found = realisations(snr * (np.cos(0.7) * w[0] + np.sin(0.7) * w[1]), w, 11)
    check_moments(chi2, DOF)
    assert kstest(chi2, law(DOF).cdf).pvalue > 1e-3
    assert np.mean(found ** 2) == pytest.approx(snr ** 2 + 2, abs=4 * np.sqrt((4 + 4 * snr ** 2) / DRAWS) + 0.02 * snr ** 2)
    assert abs(np.corrcoef(chi2, found)[0, 1]) < 4 / np.sqrt(DRAWS)


def test_the_general_form_is_the_usual_one_for_bands_of_equal_power():
    """Analytic quadratures on whole bands of a flat spectrum: the shares are
    equal to the bit and the bands hold no correlation of the two."""
    spectrum = np.zeros(N // 2 + 1, complex)
    spectrum[60:60 + 10 * BANDS] = np.exp(1j * np.linspace(0, 40, 10 * BANDS) ** 1.5)
    w = np.stack([np.fft.irfft(spectrum, N), np.fft.irfft(-1j * spectrum, N)])
    got = sc.band_chi_squared(np.random.default_rng(3).standard_normal(N), w, RATE, BANDS)
    np.testing.assert_allclose(got.shares, 1 / BANDS, rtol=1e-12)
    z = got.outputs.sum()
    assert got.chi2 == pytest.approx(BANDS * np.sum(np.abs(got.outputs - z / BANDS) ** 2), rel=1e-9)


def test_the_projection_is_that_of_project_quadratures():
    w, x = chirp(), np.random.default_rng(5).standard_normal(N)
    p = pj.project_quadratures(x, w, 20)
    for index in (0, 20, 33):
        got = sc.band_chi_squared(x, w, RATE, BANDS, shift=p.shifts[index])
        assert got.snr ** 2 == pytest.approx(p.energy[index], rel=1e-6) and got.dof == DOF
        assert got.outputs.size == got.shares.size == got.edges.size - 1 == BANDS


def test_the_bands_hold_equal_shares():
    w = chirp()
    edges = sc.equal_power_edges(w, BANDS, RATE)
    got = sc.band_chi_squared(np.zeros(N), w, RATE, edges)
    power = np.abs(np.fft.rfft(w)) ** 2
    largest = 2 * power.sum(0).max() / N / 2          # of the share at one frequency of the transform
    assert got.shares.sum() == pytest.approx(1.0) and np.abs(got.shares - 1 / BANDS).max() <= 1.05 * largest
    assert edges[0] == 0 and edges[-1] == RATE / 2 and np.all(np.diff(edges) > 0)
    inside = sc.equal_power_edges(w, 3, RATE, limits=(60.0, 140.0))
    assert inside[0] == 60 and inside[-1] == 140


def test_the_amplitude_and_the_phase_do_not_matter():
    w, rng = chirp(), np.random.default_rng(8)
    x = rng.standard_normal(N) + 4 * burst()
    held = sc.band_chi_squared(x, w, RATE, BANDS)
    turned = np.array([[np.cos(0.4), np.sin(0.4)], [-np.sin(0.4), np.cos(0.4)]]) @ w
    for other in (1e-21 * w, turned, np.array([[2.0, 0.3], [0.1, 0.5]]) @ w):       # of the template
        got = sc.band_chi_squared(x, other, RATE, BANDS)
        np.testing.assert_allclose(got.edges, held.edges)
        assert got.chi2 == pytest.approx(held.chi2, rel=1e-9) and got.snr == pytest.approx(held.snr, rel=1e-9)
    for a, b in ((30.0, 0.0), (-3.0, 11.0)):                                        # of a signal of that waveform
        assert sc.band_chi_squared(x + a * w[0] + b * w[1], w, RATE, BANDS).chi2 == pytest.approx(held.chi2, rel=1e-9)


@pytest.mark.parametrize("other", ["burst", "chirp mass"])
def test_another_shape_adds_its_non_centrality(other):
    """The non-centrality is the chi-squared of the signal without noise. The
    signal is scaled so that the projection finds an SNR of 8 in it."""
    w = chirp()
    s = burst() if other == "burst" else chirp(mass=20.3)[0]
    s = 8.0 * s / sc.band_chi_squared(s, w, RATE, BANDS).snr
    alone = sc.band_chi_squared(s, w, RATE, BANDS)
    assert alone.chi2 > 10 and alone.chi2 <= s @ s - alone.snr ** 2 + 1e-9
    assert sc.band_chi_squared(2 * s, w, RATE, BANDS).chi2 == pytest.approx(4 * alone.chi2)
    chi2, _ = realisations(s, w, 21)
    check_moments(chi2, DOF, alone.chi2)


def test_the_largest_shift_takes_the_part_of_the_frequency_between_the_bands():
    """With the shift fitted the mean is the degrees of freedom less the share
    of the variance of the frequency that is between the bands."""
    w, snr = chirp(), 12.0
    rng, chi2 = np.random.default_rng(31), []
    for _ in range(DRAWS):
        x = snr * w[0] + rng.standard_normal(N)
        p = pj.project_quadratures(x, w, 4)
        chi2.append(sc.band_chi_squared(x, w, RATE, BANDS, shift=p.shifts[int(np.argmax(p.energy))]).chi2)
    f, power = np.fft.rfftfreq(N, 1 / RATE), np.sum(np.abs(np.fft.rfft(w)) ** 2, 0)
    edges = sc.equal_power_edges(w, BANDS, RATE)
    band = np.clip(np.searchsorted(edges, f, side="right") - 1, 0, BANDS - 1)
    share = np.bincount(band, power) / power.sum()
    centre = np.bincount(band, power * f) / np.bincount(band, power)
    mean = np.average(f, weights=power)
    between = float(share @ (centre - mean) ** 2 / np.average((f - mean) ** 2, weights=power))
    assert 0.5 < between < 1
    # whole samples leave a part of the shift: an error uniform in one sample, in units of the matched-filter error
    left = between * (snr * 2 * np.pi / RATE) ** 2 * np.average((f - mean) ** 2, weights=power) / 12
    assert np.mean(chi2) == pytest.approx(DOF - between + left, abs=4 * np.sqrt(2 * DOF / DRAWS) + 0.05)


def test_one_quadrature_has_one_product_per_band():
    w = chirp()[:1]
    got = sc.band_chi_squared(np.random.default_rng(2).standard_normal(N), w, RATE, BANDS)
    assert got.dof == BANDS - 1 and np.all(got.outputs.imag == 0)


def test_the_arguments_are_checked():
    w = chirp()
    with pytest.raises(ValueError, match="samples"):
        sc.band_chi_squared(np.zeros(10), w, RATE, BANDS)
    with pytest.raises(ValueError, match="increase"):
        sc.band_chi_squared(np.zeros(N), w, RATE, [50.0, 40.0])
    with pytest.raises(ValueError, match="two at most"):
        sc.band_chi_squared(np.zeros(N), np.ones((3, N)), RATE, BANDS)
    with pytest.raises(ValueError, match="too few"):
        sc.equal_power_edges(np.cos(2 * np.pi * 50.0 * np.arange(N) / RATE), BANDS, RATE)
    with pytest.raises(ValueError, match="no power"):
        sc.equal_power_edges(np.zeros((2, N)), BANDS, RATE)


def test_the_reweighted_snr():
    assert sc.reweighted_snr(8.0, 5.0, 10, 3, 6) == 8.0 and sc.reweighted_snr(8.0, 10.0, 10, 3, 6) == 8.0
    assert sc.reweighted_snr(8.0, 20.0, 10, 3, 6) == pytest.approx(8.0 / 4.5 ** (1 / 6))
    values = sc.reweighted_snr(np.array([1e3, 1e4]), np.array([1e6, 1e8]), 10, 3, 6)
    assert values[0] == pytest.approx(values[1], rel=1e-6)
