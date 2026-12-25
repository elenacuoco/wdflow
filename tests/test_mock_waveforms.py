"""The parts of the mock waveforms that need no waveform generator, and the
measured spectrum given to the optimal signal-to-noise ratio."""
import types

import numpy as np
import pytest

from wdf.mock import waveforms as w


def test_a_tapered_start_rises_as_half_a_cosine():
    x = np.ones(10)
    y = w.tapered_start(x, 4)
    assert y == pytest.approx([0.0, 0.5 - 0.5 * np.cos(np.pi / 4), 0.5, 0.5 + 0.5 * np.cos(np.pi / 4)] + [1.0] * 6)
    assert x.all() and np.array_equal(w.tapered_start(x, 0), x)


def test_a_cut_start_keeps_the_arrival():
    x = np.arange(100.0) + 1.0
    y, arrival = w.cut_start(x, 80, 30, 5)
    assert y.size == 50 and arrival == 30 and y[arrival] == x[80] and y[0] == 0.0
    same, arrival = w.cut_start(x, 20, 30, 5)
    assert np.array_equal(same, x) and arrival == 20


def test_the_arrival_is_the_sample_at_zero():
    assert w.arrival_index(types.SimpleNamespace(start_time=-2.5, delta_t=1 / 1024)) == 2560


def test_the_inspiral_frequency_is_the_leading_order_one():
    """f = (5 / (256 t))^(3/8) (G Mc / c^3)^(-5/8) / pi."""
    mc = 4.925490947e-6
    for chirp_mass, seconds in ((1.2, 100.0), (30.0, 1.0)):
        expected = (5 / (256 * seconds)) ** 0.375 * (chirp_mass * mc) ** -0.625 / np.pi
        assert w.inspiral_frequency(chirp_mass, seconds) == pytest.approx(expected, rel=1e-12)


def test_a_median_spectrum_is_not_moved_by_a_transient():
    pytest.importorskip("pycbc")
    from wdf.mock.dataset import optimal_snr
    from wdf.mock.real_data import measured_psd

    fs, rng = 1024, np.random.default_rng(0)
    x = rng.standard_normal(64 * fs)
    loud = x.copy()
    loud[20 * fs:20 * fs + 50] += 200.0
    template = w.sine_gaussian(100.0, 8.0, fs)
    quiet = optimal_snr(template, fs, 10.0, psd=measured_psd(x, fs, 2.0, "median"))
    assert quiet == pytest.approx(np.linalg.norm(template), rel=0.1)
    assert optimal_snr(template, fs, 10.0, psd=measured_psd(loud, fs, 2.0, "median")) == pytest.approx(quiet, rel=0.1)
    assert optimal_snr(template, fs, 10.0, psd=measured_psd(loud, fs, 2.0)) < 0.8 * quiet


def test_the_phase_and_the_taper_of_a_compact_binary():
    pytest.importorskip("pycbc")
    arguments = dict(mass1=30.0, mass2=25.0, sample_rate=2048, f_lower=20.0)
    hp, hc = w.cbc_polarisations(**arguments)
    turned, _ = w.cbc_polarisations(coa_phase=np.pi / 4, **arguments)
    a, b = np.asarray(hp), np.asarray(turned)
    # a coalescence phase of an eighth of a turn is a quarter of a turn of the dominant mode
    assert abs(np.dot(a, b)) < 0.05 * np.dot(a, a)
    tapered, _ = w.cbc_polarisations(taper_s=0.05, **arguments)
    n = int(0.05 * 2048)
    assert tapered[0] == 0.0 and np.array_equal(np.asarray(tapered)[n:], a[n:])
    longest, _ = w.cbc_polarisations(taper_s=100.0, **arguments)
    assert np.array_equal(np.asarray(longest)[len(hp) // 10 + 1:], a[len(hp) // 10 + 1:])
    k = w.arrival_index(hp)
    assert hp.sample_times[k] == pytest.approx(0.0, abs=0.5 / 2048)
    assert abs(k - int(np.argmax(np.hypot(a, np.asarray(hc))))) < 0.01 * 2048
