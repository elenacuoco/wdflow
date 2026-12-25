"""The truncated zero-phase whitening, and the level every zero-phase path gives.

`TruncatedWhitening` is gwpy's inverse-spectrum truncation with the Burg
model's spectrum: the model at the resolution of the filter, inverted, held
outside the passband and Hann-truncated to the duration. Every zero-phase
path's output over its level in band is at unit density there and unit
standard deviation over the band. `MagnitudeWhitening` with a duration, the
call that built it before, still does, with a `DeprecationWarning`.
"""
import glob
import json
import warnings

import numpy as np
import pytest

# The conditioning and whitening stages are built on the compiled core.
pytest.importorskip("py4tsa")

from scipy.signal import fftconvolve, lfilter

from test_hold_outside_band import FACTOR, FS, SAMPLING, _Parameters, band_std, white_asd
from wdf.filtering import sosfiltfilt
from wdf.processes.BandPassDownSampling import BandPassDownSampling
from wdf.processes.Whitening import Whitening
from wdf.processes.zero_phase_whitening import (
    DEFAULT_TRUNCATION_S,
    MagnitudeWhitening,
    TruncatedWhitening,
    ZeroPhaseWhitening,
    _both_ways,
    truncated_taps,
)
from wdf.structures.array2SeqView import array2SeqView


@pytest.fixture(scope="module")
def front():
    return BandPassDownSampling(_Parameters())


def _conditioned(front, colour, seed, order=300, seconds=600):
    rng = np.random.default_rng(seed)
    x = lfilter([1.0], colour, rng.standard_normal(seconds * SAMPLING))
    y = sosfiltfilt(front.sos, x)[::FACTOR]
    model = Whitening(order)
    fit = y[:int(100 * FS)]
    model.ParametersEstimate(array2SeqView(0.0, FS, fit.size).Fill(0.0, fit))
    ar = np.array([model.ADE.GetAR(j) for j in range(order + 1)])
    return y, ar


@pytest.fixture(scope="module")
def white(front):
    """White noise through the band-pass: white in band."""
    return _conditioned(front, [1.0], 1)


@pytest.fixture(scope="module")
def coloured(front):
    """A red process with a resonance at 300 Hz, through the band-pass."""
    r = 0.99
    colour = np.convolve([1.0, -2 * r * np.cos(2 * np.pi * 300.0 / SAMPLING), r * r],
                         [1.0, -0.95])
    return _conditioned(front, colour, 2)


def _level_and_std(whitened, sigma, band):
    f, asd = white_asd(whitened, sigma)
    inside = (f >= band[0] + 2.0) & (f <= band[1] - 2.0)
    return float(np.median(asd[inside])), band_std(whitened, sigma, band)


def _whiten(name, y, ar, band):
    """The stream through one zero-phase path, over its own sigma."""
    edge = int(20 * FS)
    if name == "root":
        w = ZeroPhaseWhitening(ar, 1, 0, order=1000, band=band, sampling=FS)
        return _both_ways(w.polynomial, y)[edge:-edge] / w.sigma
    if name == "magnitude":
        w = MagnitudeWhitening(ar, 1, 0, band=band, sampling=FS)
    elif name == "truncated":
        w = TruncatedWhitening(ar, 1, 0, band=band, sampling=FS, duration=4.0)
    elif name == "spectrum":
        # 300 s: a filter divides by its own estimate of the spectrum, and on
        # data it was not measured on that leaves E[S / S_hat] > 1 -- 1.2 %
        # in level from 100 s, 0.1 % from 300 s.
        w = MagnitudeWhitening.from_spectrum(y[:int(300 * FS)], FS, 1, 0, band=band)
    else:  # spectrum, truncated: gwpy's own construction
        w = MagnitudeWhitening.from_spectrum(y[:int(300 * FS)], FS, 1, 0, band=band,
                                             taper=1.0, nperseg=int(4 * FS))
    return fftconvolve(y, w.taps, mode="valid")[edge:-edge] / w.sigma


@pytest.mark.parametrize("data", ["white", "coloured"])
@pytest.mark.parametrize("name", ["magnitude", "root", "truncated", "spectrum",
                                  "spectrum-truncated"])
def test_every_zero_phase_path_is_at_unit_level_in_band(front, request, data, name):
    y, ar = request.getfixturevalue(data)
    band = front.passband()
    level, std = _level_and_std(_whiten(name, y, ar, band), 1.0, band)
    assert level == pytest.approx(1.0, rel=0.01)
    assert std == pytest.approx(1.0, rel=0.01)


def test_the_truncated_filter_is_the_duration_long_and_symmetric(white):
    _, ar = white
    taps = truncated_taps(ar, DEFAULT_TRUNCATION_S, FS)
    assert taps.size == int(DEFAULT_TRUNCATION_S * FS) + 1
    assert np.array_equal(taps, taps[::-1])
    assert taps[0] == 0.0 and taps[-1] == 0.0          # Hann to the last tap
    w = TruncatedWhitening(ar, 1, 0, sampling=FS, duration=2.0)
    assert w.latency == int(1.0 * FS) and w.duration == 2.0


def test_the_default_duration_is_gwpys(white):
    w = TruncatedWhitening(white[1], 1, 0, sampling=FS)
    assert w.duration == DEFAULT_TRUNCATION_S
    assert np.array_equal(w.taps, truncated_taps(white[1], DEFAULT_TRUNCATION_S, FS))


def test_a_duration_needs_the_sampling(white):
    with pytest.raises(ValueError):
        TruncatedWhitening(white[1], 1, 0, duration=4.0)


def test_the_truncated_stream_is_the_stream_whitened_at_once(front, coloured):
    """Blocks joined are one convolution with the whole stream, joins included."""
    from test_magnitude_whitening import stream

    y, ar = coloured
    whitening = TruncatedWhitening(ar, 2000, 0, band=front.passband(), sampling=FS,
                                   duration=4.0)
    whitening.SetOutputSize(2000, whitening.latency)
    x = y[:int(60 * FS)]
    streamed, _ = stream(whitening, x, [777, 5000, 5001, 40000, 90001])
    reference = fftconvolve(x, whitening.taps, mode="full")[whitening.latency:][:streamed.size]
    settled = slice(whitening.latency, None)
    assert np.abs(streamed[settled] - reference[settled]).max() < 1e-12 * np.abs(reference).max()


def test_a_duration_given_to_magnitude_whitening_is_deprecated(white):
    with pytest.warns(DeprecationWarning, match="TruncatedWhitening"):
        w = MagnitudeWhitening(white[1], 1, 0, sampling=FS, duration=4.0)
    assert type(w) is TruncatedWhitening


@pytest.mark.parametrize("held", [False, True])
def test_the_deprecated_call_is_the_truncated_filter_to_the_bit(front, coloured, held):
    """Taps, sigma, latency and the stream, block joins included, bit for bit."""
    from test_magnitude_whitening import stream

    y, ar = coloured
    kw = dict(band=front.passband()) if held else {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        old = MagnitudeWhitening(ar, 2000, 0, sampling=FS, duration=4.0, **kw)
    new = TruncatedWhitening(ar, 2000, 0, duration=4.0, sampling=FS, **kw)
    assert np.array_equal(old.taps, new.taps)
    assert old.sigma == new.sigma
    assert old.latency == new.latency == int(2.0 * FS)
    assert old.duration == new.duration and old.band == new.band
    x = y[:int(30 * FS)]
    cuts = [777, 5000, 5001, 40000]
    for w in (old, new):
        w.SetOutputSize(2000, w.latency)
    streamed_old, starts_old = stream(old, x, cuts)
    streamed_new, starts_new = stream(new, x, cuts)
    assert np.array_equal(streamed_old, streamed_new)
    assert np.array_equal(starts_old, starts_new)


@pytest.fixture(scope="module")
def reference_triggers(tmp_path_factory):
    from conftest import run_segment_process
    return run_segment_process(str(tmp_path_factory.mktemp("magnitude")) + "/")


@pytest.mark.parametrize("model", ["burg", "spectrum"])
def test_the_worker_searches_the_truncated_stream_like_the_full_band_one(
        tmp_outdir, reference_triggers, model):
    """On the pure-noise fixture, the count and the energy of the reference, to 10%."""
    from conftest import run_segment_process

    triggers = run_segment_process(tmp_outdir, ZeroPhaseFilter="truncated",
                                   WhiteningModel=model)
    with open(glob.glob(f"{tmp_outdir}**/parametersUsed-Win*.json", recursive=True)[0]) as fh:
        used = json.load(fh)
    assert used["ZeroPhaseFilter"] == "truncated"
    assert used["ZeroPhaseDuration"] == DEFAULT_TRUNCATION_S
    assert used["ZeroPhaseLatency"] == int(DEFAULT_TRUNCATION_S * used["resampling"] / 2) - (
        1 if model == "spectrum" else 0)
    assert used["sigma"] == used["sigmaWhitened"]
    assert len(triggers) == pytest.approx(len(reference_triggers), rel=0.10)
    assert np.median(triggers.EnWDF) == pytest.approx(np.median(reference_triggers.EnWDF),
                                                      rel=0.10)


# ------------------------------------------------------------ low-frequency cut
#: A red process, x[n] = 0.9 x[n-1] + e[n], as `ArBurgEstimator` holds its model.
RED = np.array([1.0, 0.9])


def _tone_rms(taps, frequency, seconds=16.0):
    t = np.arange(int(seconds * FS)) / FS
    return float(np.std(fftconvolve(np.sin(2.0 * np.pi * frequency * t), taps, mode="valid")))


def test_the_cut_gain_is_zero_below_and_one_above():
    from wdf.processes.zero_phase_whitening import low_cut_gain

    freq = np.array([0.0, 10.0, 16.0, 16.5, 17.0, 40.0])
    assert np.allclose(low_cut_gain(freq, 16.0, 1.0), [0.0, 0.0, 0.0, 0.5, 1.0, 1.0])
    assert np.array_equal(low_cut_gain(freq, 16.0, 0.0), [0.0, 0.0, 0.0, 1.0, 1.0, 1.0])
    assert np.array_equal(low_cut_gain(freq, 0.0, 1.0), np.ones(freq.size))
    with pytest.raises(ValueError):
        low_cut_gain(freq, 16.0, -1.0)


def test_a_tone_below_the_cut_is_removed_and_one_above_is_kept():
    plain = truncated_taps(RED, 4.0, FS)
    cut = truncated_taps(RED, 4.0, FS, low_cut=16.0, cut_width=1.0)
    assert _tone_rms(cut, 8.0) < 1e-3 * _tone_rms(plain, 8.0)
    assert _tone_rms(cut, 40.0) == pytest.approx(_tone_rms(plain, 40.0), rel=1e-3)


def test_without_a_cut_the_taps_are_those_of_before():
    plain = truncated_taps(RED, 4.0, FS)
    assert np.array_equal(truncated_taps(RED, 4.0, FS, low_cut=0.0, cut_width=1.0), plain)
    w = TruncatedWhitening(RED, 1, 0, duration=4.0, sampling=FS, low_cut=0.0, cut_width=1.0)
    old = TruncatedWhitening(RED, 1, 0, duration=4.0, sampling=FS)
    assert np.array_equal(w.taps, plain) and np.array_equal(old.taps, plain)
    assert w.sigma == old.sigma and w.uncut_taps is w.taps


def test_the_level_of_a_cut_whitening_is_read_above_the_cut():
    old = TruncatedWhitening(RED, 1, 0, duration=4.0, sampling=FS)
    w = TruncatedWhitening(RED, 1, 0, duration=4.0, sampling=FS, low_cut=16.0, cut_width=1.0)
    assert w.sigma == pytest.approx(old.sigma, rel=1e-3)
    assert np.array_equal(w.uncut_taps, old.taps) and w.uncut_sigma == old.sigma
    with pytest.raises(ValueError):
        TruncatedWhitening(RED, 1, 0, duration=4.0, sampling=FS, low_cut=FS / 2, cut_width=1.0)


def test_the_model_history_applies_the_cut_it_records():
    from wdf.analysis.hrss import ModelHistory

    models = [dict(switch_gps=0.0, ar=RED, sigma=1.0)]
    attributes = dict(WhiteningMode="zerophase", resampling=FS, ZeroPhaseDuration=4.0)
    plain = ModelHistory(models, attributes)
    cut = ModelHistory(models, dict(attributes, MinFrequency=16.0, MinFrequencyTransition=1.0))
    assert np.array_equal(plain.taps(0), truncated_taps(RED, 4.0, FS))
    assert np.array_equal(cut.taps(0), truncated_taps(RED, 4.0, FS, low_cut=16.0, cut_width=1.0))
    assert np.array_equal(cut.taps(0, cut={}), plain.taps(0))
