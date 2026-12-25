"""The response of the conditioning and whitening, measured once, against the
whitening of the strain itself (wdf.analysis.whitening_response)."""
import copy

import numpy as np
import pytest

pytest.importorskip("py4tsa")

from wdf.analysis import whitening_response as wr  # noqa: E402
from wdf.analysis.hrss import ModelHistory  # noqa: E402

FS_IN, T0, T1 = 4096.0, 1000.0, 1100.0
CUT = dict(MinFrequency=16.0, MinFrequencyTransition=1.0)
#: A second-order prediction, resonant near 100 Hz at 2048 Hz.
AR = np.r_[1.0, -2 * 0.95 * np.cos(2 * np.pi * 100.0 / 2048.0), 0.95 ** 2]


@pytest.fixture(scope="module")
def chain():
    """``(read, par, history(...))`` of a run on white strain."""
    from test_online_worker import parameters

    from wdf.processes.wdfUnitOnline import wdfUnitOnline

    x = 1e-21 * np.random.default_rng(3).standard_normal(int((T1 - T0) * FS_IN))
    reads = []

    def read(a, b):
        reads.append((a, b))
        out = np.full(int(round((b - a) * FS_IN)), np.nan)
        i0, i1 = int(round((max(a, T0) - T0) * FS_IN)), int(round((min(b, T1) - T0) * FS_IN))
        out[int(round((max(a, T0) - a) * FS_IN)):][:i1 - i0] = x[i0:i1]
        return out, FS_IN, float(a)

    par = copy.copy(wdfUnitOnline(parameters(WhiteningMode="zerophase", ZeroPhaseDuration=4.0)).par)
    par.MinFrequency, par.MinFrequencyTransition = CUT["MinFrequency"], CUT["MinFrequencyTransition"]

    def history(switches=(T0,), ar=AR, **changed):
        attributes = dict(WhiteningMode="zerophase", resampling=float(par.resampling), ZeroPhaseDuration=4.0)
        models = [dict(switch_gps=t, fit_start=t, fit_end=t, sigma=2e-21, ar=np.asarray(ar)) for t in switches]
        return ModelHistory(models, dict(attributes, **dict(CUT, **changed)))

    read.calls = reads
    return read, par, history


@pytest.fixture(scope="module")
def response(chain):
    read, par, history = chain
    return wr.measure_response(read, par, history(), (T0, T1))


def burst(f0=120.0, width=0.03, seconds=1.0):
    t = np.arange(int(seconds * FS_IN)) / FS_IN - 0.5 * seconds
    return 1e-21 * np.exp(-0.5 * (t / width) ** 2) * np.sin(2 * np.pi * f0 * t)


@pytest.mark.parametrize("f0, offset", [(40.0, 0), (120.0, 1), (400.0, 0)])
def test_the_response_whitens_a_waveform_as_the_strain_is_whitened(chain, response, f0, offset):
    """At another time of the segment than the one it was measured at, and
    with a waveform that does not begin on the stream's sample grid."""
    read, par, history = chain
    h, first = burst(f0), 1060.25 + offset / FS_IN
    begin, image, rate = wr.whitened_image(read, par, history(), (T0, T1), 1058.0, 1064.0, h, FS_IN, first)
    fast = response.whiten(h, FS_IN, first, begin, image.size)
    assert rate == response.rate and np.linalg.norm(image) > 1.0
    assert np.linalg.norm(fast - image) < 1e-3 * np.linalg.norm(image)


def test_each_stretch_of_strain_is_read_once(chain):
    read, par, history = chain
    del read.calls[:]
    wr.whitened_image(read, par, history(), (T0, T1), 1058.0, 1060.0, burst(), FS_IN, 1058.5)
    assert len(read.calls) == len(set(read.calls)) == 1


def test_the_response_is_zero_beyond_its_reach(response):
    out = response.whiten(burst(), FS_IN, 1060.0, 1080.0, 100)
    assert out.shape == (100,) and not out.any()


def test_the_measure_leaves_the_configuration_alone(chain):
    read, par, history = chain
    before = dict(vars(par))
    wr.measure_response(read, par, history(), (T0, T1))
    assert dict(vars(par)) == before


def test_a_stored_response_is_refused_with_other_settings(chain, response, tmp_path):
    read, par, history = chain
    path = tmp_path / "response.npz"
    response.save(path)
    settings = wr.whitening_settings(par, history(), 1050.0)
    held = wr.WhiteningResponse.load(path, settings)
    assert np.array_equal(held.response, response.response)
    assert (held.centre, held.rate, held.settings) == (response.centre, response.rate, settings)

    def refused(match, par=par, **changed):
        with pytest.raises(ValueError, match=match):
            wr.WhiteningResponse.load(path, wr.whitening_settings(par, history(**changed), 1050.0))

    refused("MinFrequency 16.0 there, 20.0 here", MinFrequency=20.0)
    refused("MinFrequencyTransition", MinFrequencyTransition=2.0)
    refused("ZeroPhaseDuration", ZeroPhaseDuration=8.0)
    refused("ar_sha256", ar=np.r_[1.0, 0.1, 0.0])
    other = copy.copy(par)
    other.LowFrequencyCut = 2.0 * settings["low_edge_hz"]
    refused("low_edge_hz", par=other)
    assert wr.WhiteningResponse.load(path, None).settings == settings


def test_the_measure_needs_room_and_one_noise_model(chain):
    read, par, history = chain
    with pytest.raises(ValueError, match="no room"):
        wr.measure_response(read, par, history(), (T0, T1), at=T0 + 1.0)
    with pytest.raises(ValueError, match="noise model changes"):
        wr.measure_response(read, par, history(switches=(T0, 1050.5)), (T0, T1))
    with pytest.raises(ValueError, match="odd"):
        wr.measure_response(read, par, history(), (T0, T1), taps=128)


def test_rates_that_do_not_divide_are_refused(chain, response):
    read, par, history = chain
    with pytest.raises(ValueError, match="multiple"):
        response.whiten(burst(), 3000.0, 1060.0, 1060.0, 10)
    with pytest.raises(ValueError, match="waveform at 2048"):
        wr.whitened_image(read, par, history(), (T0, T1), 1058.0, 1060.0, burst(), 2048.0, 1058.5)
