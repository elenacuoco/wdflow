"""The chirping local cosine bases (``ChirpCos<M>U<r>``, ``ChirpCos<M>D<r>``) and
the Meyer wavelet basis (``Meyer<K>``) as candidates of the competition: their
names, their geometry, their inversion, and a worker run on them."""
import glob
import json

import numpy as np
import pytest

from wdf.analysis.wavelets import (chirp_rate, coeff_freq_bands, coeff_time_bounds, meyer_edge, mother_wavelet,
                                   packet_depth)

FS = 2048.0
N = 1024
NAMES = ["ChirpCos64U1", "ChirpCos64D2", "ChirpCos64U0.5", "ChirpCos32D1.25", "Meyer8", "Meyer64"]


@pytest.mark.parametrize("name, depth, rate", [
    ("ChirpCos64U1", 6, 1.0), ("ChirpCos64D2", 6, -2.0), ("ChirpCos64U0.5", 6, 0.5),
    ("ChirpCos128D10.25", 7, -10.25), ("ChirpCos2U1", 1, 1.0),
])
def test_chirp_names_declare_segment_and_rate(name, depth, rate):
    assert packet_depth(name) == depth and chirp_rate(name) == rate
    assert mother_wavelet(name) == "ChirpCos" and meyer_edge(name) == 0


def test_meyer_names_declare_their_first_edge():
    assert meyer_edge("Meyer8") == 8 and mother_wavelet("Meyer8") == "Meyer"
    assert packet_depth("Meyer8") == 0 and chirp_rate("Meyer8") == 0.0
    assert chirp_rate("LocalCos64") == chirp_rate(6) == chirp_rate(None) == 0.0


BAD_NAMES = ["ChirpCos", "ChirpCos64", "ChirpCos64U", "ChirpCosU1", "ChirpCos64U0", "ChirpCos64U0.0",
             "ChirpCos64U01", "ChirpCos64U.5", "ChirpCos64U1.", "ChirpCos64U1.5.2", "ChirpCos64X1",
             "ChirpCos64U-1", "ChirpCos64U1e1", "ChirpCos100U1", "ChirpCos064U1", "ChirpCos1U1",
             "ChirpCos64U1.000000001", "Meyer", "Meyer0", "Meyer1", "Meyer12", "Meyer08", "MeyerX"]


@pytest.mark.parametrize("name", BAD_NAMES)
def test_a_bad_name_is_refused(name):
    for read in (packet_depth, mother_wavelet):
        with pytest.raises(ValueError, match="basis"):
            read(name)


@pytest.mark.parametrize("name", BAD_NAMES)
def test_the_core_refuses_the_same_names(name):
    from _synth import core_or_skip

    core_or_skip("SetUniversalFactor")
    from py4tsa.tsa import WDF2Classify
    from wdf.processes.wdf import use_bases

    with pytest.raises(ValueError):
        use_bases(WDF2Classify(N, 0, 5.0, 1.0, N), [name])


@pytest.mark.parametrize("name", NAMES)
def test_the_core_takes_the_names_and_the_transform_inverts(name):
    from _synth import core_or_skip, forward

    core_or_skip("SetUniversalFactor")
    from py4tsa.tsa import WDF2Classify
    from wdf.analysis.reconstruction import inverse_transform
    from wdf.processes.wdf import use_bases

    search = WDF2Classify(N, 0, 5.0, 1.0, N)
    use_bases(search, [name])
    assert search.GetBases() == name
    x = np.random.default_rng(5).normal(size=N)
    c = forward(x, name)
    assert np.sum(c ** 2) == pytest.approx(np.sum(x ** 2), rel=1e-12)
    assert np.max(np.abs(inverse_transform(c, name) - x)) < 1e-11


@pytest.mark.parametrize("name", NAMES)
def test_the_geometry_places_what_the_transform_puts_there(name):
    """The atom of a coefficient has its energy in the tile of its index."""
    from _synth import core_or_skip

    core_or_skip("SetUniversalFactor")
    from wdf.analysis.reconstruction import inverse_transform

    f_lo, f_hi = coeff_freq_bands(N, FS, name)
    t_lo, t_hi = coeff_time_bounds(N, FS, name)
    t, f = np.arange(N) / FS, np.fft.rfftfreq(N, 1.0 / FS)
    for k in (3, 5, 40, 150, 333, 700):
        c = np.zeros(N)
        c[k] = 1.0
        atom = inverse_transform(c, name)
        energy, power = atom ** 2, np.abs(np.fft.rfft(atom)) ** 2
        at = float(np.sum(t * energy) / np.sum(energy))
        freq = float(np.sum(f * power) / np.sum(power))
        width, band = t_hi[k] - t_lo[k], f_hi[k] - f_lo[k]
        assert t_lo[k] - width <= at <= t_hi[k] + width
        if f_hi[k] < FS / 2 and f_lo[k] > 0:   # a band cut at the edges wraps
            assert f_lo[k] - band <= freq <= f_hi[k] + band


def test_below_its_first_edge_the_meyer_basis_is_one_band_in_time_order():
    f_lo, f_hi = coeff_freq_bands(N, FS, "Meyer8")
    t_lo, t_hi = coeff_time_bounds(N, FS, "Meyer8")
    assert np.all(f_lo[:8] == 0.0) and np.all(f_hi[:8] == 8 * FS / (2 * N))
    assert np.allclose(t_lo[:8], np.arange(8) * N / 8 / FS) and np.allclose(t_hi[:8] - t_lo[:8], N / 8 / FS)
    for meyer, pyramid in zip((f_lo, f_hi, t_lo, t_hi), (*coeff_freq_bands(N, FS), *coeff_time_bounds(N, FS))):
        assert np.array_equal(meyer[8:], pyramid[8:])
    with pytest.raises(ValueError, match="Meyer1024"):
        coeff_freq_bands(N, FS, "Meyer1024")


def test_a_worker_run_returns_triggers_from_each_basis(tmp_outdir):
    from _synth import core_or_skip
    from conftest import run_segment_process

    core_or_skip("SetUniversalFactor")
    bases = ["ChirpCos64U1", "ChirpCos64D0.5", "Meyer8"]
    triggers = run_segment_process(tmp_outdir, window=1024, overlap=256, Bases=bases)
    assert set(triggers.wave) == set(bases)
    [used] = glob.glob(f"{tmp_outdir}**/parametersUsed-Win1024.json", recursive=True)
    with open(used) as fh:
        assert json.load(fh)["Bases"] == bases
