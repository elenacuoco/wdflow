"""Denoising by thresholding windows in one basis (`wdf.analysis.reconstruction`)."""
import numpy as np
import pytest

from _synth import core_or_skip, forward
from wdf.analysis.reconstruction import denoise_series, denoise_window, inverse_transform, window_tiling

FS, WAVE, N = 2048.0, "DaubC16", 1024


def test_the_universal_rule_with_a_given_scale():
    """The coefficients above factor sqrt(2 ln n) sigma, transformed back."""
    core_or_skip("SetUniversalFactor")
    x = 3.0 * np.random.default_rng(0).standard_normal(N)
    c = forward(x, WAVE)
    kept = np.where(np.abs(c) > 0.5 * np.sqrt(2 * np.log(N)) * 3.0, c, 0.0)
    assert 0 < np.count_nonzero(kept) < N
    got = denoise_window(x, FS, WAVE, "cuoco", sigma=3.0, factor=0.5)
    assert got == pytest.approx(inverse_transform(kept, WAVE), abs=1e-9)


def test_the_factor_and_the_given_scale_multiply_each_other():
    core_or_skip("SetUniversalFactor")
    x = np.random.default_rng(1).standard_normal(N)
    a = denoise_window(x, FS, WAVE, "cuoco", sigma=1.0, factor=0.5, min_frequency=8.0)
    assert np.array_equal(a, denoise_window(x, FS, WAVE, "cuoco", sigma=0.5, min_frequency=8.0))


def test_the_minimum_frequency_drops_the_low_levels():
    """Level [2^k, 2^(k+1)) ends at 2^k fs / N: 2 Hz times 2^k here."""
    core_or_skip("SetUniversalFactor")
    c = forward(np.random.default_rng(2).standard_normal(N), WAVE)
    c[:32] = 50.0
    got = forward(denoise_window(inverse_transform(c, WAVE), FS, WAVE, "highest", min_frequency=32.0), WAVE)
    assert got[:32] == pytest.approx(0.0, abs=1e-9) and got[32:] == pytest.approx(c[32:], abs=1e-9)


@pytest.mark.parametrize("size", (1024, 1025, 5000, 8192))
@pytest.mark.parametrize("overlap", (0, 256, 512, 768))
def test_the_stretches_cover_the_series_once(size, overlap):
    tiles = window_tiling(size, N, overlap)
    assert tiles[0][1] == 0 and tiles[-1][2] == size and tiles[-1][0] == size - N
    assert all(a[2] == b[1] for a, b in zip(tiles, tiles[1:]))
    for j, (first, start, stop) in enumerate(tiles):
        assert start < stop and stop <= first + N
        assert j == 0 or start - first >= overlap // 2


def test_the_tiling_of_a_short_series_and_a_bad_overlap():
    assert window_tiling(N - 1, N, 512) == []
    for overlap in (N, 3, -2):
        with pytest.raises(ValueError):
            window_tiling(4 * N, N, overlap)


def test_a_series_is_its_windows_and_zero_away_from_the_positions():
    core_or_skip("SetUniversalFactor")
    x = np.random.default_rng(3).standard_normal(4 * N)
    whole, windows, done = denoise_series(x, FS, N, 512, WAVE, "cuoco", factor=0.5)
    assert windows == done == 7
    assert np.array_equal(whole[768:1280], denoise_window(x[512:1536], FS, WAVE, "cuoco", factor=0.5)[256:768])
    some, windows, done = denoise_series(x, FS, N, 512, WAVE, "cuoco", at=[1000, 900], factor=0.5)
    assert (windows, done) == (7, 1) and np.array_equal(some[768:1280], whole[768:1280])
    assert not some[:768].any() and not some[1280:].any()
    assert not denoise_series(x, FS, N, 512, WAVE, "cuoco", at=[], factor=0.5)[0].any()


def test_a_short_series_is_zero():
    assert denoise_series(np.ones(10), FS, N, 512, WAVE, "cuoco")[1:] == (0, 0)
