"""The coherent path search on a pair of detectors (wdf.analysis.path_search,
wdf.analysis.coherent_paths): the maps, the WDF threshold, the sum lattice,
the path search and the measures, on synthetic streams.

The tests that run the compiled kernels skip without py4tsa >= 3.5.0
(PathLattice, RowSigma, LogGammaQ, LocalCosineTransform.Quadrature)."""
import math

import numpy as np
import pandas as pd
import pytest

from wdf.analysis import coherent_paths as cp
from wdf.analysis import path_search as ps

FS = 2048.0


def kernels():
    tsa = pytest.importorskip("py4tsa.tsa")
    if not hasattr(tsa, "PathLattice"):
        pytest.skip("py4tsa older than 3.5.0: no PathLattice")
    return tsa


def chirp(n, t0, duration, f0, f1, amplitude):
    """A linear chirp from f0 to f1 Hz starting at t0 s, tapered at both ends."""
    from scipy.signal.windows import tukey
    x = np.zeros(n)
    m = int(duration * FS)
    t = np.arange(m) / FS
    a = int(t0 * FS)
    x[a:a + m] = amplitude * tukey(m, 0.2) * np.cos(2 * np.pi * (f0 * t + 0.5 * (f1 - f0) / duration * t * t))
    return x


def pair(seed=0, seconds=32, delay=6, amplitude=0.6, in_b=True):
    """White noise in A and B and a chirp at 12-13 s in A and, `delay` samples
    later, in B (or in A only)."""
    rng = np.random.default_rng(seed)
    n = int(seconds * FS)
    s = chirp(n, 12.0, 1.0, 60.0, 250.0, amplitude)
    return rng.standard_normal(n) + s, rng.standard_normal(n) + (np.roll(s, delay) if in_b else 0.0)


# ------------------------------------------------------------ settings
def test_settings_order_the_segment_lengths_and_refuse_gaps():
    s = ps.PathSearchSettings(ms=(16, 64, 32))
    assert s.ms == (64, 32, 16)
    assert s.drop == pytest.approx(s.drop_penalties * s.penalty)
    with pytest.raises(ValueError):
        ps.PathSearchSettings(ms=(64, 16))
    with pytest.raises(ValueError):
        cp.CoherentPathSettings(denoise_network="incoherent")


def test_dj_level_is_ln_n_plus_the_offset():
    assert cp.dj_level(2.0 * 2 * 568.0, 2.0) == pytest.approx(math.log(2272.0) + 2.0, rel=1e-12)


def test_lag_grid_covers_the_light_travel_time():
    from wdf.analysis.detectors import light_travel_time
    lags = cp.lag_grid("H1", "L1", FS, 1)
    assert lags[0] == -lags[-1] and lags[-1] == math.ceil(light_travel_time("H1", "L1") * FS)
    assert np.all(np.diff(lags) == 1)
    assert cp.lag_grid("H1", "L1", FS, 4)[-1] % 4 == 0


def test_group_keeps_one_candidate_per_region():
    T = pd.DataFrame(dict(start=[1.0, 1.01, 1.0, 5.0], end=[1.5, 1.52, 1.5, 5.2], f_lo=[64.0, 96.0, 300.0, 64.0],
                          f_hi=[128.0, 160.0, 400.0, 128.0], rho_c=[5.0, 7.0, 6.0, 4.0]))
    g = cp.group_candidates(T, tol_s=0.02)
    assert list(g.rho_c) == [7.0, 6.0, 4.0]                 # 5.0 overlaps 7.0 in time and band


# ------------------------------------------------------------ maps
def test_maps_are_the_local_cosine_over_the_row_sigma():
    """stream_maps against wdflow's local_cosine, scipy's Hilbert transform and
    the median of both quadratures over the unmasked columns."""
    kernels()
    from scipy.signal import hilbert
    from wdf.analysis.local_cosine import local_cosine
    rng = np.random.default_rng(1)
    n = 16 * 1024
    x = rng.standard_normal(n)
    bad = np.zeros(n, bool)
    bad[3000:3100] = True
    s = ps.PathSearchSettings(ms=(64, 32), norm_s=1.0, norm_tiles=64, norm_pool=True)
    maps, div = ps.stream_maps(x, FS, 32.0, s, bad=bad)
    xq = np.imag(hilbert(x))
    for M in (64, 32):
        nc = n // M
        C, Cq = local_cosine(x, M).reshape(M, nc), local_cosine(xq, M).reshape(M, nc)
        good = ~bad.reshape(nc, M).any(1)
        per = max(64, round(1.0 * FS / M))
        k = max(1, nc // per)
        edges = np.linspace(0, nc, k + 1).astype(int)
        sig = np.stack([np.median(np.hstack([np.abs(C[:, a:b][:, good[a:b]]), np.abs(Cq[:, a:b][:, good[a:b]])]), 1)
                        for a, b in zip(edges[:-1], edges[1:])], 1) / 0.6745
        ctr = 0.5 * (edges[:-1] + edges[1:])
        col = np.arange(nc) + 0.5
        i0 = np.clip(np.searchsorted(ctr, col) - 1, 0, k - 2)
        w = np.clip((col - ctr[i0]) / (ctr[i0 + 1] - ctr[i0]), 0, 1)
        d = sig[:, i0] * (1 - w) + sig[:, i0 + 1] * w
        z, zq, ok = maps[M]
        np.testing.assert_allclose(z, C / d, rtol=1e-9, atol=1e-12)
        np.testing.assert_allclose(zq, Cq / d, rtol=1e-9, atol=1e-12)
        f = np.arange(M) * FS / 2 / M
        assert np.array_equal(ok, (f + FS / 2 / M > 32.0) & (f < s.f_max))
        # a delayed copy on the same scale
        mz, _ = ps.stream_maps(np.roll(x, -7), FS, 32.0, s, divisors=div)
        np.testing.assert_allclose(mz[M][0], local_cosine(np.roll(x, -7), M).reshape(M, nc) / d, rtol=1e-9, atol=1e-12)


def test_two_row_energy_is_gamma2_in_white_noise():
    kernels()
    rng = np.random.default_rng(2)
    maps, _ = ps.stream_maps(rng.standard_normal(64 * 1024), FS, 32.0, ps.PathSearchSettings(ms=(64,)))
    z, zq, ok = maps[64]
    v = ps.pair_energy(z, zq, 0.622)[ok][:-1]
    assert v.mean() == pytest.approx(2.0, rel=0.03)         # Gamma(2): mean 2, variance 2
    assert v.var() == pytest.approx(2.0, rel=0.08)


# ------------------------------------------------------------ threshold, lattice
def test_threshold_keeps_the_connected_sets_that_hold_a_seed():
    kernels()
    lat = ps.lattice(1024, (64, 32))
    nrow, ncol, off, _ = lat.Layout()
    V = np.zeros(int(lat.GetSize()))
    A = V[off[0]: off[0] + ncol[0] * nrow[0]].reshape(ncol[0], nrow[0])    # M = 64: 16 columns x 64 rows
    A[5, 10], A[6, 11], A[7, 11] = 9.0, 3.5, 3.0            # a seed and two cells above lo, joined diagonally
    A[10, 30], A[10, 31] = 4.0, 4.5                         # above lo, no seed
    B = V[off[1]: off[1] + ncol[1] * nrow[1]].reshape(ncol[1], nrow[1])
    B[0, 0] = 2.9                                           # below lo
    kept = cp.threshold_keep(V, lat, 3.0, 8.0)
    K = kept[off[0]: off[0] + ncol[0] * nrow[0]].reshape(ncol[0], nrow[0])
    assert K[5, 10] and K[6, 11] and K[7, 11]
    assert not K[10, 30] and not K[10, 31]
    assert kept.sum() == 3


def test_boxes_cover_the_kept_sets_in_every_m():
    kernels()
    lat = ps.lattice(1024, (64, 32))
    nrow, ncol, off, _ = lat.Layout()
    V = np.zeros(int(lat.GetSize()))
    A = V[off[0]: off[0] + ncol[0] * nrow[0]].reshape(ncol[0], nrow[0])    # M = 64: 16 columns of 32 ms, rows of 16 Hz
    A[5, 10], A[6, 11], A[7, 12] = 9.0, 3.5, 3.0            # a kept set: columns 5-7, rows 10-12
    A[10, 30] = 4.0                                         # above lo, no seed: no box
    box = cp.threshold_boxes(V, lat, 3.0, 8.0, FS)
    K64 = box[off[0]: off[0] + ncol[0] * nrow[0]].reshape(ncol[0], nrow[0])
    want = np.zeros_like(K64)
    want[5:8, 10:13] = True                                 # the whole box, not only the three cells
    assert np.array_equal(K64, want)
    K32 = box[off[1]: off[1] + ncol[1] * nrow[1]].reshape(ncol[1], nrow[1])
    want = np.zeros_like(K32)
    want[10:16, 5:7] = True                                 # M = 32: the tiles that overlap 320-512 samples, 160-208 Hz
    assert np.array_equal(K32, want)
    assert cp.threshold_keep(V, lat, 3.0, 8.0).sum() == 3


def test_sum_lattice_is_the_coherent_sum_at_the_phase():
    kernels()
    rng = np.random.default_rng(3)
    lat = ps.lattice(2048, (64, 32))
    nrow, ncol, off, voff = lat.Layout()
    zA, zqA, zB, zqB = (rng.standard_normal(int(lat.GetSize())).astype(np.float32) for _ in range(4))
    valid = np.zeros(int(lat.GetRowCount()), bool)
    valid[voff[0] + 4: voff[0] + 40] = True
    valid[voff[1] + 2: voff[1] + 20] = True
    sh = np.array([3, 6])
    th = 2 * np.pi * 3 / 8
    c, s = np.float32(np.cos(th)), np.float32(np.sin(th))
    for pair_rows, rho in ((False, 0.0), (True, 0.622)):
        Z, V = cp.sum_lattice(zA, zqA, zB, zqB, valid, lat, sh, c, s, pair_rows, rho)
        for k, (o, M, nc) in enumerate(zip(off, nrow, ncol)):
            blk = slice(o, o + nc * M)
            a, aq = zA[blk].reshape(nc, M).T, zqA[blk].reshape(nc, M).T        # (rows, columns)
            b = np.roll(zB[blk].reshape(nc, M), -sh[k], axis=0).T
            bq = np.roll(zqB[blk].reshape(nc, M), -sh[k], axis=0).T
            z = (a + np.cos(th) * b - np.sin(th) * bq) / np.sqrt(2)
            zq = (aq + np.cos(th) * bq + np.sin(th) * b) / np.sqrt(2)
            want = ps.pair_energy(z, zq, rho) if pair_rows else 0.5 * (z * z + zq * zq)
            rows = valid[voff[k]: voff[k] + M]
            got = V[blk].reshape(nc, M).T
            np.testing.assert_allclose(got[rows], want[rows], rtol=2e-5, atol=2e-5)
            assert not got[~rows].any()


def test_significance_is_the_gamma_tail_with_the_paths_paid():
    kernels()
    from scipy.special import gammaincc, gammaln
    L, S, j = np.array([1, 5, 12]), np.array([9.0, 30.0, 70.0]), np.array([0, 1, 3])
    trials = ((L - 1 - j) * np.log(3) + j * np.log(5) + gammaln(L) - gammaln(j + 1) - gammaln(L - j)
              + np.log(L * (L + 1.0)) + (j + 2) * np.log(2))
    want = -np.log(gammaincc(2 * L, S)) - trials
    np.testing.assert_allclose(ps.significance(L, S, j, dof=2, steps=3), want, rtol=1e-9)


def test_path_search_follows_a_track_through_noise():
    kernels()
    rng = np.random.default_rng(4)
    s = ps.PathSearchSettings(ms=(64, 32, 16), pair_rows=False, f_min=0.0, f_max=FS / 2, whole_rows=False)
    lat = ps.lattice(16 * 1024, s.ms)
    nrow, ncol, off, voff = lat.Layout()
    V = rng.exponential(size=int(lat.GetSize())).astype(np.float32)
    Z = np.sqrt(2 * V).astype(np.float32)
    k = 0                                                   # M = 64: a rising track of 12 tiles
    A = V[off[k]: off[k] + ncol[k] * nrow[k]].reshape(ncol[k], nrow[k])
    track = [(100 + i, 10 + i // 2) for i in range(12)]
    for c, r in track:
        A[c, r] = 12.0
    valid = np.ones(int(lat.GetRowCount()), bool)
    ev, tl = ps.search_paths(Z, V, valid, lat, FS, s)
    top = ev.sort_values("stat", ascending=False).iloc[0]
    assert top.start == pytest.approx(100 * 64 / FS) and top.end == pytest.approx(112 * 64 / FS)
    on = tl[(tl.event == top.event) & tl.on_path]
    assert set(zip(on.col, on.row)) == set(track) and (on.M == 64).all()
    assert top.direction == 1 and top.stat > 10
    want = ps.significance([12], [12.0 * 12], [0], 1, s.rmax + 1)[0]
    assert top.lam == pytest.approx(want, rel=1e-9)


def test_a_masked_tile_is_out_of_every_path():
    kernels()
    s = ps.PathSearchSettings(ms=(64,), pair_rows=False, f_min=0.0, f_max=FS / 2, whole_rows=False)
    lat = ps.lattice(64 * 64, s.ms)
    V = np.zeros(int(lat.GetSize()), np.float32)
    A = V.reshape(64, 64)
    A[10:20, 5] = 12.0
    A[15, :] = -np.inf                                      # column 15 masked
    ev, tl = ps.search_paths(np.sqrt(2 * np.clip(V, 0, None)).astype(np.float32), V, np.ones(64, bool), lat, FS, s)
    assert len(ev) == 2
    assert not (tl.col == 15).any()


# ------------------------------------------------------------ the pair
def _search(xa, xb, lags=range(2, 9), **kw):
    return cp.search_pair(xa, xb, FS, ("H1", "L1"), lags=list(lags), f_low=20.0, **kw)


def test_a_coherent_chirp_is_found_at_its_delay_with_high_correlation():
    kernels()
    xa, xb = pair()
    r = _search(xa, xb)
    assert r.n_grid == len(cp.lag_grid("H1", "L1", FS, 1)) * 8
    top = cp.group_candidates(r.candidates).iloc[0]
    assert 11.9 < top.start < 12.3 and 12.7 < top.end < 13.1
    assert abs(top.lag - 6) <= 1
    assert top.rho_c > 10 and top.cc > 0.75 and top.overlap > 0.8
    assert top.stat_net >= 4.0 and top.rho_c_kept > 0.9 * top.rho_c
    assert top.rho_c == pytest.approx(math.sqrt(top.X * top.cc), rel=1e-12)
    assert top.cc == pytest.approx(2 * top.X / (top.E_A + top.E_B), rel=1e-12)
    assert top.X == pytest.approx(0.5 * math.hypot(top.Pa, top.Pb), rel=1e-12)
    assert top.stat_net == pytest.approx(math.sqrt(2 * (0.5 * top.stat ** 2 - math.log(r.n_grid))), rel=1e-9)
    t = r.tiles[r.tiles.candidate == top.candidate]
    assert len(t) and t.on_path.any()
    assert set(r.seconds) == {0} and r.seconds[0] == pytest.approx(32.0)


def test_a_transient_in_one_detector_has_a_low_correlation():
    kernels()
    xa, xb = pair(in_b=False, amplitude=1.2)
    T = _search(xa, xb, settings=cp.CoherentPathSettings(keep=0.0)).candidates
    near = T[(T.end > 12.0) & (T.start < 13.0)]
    path = near.loc[near.E_A.idxmax()]                      # the path that holds the transient
    assert path.E_A > 5 * path.E_B
    assert path.cc < 0.3 and path.overlap < 0.5


def test_the_threshold_rules():
    kernels()
    xa, xb = pair(seed=5)
    rules = {rule: _search(xa, xb, lags=[6], settings=cp.CoherentPathSettings(denoise=True, denoise_network=rule)).candidates
             for rule in cp.NETWORK_RULES}
    off = _search(xa, xb, lags=[6], settings=cp.CoherentPathSettings(denoise=False)).candidates
    for T in list(rules.values()) + [off]:
        assert ((T.end > 12.0) & (T.start < 13.0)).any()
    np.testing.assert_allclose(off.rho_c_kept, off.rho_c, rtol=1e-12)   # no threshold: every cell kept


def test_a_slide_by_whole_columns_moves_b():
    kernels()
    xa, xb = pair(seed=6)
    shift = 4 * 1024
    r = _search(xa, np.roll(xb, shift), shifts=(0, shift))
    T = r.candidates
    top = cp.group_candidates(T[T["shift"] == shift]).iloc[0]
    assert abs(top.lag - 6) <= 1 and 11.9 < top.start < 12.3
    z = T[(T["shift"] == 0) & (T.end > 12.0) & (T.start < 13.0)]
    assert z.empty or z.rho_c.max() < top.rho_c / 2
    with pytest.raises(ValueError):
        _search(xa, xb, shifts=(100,))


def test_masked_samples_are_out_of_every_path():
    kernels()
    xa, xb = pair(seed=7)
    bad = np.zeros(xa.size, bool)
    bad[int(11.5 * FS): int(13.5 * FS)] = True
    r = _search(xa, xb, bad_a=bad)
    T = r.candidates
    assert not ((T.end > 11.5) & (T.start < 13.5)).any()
    assert r.seconds[0] == pytest.approx(32.0 - 2.0)         # the four columns of 0.5 s the mask touches
