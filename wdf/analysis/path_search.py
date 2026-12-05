"""Paths of tiles through the LocalCos maps of several segment lengths, with
their analytic significance (track-before-detect). Blind: no seed, no
template.

**Maps** (`stream_maps`). For every M of `ms` (consecutive powers of two) the
whitened stream is transformed with the orthonormal local cosine of p4TSA
(``LocalCosineTransform.Forward``: tiles of M / fs s by fs / (2 M) Hz) and so
is its Hilbert transform (``LocalCosineTransform.Quadrature``). Every row is
divided by its own running sigma (``RowSigma``): median ``|c|`` / 0.6745 over
chunks of at least `norm_s` seconds and `norm_tiles` columns, interpolated in
time; with `norm_pool` the median takes the coefficients of the stream and of
its Hilbert transform together. The columns holding a masked sample are left
out of the medians, so the noise level is measured on the data analysed. The
divisors of a stream can be given back to put a delayed copy of it on the same
scale. The decision quantity of a tile is ``V = (z^2 + zq^2) / 2``,
independent of the carrier phase and exponential of mean 1 in Gaussian noise.

**Tiles** (`pair_energy`, `valid_rows`). With `pair_rows` a tile is two
adjacent rows of one segment, so that a track between two rows keeps its
energy; the quadrature of a row and the next row are correlated (`pair_rho`)
and the energy of the tile is the quadratic form that makes it Gamma(2) in
noise. Only the rows inside the band are searched (`whole_rows`: entirely
inside; `row_leak`: at most this share of the row's response outside it).

**Paths** (`search_paths`). The lattice of all the tiles of all the M (layout
of ``py4tsa.tsa.PathLattice``: tile (k, r, c) at ``off[k] + c nrow[k] + r``).
A path is a chain of tiles consecutive in time: each tile starts at the sample
where the previous one ends, whatever their M. For an "up" path (a "down" path
is its mirror; a horizontal path belongs to both) the next tile is in the same
row or up to `rmax` rows up (same M), the row of the same band or the one just
above it (M / 2), or one of the two rows of the same band or the one just
above (2 M). The dynamic programming (``PathLattice.Accumulate``)

    G(tile) = V - penalty + max(0, G(previous) [- switch_cost when M changes])

starts a path anywhere and keeps it while its tiles pay `penalty` each on
average; a previous tile is usable only while its path is at most
``drop_penalties x penalty`` below its running maximum, so that a path cannot
run on the credit of one loud tile. The ends are the tiles where G is the
running maximum of its path, from the largest G down (``PathLattice.Ends``,
``PathLattice.Trace``); an end whose trace-back meets a tile already used is a
branch of a better path and is dropped.

**Significance** (`significance`). For a path of L tiles, j changes of M and
summed energy S, S is Gamma(dof L, 1) in noise for one given path. Counting the
paths that end on a tile (rmax + 1 steps per tile, `PATH_SWITCH_OPTIONS` per
change of M, the places of the changes) with the priors 1 / (L (L + 1)) on the
length, 2^-(j + 1) on the changes and 1/2 on the direction,

    Lambda = -ln Q(dof L, S) - (L-1-j) ln(rmax+1) - j ln 5 - ln C(L-1, j)
             - ln(L (L+1)) - (j+1) ln 2 - ln 2

(``py4tsa.tsa.LogGammaQ``) bounds the chance that noise gives a path with
Lambda >= a ending on a given tile by exp(-a). The statistic is
``stat = sqrt(2 Lambda)``; the expected number of noise paths with stat >= s
is at most ``n_tiles exp(-s^2 / 2)`` (column ``nfa``). The up and down
directions have the same prior: the search does not prefer a rising
frequency.

**Selection.** The paths of the two directions are pooled and taken from the
most significant down; the tiles of a taken path, and one row above and below
them, are closed to the others (a path that meets them is cut to its best free
run and reconsidered), so two events never hold the same region. With
`p_neighbour` > 0 the tiles one row above or below a path tile (same segment,
same M) whose V has a noise probability below `p_neighbour` are kept with the
event.

Every default is in the table ``[path_search]`` of wdf/config/defaults.toml.
The compiled kernels are those of py4tsa >= 3.5.0 (`PathLattice`, `RowSigma`,
`LogGammaQ`, ``LocalCosineTransform.Quadrature``).
"""
from __future__ import annotations

import functools
import heapq
import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from wdf.config.constants import PATH_SWITCH_CODES, PATH_SWITCH_OPTIONS
from wdf.config.defaults import defaults

_D = defaults("path_search")
LN2 = math.log(2.0)

#: Columns of the events table of `search_paths`.
EVENT_COLUMNS = ("start", "end", "f_lo", "f_hi", "stat", "event", "lam", "nfa", "n_path", "n_switch",
                 "n_tiles", "s_path", "e", "enwdf", "direction", "m_max", "m_min")
#: Columns of the tiles table of `search_paths`.
TILE_COLUMNS = ("event", "index", "M", "row", "col", "t_lo", "t_hi", "f_lo", "f_hi", "e", "v", "on_path")


@dataclass
class PathSearchSettings:
    """Every choice of the maps and of the path search (table
    ``[path_search]``).

    :param ms: segment lengths M of the maps, samples, consecutive powers of 2.
    :param f_min: Hz, lower edge of the analysed band (the stream's own lower
        edge, when higher, wins).
    :param f_max: Hz, upper edge of the analysed band.
    :param whole_rows: only rows entirely inside the band are searched.
    :param pair_rows: a tile is two adjacent rows.
    :param pair_rho: correlation of the quadrature of a row with the next row,
        used in the energy of a two-row tile; 0 for the plain sum.
    :param row_leak: when > 0, only rows whose response outside the band is at
        most this share are searched.
    :param penalty: paid by every tile of a path.
    :param switch_cost: paid at every change of M.
    :param rmax: rows a path may move per segment.
    :param drop_penalties: a previous tile is usable while its path is at most
        this many penalties below its running maximum.
    :param stat_min: least statistic of a kept path.
    :param p_neighbour: noise probability below which a tile next to a path
        tile is kept with the event; 0 for none.
    :param norm_s: s, least length of a chunk of the row sigma.
    :param norm_tiles: least columns of a chunk of the row sigma.
    :param norm_pool: the row sigma takes both quadratures together.
    :param max_path_tiles: capacity of the trace-back, tiles.
    """

    ms: tuple = _D["ms"]
    f_min: float = _D["f_min"]
    f_max: float = _D["f_max"]
    whole_rows: bool = _D["whole_rows"]
    pair_rows: bool = _D["pair_rows"]
    pair_rho: float = _D["pair_rho"]
    row_leak: float = _D["row_leak"]
    penalty: float = _D["penalty"]
    switch_cost: float = _D["switch_cost"]
    rmax: int = _D["rmax"]
    drop_penalties: float = _D["drop_penalties"]
    stat_min: float = _D["stat_min"]
    p_neighbour: float = _D["p_neighbour"]
    norm_s: float = _D["norm_s"]
    norm_tiles: int = _D["norm_tiles"]
    norm_pool: bool = _D["norm_pool"]
    max_path_tiles: int = _D["max_path_tiles"]

    def __post_init__(self):
        self.ms = tuple(sorted((int(m) for m in self.ms), reverse=True))
        if any(a != 2 * b for a, b in zip(self.ms[:-1], self.ms[1:])):
            raise ValueError(f"ms {self.ms} must be consecutive powers of two")
        if not float(self.f_min) < float(self.f_max):
            raise ValueError(f"f_min {self.f_min} must be below f_max {self.f_max}")

    @property
    def drop(self):
        """The largest fall of a usable previous tile below its running
        maximum: ``drop_penalties x penalty``."""
        return float(self.drop_penalties) * float(self.penalty)


def _tsa():
    """py4tsa's tsa module, with the kernels of 3.5.0."""
    from py4tsa import tsa
    if not hasattr(tsa, "PathLattice"):
        raise ImportError("wdf.analysis.path_search needs py4tsa >= 3.5.0 (PathLattice, RowSigma, LogGammaQ)",
                          name="py4tsa")
    return tsa


def lattice(n, ms):
    """The lattice of the maps of `ms` on `n` samples.

    :param n: samples, a multiple of the largest M.
    :param ms: segment lengths, consecutive powers of two.
    :return: py4tsa.tsa.PathLattice -- ``Layout()`` gives (nrow, ncol, off,
        voff): M per level (decreasing), N / M, the first tile of every level,
        the first row of every level in a row mask.
    """
    return _tsa().PathLattice(int(n), [int(m) for m in ms])


def stream_maps(x, fs, f_lo, settings=None, bad=None, divisors=None):
    """The maps of one stream for every M: each row over its running sigma.

    :param x: whitened stream; it is cut to a multiple of the largest M.
    :param fs: Hz, sampling rate.
    :param f_lo: Hz, lower edge of the analysed band.
    :param settings: PathSearchSettings (defaults when None).
    :param bad: masked samples of x (bool per sample): their columns are out of
        the row medians. Ignored when `divisors` is given.
    :param divisors: ``{M: (div, divq, ok)}`` of an earlier call: the stream is
        put on that scale (a delayed copy of the same stream) instead of its
        own.
    :return: (maps, divisors) -- maps ``{M: (z, zq, ok)}``, z (M, n) the rows of
        the stream, zq those of its Hilbert transform, ok the rows with a
        positive sigma that touch the band; divisors as above.
    """
    tsa = _tsa()
    s = PathSearchSettings() if settings is None else settings
    n_all = np.asarray(x).size // s.ms[0] * s.ms[0]
    x = np.ascontiguousarray(np.asarray(x, dtype=float)[:n_all])
    maps, new = {}, {}
    for M in s.ms:
        n = n_all // M
        T = tsa.LocalCosineTransform(n_all, M)
        C = T.Forward(x).reshape(M, n)
        Cq = T.Quadrature(x).reshape(M, n)
        if divisors is None:
            per = int(max(int(s.norm_tiles), round(float(s.norm_s) * fs / M)))
            good = None if bad is None else ~np.asarray(bad, bool)[:n_all].reshape(n, M).any(axis=1)
            if s.norm_pool:
                d, ok = tsa.RowSigma(C, per, Cq, good)
                dq = d
            else:
                d, ok = tsa.RowSigma(C, per, None, good)
                dq, okq = tsa.RowSigma(Cq, per, None, good)
                ok = ok & okq
            df = 0.5 * fs / M
            f_row = np.arange(M) * df
            ok = ok & (f_row + df > f_lo) & (f_row < float(s.f_max))
            new[M] = (d, dq, ok)
        else:
            d, dq, ok = divisors[M]
        maps[M] = (C / d, Cq / dq, ok)
    return maps, (new if divisors is None else divisors)


def flat(maps, ms):
    """The maps in the lattice layout (time-major, the rows of a segment
    together), float32.

    :return: (z, zq, ok) -- flat z and zq, and ``{M: ok}``.
    """
    ms = sorted((int(m) for m in ms), reverse=True)
    return (np.concatenate([maps[M][0].astype(np.float32).T.ravel() for M in ms]),
            np.concatenate([maps[M][1].astype(np.float32).T.ravel() for M in ms]),
            {M: maps[M][2] for M in ms})


def pair_energy(z, zq, rho):
    """Energy of the two-row tiles of one map (rows r and r + 1; the last row
    holds only itself), Gamma(2) in noise.

    In one segment ``corr(zq[r], z[r+1]) = +rho`` and
    ``corr(z[r], zq[r+1]) = -rho``; with x = (z[r], zq[r], z[r+1], zq[r+1])
    and C its covariance,
    ``x' C^-1 x / 2 = (V[r] + V[r+1] - rho (zq[r] z[r+1] - z[r] zq[r+1])) / (1 - rho^2)``.

    :param z: (M, n) rows over their sigma.
    :param zq: (M, n) the quadrature rows.
    :param rho: the correlation; 0 for the plain sum V[r] + V[r+1].
    :return: numpy.ndarray -- (M, n).
    """
    v = 0.5 * (z * z + zq * zq)
    out = v.copy()
    out[:-1] += v[1:]
    if rho:
        out[:-1] -= rho * (zq[:-1] * z[1:] - z[:-1] * zq[1:])
        out[:-1] /= 1.0 - rho * rho
    return out


@functools.lru_cache(maxsize=None)
def out_of_band(M, fs, f_lo, f_hi):
    """Per row of LocalCos<M>: the share of its response (``|FFT|^2`` of its
    basis function) outside [f_lo, f_hi] Hz.

    :return: numpy.ndarray -- (M,).
    """
    from wdf.analysis.local_cosine import inverse_local_cosine
    columns = _D["leak_columns"]
    n = columns * M
    f = np.fft.rfftfreq(n, 1.0 / fs)
    out = (f < f_lo) | (f > f_hi)
    share = np.empty(M)
    for r in range(M):
        c = np.zeros((M, columns))
        c[r, columns // 2] = 1.0
        P = np.abs(np.fft.rfft(inverse_local_cosine(c.reshape(-1), M))) ** 2
        share[r] = P[out].sum() / P.sum()
    return share


def valid_rows(ok, M, fs, f_lo, settings=None):
    """The rows of LocalCos<M> searched, from the rows `ok` of the maps.

    :param ok: (M,) rows usable in the maps.
    :param M: segment length.
    :param fs: Hz.
    :param f_lo: Hz, lower edge of the analysed band.
    :param settings: PathSearchSettings (`f_max`, `whole_rows`, `row_leak`,
        `pair_rows`).
    :return: numpy.ndarray -- (M,) bool; with `pair_rows`, a row is searched
        when it and the row above are.
    """
    s = PathSearchSettings() if settings is None else settings
    ok = np.array(ok, bool)
    if s.whole_rows:
        f_row = np.arange(M) * fs / 2 / M
        ok &= (f_row >= f_lo) & (f_row + fs / 2 / M <= float(s.f_max))
    if s.row_leak:
        ok &= out_of_band(int(M), float(fs), float(f_lo), float(s.f_max)) <= float(s.row_leak)
    if s.pair_rows:
        ok = ok & np.concatenate([ok[1:], [False]])
    return ok


def significance(L, S, j, dof=1, steps=2):
    """Lambda of paths of L tiles, energy S and j changes of M (module
    docstring).

    :param L: tiles per path.
    :param S: summed tile value per path.
    :param j: changes of M per path.
    :param dof: exponentials per tile (2 with `pair_rows`).
    :param steps: rows a path can come from in the same M (rmax + 1).
    :return: numpy.ndarray -- Lambda.
    """
    from scipy.special import gammaln
    L, j = np.asarray(L, np.int64), np.asarray(j, np.int64)
    trials = ((L - 1 - j) * math.log(steps) + j * math.log(PATH_SWITCH_OPTIONS) + gammaln(L) - gammaln(j + 1)
              - gammaln(L - j) + np.log(L * (L + 1.0)) + (j + 1) * LN2 + LN2)
    return -_tsa().LogGammaQ(dof * L, np.asarray(S, float)) - trials


def search_paths(Z, V, valid, lat, fs, settings=None):
    """The events and tiles of the paths of a lattice.

    :param Z: float32 (K N,) amplitude of every tile (with `pair_rows` the
        root of the summed squares of its two rows); a masked tile holds 0.
    :param V: float32 (K N,) value of every tile, exponential (Gamma(2) with
        `pair_rows`) in noise; a masked tile holds -inf.
    :param valid: bool (rows of all levels,) the rows searched (`valid_rows`
        of every M, concatenated).
    :param lat: py4tsa.tsa.PathLattice of the maps (`lattice`).
    :param fs: Hz.
    :param settings: PathSearchSettings.
    :return: (events, tiles) -- DataFrames of `EVENT_COLUMNS` and
        `TILE_COLUMNS` (tiles None when there is no event). Times in s from
        the first sample, frequencies in Hz; ``f_hi`` of an event is the top
        of its tiles (both rows of a two-row tile); a tile is listed by its
        lower row. ``e`` is ``Z^2``, ``v`` is V.
    """
    s = PathSearchSettings() if settings is None else settings
    nrow, ncol, off, voff = lat.Layout()
    ms = [int(m) for m in nrow]
    size = int(lat.GetSize())
    N = int(lat.GetLength())
    valid = np.ascontiguousarray(valid, dtype=bool)
    n_tiles = float(sum(valid[voff[k]: voff[k] + M].sum() * ncol[k] for k, M in enumerate(ms)))
    lam_min = 0.5 * float(s.stat_min) ** 2
    g_floor = max(lam_min - float(s.penalty), 0.0)
    rmax = int(s.rmax)
    cap = int(s.max_path_tiles)

    G, Gm = np.zeros(size, np.float32), np.zeros(size, np.float32)
    P, visited = np.zeros(size, np.int8), np.zeros(size, np.uint8)
    out_idx, out_start = np.empty(cap, np.int64), np.empty(cap // 2 + 2, np.int64)
    t_idx, t_code, p_len, p_sgn = [], [], [], []
    for sgn in (1, -1):
        lat.Accumulate(V, G, Gm, P, valid, sgn, float(s.penalty), float(s.switch_cost), s.drop, rmax)
        cand = lat.Ends(G, Gm, g_floor)
        cand = np.ascontiguousarray(cand[np.argsort(-G[cand], kind="stable")])
        visited[:] = 0
        npath = lat.Trace(cand, P, visited, sgn, out_idx, out_start)
        if not npath:
            continue
        idx = out_idx[: out_start[npath]][::-1].copy()              # time order inside every path
        t_idx.append(idx)
        t_code.append(P[idx].copy())
        p_len.append(np.diff(out_start[: npath + 1])[::-1])
        p_sgn.append(np.full(npath, sgn))
    if not t_idx:
        return pd.DataFrame(columns=list(EVENT_COLUMNS)), None
    idx, code = np.concatenate(t_idx), np.concatenate(t_code)
    plen, psgn = np.concatenate(p_len), np.concatenate(p_sgn)
    pstart = np.concatenate([[0], np.cumsum(plen)[:-1]])
    k = np.searchsorted(off, idx, "right") - 1
    r, c = (idx - off[k]) % nrow[k], (idx - off[k]) // nrow[k]
    v = V[idx].astype(float)
    sw = np.isin(code, PATH_SWITCH_CODES).astype(np.int64)         # a change of M
    dof = 2 if s.pair_rows else 1
    lam = significance(plen, np.add.reduceat(v, pstart), np.add.reduceat(sw, pstart), dof, rmax + 1)

    # from the most significant down; a taken path closes its tiles and one row above and below
    R, Cw = ms[0] // nrow[k], nrow[k] // ms[-1]       # tile size on the grid: rows of fs/(2 M_max), M_min samples
    r0, r1, c0, c1 = r * R, (r + 1) * R, c * Cw, (c + 1) * Cw
    occ = np.zeros((ms[0], N // ms[-1]), np.int8)     # 0 free, 1 next to a taken path, 2 kept tile
    v_nb = -math.log(s.p_neighbour) if s.p_neighbour and s.p_neighbour > 0 else np.inf
    heap = [(-float(lam[i]), int(i), int(pstart[i]), int(pstart[i] + plen[i])) for i in np.flatnonzero(lam >= lam_min)]
    heapq.heapify(heap)
    ev, tl = [], []
    while heap:
        neg, pid, a, b = heapq.heappop(heap)
        free = np.array([not occ[r0[i]:r1[i], c0[i]:c1[i]].any() for i in range(a, b)])
        if not free.all():                                # cut to the best free run and reconsider
            edges = np.flatnonzero(np.diff(np.concatenate([[0], free.astype(np.int8), [0]])))
            best = None
            for s0, s1 in zip(edges[::2] + a, edges[1::2] + a):
                lv = significance([s1 - s0], [v[s0:s1].sum()], [sw[s0 + 1:s1].sum()], dof, rmax + 1)[0]
                if lv >= lam_min and (best is None or lv > best[0]):
                    best = (lv, s0, s1)
            if best is not None:
                heapq.heappush(heap, (-float(best[0]), pid, int(best[1]), int(best[2])))
            continue
        e_id = len(ev)
        kk, rr, cc = k[a:b], r[a:b], c[a:b]
        keep_i, on = [idx[a:b]], [np.ones(b - a, bool)]
        for d in (-1, 1):                                 # neighbours: same M, same segment, one row
            rn = rr + d
            m = (rn >= 0) & (rn < nrow[kk])
            m[m] &= valid[voff[kk[m]] + rn[m]]
            i_n = off[kk[m]] + cc[m] * nrow[kk[m]] + rn[m]
            good = V[i_n] >= v_nb
            Rn, Cn = R[a:b][m][good], Cw[a:b][m][good]
            rg, cg, ig = rn[m][good], cc[m][good], i_n[good]
            sel = np.array([occ[rg[i] * Rn[i]:(rg[i] + 1) * Rn[i], cg[i] * Cn[i]:(cg[i] + 1) * Cn[i]].max() < 2
                            for i in range(rg.size)], bool)
            keep_i.append(ig[sel])
            on.append(np.zeros(int(sel.sum()), bool))
            for i in np.flatnonzero(sel):
                occ[rg[i] * Rn[i]:(rg[i] + 1) * Rn[i], cg[i] * Cn[i]:(cg[i] + 1) * Cn[i]] = 2
        for i in range(a, b):
            lo, hi = max(r0[i] - R[i], 0), min(r1[i] + R[i], occ.shape[0])
            np.maximum(occ[lo:hi, c0[i]:c1[i]], 1, out=occ[lo:hi, c0[i]:c1[i]])
            occ[r0[i]:r1[i], c0[i]:c1[i]] = 2
        ki, on = np.concatenate(keep_i), np.concatenate(on)
        k2 = np.searchsorted(off, ki, "right") - 1
        M2 = nrow[k2]
        r2, c2 = (ki - off[k2]) % nrow[k2], (ki - off[k2]) // nrow[k2]
        tl.append((np.full(ki.size, e_id, np.int64), ki, on))
        e_t = Z[ki].astype(float) ** 2
        lv = -neg
        ev.append(dict(start=(c2 * M2 / fs).min(), end=((c2 + 1) * M2 / fs).max(), f_lo=(r2 * fs / 2 / M2).min(),
                       f_hi=(np.minimum(r2 + 1 + int(bool(s.pair_rows)), M2) * fs / 2 / M2).max(),
                       stat=math.sqrt(2.0 * lv), event=e_id, lam=lv, nfa=n_tiles * math.exp(-lv), n_path=b - a,
                       n_switch=int(sw[a + 1:b].sum()), n_tiles=int(ki.size), s_path=float(v[a:b].sum()),
                       e=float(e_t.sum()), enwdf=math.sqrt(float(e_t.sum())), direction=int(psgn[pid]),
                       m_max=int(M2.max()), m_min=int(M2.min())))
    if not ev:
        return pd.DataFrame(columns=list(EVENT_COLUMNS)), None
    eid, ki, on = (np.concatenate(a) for a in zip(*tl))     # the tiles table, built once
    k2 = np.searchsorted(off, ki, "right") - 1
    M2 = nrow[k2]
    r2, c2 = (ki - off[k2]) % nrow[k2], (ki - off[k2]) // nrow[k2]
    T = pd.DataFrame(dict(event=eid, index=ki, M=M2, row=r2, col=c2, t_lo=c2 * M2 / fs, t_hi=(c2 + 1) * M2 / fs,
                          f_lo=r2 * fs / 2 / M2, f_hi=(r2 + 1) * fs / 2 / M2, e=Z[ki].astype(float) ** 2,
                          v=V[ki].astype(float), on_path=on))
    return pd.DataFrame(ev), T
