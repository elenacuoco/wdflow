"""The coherent path search on a pair of detectors: paths of tiles through the
coherent sum of their LocalCos maps, measured on both detectors.

Inputs: the whitened streams A and B of two detectors on the same span, the
sampling rate, and per sample the masked samples of each (flagged, gated).

1. **Maps** (`wdf.analysis.path_search.stream_maps`). The maps of A, and the
   divisors of B, are computed once; the maps of B are computed at every
   delay d, from B read d samples later, with B's own divisors (a stream read
   at another delay has the same noise level). Only B moves.
2. **WDF threshold** (`threshold_keep`, with `denoise`). On the cell energy
   ``V = (z^2 + zq^2) / 2`` of each detector's maps (exponential of mean 1 in
   noise), every M alone, on its grid of time x rows with 8 neighbours: the
   connected sets of cells with ``V >= denoise_lo`` that hold a cell above the
   seed ``ln N + denoise_seed_offset`` (`dj_level`; ``ln N`` is the
   Donoho-Johnstone level ``|c| > sigma sqrt(2 ln N)`` on the energy,
   ``N = denoise_window_s x 2 x band``). A cell enters the sum when it is kept
   in either detector (``denoise_network = "either"``) or in both
   (``"both"``); the cells not kept are set to 0 in both maps. With
   ``"boxes"`` (`threshold_boxes`) every kept set of every M gives its box
   (first to last column, lowest to highest row) and every cell of any M
   whose tile overlaps a box of either detector enters the sum with its own
   coefficients.
3. **Coherent sum** (`sum_lattice`). For every delay (``|d|`` up to the light
   travel time of the pair, by `lag_step` samples), every slide of B by whole
   columns, and every phase theta of `phases` over 2 pi:
   ``z = (z_A + cos(theta) z_B - sin(theta) zq_B) / sqrt(2)``,
   ``zq = (zq_A + cos(theta) zq_B + sin(theta) z_B) / sqrt(2)``,
   on the rows searched by both, with the two-row tile energy of
   `path_search.pair_energy`. The columns holding a masked sample of either
   detector are out of every path.
4. **Paths** (`wdf.analysis.path_search.search_paths`) on that lattice.
5. **Measures.** Per path, on its cells (both rows of each tile and the
   neighbour tiles kept with it), with ``a = z_A + i zq_A`` and
   ``b = z_B + i zq_B`` of the maps before the threshold:
   ``E_A = sum |a|^2 / 2``, ``E_B = sum |b|^2 / 2``,
   ``Pa + i Pb = sum conj(a) b``, ``X = |Pa + i Pb| / 2`` (the coherent energy
   at the best phase), ``cc = 2 X / (E_A + E_B)`` (the network correlation:
   0 for a transient in one detector, 1 for the same signal in both),
   ``rho_c = sqrt(X cc)`` (the coherent ranking), ``phase = atan2(Pb, Pa)``,
   ``stat_net = sqrt(2 (Lambda - ln n_grid))`` (the path's significance on
   the sum with the grid of delays x phases paid), ``snr`` = sqrt of the sum's
   energy on the cells minus their number, and, with `overlap_p` > 0,
   ``overlap`` = the share of ``E_A + E_B`` in the cells where both
   ``|a|^2 / 2`` and ``|b|^2 / 2`` exceed ``-ln(overlap_p)``. The same
   ``E``, ``X``, ``cc`` and ``rho_c`` on the cells the threshold kept are the
   ``_kept`` columns.
6. **Kept**: ``stat_net >= stat_floor`` and ``rho_c >= keep``.

`group_candidates` reduces the candidates of the whole grid to one per region
of time (within `group_tol_s`) and band, the largest `rho_c` first.

`search_pair` runs it; the delays can be split among calls (`lags`), the grid
paid is always the whole one. The slides of B (`shifts`, samples, multiples of
the largest M) are chosen by the caller. Every default is in the table
``[coherent_paths]`` of wdf/config/defaults.toml; the maps and the paths take
``[path_search]``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from wdf.analysis import path_search as ps
from wdf.config.defaults import defaults

_D = defaults("coherent_paths")

#: The network rules of the threshold.
NETWORK_RULES = ("either", "both", "boxes")
#: Columns of the candidates table of `search_pair`.
CANDIDATE_COLUMNS = ("candidate", "shift", "lag", "theta_grid", "start", "end", "gps_start", "gps_end", "f_lo",
                     "f_hi", "stat", "stat_net", "snr", "n_cells", "E_A", "E_B", "Pa", "Pb", "phase", "X", "cc",
                     "rho_c", "overlap", "E_A_kept", "E_B_kept", "X_kept", "cc_kept", "rho_c_kept")


@dataclass
class CoherentPathSettings:
    """Every choice of the coherent search (table ``[coherent_paths]``).

    :param lag_step: samples between two delays of the grid.
    :param phases: phases of the grid over 2 pi.
    :param stat_floor: least ``stat_net`` of a candidate.
    :param keep: least ``rho_c`` of a candidate.
    :param overlap_p: noise probability of the level of a detector's excess
        in ``overlap``; 0: not computed (NaN).
    :param denoise: the WDF threshold of the maps before the sum.
    :param denoise_network: "either" (a cell kept in one detector enters the
        sum), "both" (kept in both) or "boxes" (a cell of any M inside the box
        of a set kept in one detector enters the sum, not thresholded).
    :param denoise_lo: low level of the hysteresis, cell energy.
    :param denoise_seed_offset: added to the Donoho-Johnstone level ln N.
    :param denoise_window_s: s, window of the N coefficients of the level.
    :param group_tol_s: s, two candidates closer than this in time and
        overlapping in band are one (`group_candidates`).
    """

    lag_step: int = _D["lag_step"]
    phases: int = _D["phases"]
    stat_floor: float = _D["stat_floor"]
    keep: float = _D["keep"]
    overlap_p: float = _D["overlap_p"]
    denoise: bool = _D["denoise"]
    denoise_network: str = _D["denoise_network"]
    denoise_lo: float = _D["denoise_lo"]
    denoise_seed_offset: float = _D["denoise_seed_offset"]
    denoise_window_s: float = _D["denoise_window_s"]
    group_tol_s: float = _D["group_tol_s"]

    def __post_init__(self):
        if self.denoise_network not in NETWORK_RULES:
            raise ValueError(f"denoise_network {self.denoise_network!r}: one of {NETWORK_RULES}")
        if int(self.lag_step) < 1 or int(self.phases) < 1:
            raise ValueError("lag_step and phases must be at least 1")
        if not 0.0 <= float(self.overlap_p) < 1.0:
            raise ValueError(f"overlap_p {self.overlap_p} must lie in [0, 1)")


@dataclass
class CoherentPathResult:
    """What `search_pair` returns.

    :param candidates: one row per kept path of every (shift, lag, phase),
        `CANDIDATE_COLUMNS`, before any grouping.
    :param tiles: the tiles of the kept paths, `path_search.TILE_COLUMNS`
        with ``candidate`` instead of ``event``.
    :param seconds: ``{shift: s}`` analysed: the columns of the largest M
        with no masked sample in A nor in B read at the shift.
    :param n_paths: paths found on the sum (``stat >= stat_min``) over the
        whole grid, before the floor and the ranking.
    :param n_grid: delays x phases of the whole grid, the trials paid by
        ``stat_net``.
    """

    candidates: pd.DataFrame
    tiles: pd.DataFrame
    seconds: dict = field(default_factory=dict)
    n_paths: int = 0
    n_grid: int = 0


def lag_grid(ifo_a, ifo_b, fs, lag_step):
    """The delays of the pair, samples: ``|d|`` up to the light travel time
    rounded up to a multiple of `lag_step`.

    :return: list of int.
    """
    from wdf.analysis.detectors import light_travel_time
    dmax = int(np.ceil(light_travel_time(ifo_a, ifo_b) * fs / lag_step)) * lag_step
    return [int(d) for d in range(-dmax, dmax + 1, lag_step)]


def dj_level(n_cells, offset):
    """The universal threshold ``|c| > sigma sqrt(2 ln N)`` of a window of N
    coefficients on the cell energy ``V = (z^2 + zq^2) / 2`` (exponential of
    mean 1: a noise cell exceeds ln N with chance 1 / N), plus `offset`."""
    return float(np.log(n_cells)) + offset


def _kept_sets(A, lo, seed):
    """The labels of the connected sets (8 neighbours) of the cells of one
    map with ``A >= lo``, and which labels hold a cell with ``A >= seed``."""
    from scipy import ndimage
    lab, n = ndimage.label(A >= lo, structure=np.ones((3, 3), bool))
    good = np.zeros(n + 1, bool)
    if n:
        good[np.unique(lab[A >= seed])] = True
        good[0] = False
    return lab, n, good


def threshold_keep(V, lat, lo, seed):
    """The WDF threshold with neighbours (hysteresis) of maps in the lattice
    layout: in every M, on its grid of time x rows with 8 neighbours, the
    connected sets of cells with ``V >= lo`` that hold a cell with
    ``V >= seed``.

    :param V: (K N,) cell energy, lattice layout.
    :param lat: py4tsa.tsa.PathLattice.
    :return: numpy.ndarray -- bool, the cells kept, same layout.
    """
    nrow, ncol, off, _ = lat.Layout()
    out = np.zeros(V.size, bool)
    for o, M, nc in zip(off, nrow, ncol):
        lab, n, good = _kept_sets(V[o: o + nc * M].reshape(nc, M), lo, seed)
        if n:
            out[o: o + nc * M] = good[lab].ravel()
    return out


def threshold_boxes(V, lat, lo, seed, fs):
    """The boxes of the sets `threshold_keep` keeps: every kept set of every M
    gives its box (first to last column in time, lowest to highest row in
    frequency); a cell of any M is in the mask when its tile overlaps a box.

    :param V: (K N,) cell energy, lattice layout.
    :param lat: py4tsa.tsa.PathLattice.
    :param fs: Hz.
    :return: numpy.ndarray -- bool, the cells inside a box, same layout.
    """
    from scipy import ndimage
    nrow, ncol, off, _ = lat.Layout()
    boxes = []                                            # (t0, t1) samples, (f0, f1) Hz
    for o, M, nc in zip(off, nrow, ncol):
        lab, n, good = _kept_sets(V[o: o + nc * M].reshape(nc, M), lo, seed)
        if not n:
            continue
        df = fs / 2.0 / M
        for j, sl in enumerate(ndimage.find_objects(lab), start=1):
            if sl is not None and good[j]:
                boxes.append((sl[0].start * M, sl[0].stop * M, sl[1].start * df, sl[1].stop * df))
    out = np.zeros(V.size, bool)
    for o, M, nc in zip(off, nrow, ncol):
        B = out[o: o + nc * M].reshape(nc, M)
        df = fs / 2.0 / M
        for t0, t1, f0, f1 in boxes:
            B[t0 // M: -(-t1 // M), int(f0 // df): int(-(-f1 // df))] = True
    return out


def roll_cols(x, sh, lat):
    """x in the lattice layout with the columns of every level k rolled by
    ``-sh[k]``: ``y[col] = x[(col + sh) % ncol]``."""
    nrow, ncol, off, _ = lat.Layout()
    y = np.empty_like(x)
    for k, (o, M, nc) in enumerate(zip(off, nrow, ncol)):
        a = slice(o, o + nc * M)
        y[a] = np.roll(x[a].reshape(nc, M), -int(sh[k]), axis=0).ravel()
    return y


def sum_lattice(zA, zqA, zB, zqB, valid, lat, sh, c, s, pair_rows, pair_rho):
    """The lattice (Z, V) of the coherent sum of two maps, on the rows
    searched (the others hold 0), float32 arithmetic:
    ``z = (zA + c zB - s zqB) / sqrt(2)``, ``zq = (zqA + c zqB + s zB) / sqrt(2)``,
    ``V = (z^2 + zq^2) / 2``, B read ``sh[k]`` columns later (circularly) at
    level k. With `pair_rows` a tile is two rows: Z the root of the summed
    ``z^2``, V the two-row energy with `pair_rho`
    (`path_search.pair_energy`, the sum's coefficients having the covariance
    of one stream's).

    :param zA: float32 flat map of A (`path_search.flat`).
    :param zqA: float32 flat quadrature map of A.
    :param zB: float32 flat map of B, in B's own columns.
    :param zqB: float32 flat quadrature map of B.
    :param valid: bool, the rows searched.
    :param lat: py4tsa.tsa.PathLattice.
    :param sh: per level, the columns B is read later.
    :param c: numpy.float32, cos of the phase.
    :param s: numpy.float32, sin of the phase.
    :param pair_rows: a tile is two rows.
    :param pair_rho: the correlation of the two-row energy.
    :return: (Z, V) -- float32 (K N,).
    """
    nrow, ncol, off, voff = lat.Layout()
    Z, V = np.zeros(zA.size, np.float32), np.zeros(zA.size, np.float32)
    r2 = np.float32(1.0 / math.sqrt(2.0))
    half, one = np.float32(0.5), np.float32(1.0)
    rho = np.float32(pair_rho)
    inv = one / (one - rho * rho)
    for k, (o, M, nc) in enumerate(zip(off, nrow, ncol)):
        rows = valid[voff[k]: voff[k] + M]
        if not rows.any():
            continue
        used = np.flatnonzero(rows)
        r0, r1 = used[0], used[-1] + 1                    # the rows written
        rb = r1 + 1 if pair_rows else r1                  # the rows read: a two-row tile reads the row above
        a_ = slice(o, o + nc * M)
        hA, hqA = zA[a_].reshape(nc, M)[:, r0:rb], zqA[a_].reshape(nc, M)[:, r0:rb]
        lB = np.roll(zB[a_].reshape(nc, M)[:, r0:rb], -int(sh[k]), axis=0)
        lqB = np.roll(zqB[a_].reshape(nc, M)[:, r0:rb], -int(sh[k]), axis=0)
        a = (hA + c * lB - s * lqB) * r2
        b = (hqA + c * lqB + s * lB) * r2
        v = half * (a * a + b * b)
        if pair_rows:
            v = (v[:, :-1] + v[:, 1:] - rho * (b[:, :-1] * a[:, 1:] - a[:, :-1] * b[:, 1:])) * inv
            a = np.sqrt(a[:, :-1] * a[:, :-1] + a[:, 1:] * a[:, 1:])
        Zk, Vk = Z[a_].reshape(nc, M)[:, r0:r1], V[a_].reshape(nc, M)[:, r0:r1]
        Vk[...] = v
        Zk[...] = a
        off_rows = ~rows[r0:r1]                           # rows not searched inside the span: 0
        if off_rows.any():
            Vk[:, off_rows] = 0.0
            Zk[:, off_rows] = 0.0
    return Z, V


def _columns_bad(bad, lat):
    """Per level, the columns holding a masked sample."""
    nrow, ncol, _, _ = lat.Layout()
    return [bad[: nc * int(M)].reshape(nc, int(M)).any(1) for M, nc in zip(nrow, ncol)]


def _cells(tiles, pair_rows):
    """One row per coefficient of the tiles (event, M, row, col), each once;
    with `pair_rows` a tile is its row and the one above."""
    ev, M = tiles.event.to_numpy(np.int64), tiles.M.to_numpy(np.int64)
    r0, col = tiles.row.to_numpy(np.int64), tiles.col.to_numpy(np.int64)
    out = [np.stack([ev, M, r0 + q, col], 1) for q in range(2 if pair_rows else 1)]
    C = np.unique(np.concatenate(out), axis=0)
    return C[C[:, 2] < C[:, 1]]


def _measure(ev, tl, lat, sh, maps, kept, c, s, tau, pair_rows):
    """On the cells of the paths ev: E_A, E_B, Pa, Pb, the sum's energy, the
    number of cells, the overlap energy and the same four on the kept cells.
    -> (10, len(ev))."""
    nrow, ncol, off, _ = lat.Layout()
    zA, zqA, zB, zqB = maps
    C = _cells(tl[tl.event.isin(ev.event)], pair_rows)
    ne = int(ev["event"].max()) + 1
    kk = np.searchsorted(-nrow, -C[:, 1])                 # level of each cell
    e, r, col = C[:, 0], C[:, 2], C[:, 3]
    i = off[kk] + col * nrow[kk] + r
    il = off[kk] + ((col + sh[kk]) % ncol[kk]) * nrow[kk] + r
    h, hq = zA[i].astype(float), zqA[i].astype(float)
    l0, lq0 = zB[il].astype(float), zqB[il].astype(float)
    zs = (h + c * l0 - s * lq0) * (1.0 / math.sqrt(2.0))
    eA, eB = 0.5 * (h * h + hq * hq), 0.5 * (l0 * l0 + lq0 * lq0)
    both = (eA > tau) & (eB > tau) if tau is not None else np.zeros(h.size, bool)
    kp = kept[i]
    hk, hqk, lk, lqk = h * kp, hq * kp, l0 * kp, lq0 * kp
    vals = [eA, eB, h * l0 + hq * lq0, h * lq0 - hq * l0, zs * zs, np.ones_like(h), (eA + eB) * both,
            0.5 * (hk * hk + hqk * hqk), 0.5 * (lk * lk + lqk * lqk), hk * lk + hqk * lqk, hk * lqk - hqk * lk]
    acc = np.stack([np.bincount(e, v, ne) for v in vals])
    return acc[:, ev["event"].to_numpy()]


def search_pair(xa, xb, fs, ifos=("H1", "L1"), bad_a=None, bad_b=None, f_low=None, lags=None, shifts=(0,),
                t0=0.0, settings=None, path_settings=None):
    """The candidates of the coherent sum of a pair of whitened streams.

    :param xa: stream of detector A (the reference), whitened.
    :param xb: stream of detector B (read at the delay and the slide), same
        span and length as xa.
    :param fs: Hz, sampling rate.
    :param ifos: (A, B) detector names, for the light travel time.
    :param bad_a: masked samples of A (bool per sample), None for none.
    :param bad_b: masked samples of B.
    :param f_low: Hz, lower edge of the streams' band; the searched band starts
        at the larger of it and `path_settings.f_min`.
    :param lags: the delays searched, samples (a part of `lag_grid`); None for
        the whole grid. The grid paid by ``stat_net`` is always the whole one.
    :param shifts: slides of B, samples, multiples of the largest M (whole
        columns of every map); 0 is the zero lag.
    :param t0: GPS of the first sample (``gps_start``, ``gps_end``).
    :param settings: CoherentPathSettings.
    :param path_settings: path_search.PathSearchSettings.
    :return: CoherentPathResult
    """
    cs = CoherentPathSettings() if settings is None else settings
    S = ps.PathSearchSettings() if path_settings is None else path_settings
    ms = S.ms
    n = np.asarray(xa).size // ms[0] * ms[0]
    if np.asarray(xb).size < n:
        raise ValueError("xa and xb must cover the same span")
    xa, xb = np.asarray(xa, float)[:n], np.asarray(xb, float)[:n]
    bad_a = np.zeros(n, bool) if bad_a is None else np.asarray(bad_a, bool)[:n]
    bad_b = np.zeros(n, bool) if bad_b is None else np.asarray(bad_b, bool)[:n]
    shifts = [int(v) for v in shifts]
    if any(v % ms[0] for v in shifts):
        raise ValueError(f"shifts {shifts} must be multiples of the largest M, {ms[0]}")
    grid = lag_grid(ifos[0], ifos[1], fs, int(cs.lag_step))
    lags = grid if lags is None else [int(d) for d in lags]
    n_grid = len(grid) * int(cs.phases)
    fa = max(float(S.f_min), float(f_low)) if f_low is not None else float(S.f_min)
    lat = ps.lattice(n, ms)
    nrow, ncol, off, voff = lat.Layout()
    thetas = 2 * np.pi * np.arange(int(cs.phases)) / int(cs.phases)
    tau = -np.log(cs.overlap_p) if cs.overlap_p > 0 else None
    floor = 0.5 * float(cs.stat_floor) ** 2
    seed = dj_level(float(cs.denoise_window_s) * 2.0 * (float(S.f_max) - fa), float(cs.denoise_seed_offset))

    def energy(z, zq):
        return 0.5 * (z.astype(float) ** 2 + zq.astype(float) ** 2)

    mA, _ = ps.stream_maps(xa, fs, fa, S, bad=bad_a)
    zA, zqA, okA = ps.flat(mA, ms)
    del mA
    _, divB = ps.stream_maps(xb, fs, fa, S, bad=bad_b)

    def keep_mask(z, zq):                                 # the cells a detector keeps
        if cs.denoise_network == "boxes":
            return threshold_boxes(energy(z, zq), lat, cs.denoise_lo, seed, fs)
        return threshold_keep(energy(z, zq), lat, cs.denoise_lo, seed)

    keepA = keep_mask(zA, zqA) if cs.denoise else None
    colA = _columns_bad(bad_a, lat)
    colB0 = _columns_bad(bad_b, lat)
    k0 = int(np.argmax(nrow))
    sh_of = {v: np.array([(v // int(M)) % int(nc) for M, nc in zip(nrow, ncol)], np.int64) for v in shifts}
    seconds = {v: float((~(colA[k0] | np.roll(colB0[k0], -int(sh_of[v][k0])))).sum()) * int(nrow[k0]) / fs
               for v in shifts}

    rows, tiles, n_paths, cand = [], [], 0, 0
    for lag in lags:
        mB, _ = ps.stream_maps(np.roll(xb, -lag), fs, fa, S, divisors=divB)
        zB, zqB, okB = ps.flat(mB, ms)
        del mB
        keepB = keep_mask(zB, zqB) if cs.denoise else None
        valid = np.concatenate([ps.valid_rows(okA[int(M)] & okB[int(M)], int(M), fs, fa, S) for M in nrow])
        colB = _columns_bad(np.roll(bad_b, -lag), lat)
        for v_ in shifts:
            sh = sh_of[v_]
            if cs.denoise:                                # a cell enters the sum if kept in one (both) detector
                kBs = roll_cols(keepB, sh, lat)           # B's cells in A's columns
                kept = (keepA & kBs) if cs.denoise_network == "both" else (keepA | kBs)
                keptB = roll_cols(kept, -sh, lat)         # back to B's columns
                sA, sqA = np.where(kept, zA, 0).astype(np.float32), np.where(kept, zqA, 0).astype(np.float32)
                sB, sqB = np.where(keptB, zB, 0).astype(np.float32), np.where(keptB, zqB, 0).astype(np.float32)
            else:
                kept = np.ones(zA.size, bool)
                sA, sqA, sB, sqB = zA, zqA, zB, zqB
            bad_cols = [colA[k] | np.roll(colB[k], -int(sh[k])) for k in range(len(nrow))]
            for th in thetas:
                c, s = np.float32(np.cos(th)), np.float32(np.sin(th))
                Z, V = sum_lattice(sA, sqA, sB, sqB, valid, lat, sh, c, s, S.pair_rows, S.pair_rho)
                for k, (o, M, nc) in enumerate(zip(off, nrow, ncol)):   # masked columns: no path crosses them
                    if bad_cols[k].any():
                        V[o: o + nc * M].reshape(nc, M)[bad_cols[k]] = -np.inf
                        Z[o: o + nc * M].reshape(nc, M)[bad_cols[k]] = 0.0
                ev, tl = ps.search_paths(Z, V, valid, lat, fs, S)
                if not len(ev):
                    continue
                ev = ev[ev.stat >= S.stat_min]
                n_paths += len(ev)
                ev = ev[ev.lam - np.log(n_grid) >= floor]   # significant on the sum, the grid paid
                if not len(ev):
                    continue
                EA, EB, Pa, Pb, ES, NC, OV, EAk, EBk, Pak, Pbk = _measure(
                    ev, tl, lat, sh, (zA, zqA, zB, zqB), kept, c, s, tau, S.pair_rows)
                X = 0.5 * np.hypot(Pa, Pb)
                cc = 2 * X / np.maximum(EA + EB, 1e-12)
                sel = np.sqrt(X * cc) >= cs.keep
                if not sel.any():
                    continue
                g = ev[sel]
                ids = cand + np.arange(len(g))
                cand += len(g)
                Xk = 0.5 * np.hypot(Pak[sel], Pbk[sel])
                cck = 2 * Xk / np.maximum(EAk[sel] + EBk[sel], 1e-12)
                start, end = g["start"].to_numpy(float), g["end"].to_numpy(float)
                rows.append(pd.DataFrame(dict(
                    candidate=ids, shift=v_, lag=int(lag), theta_grid=float(th), start=start, end=end,
                    gps_start=t0 + start, gps_end=t0 + end, f_lo=g["f_lo"].to_numpy(float),
                    f_hi=g["f_hi"].to_numpy(float), stat=g["stat"].to_numpy(float),
                    stat_net=np.sqrt(2.0 * np.clip(g["lam"].to_numpy(float) - np.log(n_grid), 0.0, None)),
                    snr=np.sqrt(np.clip(ES[sel] - NC[sel], 0, None)), n_cells=NC[sel], E_A=EA[sel], E_B=EB[sel],
                    Pa=Pa[sel], Pb=Pb[sel], phase=np.arctan2(Pb[sel], Pa[sel]), X=X[sel], cc=cc[sel],
                    rho_c=np.sqrt(X[sel] * cc[sel]),
                    overlap=OV[sel] / np.maximum(EA[sel] + EB[sel], 1e-12) if tau is not None else np.nan,
                    E_A_kept=EAk[sel], E_B_kept=EBk[sel], X_kept=Xk, cc_kept=cck, rho_c_kept=np.sqrt(Xk * cck))))
                t = tl[tl.event.isin(g.event)]
                tiles.append(t.assign(event=t.event.map(dict(zip(g.event.to_numpy(), ids))))
                             .rename(columns={"event": "candidate"}))
    candidates = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=list(CANDIDATE_COLUMNS))
    tile_columns = ["candidate"] + list(ps.TILE_COLUMNS[1:])
    tiles = pd.concat(tiles, ignore_index=True) if tiles else pd.DataFrame(columns=tile_columns)
    return CoherentPathResult(candidates=candidates, tiles=tiles, seconds=seconds, n_paths=n_paths, n_grid=n_grid)


def group_candidates(T, by="rho_c", tol_s=None):
    """One candidate per region: greedy in decreasing `by`, a candidate that
    overlaps in time within `tol_s` and in band one already taken is dropped.

    :param T: candidates (`search_pair`), of one slide; with ``gps_start`` /
        ``gps_end`` the times are GPS (several pairs of streams).
    :param by: the ranking column.
    :param tol_s: s; `CoherentPathSettings.group_tol_s` when None.
    :return: pandas.DataFrame -- the rows kept, in decreasing `by`.
    """
    tol = float(_D["group_tol_s"] if tol_s is None else tol_s)
    T = T.sort_values(by, ascending=False)
    t = ("gps_start", "gps_end") if "gps_start" in T else ("start", "end")
    s, e, lo, hi = (T[c].to_numpy(float) for c in (*t, "f_lo", "f_hi"))
    K, keep, nk = np.empty((4, len(T))), np.zeros(len(T), bool), 0
    for i in range(len(T)):
        if nk and ((K[0, :nk] <= e[i] + tol) & (K[1, :nk] >= s[i] - tol) & (K[2, :nk] < hi[i])
                   & (K[3, :nk] > lo[i])).any():
            continue
        keep[i] = True
        K[:, nk] = s[i], e[i], lo[i], hi[i]
        nk += 1
    return T[keep]
