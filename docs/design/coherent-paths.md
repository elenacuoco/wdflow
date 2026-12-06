# Coherent path search on a pair of detectors

`wdf.analysis.coherent_paths` searches two whitened streams for paths of tiles
through the coherent sum of their LocalCos maps, and measures every path on
both detectors. `wdf.analysis.path_search` holds the maps and the path search
it runs on. Both need the compiled core, py4tsa >= 4.0.0 (the `pipeline`
extra): the transforms, the row sigma and the path kernels are p4TSA's.

It works on the dense whitened streams, not on WDF triggers: nothing here reads
the trigger files, the detector graph or the pixel graph.

## What it does

For two detectors A and B, streams of the same span at rate `fs`, and per
sample the masked samples of each (flagged, gated):

1. **Maps** (`path_search.stream_maps`). For every M of `ms`, the local cosine
   coefficients of the stream (`LocalCosineTransform.Forward`) and of its
   Hilbert transform (`LocalCosineTransform.Quadrature`), every row divided by
   its running sigma (`RowSigma`: median `|c|` / 0.6745 over chunks of at least
   `norm_s` s and `norm_tiles` columns, interpolated in time; with `norm_pool`
   both quadratures in one median). The columns holding a masked sample are
   out of the medians. The maps of A and the divisors of B are computed once;
   at every delay d the maps of B are those of B read d samples later, on B's
   own divisors.
2. **WDF threshold** (`threshold_keep`, with `denoise`; off by default: the sum of the maps as they are). On the cell energy
   `V = (z^2 + zq^2) / 2` of each detector (exponential of mean 1 in noise),
   every M alone, 8 neighbours on its time x rows grid: the connected sets of
   cells with `V >= denoise_lo` that hold a cell with
   `V >= ln N + denoise_seed_offset` (`dj_level`; `N = denoise_window_s x 2 x
   band`). With `denoise_network = "either"` a cell enters the sum when one
   detector keeps it, with `"both"` when both do; the other cells are 0 in
   both maps. With `"boxes"` (`threshold_boxes`) every kept set
   of every M gives its box, from its first to its last column and from its
   lowest to its highest row, and every cell of any M whose tile overlaps a
   box of either detector enters the sum with its own coefficients, not
   thresholded.
3. **Coherent sum** (`sum_lattice`). For every delay `|d|` up to the light
   travel time of the pair (`lag_grid`, by `lag_step` samples), every slide of
   B and every phase theta of `phases`:
   `z = (z_A + cos(theta) z_B - sin(theta) zq_B) / sqrt(2)`,
   `zq = (zq_A + cos(theta) zq_B + sin(theta) z_B) / sqrt(2)`. With
   `pair_rows` a tile is two adjacent rows and its energy is corrected for the
   correlation `pair_rho` of the quadratures (`path_search.pair_energy`,
   Gamma(2) in noise). The columns holding a masked sample of either detector
   are out of every path.
4. **Paths** (`path_search.search_paths`). Chains of tiles consecutive in time
   through all the M, by dynamic programming (`PathLattice`): each tile pays
   `penalty`, a change of M `switch_cost`, a path moves up to `rmax` rows per
   segment and is cut when it falls `drop_penalties` penalties below its
   running maximum. Its significance is the Gamma tail of its energy with the
   number of paths of its length paid (`path_search.significance`,
   `LogGammaQ`); the statistic is `stat = sqrt(2 Lambda)`. Up and down paths
   have the same prior. The paths are taken from the most significant down,
   each closing its tiles and the rows next to them to the others; tiles next
   to a path whose noise probability is below `p_neighbour` are kept with it.
5. **Measures**, per path on its cells, with `a = z_A + i zq_A` and
   `b = z_B + i zq_B` before the threshold: `E_A`, `E_B` (sum of `|a|^2 / 2`,
   `|b|^2 / 2`), `Pa + i Pb = sum conj(a) b`, `X = |Pa + i Pb| / 2`,
   `cc = 2 X / (E_A + E_B)`, `rho_c = sqrt(X cc)`, `phase = atan2(Pb, Pa)`,
   `stat_net = sqrt(2 (Lambda - ln n_grid))` with `n_grid` = delays x phases
   of the whole grid, `snr`, `n_cells`, `overlap` (share of `E_A + E_B` in the
   cells where both detectors exceed `-ln(overlap_p)`), and `E_A_kept`,
   `E_B_kept`, `X_kept`, `cc_kept`, `rho_c_kept` on the cells the threshold
   kept.
6. **Kept**: `stat_net >= stat_floor` and `rho_c >= keep`.

`group_candidates` keeps one candidate per region of time (within
`group_tol_s`) and band, the largest `rho_c` first.

## How to call it

```python
from wdf.analysis import coherent_paths as cp
from wdf.analysis import path_search as ps

result = cp.search_pair(
    xa, xb, fs,                    # whitened streams of A and B, same span
    ifos=("H1", "L1"),             # for the light travel time
    bad_a=mask_a, bad_b=mask_b,    # masked samples, bool per sample
    f_low=20.0,                    # the streams' lower band edge
    shifts=(0,),                   # slides of B, samples, multiples of the largest M
    t0=gps_of_first_sample,
    settings=cp.CoherentPathSettings(),
    path_settings=ps.PathSearchSettings(),
)
events = cp.group_candidates(result.candidates[result.candidates["shift"] == 0])
```

`result` is a `CoherentPathResult`: `candidates` (one row per kept path of
every shift, delay and phase, before grouping), `tiles` (the tiles of those
paths, by `candidate`), `seconds` (per shift, the time analysed: columns of the
largest M with no masked sample in A nor in B at the shift), `n_paths` and
`n_grid`.

`lags` takes a part of the delay grid, so that the delays can be split among
jobs; `stat_net` always pays the whole grid. The choice of the slides is the
caller's: `shifts` only moves B by whole columns, circularly.

## Parameters

Table `[coherent_paths]` (`CoherentPathSettings`): `lag_step`, `phases`,
`stat_floor`, `keep`, `overlap_p`, `denoise`, `denoise_network`, `denoise_lo`,
`denoise_seed_offset`, `denoise_window_s`, `group_tol_s`.

Table `[path_search]` (`PathSearchSettings`): `ms`, `f_min`, `f_max`,
`whole_rows`, `pair_rows`, `pair_rho`, `row_leak`, `leak_columns`, `penalty`,
`switch_cost`, `rmax`, `drop_penalties`, `stat_min`, `p_neighbour`, `norm_s`,
`norm_tiles`, `norm_pool`, `max_path_tiles`.

Their defaults, units and meanings are in the configuration reference.
