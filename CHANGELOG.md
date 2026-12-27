# Changelog

Versions follow [semantic versioning](https://semver.org).

## 1.7.0 --- 2026-12-27

### Added

- The `ChirpCos<M>U<r>`, `ChirpCos<M>D<r>` and `Meyer<K>` bases of p4TSA in `Bases` and in the analysis (`wdf.analysis.wavelets`, `wdf.analysis.reconstruction.basis_transform`).
- `UniversalFactor`, `TieBreak` and `ClockTolerance`: the settings of p4TSA's search of the same names; `StatisticDivisor`, for `wdf.processes.wdf.reconstruct_search`. The defaults are the values used before.
- `wdf.analysis.flow`: the posterior of named parameters given the whitened data of a network, by a conditional normalizing flow (`PosteriorFlow`, `train_flow`, `draw_examples`; `[flow]`, `[flow.training]`; the `flow` extra).
- `wdf.analysis.whitening_response`: the response of a run's conditioning and whitening, measured once and applied to a waveform (`measure_response`, `WhiteningResponse`; `[whitening_response]`).
- `wdf.analysis.projection`: whitened data projected on two quadratures, and the coherent quantities of two series.
- `wdf.processes.frame_stream`: a stretch of a channel decoded once (`DecodedStrain`) and served in blocks with the interface of `FrameIChannel` (`FrameStream`). `DecodeSegment` (`[worker]`, false by default) and the argument `strain` of `segmentProcess` read the segment's strain from the frames once; the triggers are the same.
- `wdf.mock`: `coa_phase` and `taper_s` of `cbc_polarisations`, `average` of `measured_psd`, `tapered_start`, `cut_start`, `arrival_index` and `inspiral_frequency`.
- `PosteriorFlow.draws` and `most_probable`: `inverse` (`[flow] inverse`, `"passes"` by default). `"ordered"` computes every unit of the flow's networks once: the same random numbers, draws equal up to the rounding of single precision, several times faster.
- `wdf.analysis.projection_batch`: many aligned-spin binaries whitened and projected on the data of a pair at once, on a torch device (`frequency_knots`, `TransferFunction`, `whitened_quadratures`, `pair_projections`; `[projection_batch]`).
- `wdf.analysis.skymap.localise_delays`: the sky region from posterior draws of the delays of one or more pairs of detectors (`[skymap] delay_bins`); `delays_closure`: how compatible three delays are with one source.
- `wdf.analysis.reconstruction`: a series denoised by thresholding overlapping windows in one basis with p4TSA's `WaveletThreshold` (`denoise_window`, `denoise_series`, `window_tiling`).
- `PosteriorFlow.most_probable`: `count`, the draws of largest density of every window instead of the first alone (the random numbers do not change). `projection_batch.candidate_energies`: the energy the data of a pair project on many waveforms per window, fast and approximate, to choose among them.
- `projection_batch.template_norms`: the norm of a whitened waveform in every detector for the same strain, their relative sensitivity to it; `TransferFunction(with_scale=True)` gives the scale it divides out, `pair_projections(energies=True)` the energies of the two projections. The defaults change nothing.
- `wdf.analysis.projection.shift_probability`: the probability of every shift of a projection, given the waveform: the arrival time in one detector with its uncertainty.
- `wdf.processes.glitch_subtraction.constant_q_map`: the squared SNR of every atom of a `SineGaussianBank` centred on every sample of a stretch, with its axes (`ConstantQMap`); `noise_energy`, the mean noise energy of every row, to normalise it. `atom_projection`, the fit of one atom at every centre, is now the one formula of `matching_pursuit` and `waveform_completion.masked_pursuit`, whose results are the same.
- `wdf.analysis.signal_consistency`: the chi-squared between frequency bands of a projection, for a waveform of free amplitude and phase (`band_chi_squared`, `equal_power_edges`), and the SNR lowered by it (`reweighted_snr`).

### Changed

- The search has no low-frequency cut: the triggers of the shipped configurations, which cut at 16 or 20 Hz, change. Triggers below a frequency can be dropped after the search.
- `GlitchCensusLow`, `RidgeLowFrequency` and `HrssLowFrequency` default to `LowFrequencyCut`, `CompletionLowFrequency` to 0 (no floor), in place of `MinFrequency`; the default of `HrssLowFrequency` is named `"LowFrequencyCut"`. The shipped configurations set them to the values they had.
- Messages, comments and documentation describe the methods, not one search.
- `local_cosine` and `inverse_local_cosine` fold the segment edges on the segments: the same values to the bit, about 1.5x faster.
- The samples pass between p4TSA and NumPy in one call per block (`SeqView_double_t.from_array`, `to_array`): the same values.
- `BandPassDownSampling.response_db` computes the response of a design once (`response_cache`, `[bandpass]`).
- `gwosc_frame_reader` reads with p4TSA's `FrameIChannel` in place of gwpy (`frame_stream.read_frames`): the same values.
- `wdf.mock`: `read_strain` and `read_ffl` read with p4TSA's `FrameIChannel` in place of gwpy: the same values. `worker_read_check` compares the reads through the frame index with those of each file.
- The `pipeline` extra requires `py4tsa >= 4.1.0, < 5`: the bases and the settings above are those of p4TSA 4.1.0.

### Removed

- `MinFrequency`, the low-frequency cut of the search, and `wdf.processes.wdf.use_min_frequency`. A run that sets the key to a frequency stops with an error; 0 is accepted.

### Fixed

- `draw_examples`: a source whose norms are so small or so large that their squares leave single precision gave windows that are not finite, and the training stopped. Every other example is the same to the bit. `WaveformBank` refuses a source without a finite norm above 0.

## 1.6.0 --- 2026-12-06

### Changed

- The `pipeline` extra requires `py4tsa >= 4.0.0, < 5`.
- `[coherent_paths] denoise` is off by default.

### Fixed

- The last window of a segment is analysed.
- A frame read with missing data stops the run.

## 1.5.0 --- 2026-12-05

### Added

- `wdf.processes.noise_model`: each detector's noise model chosen before the search, for `ARModelsFrom` (`NoiseModel`, `[noise_model]`).
- `wdf.analysis.network_events`: network events, with time slides (`NetworkEvents`, `[network_events]`); `configs/offline_events.toml`.
- `wdf.analysis.coherent_paths.search_pair` and `wdf.analysis.path_search`: the coherent path search on a pair of detectors (`[coherent_paths]`, `[path_search]`).
- `RidgeMaxDown` and `RidgeCalibration = "path"`.
- `hrss.ModelHistory.sigma_at`.

### Fixed

- The online worker whitens and discards `preWhite` blocks before the search; `preWhite` is required.

## 1.4.0 --- 2026-10-10

### Added

- `wdfUnitOnline`: the causal online worker, reading frames (`FrameSource`) or arrays (`ArraySource`).
- TOML configurations, read by `load_config`, with `[detectors.<IFO>]` tables.
- `WhiteningMode = "zerophase"`: the online worker with zero-phase whitening at a fixed latency (`Latency_s`); `configs/online_zerophase_default.toml`.
- `wdfUnitOffline` and `offline_network`: the offline worker, with optional glitch subtraction (`GlitchSubtraction`) and ridge (`Ridge`).
- `Reconstruction`, `Coincidence` and `Scorer`: the wavegram and track paths of stages 2 to 4 (`wdf.analysis.network_driver.run_network`, `NetworkStream`, `wdf.analysis.track_reconstruction`, `wdf.analysis.track_coincidence`); `configs/online_zerophase_track.toml`.
- `wdf.analysis.combine`: one candidate list from several paths.
- `TrackCommonRule`, `TrackSlotTolerance` and `TrackLagSearch = "physical"`.
- `TrackOverlapPolicy` and `TrackEventInstant`.
- `wdf.analysis.alerts`: the alert table (`AlertCSV`, `AlertFARThreshold`).
- `HrssEstimate`: the hrss of events and candidates (`wdf.analysis.hrss`).
- `wdf.analysis.waveform_completion`.
- `wdf.analysis.ridge_tracking`: the offline and streaming ridge.
- `wdf.analysis.local_cosine` and `wdf.analysis.dechirp`.
- `wdf.processes.glitch_subtraction` and `wdf.processes.census`: glitch subtraction with sine-Gaussian atoms, with coincidence protection (`GlitchProtectCoincident`).
- `GlitchProtection` recorded by every offline run.
- `GlitchLabel = "census"` (default): the online glitch label from a causal census (`wdf.processes.causal_census`).
- `ARFitQuality`, `ARFitSubStretch`, `ARFitLevelCheck` and `ARFitOwnLevelCheck`: the online fit stretch.
- `ARModelsFile` and `ARModelsFrom`: the online model history, written and reusable.
- `gpsEndSearched`, `UnsearchedTail_s` and `ReadAheadParts_s` recorded offline; `parametersUsed` written again at the end of a segment.
- `NetworkGlitchVeto`: the network's glitch decision (`run_network(..., census=)`).
- `NetworkLagCut`, `NetworkLagWindow` and `NetworkLagScale`.
- `NetworkEventInstant`.
- `NetworkPenaltySpace`.
- `BandPassFilter = "butterworth"`, with `LowPassCornerFraction`, `AliasAttenuationDB` and `BandPassPhase`.
- `ZeroPhaseFilter = "magnitude"` and `"causal"`.
- `ThresholdRule`, `BlockLength`, `BlockLambda` and `SearchName`.
- `Bases`, `MinFrequency` and `BlockRemainder`; packet and `LocalCos<M>` bases.
- `GNNCoincidenceScorer.fit(..., pos_weight=)`.
- `TrackCalibrationSeeds` and `TrackOverlapMemory`.
- `GlitchAtomsFrom`: the online worker on samples cleaned by an offline run's glitch atoms.
- `configs/offline_c20.toml`.
- The configuration reference, generated by `docs/generate_configuration.py`.

### Changed

- Every analysis default is in `wdf/config/defaults.toml` (`wdf.config.defaults`); constants are in `wdf/config/constants.py`; `REQUIRED_KEYS`.
- Requires `py4tsa >= 3.4.1, < 4`, and `tomli` on Python 3.10.
- `NetworkRankColumn` defaults to `network_morphology`.
- The shipped configurations set `Bases`.
- The noise model is fitted with `ARFitContext` of data on each side.
- `ZeroPhaseFilter = "truncated"` runs `TruncatedWhitening`.

### Fixed

- Penalties on `gnn_logit` act in log-odds.
- `load_config` on Python 3.10.
- `combine_candidates` with an empty candidate table.
- The Butterworth band-pass records `LowPassCornerFraction` and `AliasAttenuationDB`.

## 1.3.0 --- 2026-09-18

- `pip install "wdflow[pipeline]"` installs `py4tsa` from PyPI.
- `wdf.filtering`: zero-phase filtering independent of the installed scipy.
- The core is imported as `py4tsa`.
- The block rule (`WaveletThreshold.block`) is the default threshold rule.
- `correlation_profiles` runs on a GPU when there is one (`gpu`, `block`).
- Wavegram shapes are compared on magnitudes.
- `TimeSlideFAR.background_distribution(reduce=)` and `BackgroundAccumulator`.

## 1.2.0 --- 2026-09-04

- The wavegram comparison bin is set by the network stage.
- `TriggerGraphBuilder(match_wavegrams=)` and `network_wavegram_matched`.
- `network_block_morphology` removed; `network_morphology` remains.
- Each pair is compared on its own grid.
- The displacement of the wavegram match is reported beside it.
- The wavegram match is formed only for pairs coincident in their instants.
- `correlation_profiles` searches the lags the tolerance admits.
- The map norm is computed once per event.
- `network_coherent_shape` removed.
- `TimeSlideFAR` checks the slide step (`FARConfig.min_shift_s`).
- `INSTANT_COLUMNS` orders the instants a coincidence reads: `gpsEnvelope`, then `gpsPeak` (with a warning), then `gpsCentroid`.
- `wdf.analysis.timing.arrival_time_difference`.
- `tile_coherence_many(displacement=)`: a slid event carries its tiles.
- `EventWavegram.block_tiles`.
- `WavegramCoincidenceFinder` with a scorer reports `gnn_logit`.
- `paired_dot(resident=)`.

## 1.1.1 --- 2026-09-02

- Documentation only.

## 1.1.0 --- 2026-09-02

- `network_graph` ranks its nodes on `EnWDF_window`.
- `event_significance.out_of_sample_significance` and `significance_off_source`.
- `EventCalibration` conditions on `n_pixels`.
- The exponential tail fit, missing sizes and infinite statistics are handled.
- `event_tiles` returns signed amplitudes, which `tile_coherence` uses.
- `scale.local_noise_scale` and `scale.on_local_scale`.
- `detector_events` carries `n_pixels`.
- `efficiency_at_far` returns the realised rate and the number of accidentals.
- `match_injections` ignores non-finite statistics.

## 1.0.0 --- 2026-08-20

First tagged release.

- `paired_dot` keeps the device copies across time slides.
- `band_limit` brings both ends of a pulse to zero; the detector floor is drawn per injection.
- `ccsn_polarisations` high-passes the waveforms and brings their ends to zero.
