"""The online search: from the frames to the triggers and the ridge, causal or
at a fixed latency.

In its default `WhiteningMode`, "causal", `wdfUnitOnline` never uses
information from the future. Every output carries
the stream time at which it was emitted (`emitted_at`, the end of the data read
so far) and its latency, the time between the end of the data it describes and
that emission; altering the input after a time t changes no output emitted at
or before t.

The defaults of the keys below are the `[worker.online]`,
`[worker.online.causal]` and `[worker.online.zerophase]` tables of
wdf/config/defaults.toml.

The chain, block by block of `len` seconds:

1. **Band-pass and decimation, causal:** `BandPassDownSampling` with
   `BandPassPhase` "causal", its state carried from block to block.
2. **Whitening, causal:** the prediction-error filter of an autoregressive
   model of order `ARorder`, ``A(z) = 1 - sum a_k z^-k``, run forward with its
   state carried (`CausalPredictionError`; the lattice of `CausalWhitening` in
   direct form). The model is fitted (Burg, `Whitening.ParametersEstimate`) on
   `learn` seconds of the conditioned stream that end `ARFitGap` seconds before
   the time it starts whitening, after `ARFitContext` seconds of band-pass
   settling; it is fitted again every `ARRefitInterval` seconds from the past
   only, and a new filter takes over after a warm-up on the last `ARWarmup`
   samples (default `ARorder`), which sets its state exactly. The stretch
   is chosen from the past by a quality rule (`ARFitQuality`): of `ARFitCandidates` stretches `ARFitStep` seconds apart, the
   most recent whose whitened samples hold no census transient reaching
   `GlitchTrigger` and, for a refit, whose power in each octave from
   `GlitchCensusLow` through the current model stays within
   `ARFitLevelRatio` of white (`ARFitLevelCheck`); a refit
   with none keeps the current model, the first fit takes the candidate of
   smallest census peak. With `ARFitOwnLevelCheck` every
   candidate, first fit and sub-stretches included, must also keep each
   octave's power through its OWN model within `ARFitOwnLevelRatio`
   (default `ARFitLevelRatio`) of white, which rejects a model whose scale
   or shape does not whiten the stretch it was fitted on; the first fit
   then falls back on the least loud candidate that passes this check, if
   any. With `ARFitSubStretch` "latest" or "longest" a fit whose candidates fail and hold census transients
   is taken instead on the contiguous stretch between the transients (each
   padded by `ARFitExcludePad`, default `GlitchSeedPad`), the most recent or
   the longest, at least `ARFitMinimumLearn` seconds (default
   `ARFitMinimumLearnFraction` of `learn`), fitted on those samples alone (nothing zeroed or tapered) and
   judged by the same rule; its `fit_start` and `fit_end` are written with
   the candidate it was cut from and the seconds left out. Every model
   applied is written, with its switch time and fit stretch, to
   ``ARModels-<itf><suffix>.h5`` (`save_ar_models`; path `ARModelsFile`).
   With `ARModelsFrom` set to such a file the worker fits nothing: it applies
   that run's models at that run's switch times (the first model when its
   switch time is reached, each later one at its own), so two runs over the
   same stretch (a background and an injection run) whiten with one model
   history. Each model was fitted on data before its switch time, so the run
   stays causal, at the same latency.

   With `GlitchAtomsFrom` set to the ``GlitchAtoms`` file of an offline run
   (`wdf.processes.wdfUnitOffline`) the worker subtracts those atoms
   from its conditioned samples, block by block, before everything else:
   the model fits, the whitening, the census, the search and the ridge all
   see the cleaned stream. The atoms are evaluated at the worker's rate
   (`GlitchModel.evaluate`), which must be the rate they were fitted at.
   They were fitted offline on the whole segment, so a run with them is not
   an online run: it records ``OnlineRun`` false, the file, the number of
   atoms (``GlitchAtomsLoaded``) and of conditioned blocks they reached
   (``GlitchAtomsBlocks``). Its outputs depend on the input after their
   emission only through the atoms; unset (the default), nothing is
   subtracted.
   **Warm-up:** the first `preWhite` blocks of `len` seconds the first
   model whitens (`WarmupSeconds` = ``preWhite * len``, from `WarmupStart`)
   are band-passed and whitened and then discarded, so that the band-pass
   and the whitening have decayed before anything is searched; the search,
   the census and the ridge start at ``AnalysisStart = WarmupStart +
   WarmupSeconds``. The warm-up is in addition to the data the filters
   read on each side of a sample. `preWhite` is required (0: no warm-up);
   the samples discarded are recorded as `WarmupSamplesDiscarded`.
3. **The search:** `wdf` at each window of the schedule, with `Bases`,
   `MinFrequency`, `ThresholdRule`, `BlockLength`, `BlockLambda` and
   `BlockRemainder` from the parameters. **No glitch subtraction and no
   gating:** the online search finds glitches too. Each trigger is labelled
   and kept: with `GlitchLabel` "census" "glitch" when its
   window meets a transient of the causal census of the whitened stream
   (`wdf.processes.causal_census.CausalCensus`, written as
   ``GlitchCensusOnline``), with "bases" when the basis it won is one of
   `GlitchLabelBases`; "candidate" otherwise. A label removes nothing.
4. **The ridge (`Ridge`):** the running wavegram of the window coefficients
   (`StreamingCells`, a ring of the recent windows' dense coefficients), a
   per-row z from the past only (`CausalBackground`), and the causal local
   alignment (`StreamingRidge`), whose drift and X-drop are calibrated on the
   past background unless given. It emits candidates with their path, their
   integrated energy (`ridge_waveform`) and their latency, and records the
   running best score of every slot.

Outputs go to ``<outdir>/<run>/<itf>/<channel>_<gpsStart>/``, every file
named with `SearchName`: the triggers (Parquet), their
labels and latencies, the ridge candidates, the running best, the model refits,
and the parameters used.

**`WhiteningMode` "zerophase": the online search with the offline whitening
and a fixed, declared latency.** `WhiteningMode` "causal" (the default) is the
chain above. "zerophase" replaces step 2 by the offline whitening,
`TruncatedWhitening` of `ZeroPhaseDuration` seconds (`ZeroPhaseFilter`
"truncated", `HoldOutsideBand` as offline), built on the same autoregressive
model fitted on the past only, and allows `BandPassPhase` "zero" (its default
in this mode: the offline band-pass, `BandPassDownSampling.Process`) or
"causal". The search is then no longer causal but reads ahead by a fixed
latency ``Latency_s = BandPassLookahead_s + WhiteningLookahead_s``:

- `WhiteningLookahead_s`, the filter's half-support ``K / resampling`` with
  ``K = round(ZeroPhaseDuration * resampling / 2)`` (8 s at 16 s);
- `BandPassLookahead_s`, zero for the causal band-pass, and for the zero-phase
  one the read blocks it holds a block for until its settling `padlen` has
  been read, ``ceil(padlen / (len * sampling)) * len``.

The whitened stream at every read is complete up to ``now - Latency_s``: the
stream time `emitted_at` of every output is its `data_time` plus `Latency_s`,
and both are written. Altering the input after a time t changes no output whose
`data_time` is at or before ``t - Latency_s`` (tested). A model fitted when
the conditioned stream reaches S (on `learn` s ending ``S - ARFitGap``, as in
the causal mode) whitens the samples from S on, and the search's sigma follows
it from S. Glitches are labelled and kept, and the causal ridge runs on the
whitened stream, as in the causal mode.
"""
__author__ = "Elena Cuoco"
__license__ = "GPL"
__maintainer__ = "Elena Cuoco"
__email__ = "elena.cuoco@unibo.it"

import logging
import os
import time
from collections import deque
from dataclasses import dataclass, field

import numpy as np
from scipy.signal import lfilter

import math

from wdf.analysis.io import parameters_file_name, search_suffix
from wdf.config.Parameters import (Parameters, check_bases, low_frequency_cut, reconstruction_mode,
                                   whitening_cut, window_schedule)
from wdf.config.defaults import defaults, parameter
from wdf.observers.observer import Observer

_ON = defaults("worker.online")
_CAUSAL = defaults("worker.online.causal")
_ZEROPHASE = defaults("worker.online.zerophase")

#: Basis names whose triggers are labelled "glitch" when none are given
#: (`[worker.online] GlitchLabelBases` of wdf/config/defaults.toml): the
#: shortest mothers, which win broadband transients and hardly any window of a
#: chirp.
DEFAULT_GLITCH_LABEL_BASES = _ON["GlitchLabelBases"]
#: Default `SearchName` of the online search (`[worker.online.causal]`).
DEFAULT_SEARCH_NAME = _CAUSAL["SearchName"]
#: Default seconds of band-pass settling read before the fit stretch.
DEFAULT_FIT_CONTEXT_S = _ON["ARFitContext"]
#: The whitenings the online worker runs (`WhiteningMode`): "causal", the
#: prediction-error filter, no read-ahead; "zerophase", the offline zero-phase
#: whitening, with a fixed read-ahead `Latency_s`.
WHITENING_MODES = ("causal", "zerophase")
#: Default stretches of the past a fit may be taken on (`ARFitCandidates`).
DEFAULT_FIT_CANDIDATES = _ON["ARFitCandidates"]
#: Default spacing of those stretches, as a fraction of `learn` (`ARFitStep`).
DEFAULT_FIT_STEP_FRACTION = _ON["ARFitStepFraction"]
#: Default largest octave power, through the current model, over white
#: (and smallest, its inverse) of a refit's stretch (`ARFitLevelRatio`).
DEFAULT_FIT_LEVEL_RATIO = _ON["ARFitLevelRatio"]
#: What a fit takes from candidates that hold census transients
#: (`ARFitSubStretch`): "none", nothing; "latest", the most recent contiguous
#: stretch between them; "longest", the longest.
FIT_SUBSTRETCH_RULES = ("none", "latest", "longest")
#: Default shortest sub-stretch, as a fraction of `learn` (`ARFitMinimumLearn`).
DEFAULT_FIT_MINIMUM_FRACTION = _ON["ARFitMinimumLearnFraction"]
#: Default `SearchName` in the "zerophase" mode (`[worker.online.zerophase]`).
DEFAULT_ZEROPHASE_SEARCH_NAME = _ZEROPHASE["SearchName"]
#: Zero-phase filters the "zerophase" mode runs: those of fixed support, so
#: that the latency is fixed.
ONLINE_ZERO_PHASE_FILTERS = ("truncated",)


# ================================================================ data sources
class ArraySource:
    """A stream held in memory, read block by block.

    :type samples: numpy.ndarray
    :param samples: the strain.
    :type t0: float
    :param t0: GPS time of the first sample.
    :type sampling: float
    :param sampling: sampling rate, Hz.
    """

    def __init__(self, samples, t0, sampling):
        self.samples = np.asarray(samples, dtype=float)
        self.t0, self.sampling = float(t0), float(sampling)

    def read(self, start, seconds):
        """The samples of ``[start, start + seconds)``.

        :raises EOFError: if the stream does not hold them all.
        """
        a = int(round((float(start) - self.t0) * self.sampling))
        n = int(round(float(seconds) * self.sampling))
        if a < 0 or a + n > self.samples.size:
            raise EOFError(f"the stream holds no {seconds} s from {start}")
        return self.samples[a:a + n]


class FrameSource:
    """A channel of frame files, read in sequence through p4TSA.

    :type file: str
    :param file: the frame file or frame-file list `FrameIChannel` reads.
    :type channel: str
    :param channel: the channel.
    """

    def __init__(self, file, channel):
        self.file, self.channel = file, channel
        self._reader, self._next, self._length = None, None, None

    def read(self, start, seconds):
        """The samples of ``[start, start + seconds)``.

        :raises EOFError: if the frames do not return them.
        """
        from py4tsa.tsa import FrameIChannel
        from py4tsa.tsa import SeqView_double_t as SV

        from wdf.processes.BandPassDownSampling import SV_to_array

        if self._reader is None or self._next is None or abs(self._next - start) > _ON["frame_contiguity_tolerance_s"]:
            self._reader = FrameIChannel(self.file, self.channel, float(seconds), float(start))
        elif self._length != seconds:
            self._reader.SetDataLength(float(seconds))
        self._length = seconds
        view = SV()
        try:
            complete = self._reader.GetData(view)
        except Exception as error:
            raise EOFError(f"no frame data at {start}: {error}") from error
        if not complete:
            raise EOFError(f"frame data missing in the {seconds} s from {start}")
        if abs(view.GetStart() - start) > 0.5 * view.GetSampling():
            raise EOFError(f"asked for {start}, the frames gave {view.GetStart()}")
        self._next = start + seconds
        return SV_to_array(view) * view.GetScale()


# ================================================================ causal whitening
def fit_autoregressive(samples, start, rate, order):
    """Burg's autoregressive model of a stretch (`Whitening.ParametersEstimate`).

    :return: numpy.ndarray -- the scale in ``[0]`` and the prediction
        coefficients in ``[1:]``, as `Whitening` stores them.
    """
    from wdf.processes.Whitening import Whitening
    from wdf.structures.array2SeqView import array2SeqView

    view = array2SeqView(start, rate, len(samples))
    view.Fill(start, np.asarray(samples, dtype=float))
    model = Whitening(int(order))
    model.ParametersEstimate(view.SV)
    return np.array([model.ADE.GetAR(j) for j in range(int(order) + 1)])


class CausalPredictionError:
    """The autoregressive prediction-error filter, run forward with its state.

    The output is ``A(z) x`` with ``A = 1 - sum a_k z^-k``, the lattice
    filter's output in direct form, with standard deviation the model's scale
    ``ar[0]`` on the noise it was fitted to. Its state is the last `order`
    input samples, set exactly by a warm-up on at least that many.

    :type ar: numpy.ndarray
    :param ar: the model, scale in ``[0]``, coefficients in ``[1:]``.
    :type warmup: numpy.ndarray
    :param warmup: the samples just before the first one to whiten.
    """

    def __init__(self, ar, warmup):
        from wdf.processes.zero_phase_whitening import prediction_error_polynomial

        self.ar = np.asarray(ar, dtype=float)
        self.sigma = float(self.ar[0])
        self.taps = prediction_error_polynomial(self.ar)
        self.state = np.zeros(self.taps.size - 1)
        if len(warmup):
            self.process(warmup)

    def process(self, samples):
        """Whiten the next samples.

        :return: numpy.ndarray -- ``A(z) x``.
        """
        out, self.state = lfilter(self.taps, [1.0], np.asarray(samples, dtype=float), zi=self.state)
        return out


class LookaheadWhitening:
    """The offline zero-phase whitening of one model, applied from a time on.

    The taps are those `TruncatedWhitening` builds (`truncated_taps`), ``2 K +
    1`` symmetric with lag zero at ``K``; a whitened sample is their
    convolution with the conditioned stream ``K`` samples on each side of it,
    as the offline worker computes it, so it needs ``K`` samples of future.

    :type ar: numpy.ndarray
    :param ar: the model, scale in ``[0]``, coefficients in ``[1:]``.
    :type duration: float
    :param duration: `ZeroPhaseDuration`, s.
    :type rate: float
    :param rate: sampling rate of the conditioned stream, Hz.
    :type start: float
    :param start: GPS time of the first sample it whitens.
    :type held: dict
    :param held: ``band`` and ``blend`` with `HoldOutsideBand`, else empty.
    :type cut: dict or None
    :param cut: ``low_cut`` and ``cut_width`` of `MinFrequency`
        (`wdf.config.Parameters.whitening_cut`), or None for no cut.
    """

    def __init__(self, ar, duration, rate, start, held, cut=None):
        from wdf.processes.zero_phase_whitening import TruncatedWhitening

        filt = TruncatedWhitening(np.asarray(ar, dtype=float), 1, 0, duration=float(duration),
                                  sampling=float(rate), **held, **(cut or {}))
        self.taps, self.support, self.sigma = filt.taps, int(filt.support), float(filt.sigma)
        self.start = float(start)

    def apply(self, stream, a, b):
        """The whitened samples ``[a, b)`` of `stream` (indices), which must
        hold ``K`` samples on each side."""
        from scipy.signal import fftconvolve

        k = self.support
        if a - k < 0 or b + k > stream.size:
            raise ValueError(f"whitening samples {a}-{b} needs {k} on each side of a stream "
                             f"of {stream.size}")
        return fftconvolve(stream[a - k:b + k], self.taps, mode="valid")


# ================================================================ model history
#: Datasets of a model-history file (`save_ar_models`).
AR_MODEL_FIELDS = ("switch_gps", "fit_start", "fit_end", "sigma", "ar")


def cut_attributes(cut):
    """The file attributes of a whitening's low-frequency cut, `MinFrequency`
    and `MinFrequencyTransition` in Hz, from `whitening_cut`; empty without one.

    :type cut: dict or None
    :param cut: ``low_cut`` and ``cut_width``, Hz, or None.
    :return: dict -- the attributes.
    """
    if not cut:
        return {}
    return dict(MinFrequency=float(cut["low_cut"]), MinFrequencyTransition=float(cut["cut_width"]))


def save_ar_models(path, models, attributes):
    """Write the time-stamped sequence of noise models a run applied.

    HDF5, one row per model in switch order: ``switch_gps`` (GPS from which
    the model whitens: the read time in the causal mode, the end of the
    conditioned stream in the "zerophase" mode), ``fit_start`` and
    ``fit_end`` (its fit stretch, GPS), ``sigma`` (its whitening's scale) and
    ``ar`` (``(models, ARorder + 1)``, the scale in column 0 and the
    prediction coefficients after it, as `fit_autoregressive` returns them).
    The run's ``ARorder``, ``WhiteningMode``, ``resampling``,
    ``ZeroPhaseDuration`` and ``itf`` are file attributes, with
    ``MinFrequency`` and ``MinFrequencyTransition`` when it cut the whitened
    stream (`cut_attributes`).

    :param path: the file.
    :param models: list of dicts with those fields.
    :param attributes: dict of the file attributes.
    :return: None
    """
    import h5py

    with h5py.File(path, "w") as h5:
        for name in AR_MODEL_FIELDS[:-1]:
            h5.create_dataset(name, data=np.array([m[name] for m in models], dtype=float))
        order = int(attributes["ARorder"])
        h5.create_dataset("ar", data=np.array([m["ar"] for m in models], dtype=float).reshape(
            len(models), order + 1))
        for key, value in attributes.items():
            h5.attrs[key] = value


def load_ar_models(path):
    """Read what `save_ar_models` wrote.

    :return: tuple -- (list of dicts in switch order, dict of attributes).
    """
    import h5py

    with h5py.File(path, "r") as h5:
        columns = {name: np.asarray(h5[name]) for name in AR_MODEL_FIELDS}
        attributes = {k: (v.decode() if isinstance(v, bytes) else v) for k, v in h5.attrs.items()}
    models = [{name: (columns[name][i] if name == "ar" else float(columns[name][i]))
               for name in AR_MODEL_FIELDS} for i in range(columns["switch_gps"].size)]
    return sorted(models, key=lambda m: m["switch_gps"]), attributes


# ================================================================ outputs
@dataclass
class OnlineResult:
    """What an online run emitted, each with its emission time.

    :param triggers: one dict per trigger: its record without the
        coefficients, ``window_end``, ``emitted_at``, ``latency``, ``label``
        and ``search``.
    :param candidates: one dict per ridge candidate (`RidgeCandidate.row`),
        with ``waveform_energy``.
    :param running: per slot, ``slot_end``, ``score`` and ``state`` of the
        running best path and ``emitted_at``.
    :param refits: one dict per model fit: ``emitted_at``, ``fit_start``,
        ``fit_end``, ``sigma`` and the quality record (``candidate``,
        ``census_peak``, ``census_transients``, ``level_min``,
        ``level_max``, ``passed``, ``accepted``; with `ARFitSubStretch`
        ``substretch``, ``candidate_start``, ``candidate_end``,
        ``excluded_s``); one row per refit with no stretch accepted
        (``accepted`` False), with the candidates' census peaks and octave
        levels (`_choose_stretch`).
    :param models: the noise models applied, in switch order (the fields of
        `save_ar_models`).
    :param census: with `GlitchLabel` "census", one dict per transient of the
        causal census (`CausalCensus`) once closed: ``first``, ``last``,
        ``peak``, ``peak_time``, ``extent_first``, ``extent_last``,
        ``emitted_at``.
    :param parameters: the parameters used.
    :param tracks: with `Reconstruction` "track", one dict per track
        (`TRACK_EVENT_COLUMNS`), with ``seed_end`` (the end of its last
        seed's window), ``emitted_at``, ``latency`` (``emitted_at -
        seed_end``) and ``search``.
    :param track_waveforms: ``{cluster_id: (GPS of the first sample,
        waveform)}`` of those tracks.

    In the "zerophase" mode every row also holds ``data_time``,
    ``emitted_at - Latency_s``: the end of the whitened stream at emission.
    """

    triggers: list = field(default_factory=list)
    candidates: list = field(default_factory=list)
    running: dict = field(default_factory=dict)
    refits: list = field(default_factory=list)
    parameters: object = None
    tracks: list = field(default_factory=list)
    track_waveforms: dict = field(default_factory=dict)
    census: list = field(default_factory=list)
    models: list = field(default_factory=list)

    def before(self, t):
        """Everything emitted at or before GPS `t`, as plain lists (NaN as
        None), for comparing two runs.

        :return: dict
        """
        def plain(x):
            return None if isinstance(x, float) and np.isnan(x) else x

        def keep(rows):
            return [{k: plain(v) for k, v in r.items()} for r in rows if r["emitted_at"] <= t]

        mask = np.asarray(self.running.get("emitted_at", []), dtype=float) <= t
        running = {k: [plain(x) for x in np.asarray(v)[mask].tolist()]
                   for k, v in self.running.items()}
        def plain_track(row):
            return {k: (plain(v) if not isinstance(v, (list, np.ndarray)) else
                        [plain(float(x)) for x in v]) for k, v in row.items()}

        tracks = [plain_track(r) for r in self.tracks if r["emitted_at"] <= t]
        return dict(triggers=keep(self.triggers), candidates=keep(self.candidates),
                    running=running, refits=keep(self.refits), tracks=tracks,
                    census=keep(self.census))


class _TriggerLog(Observer):
    """Collects the triggers with their emission time, latency and label."""

    def __init__(self, worker, par):
        Observer.__init__(self)
        self.worker, self.par = worker, par
        self.duration = par.window / float(par.resampling)
        self.label_bases = set(getattr(par, "GlitchLabelBases", DEFAULT_GLITCH_LABEL_BASES))

    def update(self, event):
        row = {k: v for k, v in event.record().items() if k not in ("wt_index", "wt_value")}
        now = self.worker.now
        end = row["gps"] + self.duration
        census = self.worker._census
        if census is None:
            glitch = row["wave"] in self.label_bases
        else:
            glitch = census.overlaps(row["gps"], end)
        row.update(window_end=end, emitted_at=now, latency=now - end,
                   label="glitch" if glitch else "candidate", search=self.par.SearchName)
        if self.worker.latency is not None:
            row["data_time"] = now - self.worker.latency
        self.worker.result.triggers.append(row)


# ================================================================ the worker
class wdfUnitOnline:
    """The streaming search of one detector: causal, or with `WhiteningMode`
    "zerophase" the offline whitening at the fixed latency `Latency_s`.

    :type parameters: wdf.config.Parameters.Parameters
    :param parameters: the run configuration (`configs/online_default.toml`
        through `load_config`); copied, so the caller's object is not changed.
    """

    def __init__(self, parameters):
        self.par = Parameters()
        self.par.copy(parameters)
        par = self.par
        par.resampling = par.sampling / par.ResamplingFactor
        mode = str(getattr(par, "WhiteningMode", None) or _ON["WhiteningMode"]).lower()
        if mode not in WHITENING_MODES:
            raise ValueError(f"WhiteningMode {mode!r}: use one of {WHITENING_MODES}")
        self.mode = mode
        self._cut = whitening_cut(par)
        if self._cut and mode == "causal":
            raise ValueError("MinFrequency cuts the whitened stream in the zero-phase whitening; "
                             "the causal whitening has no cut: use WhiteningMode 'zerophase' or "
                             "leave MinFrequency unset")
        if self._cut:
            par.MinFrequency, par.MinFrequencyTransition = self._cut["low_cut"], self._cut["cut_width"]
        phase = str(getattr(par, "BandPassPhase", None)
                    or (_CAUSAL["BandPassPhase"] if mode == "causal"
                        else _ZEROPHASE["BandPassPhase"])).lower()
        if mode == "causal" and phase != "causal":
            raise ValueError(f"the online worker runs the causal band-pass; BandPassPhase is {phase!r}")
        par.BandPassPhase = phase
        par.LowFrequencyCut = low_frequency_cut(par)
        default_name = DEFAULT_SEARCH_NAME if mode == "causal" else DEFAULT_ZEROPHASE_SEARCH_NAME
        par.SearchName = getattr(par, "SearchName", None) or default_name
        search_suffix(par)
        self.schedule = window_schedule(par)
        check_bases(par, self.schedule)
        par.Ncoeff = max(w for w, _ in self.schedule)
        par.Ridge = bool(getattr(par, "Ridge", _ON["Ridge"]))
        par.GlitchLabelBases = list(getattr(par, "GlitchLabelBases", None) or DEFAULT_GLITCH_LABEL_BASES)
        from wdf.processes.causal_census import GLITCH_LABELS, CensusSettings

        label = str(getattr(par, "GlitchLabel", None) or _ON["GlitchLabel"]).lower()
        if label not in GLITCH_LABELS:
            raise ValueError(f"GlitchLabel {label!r}: use one of {GLITCH_LABELS}")
        par.GlitchLabel = label
        self.census_settings = CensusSettings.from_parameters(par) if label == "census" else None
        self._census = None
        par.ARFitGap = float(getattr(par, "ARFitGap", None) or _ON["ARFitGap"])
        par.ARFitContext = float(getattr(par, "ARFitContext", None) or DEFAULT_FIT_CONTEXT_S)
        par.ARRefitInterval = float(getattr(par, "ARRefitInterval", None) or _ON["ARRefitInterval"])
        warm = getattr(par, "ARWarmup", _ON["ARWarmup"])
        par.ARWarmup = int(par.ARorder if warm is None else warm)
        par.ARFitQuality = bool(getattr(par, "ARFitQuality", _ON["ARFitQuality"]))
        par.ARFitCandidates = int(getattr(par, "ARFitCandidates", None) or DEFAULT_FIT_CANDIDATES)
        step = getattr(par, "ARFitStep", _ON["ARFitStep"])
        par.ARFitStep = float(DEFAULT_FIT_STEP_FRACTION * par.learn if step is None else step)
        par.ARFitLevelRatio = float(getattr(par, "ARFitLevelRatio", None) or DEFAULT_FIT_LEVEL_RATIO)
        if par.ARFitCandidates < 1 or par.ARFitStep < 0 or par.ARFitLevelRatio <= 1:
            raise ValueError("ARFitCandidates must be at least 1, ARFitStep not negative and "
                             "ARFitLevelRatio above 1")
        check = getattr(par, "ARFitLevelCheck", None)
        par.ARFitLevelCheck = bool(_ON["ARFitLevelCheck"] if check is None else check)
        par.ARFitOwnLevelCheck = bool(getattr(par, "ARFitOwnLevelCheck", None) or _ON["ARFitOwnLevelCheck"])
        own = getattr(par, "ARFitOwnLevelRatio", _ON["ARFitOwnLevelRatio"])
        par.ARFitOwnLevelRatio = float(par.ARFitLevelRatio if own is None else own)
        if par.ARFitOwnLevelRatio <= 1:
            raise ValueError("ARFitOwnLevelRatio must be above 1")
        rule = str(getattr(par, "ARFitSubStretch", None) or _ON["ARFitSubStretch"]).lower()
        if rule not in FIT_SUBSTRETCH_RULES:
            raise ValueError(f"ARFitSubStretch {rule!r}: use one of {FIT_SUBSTRETCH_RULES}")
        par.ARFitSubStretch = rule
        from wdf.processes.causal_census import CensusSettings as _Census

        self._fit_census = _Census.from_parameters(par)
        pad = getattr(par, "ARFitExcludePad", _ON["ARFitExcludePad"])
        par.ARFitExcludePad = float(self._fit_census.pad if pad is None else pad)
        shortest = getattr(par, "ARFitMinimumLearn", _ON["ARFitMinimumLearn"])
        par.ARFitMinimumLearn = float(DEFAULT_FIT_MINIMUM_FRACTION * par.learn if shortest is None
                                      else shortest)
        if par.ARFitExcludePad < 0:
            raise ValueError("ARFitExcludePad must not be negative")
        self._model = None
        self._atoms = None
        if par.ARWarmup < par.ARorder:
            raise ValueError(f"ARWarmup {par.ARWarmup} samples is shorter than the model's order "
                             f"{par.ARorder}: the filter's state would not be set by real data")
        pre = getattr(par, "preWhite", None)
        if pre is None or float(pre) < 0 or float(pre) != int(float(pre)):
            raise ValueError(f"preWhite is {pre!r}: give the warm-up as a whole number of blocks "
                             f"of len seconds, band-passed, whitened and discarded before the "
                             f"search starts (0: none)")
        par.preWhite = int(float(pre))
        #: The warm-up, s: `preWhite` blocks of `len` seconds.
        par.WarmupSeconds = par.preWhite * float(par.len)
        self.now = None
        self.result = None
        #: The fixed read-ahead, s; None in the causal mode, which has none.
        self.latency = None
        if mode == "zerophase":
            self._declare_latency()
        if par.ARFitSubStretch != "none":
            # the judge's filter must reach real data on both sides of at
            # least one sample of the shortest sub-stretch
            judge_s = (2.0 * par.WhiteningLookahead_s if mode == "zerophase"
                       else par.ARorder / float(par.resampling))
            if not judge_s < par.ARFitMinimumLearn <= par.learn:
                raise ValueError(f"ARFitMinimumLearn {par.ARFitMinimumLearn:g} s must exceed the "
                                 f"whitening filter's span, {judge_s:g} s, and not exceed learn "
                                 f"{par.learn:g} s")
        #: Stage 2 the worker feeds: "wavegram" (nothing beyond the triggers)
        #: or "track" (`TrackObserver`).
        self.reconstruction = reconstruction_mode(par)
        self.track_settings = None
        if self.reconstruction == "track":
            self._declare_track_latency()

    def _declare_track_latency(self):
        """With `Reconstruction` "track": the track settings and the declared
        latency of a track, `TrackLatency_s`.

        A track is built once the map is complete `TrackHorizon` seconds past
        its last seed's window: the map's slot and the part of its last window
        past the slot (`TrackSettings.completion_s`) are read too, on top of
        the stream's own latency (`Latency_s`, 0 in the causal mode).

        :raises ValueError: without `Ridge`, or for a slice longer than the
            map's ring holds.
        """
        from wdf.analysis.track_reconstruction import TrackSettings

        par = self.par
        if not par.Ridge:
            raise ValueError("Reconstruction 'track' reads the ridge's map: set Ridge = true")
        par.Reconstruction = "track"
        rate = float(par.resampling)
        ts = TrackSettings.from_parameters(par, rate)
        rs = ts.ridge
        window_s = max(w for w, _ in self.schedule) / rate
        need = ts.lookback + window_s + ts.horizon + ts.completion_s(rate)
        held = rs.max_slots * rs.slot_s
        if need > held:
            raise ValueError(f"TrackLookback + window + TrackHorizon, {need:g} s, is longer than "
                             f"the map's ring, RidgeMaxSlots x RidgeSlot = {held:g} s")
        self.track_settings = ts
        par.TrackCompletion_s = ts.completion_s(rate)
        par.TrackLatency_s = (self.latency or 0.0) + ts.horizon + par.TrackCompletion_s
        logging.info(f"online track: declared latency {par.TrackLatency_s:g} s = stream "
                     f"{self.latency or 0.0:g} s + TrackHorizon {ts.horizon:g} s + map "
                     f"completion {par.TrackCompletion_s:g} s")

    def _declare_latency(self):
        """Set the "zerophase" mode's parameters and its latency, and log it.

        :raises ValueError: for a zero-phase filter whose support is not fixed,
            or a fit stretch shorter than the filter's past.
        """
        from wdf.processes.BandPassDownSampling import BAND_PASS_PHASES, BandPassDownSampling
        from wdf.processes.zero_phase_whitening import DEFAULT_TRUNCATION_S

        par = self.par
        par.WhiteningMode = self.mode
        if par.BandPassPhase not in BAND_PASS_PHASES:
            raise ValueError(f"BandPassPhase {par.BandPassPhase!r}: use one of {BAND_PASS_PHASES}")
        name = str(getattr(par, "ZeroPhaseFilter", None) or _ZEROPHASE["ZeroPhaseFilter"]).lower()
        if name not in ONLINE_ZERO_PHASE_FILTERS:
            raise ValueError(f"WhiteningMode 'zerophase' runs a filter of fixed support, so of "
                             f"fixed latency: ZeroPhaseFilter {name!r}, use one of "
                             f"{ONLINE_ZERO_PHASE_FILTERS}")
        par.ZeroPhaseFilter = name
        par.ZeroPhaseDuration = float(parameter(par, "ZeroPhaseDuration", "worker") or DEFAULT_TRUNCATION_S)
        par.HoldOutsideBand = bool(getattr(par, "HoldOutsideBand", _ZEROPHASE["HoldOutsideBand"]))
        rate = float(par.resampling)
        support = int(round(0.5 * par.ZeroPhaseDuration * rate))
        par.ZeroPhaseLatency = support
        par.WhiteningLookahead_s = support / rate
        if par.learn + par.ARFitGap < par.WhiteningLookahead_s:
            raise ValueError(f"learn + ARFitGap, {par.learn + par.ARFitGap} s, is shorter than the "
                             f"whitening's past, {par.WhiteningLookahead_s} s: the first whitened "
                             f"sample would reach before the band-pass settled")
        if par.BandPassPhase == "zero":
            ds = BandPassDownSampling(par)
            block = int(round(float(par.len) * ds.sampling))
            par.BandPassSettling = int(ds.padlen)
            par.BandPassLookahead_s = math.ceil(ds.padlen / block) * float(par.len)
        else:
            par.BandPassLookahead_s = 0.0
        par.Latency_s = par.BandPassLookahead_s + par.WhiteningLookahead_s
        self.latency = par.Latency_s
        logging.info(f"online zerophase: declared latency {par.Latency_s:g} s = band-pass "
                     f"{par.BandPassLookahead_s:g} s ({par.BandPassPhase} phase) + whitening "
                     f"{par.WhiteningLookahead_s:g} s (TruncatedWhitening "
                     f"{par.ZeroPhaseDuration:g} s, half-support {support} samples)")

    # ------------------------------------------------------------ helpers
    def _view(self, samples, start):
        from wdf.structures.array2SeqView import array2SeqView

        view = array2SeqView(start, self.par.resampling, len(samples))
        view.Fill(start, samples)
        return view.SV

    def _searches(self, sigma):
        from wdf.observers.ParameterEstimationObserver import ParameterEstimation
        from wdf.observers.SingleEventPrintFileObserver import SingleEventPrintTriggers
        from wdf.processes.wdf import wdf
        from wdf.processes.wdfUnitDSWorker import search_names

        searches, writers = [], []
        for window, overlap, name in search_names(self.schedule, self.par.SearchName):
            par = Parameters()
            par.copy(self.par)
            par.window, par.overlap, par.Ncoeff, par.SearchName = window, overlap, window, name
            par.sigma = sigma
            search = wdf(par)
            estimation = ParameterEstimation(par)
            estimation.register(_TriggerLog(self, par))
            if self._tracker is not None:
                estimation.register(self._tracker)
            if self.dir is not None:
                writer = SingleEventPrintTriggers(par)
                estimation.register(writer)
                writers.append(writer)
                par.dump(par.dir + parameters_file_name(par))
            search.register(estimation)
            searches.append(search)
        return searches, writers

    def _fit(self, past, past_start, now):
        """A model fitted on the past only and its filter, from `now` on; None
        when a refit finds no stretch of the past fit to fit on.

        In the causal mode `now` is the read time and the filter is warmed up
        to it; in the "zerophase" mode it is the end of the conditioned stream,
        and the filter whitens the samples from it on.

        The stretch is chosen by `_choose_stretch`: the most recent of
        `ARFitCandidates` stretches of `learn` seconds, `ARFitStep` apart,
        ending `ARFitGap` before `now`, that passes the quality rule.
        """
        par = self.par
        chosen = (self._reused_model(now) if self._reused is not None
                  else self._choose_stretch(past, past_start, now))
        if chosen is None:
            return None
        fit_start, fit_end, ar, filt, quality = chosen
        self.result.models.append(dict(switch_gps=float(now), fit_start=float(fit_start),
                                       fit_end=float(fit_end), ar=np.asarray(ar, dtype=float)))
        if self.mode == "causal":
            warm = past[past.size - par.ARWarmup:]
            self.result.refits.append(dict(emitted_at=self.now, fit_start=fit_start,
                                           fit_end=fit_end, sigma=float(ar[0]), **quality))
            logging.info(f"online: AR {par.ARorder} fitted on {fit_start:.1f}-{fit_end:.1f}, "
                         f"sigma {ar[0]:.4g}")
            filt = CausalPredictionError(ar, warm)
        else:
            self.result.refits.append(dict(emitted_at=self.now, fit_start=fit_start,
                                           fit_end=fit_end, sigma=filt.sigma,
                                           ar_sigma=float(ar[0]), whitens_from=now,
                                           data_time=self.now - self.latency, **quality))
            logging.info(f"online zerophase: AR {par.ARorder} fitted on {fit_start:.1f}-"
                         f"{fit_end:.1f}, TruncatedWhitening {par.ZeroPhaseDuration:g} s from "
                         f"{now:.1f}, sigma {filt.sigma:.4g}")
        self.result.models[-1]["sigma"] = float(filt.sigma)
        self._model = filt
        return filt

    def _reused_model(self, now):
        """With `ARModelsFrom`: the model the other run switched to at `now`,
        or None when it switched to none then. No stretch is fitted or
        judged."""
        rate = float(self.par.resampling)
        for m in self._reused:
            if abs(m["switch_gps"] - now) <= 0.5 / rate:
                ar = np.asarray(m["ar"], dtype=float)
                filt = self._filter_of(ar, now) if self.mode == "zerophase" else None
                return m["fit_start"], m["fit_end"], ar, filt, dict(accepted=True, reused=True)
        return None

    def _next_switch(self, after):
        """When to try the next model: `ARRefitInterval` after `after`, or,
        with `ARModelsFrom`, the other run's next switch time."""
        if self._reused is not None:
            rate = float(self.par.resampling)
            later = [m["switch_gps"] for m in self._reused if m["switch_gps"] > after + 0.5 / rate]
            return min(later) if later else None
        return after + self.par.ARRefitInterval if self.par.ARRefitInterval > 0 else None

    def _load_reused(self):
        """`ARModelsFrom`: the other run's model history, checked against this
        run's model order, whitening, low-frequency cut and rate."""
        par = self.par
        path = str(getattr(par, "ARModelsFrom", None) or _ON["ARModelsFrom"])
        par.ARModelsFrom = path
        if not path:
            return None
        models, attributes = load_ar_models(path)
        if not models:
            raise ValueError(f"ARModelsFrom {path} holds no model")
        mine = dict(ARorder=int(par.ARorder), WhiteningMode=self.mode,
                    resampling=float(par.resampling))
        if self.mode == "zerophase":
            mine["ZeroPhaseDuration"] = float(par.ZeroPhaseDuration)
            # a file without the cut's attributes was written without a cut
            none = dict(MinFrequency=0.0, MinFrequencyTransition=0.0)
            mine.update(none, **cut_attributes(self._cut))
            attributes = dict(none, **attributes)
        for key, value in mine.items():
            theirs = attributes.get(key)
            if theirs is None or (theirs != value if isinstance(value, str)
                                  else abs(float(theirs) - float(value)) > 1e-9):
                raise ValueError(f"ARModelsFrom {path} was written with {key} {theirs}; this "
                                 f"run has {value}")
        par.ARModelsReused = len(models)
        logging.info(f"online: {len(models)} noise models reused from {path}; no fit is made")
        return models

    def _load_glitch_atoms(self):
        """`GlitchAtomsFrom`: the glitch model of an offline run's
        ``GlitchAtoms`` file, checked against this run's rate; None when
        unset."""
        import pandas as pd

        from wdf.processes.glitch_subtraction import Atom, GlitchModel

        par = self.par
        path = str(getattr(par, "GlitchAtomsFrom", None) or _ON["GlitchAtomsFrom"])
        par.GlitchAtomsFrom = path
        par.OnlineRun = not path
        if not path:
            return None
        atoms = [Atom(**row) for row in pd.read_csv(path).to_dict("records")]
        rate = float(par.resampling)
        for atom in atoms:
            if abs(atom.rate - rate) > 1e-9 * rate:
                raise ValueError(f"GlitchAtomsFrom {path} holds atoms fitted at {atom.rate} Hz; "
                                 f"this run conditions to {rate} Hz")
        par.GlitchAtomsLoaded = len(atoms)
        par.GlitchAtomsBlocks = 0
        logging.warning(f"online: {len(atoms)} glitch atoms of an offline run subtracted from the "
                        f"conditioned stream ({path}); this run is not an online run")
        return GlitchModel(atoms)

    def _filter_of(self, ar, now):
        """The whitening filter of a model in this mode (no warm-up)."""
        if self.mode == "causal":
            return CausalPredictionError(ar, np.zeros(0))
        return LookaheadWhitening(ar, self.par.ZeroPhaseDuration, float(self.par.resampling), now,
                                  self._held, self._cut)

    @staticmethod
    def _whitened_stretch(filt, x):
        """A stretch of the conditioned stream through a filter, in units of
        its scale, where the filter reached real data on every side."""
        from scipy.signal import fftconvolve

        if isinstance(filt, CausalPredictionError):
            return lfilter(filt.taps, [1.0], x)[filt.taps.size - 1:] / filt.sigma
        return fftconvolve(x, filt.taps, mode="valid") / filt.sigma

    def _stretch_quality(self, w, start, current, seeds_out=None):
        """The quality rule on a whitened stretch: its census (no transient
        reaching `GlitchTrigger`) and, against the current model, its power
        in each octave from `GlitchCensusLow` over that of white noise,
        within ``[1 / ARFitLevelRatio, ARFitLevelRatio]`` (with
        `ARFitLevelCheck`; the levels are recorded either way).
        An empty whitened stretch (shorter than the filter) fails.

        :param seeds_out: a list the census seeds (`glitch_seeds`) are
            appended to, or None.
        """
        from wdf.processes.glitch_subtraction import glitch_seeds

        par, rate, cs = self.par, float(self.par.resampling), self._fit_census
        seeds = glitch_seeds(w, start, rate, **cs.seeds()) if w.size else []
        if seeds_out is not None:
            seeds_out.extend(seeds)
        peak = max((sd["peak"] for sd in seeds), default=0.0)
        ratios = self._octave_levels(w) if current is not None else []
        lo = min(ratios) if ratios else float("nan")
        hi = max(ratios) if ratios else float("nan")
        level_ok = (not par.ARFitLevelCheck or not ratios
                    or (lo >= 1.0 / par.ARFitLevelRatio and hi <= par.ARFitLevelRatio))
        return dict(census_peak=float(peak), census_transients=len(seeds), level_min=lo,
                    level_max=hi, passed=bool(w.size and not seeds and level_ok))

    def _octave_levels(self, w):
        """The power of a whitened stretch in each octave from
        `GlitchCensusLow` up, over that of white noise of unit variance; an
        empty list for an empty stretch."""
        from wdf.processes.census import band_stream, octave_bands

        rate, cs = float(self.par.resampling), self._fit_census
        if not w.size:
            return []
        nyquist = 0.5 * rate
        return [float(np.mean(band_stream(w, rate, band, cs.order) ** 2)) / ((band[1] - band[0]) / nyquist)
                for band in octave_bands(rate, cs.low)]

    def _own_level(self, q, x, ar, filt, now):
        """With `ARFitOwnLevelCheck`: the stretch `x` whitened by the model
        fitted on it (`ar`, its filter `filt` in the "zerophase" mode), each
        octave's power over white within ``[1 / ARFitOwnLevelRatio,
        ARFitOwnLevelRatio]``. Writes ``own_level_min``, ``own_level_max``
        and ``own_level_ok`` into the quality record `q`, and fails it when
        the check fails. Without the check `q` is returned unchanged.
        """
        par = self.par
        if not par.ARFitOwnLevelCheck:
            return q
        ratios = self._octave_levels(self._whitened_stretch(filt or self._filter_of(ar, now), x))
        lo = min(ratios) if ratios else float("nan")
        hi = max(ratios) if ratios else float("nan")
        ok = bool(ratios) and lo >= 1.0 / par.ARFitOwnLevelRatio and hi <= par.ARFitOwnLevelRatio
        q.update(own_level_min=lo, own_level_max=hi, own_level_ok=ok)
        q["passed"] = bool(q["passed"] and ok)
        return q

    def _judge(self, x, fit_start, judge, current, seeds_out=None):
        """`_stretch_quality` of the stretch `x` (from `fit_start`) whitened
        by the filter `judge`, where it reached real data on every side."""
        rate = float(self.par.resampling)
        w = self._whitened_stretch(judge, x)
        offset = (x.size - w.size) / rate if self.mode == "causal" else 0.5 * (x.size - w.size) / rate
        return self._stretch_quality(w, fit_start + offset, current, seeds_out)

    def _gaps(self, fit_start, fit_end, seeds):
        """With `ARFitSubStretch`: the contiguous stretches of
        ``[fit_start, fit_end]`` outside every census seed (the wider of its
        census span ``[first, last]`` and its extent ``centre +-
        half_width``, padded by `ARFitExcludePad`), at least
        `ARFitMinimumLearn` long, best first by the rule ("latest": latest
        end, then longest; "longest": longest, then latest end).

        :return: list of (start, end), GPS.
        """
        par, rate = self.par, float(self.par.resampling)
        pad = par.ARFitExcludePad
        cut = sorted((max(fit_start, min(s["first"], s["centre"] - s["half_width"]) - pad),
                      min(fit_end, max(s["last"], s["centre"] + s["half_width"]) + pad))
                     for s in seeds)
        gaps, at = [], fit_start
        for a, b in cut:
            if a > at:
                gaps.append((at, a))
            at = max(at, b)
        if fit_end > at:
            gaps.append((at, fit_end))
        gaps = [g for g in gaps if g[1] - g[0] >= par.ARFitMinimumLearn - 0.5 / rate]
        if par.ARFitSubStretch == "latest":
            return sorted(gaps, key=lambda g: (-g[1], -(g[1] - g[0])))
        return sorted(gaps, key=lambda g: (-(g[1] - g[0]), -g[1]))

    def _sub_stretch(self, past, past_start, now, gap, candidate, current):
        """Fit on one sub-stretch of a candidate and judge it: by the current
        model for a refit, by its own for the first fit. The samples are
        used as they are (no zeroing, no taper); the sub-stretch lies inside
        its candidate, so it ends at or before ``now - ARFitGap``.

        :param candidate: (index, start, end) of the candidate it is cut from.
        :return: tuple -- (fit_start, fit_end, model, filter or None, quality).
        """
        rate = float(self.par.resampling)
        j, c0, c1 = candidate
        a = int(round((gap[0] - past_start) * rate))
        b = int(round((gap[1] - past_start) * rate))
        fit_start, fit_end = past_start + a / rate, past_start + b / rate
        x = past[a:b]
        ar = fit_autoregressive(x, fit_start, rate, self.par.ARorder)
        filt = self._filter_of(ar, now) if self.mode == "zerophase" else None
        judge = current if current is not None else (filt or self._filter_of(ar, now))
        q = self._own_level(self._judge(x, fit_start, judge, current), x, ar, filt, now)
        q.update(candidate=j, substretch=True, candidate_start=float(c0), candidate_end=float(c1),
                 excluded_s=float((c1 - c0) - (fit_end - fit_start)))
        return fit_start, fit_end, ar, filt, q

    def _try_sub_stretches(self, past, past_start, now, failed, current):
        """With `ARFitSubStretch`: of the failed candidates that hold census
        seeds, the best sub-stretch of each (`_gaps`), tried best first
        across candidates by the same rule; the first that passes the
        quality rule, or None.

        :param failed: list of (index, start, end, seeds).
        """
        options = []
        for j, c0, c1, seeds in failed:
            if seeds:
                gaps = self._gaps(c0, c1, seeds)
                if gaps:
                    options.append((gaps[0], (j, c0, c1)))
        if self.par.ARFitSubStretch == "latest":
            options.sort(key=lambda o: (-o[0][1], -(o[0][1] - o[0][0])))
        else:
            options.sort(key=lambda o: (-(o[0][1] - o[0][0]), -o[0][1]))
        for gap, candidate in options:
            chosen = self._sub_stretch(past, past_start, now, gap, candidate, current)
            self._sub_tried.append(chosen[4])
            if chosen[4]["passed"]:
                chosen[4]["accepted"] = True
                logging.info(f"online: fit sub-stretch {chosen[0]:.1f}-{chosen[1]:.1f} of the "
                             f"candidate {candidate[1]:.1f}-{candidate[2]:.1f} "
                             f"({chosen[4]['excluded_s']:.1f} s left out around census transients)")
                return chosen
        return None

    @staticmethod
    def _full(q, fit_start, fit_end, rule):
        """A full candidate's quality record, with the sub-stretch columns
        when `ARFitSubStretch` is on."""
        if rule != "none":
            q.update(substretch=False, candidate_start=float(fit_start),
                     candidate_end=float(fit_end), excluded_s=0.0)
        return q

    def _first_stretch(self, past, past_start, now):
        """The first model's stretch: the `learn` seconds ending `ARFitGap`
        before `now`, judged by its own model's whitening. When it fails the
        rule and holds census transients, with `ARFitSubStretch` its best
        sub-stretch between them is fitted and judged by its own model, and
        taken if it passes. Otherwise the search waits `ARFitStep` seconds
        and judges the stretch then ending, up to `ARFitCandidates`
        stretches; then it takes the full candidate of smallest census peak
        (with `ARFitOwnLevelCheck`, among those whose own level passes, when
        any does). None while waiting."""
        par, rate = self.par, float(self.par.resampling)
        tried = self._first_tried
        if tried and now < tried[-1][1] + par.ARFitGap + par.ARFitStep - 0.5 / rate:
            return None
        fit_end = now - par.ARFitGap
        fit_start = fit_end - par.learn
        a = int(round((fit_start - past_start) * rate))
        b = int(round((fit_end - past_start) * rate))
        if a < 0 or b > past.size:
            raise ValueError(f"the past held from {past_start} does not cover the fit stretch "
                             f"{fit_start}-{fit_end}")
        x = past[a:b]
        ar = fit_autoregressive(x, fit_start, rate, par.ARorder)
        filt = self._filter_of(ar, now) if self.mode == "zerophase" else None
        if not par.ARFitQuality:
            return fit_start, fit_end, ar, filt, dict(candidate=0, accepted=True)
        seeds = []
        q = self._judge(x, fit_start, filt or self._filter_of(ar, now), None, seeds)
        q = self._own_level(q, x, ar, filt, now)
        q.update(candidate=len(tried))
        self._full(q, fit_start, fit_end, par.ARFitSubStretch)
        tried.append((fit_start, fit_end, ar, filt, q))
        if q["passed"]:
            q["accepted"] = True
            return tried[-1]
        if par.ARFitSubStretch != "none":
            sub = self._try_sub_stretches(past, past_start, now,
                                          [(len(tried) - 1, fit_start, fit_end, seeds)], None)
            if sub is not None:
                return sub
        if len(tried) < par.ARFitCandidates:
            logging.warning(f"online: the fit stretch {fit_start:.1f}-{fit_end:.1f} holds a "
                            f"transient (census peak {q['census_peak']:.1f}); the search waits "
                            f"{par.ARFitStep:g} s for the next one")
            return None
        pool = [c for c in tried if c[4].get("own_level_ok", True)] or tried
        best = min(pool, key=lambda c: c[4]["census_peak"])
        best[4]["accepted"] = True
        logging.warning(f"online: no fit stretch passed the quality rule; the first model is "
                        f"fitted on {best[0]:.1f}-{best[1]:.1f}, census peak "
                        f"{best[4]['census_peak']:.1f}")
        if best is not tried[-1] and self.mode == "zerophase":
            best = best[:3] + (self._filter_of(best[2], now), best[4])
        return best

    def _choose_stretch(self, past, past_start, now):
        """The stretch of the past a model is fitted on, the model and its
        filter; None for a refit with no stretch passing the rule, which
        keeps the current model.

        With `ARFitQuality` each candidate is whitened, by the
        current model for a refit and by its own for the first fit, and must
        hold no census transient reaching `GlitchTrigger`; a refit's candidate
        must also keep each octave's power, through the current model, within
        `ARFitLevelRatio` of white (`ARFitLevelCheck`). With
        `ARFitOwnLevelCheck` every candidate must also keep each octave's
        power, through its own model, within `ARFitOwnLevelRatio` of white
        (`_own_level`). The first fit takes, when none passes, the candidate
        of smallest census peak among those that pass the own-level check,
        or among all when none does.

        With `ARFitSubStretch` "latest" or "longest" a refit
        whose full candidates all fail then tries, in the candidates that
        hold census transients, the contiguous stretch between them
        (`_gaps`, at least `ARFitMinimumLearn` long), fitted on those samples
        alone and judged by the same rule. Without `ARFitQuality` no
        candidate is judged, so no sub-stretch is taken.

        A refit with none passing writes one rejected row: ``census_peak``
        (the smallest), and per candidate, ";"-joined in candidate order,
        ``candidate_census_peaks``, ``candidate_level_min`` and
        ``candidate_level_max``, and the sub-stretches tried.

        :return: tuple -- (fit_start, fit_end, model, filter or None, quality
            record) or None.
        """
        par, rate = self.par, float(self.par.resampling)
        current = self._model
        if current is None:
            return self._first_stretch(past, past_start, now)
        tried, failed = [], []
        for j in range(par.ARFitCandidates):
            fit_end = now - par.ARFitGap - j * par.ARFitStep
            fit_start = fit_end - par.learn
            a = int(round((fit_start - past_start) * rate))
            b = int(round((fit_end - past_start) * rate))
            if a < 0 or b > past.size:
                if j == 0:
                    raise ValueError(f"the past held from {past_start} does not cover the fit "
                                     f"stretch {fit_start}-{fit_end}")
                break
            x = past[a:b]
            ar = fit_autoregressive(x, fit_start, rate, par.ARorder)
            filt = self._filter_of(ar, now) if self.mode == "zerophase" else None
            if not par.ARFitQuality:
                return fit_start, fit_end, ar, filt, dict(candidate=j, accepted=True)
            seeds = []
            q = self._judge(x, fit_start, current, current, seeds)
            q = self._own_level(q, x, ar, filt, now)
            q.update(candidate=j)
            self._full(q, fit_start, fit_end, par.ARFitSubStretch)
            tried.append((fit_start, fit_end, ar, filt, q))
            failed.append((j, fit_start, fit_end, seeds))
            if q["passed"]:
                q["accepted"] = True
                return fit_start, fit_end, ar, filt, q
        self._sub_tried = []
        if par.ARFitSubStretch != "none":
            sub = self._try_sub_stretches(past, past_start, now, failed, current)
            if sub is not None:
                return sub

        def joined(key, rows):
            return ";".join(f"{r[key]:.6g}" for r in rows)

        qs = [t[4] for t in tried]
        row = dict(emitted_at=self.now, fit_start=float("nan"), fit_end=float("nan"),
                   sigma=float("nan"), accepted=False, candidates=len(tried),
                   census_peak=min(q["census_peak"] for q in qs),
                   candidate_census_peaks=joined("census_peak", qs),
                   candidate_level_min=joined("level_min", qs),
                   candidate_level_max=joined("level_max", qs))
        if par.ARFitOwnLevelCheck:
            row.update(candidate_own_level_min=joined("own_level_min", qs),
                       candidate_own_level_max=joined("own_level_max", qs))
        if par.ARFitSubStretch != "none":
            subs = self._sub_tried
            row.update(substretches_tried=len(subs),
                       substretch_census_peaks=joined("census_peak", subs),
                       substretch_level_max=joined("level_max", subs))
        if self.latency is not None:
            row["data_time"] = self.now - self.latency
        self.result.refits.append(row)
        logging.warning(f"online: no stretch of the past passed the quality rule at {now:.1f}; "
                        "the current model is kept")
        return None

    def _condition(self, ds, raw, t):
        """The conditioned samples a read releases and the time of the first:
        at once in the causal band-pass, one block late in the zero-phase one
        (None while its future is arriving). With `GlitchAtomsFrom`, the
        atoms that reach them are subtracted."""
        y, start = self._band_pass(ds, raw, t)
        if y is None or self._atoms is None:
            return y, start
        model = self._atoms.evaluate(start, float(self.par.resampling), len(y))
        if model is None:
            return y, start
        self.par.GlitchAtomsBlocks += 1
        return np.asarray(y, dtype=float) - model, start

    @staticmethod
    def _band_pass(ds, raw, t):
        """`_condition` without the atoms: the band-pass and decimation."""
        if ds.phase == "causal":
            return ds.process_array(raw, t)
        from wdf.processes.BandPassDownSampling import SV_to_array
        from wdf.structures.array2SeqView import array2SeqView

        view = array2SeqView(t, ds.sampling, len(raw))
        view.Fill(t, np.asarray(raw, dtype=float))
        out = ds.Process(view.SV)
        if out is None:
            return None, None
        return SV_to_array(out) * out.GetScale(), float(out.GetStart())

    # ------------------------------------------------------------ the run
    def segmentProcess(self, segment, source=None):
        """Run over one segment and write its outputs.

        :type segment: tuple
        :param segment: (gpsStart, gpsEnd): the analysis starts at gpsStart;
            the stream is read from ``gpsStart - ARFitContext - learn -
            ARFitGap``.
        :type source: ArraySource, FrameSource or None
        :param source: the strain; `FrameSource(file, channel)` when None.
        :return: OnlineResult
        """
        par = self.par
        gps_start, gps_end = float(segment[0]), float(segment[1])
        ID = f"{par.channel}_{int(gps_start)}"
        self.dir = f"{par.outdir}{par.run}/{par.itf}/{ID}/"
        os.makedirs(self.dir, exist_ok=True)
        par.dir, par.ID, par.gps, par.gpsStart = self.dir, ID, gps_start, gps_start
        if source is None:
            source = FrameSource(par.file, par.channel)
        result = self.process(source, gps_start, gps_end)
        self._write(result)
        return result

    def _start_search(self, origin, sigma):
        """The searches and the ridge's state, from `origin` on."""
        from wdf.analysis.ridge_tracking import CausalBackground, StreamingCells, StreamingRidge

        par = self.par
        par.AnalysisStart = origin
        self._searching = True
        par.sigma = sigma
        if self.census_settings is not None:
            from wdf.processes.causal_census import CausalCensus

            self._census = CausalCensus(self.census_settings, float(par.resampling))
        if self.reconstruction == "track":
            from wdf.observers.TrackObserver import TrackObserver

            self._tracker = TrackObserver(self.track_settings, float(par.resampling),
                                          getattr(par, "itf", None))
        self._searches_on, self._writers = self._searches(sigma)
        st = self._ridge_state
        if par.Ridge:
            rs = st["rs"]
            st["cells"] = StreamingCells(rs, origin, float(par.resampling))
            st["background"] = CausalBackground(rs)
            st["zpast"] = deque(maxlen=rs.slots(rs.background_s))
            if rs.drift is not None and rs.xdrop is not None:
                st["ridge"] = StreamingRidge(rs, st["cells"].origin)
            if self._tracker is not None:
                st["zrows"] = deque(maxlen=rs.max_slots)

    def _begin_warmup(self, origin, sigma):
        """The whitening starts at `origin`; the search starts `WarmupSeconds`
        (`preWhite` blocks of `len`) later, at `AnalysisStart`. With no
        warm-up it starts at `origin`."""
        par = self.par
        par.WarmupStart = float(origin)
        self._search_from = float(origin) + par.WarmupSeconds
        par.WarmupSamplesDiscarded = 0
        if par.WarmupSeconds == 0:
            self._start_search(origin, sigma)
        else:
            logging.info(f"online: warm-up of {par.preWhite} blocks of {par.len:g} s from "
                         f"{origin:.3f}, whitened and discarded; the search starts at "
                         f"{self._search_from:.3f}")

    def _feed(self, w, w_start, sigma):
        """Whitened samples from `w_start`: those of the warm-up (before
        `AnalysisStart`) are discarded, the others searched (`_consume`). The
        search starts, with scale `sigma`, at the first sample past the
        warm-up."""
        rate = float(self.par.resampling)
        if not self._searching:
            k = int(round((self._search_from - w_start) * rate))
            if k >= w.size:
                self.par.WarmupSamplesDiscarded += int(w.size)
                return
            k = max(k, 0)
            self.par.WarmupSamplesDiscarded += k
            w, w_start = w[k:], w_start + k / rate
            self._start_search(w_start, sigma)
        self._consume(w, w_start)

    def _consume(self, w, w_start):
        """Search a whitened chunk and run the ridge over it."""
        from dataclasses import replace

        from wdf.analysis.ridge_tracking import StreamingRidge, calibrate_drift, ridge_waveform

        par, rate = self.par, float(self.par.resampling)
        if self._census is not None:
            for row in self._census.push(w, w_start):
                row["emitted_at"] = self.now
                if self.latency is not None:
                    row["data_time"] = self.now - self.latency
                self.result.census.append(row)
        view = self._view(w, w_start)
        for search in self._searches_on:
            search.SetData(view)
            search.Process()
        if not par.Ridge:
            return
        st, running = self._ridge_state, self._running
        rs, cells = st["rs"], st["cells"]
        for row in cells.push(w):
            k = len(running["slot_end"])
            z = st["background"].update(row)
            ridge = st["ridge"]
            if (ridge is not None and self._tracker is not None and self._track_calibrated is None
                    and np.all(np.isfinite(z))):
                # A drift given for the ridge leaves its background unread:
                # the track's calibration reads it.
                st["zpast"].append(z)
            if ridge is None and np.all(np.isfinite(z)):
                st["zpast"].append(z)
                if len(st["zpast"]) >= rs.slots(rs.background_min_s):
                    b, x = calibrate_drift(np.array(st["zpast"]), rs)
                    rs = replace(rs, drift=rs.drift if rs.drift is not None else b,
                                 xdrop=rs.xdrop if rs.xdrop is not None else x)
                    st["rs"] = rs
                    par.RidgeDriftUsed, par.RidgeXDropUsed = rs.drift, rs.xdrop
                    par.RidgeCalibratedAt = self.now
                    st["ridge"] = StreamingRidge(rs, cells.origin + (k + 1) * rs.slot_s)
                score, state = np.nan, -1
            elif ridge is not None:
                for c in ridge.update(z, row):
                    row_out = c.row()
                    starts, coeffs, sigmas = cells.held()
                    if starts.size and starts[0] <= c.t_start:
                        _, _, energy = ridge_waveform(c, coeffs, sigmas, starts, rate,
                                                      ridge.t0, rs)
                    else:
                        energy = float("nan")
                    row_out.update(emitted_at=self.now, latency=self.now - c.t_end,
                                   waveform_energy=energy, search=par.SearchName)
                    if self.latency is not None:
                        row_out["data_time"] = self.now - self.latency
                    self.result.candidates.append(row_out)
                best = int(np.argmax(ridge.H))
                score, state = float(ridge.H[best]), best
            else:
                score, state = np.nan, -1
            running["slot_end"].append(cells.origin + (k + 1) * rs.slot_s)
            running["score"].append(score)
            running["state"].append(state)
            running["emitted_at"].append(self.now)
            if self.latency is not None:
                running["data_time"].append(self.now - self.latency)
            if self._tracker is not None:
                st["zrows"].append((k, z, row))
        if self._tracker is not None:
            self._drain_tracks()

    def _drain_tracks(self):
        """The tracks whose seeds' slices of the map are complete."""

        st, par = self._ridge_state, self.par
        cells = st["cells"]
        need = self.track_settings.ridge.calibration_steps + 2
        if (self._track_calibrated is None and st["ridge"] is not None
                and (len(st["zpast"]) >= need or (self.track_settings.ridge.drift is not None
                                                   and self.track_settings.ridge.xdrop is not None))):
            from wdf.analysis.track_reconstruction import calibrated as _calibrated

            # The track's drift and X-drop, with its own penalty, on the past
            # background the streaming ridge was calibrated on.
            self._track_calibrated = _calibrated(self.track_settings, np.array(st["zpast"]))
            tr = self._track_calibrated.ridge
            par.TrackDriftUsed, par.TrackXDropUsed = tr.drift, tr.xdrop
        calibrated = self._track_calibrated
        rows, waveforms = self._tracker.drain(cells.origin, cells.next_slot, list(st["zrows"]),
                                              cells.held(), calibrated)
        for row in rows:
            row.update(emitted_at=self.now, latency=self.now - row["seed_end"],
                       search=par.SearchName)
            if self.latency is not None:
                row["data_time"] = self.now - self.latency
            self.result.tracks.append(row)
        self.result.track_waveforms.update(waveforms)

    def process(self, source, gps_start, gps_end):
        """Run over ``[gps_start, gps_end)`` without writing, unless
        `segmentProcess` set an output folder.

        :return: OnlineResult
        """
        from wdf.analysis.ridge_tracking import RidgeSettings
        from wdf.processes.BandPassDownSampling import BandPassDownSampling

        par = self.par
        if not hasattr(self, "dir"):
            self.dir = None
        par.gps = getattr(par, "gps", None) or gps_start
        self.result = OnlineResult()
        self._model, self._first_tried, self._sub_tried = None, [], []
        self._reused = self._load_reused()
        self._atoms = self._load_glitch_atoms()
        rate = float(par.resampling)
        ds = BandPassDownSampling(par)
        par.BandPassFilter, par.BandPassPassband = ds.family, list(ds.passband())
        if getattr(ds, "lowpass_order", None) is not None:
            par.LowPassOrder = int(ds.lowpass_order)
            par.AliasAttenuationReached = ds.alias_attenuation_db()
        if par.ARFitContext * ds.sampling < ds.padlen:
            raise ValueError(f"ARFitContext {par.ARFitContext} s is shorter than the band-pass's "
                             f"settling, {ds.padlen / ds.sampling:.3f} s")
        self._held = {}
        if self.mode == "zerophase" and par.HoldOutsideBand:
            from wdf.processes.wdfUnitDSWorker import DEFAULT_PASSBAND_LEVEL_DB
            from wdf.processes.zero_phase_whitening import DEFAULT_BAND_BLEND_HZ

            par.PassbandLevel = float(getattr(par, "PassbandLevel", DEFAULT_PASSBAND_LEVEL_DB))
            par.BandEdgeBlend = float(getattr(par, "BandEdgeBlend", DEFAULT_BAND_BLEND_HZ))
            band = ds.passband(par.PassbandLevel)
            par.Passband = list(band)
            self._held = dict(band=band, blend=par.BandEdgeBlend)
        block = float(par.len)
        back = (par.ARFitCandidates - 1) * par.ARFitStep
        t_read = gps_start - par.ARFitContext - par.learn - par.ARFitGap
        keep_s = par.learn + par.ARFitGap + par.ARWarmup / rate + block + back
        if self.mode == "zerophase":
            keep_s = max(keep_s, 2.0 * par.WhiteningLookahead_s + block) + block
        self._ridge_state = dict(rs=RidgeSettings.from_parameters(par, rate) if par.Ridge else None,
                                 cells=None, background=None, zpast=None, ridge=None)
        self._searches_on, self._writers = [], []
        self._tracker = None
        self._track_calibrated = None
        self._running = dict(slot_end=[], score=[], state=[], emitted_at=[])
        if self.mode == "zerophase":
            self._running["data_time"] = []
        past, past_start = np.zeros(0), None
        self._search_from, self._searching = None, False
        par.WarmupStart = None
        whitener = None
        filters, released, in_search = [], None, None
        next_refit = None
        started = time.time()
        t = t_read
        while t < gps_end:
            try:
                raw = source.read(t, block)
            except EOFError as error:
                logging.warning(f"online: stopping at {t}: {error}")
                break
            y, y_start = self._condition(ds, raw, t)
            t += block
            self.now = t
            if y is None:
                continue
            past_start = y_start if past_start is None else past_start
            past = np.concatenate([past, y])
            excess = past.size - int(round(keep_s * rate))
            if excess > 0:
                past, past_start = past[excess:], past_start + excess / rate
            if self.mode == "causal":
                if whitener is None:
                    if self.now < gps_start:
                        continue
                    whitener = self._fit(past, past_start, self.now)
                    if whitener is None:
                        continue
                    self._begin_warmup(self.now, whitener.sigma)
                    next_refit = self._next_switch(self.now)
                    continue
                w = whitener.process(y)
                self._feed(w, y_start, whitener.sigma)
                if next_refit is not None and self.now >= next_refit:
                    refit = self._fit(past, past_start, self.now)
                    if refit is not None:
                        whitener = refit
                        for search in self._searches_on:
                            search.parameters.sigma = whitener.sigma
                    next_refit = self._next_switch(next_refit)
                continue
            # ---- "zerophase": the conditioned stream ends at `clock`, the
            # whitened one at clock - WhiteningLookahead_s = now - Latency_s.
            clock = y_start + y.size / rate
            if abs((self.now - clock) - par.BandPassLookahead_s) > 0.5 / rate:
                raise RuntimeError(f"the conditioned stream ends at {clock}, {self.now - clock} s "
                                   f"behind the read, not BandPassLookahead_s "
                                   f"{par.BandPassLookahead_s}")
            if not filters:
                if clock < gps_start:
                    continue
                first = self._fit(past, past_start, clock)
                if first is None:
                    continue
                filters.append(first)
                released, in_search = clock, filters[0]
                self._begin_warmup(clock, filters[0].sigma)
                next_refit = self._next_switch(clock)
                continue
            ready = clock - par.WhiteningLookahead_s
            while ready - released > 0.5 / rate:
                active = [f for f in filters if f.start <= released + 0.5 / rate]
                current = active[-1]
                later = [f.start for f in filters if f.start > released + 0.5 / rate]
                end = min([ready] + later)
                a = int(round((released - past_start) * rate))
                b = int(round((end - past_start) * rate))
                if current is not in_search:
                    for search in self._searches_on:
                        search.parameters.sigma = current.sigma
                    in_search = current
                self._feed(current.apply(past, a, b), released, current.sigma)
                released = past_start + b / rate
            # keep only the filters still needed
            while len(filters) > 1 and filters[1].start <= released + 0.5 / rate:
                filters.pop(0)
            if next_refit is not None and clock >= next_refit:
                refit = self._fit(past, past_start, clock)
                if refit is not None:
                    filters.append(refit)
                next_refit = self._next_switch(next_refit)
        for writer in self._writers:
            writer.close()
        par.RefitCount = sum(1 for r in self.result.refits if r.get("accepted", True))
        par.RefitRejected = len(self.result.refits) - par.RefitCount
        par.ElapsedSeconds = time.time() - started
        if par.Ridge:
            par.RidgeSettingsUsed = {k: (list(v) if isinstance(v, tuple) else v)
                                     for k, v in self._ridge_state["rs"].record().items()}
        if self._tracker is not None:
            par.TrackSeeds = len(self._tracker.records)
            par.TrackSeedsDropped = self._tracker.dropped
            par.TrackSeedsAbsorbed = self._tracker.absorbed
            par.TrackSuperseded = self._tracker.superseded
            par.TrackSeedsCarried = self._tracker.carried
            par.TrackSeedsPending = len(self._tracker.queue)
            par.TrackCount = len(self.result.tracks)
        self.result.running = {k: np.asarray(v) for k, v in self._running.items()}
        self.result.parameters = par
        return self.result

    def _write(self, result):
        """The run's outputs beside its triggers."""
        import pandas as pd

        par, suffix = self.par, search_suffix(self.par)
        pd.DataFrame(result.triggers).to_csv(f"{self.dir}TriggerLatency{suffix}.csv", index=False)
        pd.DataFrame(result.candidates).to_csv(f"{self.dir}RidgeCandidates{suffix}.csv", index=False)
        pd.DataFrame(result.refits).to_csv(f"{self.dir}ARRefits{suffix}.csv", index=False)
        par.ARModelsFile = f"{self.dir}ARModels-{par.itf}{suffix}.h5"
        attributes = dict(ARorder=int(par.ARorder), WhiteningMode=self.mode,
                          resampling=float(par.resampling), itf=str(par.itf))
        if self.mode == "zerophase":
            attributes["ZeroPhaseDuration"] = float(par.ZeroPhaseDuration)
            attributes.update(cut_attributes(self._cut))
        save_ar_models(par.ARModelsFile, result.models, attributes)
        if self._census is not None:
            pd.DataFrame(result.census).to_csv(f"{self.dir}GlitchCensusOnline{suffix}.csv",
                                               index=False)
        np.savez(f"{self.dir}RidgeRunning{suffix}.npz", **result.running)
        if self.reconstruction == "track":
            from wdf.analysis.track_reconstruction import TRACK_EVENT_COLUMNS, save_tracks

            columns = TRACK_EVENT_COLUMNS + ["seed_end", "emitted_at", "latency", "search"] + (
                ["data_time"] if self.latency is not None else [])
            save_tracks(pd.DataFrame(result.tracks, columns=columns), result.track_waveforms,
                        f"{self.dir}TrackEvents{suffix}.csv", f"{self.dir}TrackWaveforms{suffix}.npz")
        par.dump(f"{self.dir}parametersUsed-Online{suffix}.json")
