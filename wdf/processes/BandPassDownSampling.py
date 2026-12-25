"""Band-pass and downsample, before anything is estimated from the data.

The strain is dominated by frequencies the search does not use, and modelling
noise it will not look at spends the model's order where it buys nothing. This
stage restricts the band and reduces the rate to match it, so the noise model
and the transform that follow work on the band the search actually searches.

The filter is applied so that its own settling is accounted for rather than
left in the output: a filter has a memory, and the samples that carry only that
memory are not data.
"""
__author__ = "Francesco Di Renzo, Elena Cuoco"
__project__ = "wdf"


import logging
from functools import lru_cache

from wdf.structures.array2SeqView import *
import numpy as np
from scipy.signal import butter, cheby2, sosfilt, sosfilt_zi, sosfreqz

from wdf.filtering import sosfiltfilt
from wdf.config.Parameters import low_frequency_cut
from wdf.config.constants import DB_AMPLITUDE
from wdf.config.defaults import defaults

#: The defaults of this stage: table ``[bandpass]`` of wdf/config/defaults.toml.
_BP = defaults("bandpass")

#: Default low-pass corner of the Butterworth, as a fraction of the decimated
#: Nyquist frequency (`[bandpass] LowPassCornerFraction`).
DEFAULT_LOWPASS_CORNER_FRACTION = _BP["LowPassCornerFraction"]
#: Default attenuation the Butterworth low-pass must reach, in the response the
#: data receive, at the lowest input frequency that folds onto the corner
#: (resampling - corner) (`[bandpass] AliasAttenuationDB`).
DEFAULT_ALIAS_ATTENUATION_DB = _BP["AliasAttenuationDB"]
#: Highest low-pass order the alias requirement may ask for
#: (`[bandpass] max_lowpass_order`).
MAX_LOWPASS_ORDER = _BP["max_lowpass_order"]
#: The two ways the band-pass is applied: "zero", forward and backward over a
#: block with its real past and future (`sosfiltfilt`, offline, one block of
#: latency, response ``|H|^2``); "causal", forward only with its state carried
#: across blocks (`sosfilt`, online, no read-ahead, response ``|H|`` and the
#: filter's phase).
BAND_PASS_PHASES = ("zero", "causal")


def SV_to_array(seqView):
    """Copies a py4tsa SeqView's single channel into a plain numpy array.

    :type seqView: py4tsa.tsa.SeqView_double_t
    :param seqView: sequence view to read from (channel 0 only).
    :return: numpy.ndarray -- 1-D array of length `seqView.GetSize()`.
    """
    return seqView.to_array(0)


@lru_cache(maxsize=_BP["response_cache"])
def _section_response(sections, sampling, power, freq):
    """The gain of second-order sections, dB, kept for the filters built again
    with the same design.

    :type sections: tuple[tuple[float]]
    :param sections: the sections, one per row.
    :type sampling: float
    :param sampling: sampling frequency, Hz.
    :type power: float
    :param power: 2 for the response ``|H|^2``, 1 for ``|H|``.
    :type freq: tuple[float]
    :param freq: frequencies, Hz.
    :return: numpy.ndarray -- the gain, dB, read-only.
    """
    _, response = sosfreqz(np.array(sections), worN=np.array(freq), fs=sampling)
    gain = DB_AMPLITUDE * np.log10(np.abs(response) ** power + 1e-300)
    gain.setflags(write=False)
    return gain


def settling_length(sos, sampling, floor=_BP["settling_floor"], limit_s=_BP["settling_limit_s"]):
    """How many samples the filter needs before its response has decayed.

    Measured from the impulse response rather than assumed from the order: a
    steep filter close to Nyquist rings far longer than its order suggests, and
    this length is the context a block needs on each side.

    The floor is set by what happens downstream, not by what looks negligible
    here. Whitening against a high-order autoregressive model applies its
    largest gain at the band edges, which is exactly where the conditioning
    residual lives, so a residual small enough to ignore in the conditioned data
    can still dominate the block edges once whitened, where it reads as a short
    broadband burst. The default is therefore well below what the conditioned
    data alone would justify.

    :type sos: numpy.ndarray
    :param sos: second-order sections.
    :type sampling: float
    :param sampling: sampling frequency, Hz.
    :type floor: float
    :param floor: fraction of the peak below which the response is spent.
    :type limit_s: float
    :param limit_s: longest response to look for, seconds.
    :return: int -- samples until the response has decayed below `floor`.
    """
    impulse = np.zeros(int(limit_s * sampling))
    impulse[0] = 1.0
    response = np.abs(sosfilt(sos, impulse))
    peak = response.max()
    if peak <= 0.0:
        return 1
    above = np.flatnonzero(response > floor * peak)
    return int(above[-1]) + 1 if above.size else 1


def discard_edges(view, seconds):
    """A view without `seconds` of samples at each end.

    What a filter run over a stretch in one shot leaves at the stretch's two
    ends is its own settling, not data: the band-pass started from an assumed
    boundary rather than from the samples that preceded it. When the stretch
    was read with real data on each side of the part that is wanted, dropping
    those sides leaves only samples the filter reached already settled.

    :type view: py4tsa.tsa.SeqView_double_t
    :param view: the filtered stretch.
    :type seconds: float
    :param seconds: seconds dropped at each end.
    :return: py4tsa.tsa.SeqView_double_t -- the remaining samples, starting at
        the time of the first one kept, taken from `view`'s own start.
    :raises ValueError: if nothing would remain.
    """
    interval = view.GetSampling()
    drop = round(float(seconds) / interval)
    size = view.GetSize()
    if 2 * drop >= size:
        raise ValueError(f"dropping {drop} samples at each end of {size} leaves nothing")
    kept = SV_to_array(view)[drop:size - drop]
    start = view.GetStart() + drop * interval
    out = array2SeqView(start, 1.0 / interval, kept.size)
    out.Fill(start, kept)
    return out.SV


class BandPassDownSampling(object):
    """
    Band-pass, then decimate.

    `Parameters.BandPassPhase` chooses the form (`BAND_PASS_PHASES`): "zero"
    (the default) filters each block forward and backward with its real past
    and future, offline; "causal" filters forward only and carries the state
    from block to block, online, emitting each block as soon as it is read.

    Over a stream, drive this through `read_conditioned` rather than calling
    `Process` once per read: a block is emitted only once the data following it
    has arrived, so `Process` returns None until then.
    """

    def __init__(self, Parameters, order=None, low_freq_hp=None, padlen=None,
                 estimation=False, stopband_attenuation_db=_BP["stopband_attenuation_db"]):
        """
        The constructor

        :type Parameters: dict
        :param Parameters: The dictionary containing list of parameters
        :type order: int
        :order : the filter order; if None (the default), taken from
            `Parameters.FilterOrder`, falling back to `[bandpass] FilterOrder`
            of wdf/config/defaults.toml if that is unset. Pass a number to
            override the configured value.
        :type stopband_attenuation_db: float
        :stopband_attenuation_db: attenuation reached at the band edges, in dB
            (default: `[bandpass] stopband_attenuation_db`).
            This is what suppresses aliasing: everything above the decimated
            Nyquist folds back into the analysed band, so the attenuation
            reached before it is the only thing keeping it out.
        :type padlen: int
        :padlen: samples of real future data the backward pass settles over
            before it reaches the stretch being emitted. Measured from the
            impulse response when None; it must not exceed the read block, since
            it is taken from the block that follows the one emitted.
        """
        try:
            self.sampling = int(Parameters.sampling)
        except ValueError:
            logging.error("sampling not defined")
        try:
            self.resampling = int(Parameters.resampling)
        except ValueError:
            logging.error("Resampling  not defined")
        try:
            self.ResamplingFactor = int(Parameters.ResamplingFactor)
        except ValueError:
            logging.error("Resampling factor not defined")

        self.nyquist_frequency = 0.5 * self.sampling
        self.cutoff_frequency = _BP["cheby2_cutoff_fraction"] * (self.nyquist_frequency
                                                                 / self.ResamplingFactor)
         
        self.low_freq_hp = (low_frequency_cut(Parameters) if low_freq_hp is None
                            else float(low_freq_hp))

        if order is None:
            order = getattr(Parameters, "FilterOrder", None)
        self.order = _BP["FilterOrder"] if order is None else int(order)
        self.stopband_attenuation_db = float(stopband_attenuation_db)
        self.family = str(getattr(Parameters, "BandPassFilter", None) or _BP["BandPassFilter"])
        self.phase = str(getattr(Parameters, "BandPassPhase", None) or _BP["BandPassPhase"]).lower()
        if self.phase not in BAND_PASS_PHASES:
            raise ValueError(f"BandPassPhase {self.phase!r}: use one of {BAND_PASS_PHASES}")

        if self.family == "cheby2":
            # Apply a low-pass filter to the data to prevent aliasing. Chebyshev
            # type II is flat in the pass band, with its ripple confined to the
            # stop band where nothing is read, and it reaches full attenuation at
            # the edges given here rather than merely starting to roll off there.
            self.sos = cheby2(self.order, self.stopband_attenuation_db,
                              [self.low_freq_hp, self.cutoff_frequency],
                              fs=self.sampling, btype='bandpass', output='sos')
        elif self.family == "butterworth":
            # A Butterworth high-pass cascaded with a Butterworth low-pass. The
            # Chebyshev's zeros lie on the unit circle inside the decimated band
            # (below the low edge and between its high edge and the decimated
            # Nyquist); an all-pole noise model cannot follow a spectral zero,
            # so each one comes out of the whitening as a notch. Here the only
            # zeros are at DC and at the input Nyquist, the corners are -3 dB
            # points of each pass (-6 dB of the |H|^2 the data receive), and the
            # response settles in a third of the time. Aliasing is kept out by
            # the low-pass's roll-off above the decimated Nyquist, which the
            # low-pass order and corner must leave deep enough there.
            self.highpass_order = int(getattr(Parameters, "HighPassOrder", None)
                                      or _BP["HighPassOrder"])
            # The corner and the order must leave the low-pass deep enough from
            # the lowest input frequency that folds below the corner. A steeper
            # edge buys nothing in band, because the full-band whitening undoes
            # the band-pass there; a lower order or a higher corner lets the
            # folded power through the top of the band.
            corner = getattr(Parameters, "LowPassCorner", _BP["LowPassCorner"])
            fraction = getattr(Parameters, "LowPassCornerFraction", None)
            self.corner_fraction = (DEFAULT_LOWPASS_CORNER_FRACTION if fraction is None
                                    else float(fraction))
            self.cutoff_frequency = (self.corner_fraction * 0.5 * self.resampling
                                     if corner is None else float(corner))
            if not self.low_freq_hp < self.cutoff_frequency < 0.5 * self.resampling:
                raise ValueError(
                    f"low-pass corner {self.cutoff_frequency} Hz must lie between the "
                    f"high-pass corner {self.low_freq_hp} Hz and the decimated Nyquist "
                    f"{0.5 * self.resampling} Hz")
            required = getattr(Parameters, "AliasAttenuationDB", None)
            self.alias_requirement_db = (DEFAULT_ALIAS_ATTENUATION_DB if required is None
                                         else float(required))
            if corner is None:
                Parameters.LowPassCornerFraction = self.corner_fraction
            Parameters.AliasAttenuationDB = self.alias_requirement_db
            highpass = butter(self.highpass_order, self.low_freq_hp, btype='highpass',
                              fs=self.sampling, output='sos')
            given = getattr(Parameters, "LowPassOrder", _BP["LowPassOrder"])
            if given is None:
                self.lowpass_order = self._order_for_alias(highpass)
            else:
                self.lowpass_order = int(given)
            self.sos = np.vstack([
                highpass,
                butter(self.lowpass_order, self.cutoff_frequency, btype='lowpass',
                       fs=self.sampling, output='sos')])
            if self.alias_attenuation_db() < self.alias_requirement_db:
                raise ValueError(
                    f"a low-pass of order {self.lowpass_order} at {self.cutoff_frequency:.1f} Hz "
                    f"attenuates by {self.alias_attenuation_db():.1f} dB at "
                    f"{self.alias_frequency:.1f} Hz, the lowest input frequency that folds "
                    f"onto the corner, less than the {self.alias_requirement_db:.1f} dB "
                    f"AliasAttenuationDB asks; raise LowPassOrder or leave it unset")
        else:
            raise ValueError(f"BandPassFilter {self.family!r}: use 'cheby2' or 'butterworth'")
        self.estimation=estimation
        

        # Measured from this filter's own impulse response, not fixed: a value
        # tuned to a gentler filter is one a steeper one rings past, which puts
        # the unsettled transient into the emitted block.
        if padlen is None:
            self.padlen = settling_length(self.sos, self.sampling)
        else:
            self.padlen = int(padlen)

        # Blocks read but not yet emitted, and the stretch already emitted.
        self.pending = []
        self.history = np.zeros(0)
        # The causal form's state, carried from one block to the next.
        self.state = None

        if self.family == "cheby2":
            design = (f"cheby2 order {self.order}, {self.stopband_attenuation_db:.0f} dB "
                      f"at {self.low_freq_hp:.1f}-{self.cutoff_frequency:.1f} Hz")
        else:
            design = (f"butterworth high-pass {self.highpass_order} at {self.low_freq_hp:.1f} Hz, "
                      f"low-pass {self.lowpass_order} at {self.cutoff_frequency:.1f} Hz "
                      f"({self.alias_attenuation_db():.1f} dB from {self.alias_frequency:.1f} Hz)")
        design += f", {self.phase} phase"
        low, high = self.passband()
        logging.info(
            "BandPassDownSampling: %d -> %d Hz, %s, -3 dB passband %.1f-%.1f Hz, "
            "settling %d samples (%.3f s)",
            self.sampling, self.resampling, design, low, high,
            self.padlen, self.padlen / self.sampling)

    def Process(self, data):
        """
        The method for the downsampling the data.

        With `estimation=True` the block is complete in itself, so it is
        band-passed with `sosfiltfilt` and decimated in one shot. Its two ends
        then carry the filter's settling from an odd extension of a few dozen
        samples rather than from real data; a caller that needs settled samples
        reads real data on each side and drops it with `discard_edges`, as the
        worker does for the stretch the noise model is fitted on.

        Otherwise a block is filtered only once `padlen` samples of what follows
        it have been read. `sosfiltfilt` is then applied to the block together
        with its real past and its real future, and only the middle is kept, so
        the result is what filtering the whole stream at once would give there.
        None is returned while the future is still arriving, however many reads
        that takes.

        The cost is one block of latency, stated in `latency_s` and carried by
        the timestamps. It is not optional: a block cannot be filtered with zero
        phase before the filter has seen what follows it, and the residual left
        by assuming a boundary instead is small in the conditioned data but is
        amplified by the whitening, which applies its largest gain exactly at
        the band edges where that residual lives.

        :type data: py4tsa.tsa.SeqView_double_t
        :param data: input data chunk at the original sampling rate.
        :return: py4tsa.tsa.SeqView_double_t or None -- band-passed, decimated
            data at `self.resampling` Hz, or None while the future is filling.
        """
        y = SV_to_array(data)
        start = data.GetStart()

        if self.estimation:
            if self.phase == "causal":
                y_ds = sosfilt(self.sos, y)[::self.ResamplingFactor]
            else:
                y_ds = sosfiltfilt(self.sos, y)[::self.ResamplingFactor]
            self.estimation = False
            return self._decimated_view(y_ds, data.GetStart())

        if self.phase == "causal":
            return self._process_causal(y, start)

        self.pending.append((y, start))
        if sum(len(s) for s, _ in self.pending[1:]) < self.padlen:
            return None

        block, block_start = self.pending.pop(0)
        # The decimation below starts at this block's own first sample, so the
        # phase it picks is the phase of the stream only while every block
        # holds a whole number of decimated samples. A single block that does
        # not shifts every sample after it by one sample of the input, which is
        # a step at that join -- amplified by the whitening, whose gain at the
        # band edges is large, into something indistinguishable from a burst --
        # and a permanent timing bias thereafter. Nothing in the reader
        # enforces it, so it is checked here rather than assumed.
        self._check_decimation_phase(block)
        lookahead = np.concatenate([s for s, _ in self.pending])[:self.padlen]

        joined = np.concatenate([self.history, block, lookahead])
        filtered = sosfiltfilt(self.sos, joined)

        first = len(self.history)
        emitted = filtered[first:first + len(block)]
        self.history = joined[:first + len(block)][-self.padlen:]

        y_ds = emitted[::self.ResamplingFactor]
        return self._decimated_view(y_ds, block_start)

    def _check_decimation_phase(self, block):
        """Refuse a block that would move the decimation phase of the stream."""
        if len(block) % self.ResamplingFactor:
            raise ValueError(
                f"a block of {len(block)} samples cannot be decimated by "
                f"{self.ResamplingFactor} without moving the decimation phase "
                f"of everything that follows it; read blocks whose length is a "
                f"multiple of {self.ResamplingFactor} samples "
                f"({self.ResamplingFactor / self.sampling:.6g} s)")

    def _process_causal(self, block, start):
        """The causal form: filter forward with the state the previous block
        left, decimate, and emit at once.

        The stream starts from the filter at rest scaled to its first sample
        (`sosfilt_zi`), so a constant offset does not ring; its first
        `padlen` samples are the filter's settling, which a caller drops with
        the warm-up. Nothing after a sample is read before it is emitted.

        :type block: numpy.ndarray
        :param block: input samples.
        :type start: float
        :param start: GPS time of the first one.
        :return: py4tsa.tsa.SeqView_double_t -- the decimated block.
        """
        filtered, start = self.process_array(block, start)
        return self._decimated_view(filtered, start)

    def process_array(self, samples, start):
        """The causal form on a NumPy block: filtered forward with the carried
        state and decimated, emitted at once.

        :type samples: numpy.ndarray
        :param samples: input samples at `sampling`.
        :type start: float
        :param start: GPS time of the first.
        :return: tuple -- (decimated samples, GPS time of the first).
        :raises ValueError: in the zero-phase form, which needs the block's
            future and runs through `Process`.
        """
        if self.phase != "causal":
            raise ValueError("process_array runs the causal form; the zero-phase form reads "
                             "ahead and runs through Process")
        block = np.asarray(samples, dtype=float)
        self._check_decimation_phase(block)
        if self.state is None:
            self.state = sosfilt_zi(self.sos) * block[0]
        filtered, self.state = sosfilt(self.sos, block, zi=self.state)
        return filtered[::self.ResamplingFactor], float(start)

    def response_db(self, freq):
        """The response the data receive, in dB, at frequencies in Hz.

        ``20 log10 |H|^2`` for the zero-phase form, run forward and backward,
        and ``20 log10 |H|`` for the causal one, run forward only.

        :type freq: numpy.ndarray
        :param freq: frequencies, Hz.
        :return: numpy.ndarray -- the gain, dB.
        """
        power = 2.0 if self.phase == "zero" else 1.0
        return _section_response(tuple(map(tuple, np.asarray(self.sos, dtype=float).tolist())), self.sampling, power,
                                 tuple(np.atleast_1d(np.asarray(freq, dtype=float)).tolist())).copy()

    @property
    def alias_frequency(self):
        """The lowest input frequency that folds onto the low-pass corner after
        decimation, ``resampling - corner``, Hz."""
        return float(self.resampling - self.cutoff_frequency)

    def alias_attenuation_db(self):
        """How far down the response the data receive is at and above
        `alias_frequency`, up to the input Nyquist frequency: a positive number
        of dB, read on the designed sections.

        :return: float -- minus the largest gain over that range, dB.
        """
        freq = np.linspace(self.alias_frequency, 0.5 * self.sampling,
                           _BP["alias_response_points"])[:-1]
        return float(-self.response_db(freq).max())

    def _order_for_alias(self, highpass):
        """The smallest low-pass order whose cascade with `highpass` meets the
        alias requirement.

        :raises ValueError: if no order up to `MAX_LOWPASS_ORDER` meets it.
        """
        for order in range(1, MAX_LOWPASS_ORDER + 1):
            self.sos = np.vstack([highpass, butter(order, self.cutoff_frequency, btype='lowpass',
                                                   fs=self.sampling, output='sos')])
            if self.alias_attenuation_db() >= self.alias_requirement_db:
                return order
        raise ValueError(
            f"no low-pass order up to {MAX_LOWPASS_ORDER} at {self.cutoff_frequency:.1f} Hz "
            f"reaches {self.alias_requirement_db:.1f} dB at {self.alias_frequency:.1f} Hz")

    def passband(self, level_db=_BP["passband_level_db"],
                 resolution_hz=_BP["passband_resolution_hz"]):
        """The band where the conditioning passes the data, read off its design.

        The response is the one the data receive (`response_db`): ``|H|^2``
        for the zero-phase form, ``|H|`` for the causal one; the edges are the first and the last frequency of
        the decimated band at which ``20 log10 |H|^2`` is at least `level_db`.
        They are measured on the designed sections, not assumed from the
        corner frequencies the design was given: a Chebyshev type II reaches
        its attenuation at those corners, and its passband ends inside them.
        This is the band a whitening built after this stage is to whiten, and
        outside it the stop band is the conditioning's own and nothing to undo.

        :type level_db: float
        :param level_db: level of ``|H|^2`` that defines the edges, dB, negative.
        :type resolution_hz: float
        :param resolution_hz: spacing of the frequencies the response is read on.
        :return: tuple -- ``(f_lo, f_hi)`` in hertz.
        :raises ValueError: if the response nowhere reaches `level_db`.
        """
        freq = np.arange(0.0, 0.5 * self.resampling, float(resolution_hz))
        gain_db = self.response_db(freq)
        inside = np.flatnonzero(gain_db >= float(level_db))
        if inside.size == 0:
            raise ValueError(f"the band-pass response never reaches {level_db} dB")
        return float(freq[inside[0]]), float(freq[inside[-1]])

    @property
    def latency_s(self):
        """Seconds of data read but not yet emitted. Zero in estimation mode
        and in the causal form, whose delay is the filter's group delay and is
        not compensated."""
        return sum(len(s) for s, _ in self.pending) / self.sampling

    def _decimated_view(self, y_ds, start):
        """Wrap decimated samples in a SeqView starting at `start`.

        :type y_ds: numpy.ndarray
        :param y_ds: decimated samples.
        :type start: float
        :param start: GPS time of the first sample.
        :return: py4tsa.tsa.SeqView_double_t
        """
        view = array2SeqView(start, self.resampling, len(y_ds))
        view.Fill(start, array=y_ds)
        return view.SV


def read_conditioned(streaming, block, downsampling):
    """Read from a stream until the conditioning front end returns a block.

    This is the supported way to drive `BandPassDownSampling` over a stream.
    The filter holds each block until the data following it has arrived, so it
    returns None for the first few reads and a caller that assumes one block
    per read will hand None to whatever it feeds. How many reads it takes
    depends on the filter's ringing and on the read size, neither of which the
    caller should have to know.

    :type streaming: py4tsa.tsa.FrameIChannel
    :param streaming: the frame reader.
    :type block: py4tsa.tsa.SeqView_double_t
    :param block: scratch view the reader fills.
    :type downsampling: BandPassDownSampling
    :param downsampling: the conditioning front end.
    :return: py4tsa.tsa.SeqView_double_t -- one conditioned block, labelled with
        the time of the samples it holds.
    """
    while True:
        if not streaming.GetData(block):
            # a frame partly missing: the reader marks the samples it could not read instead of raising
            raise ValueError(f"missing frame data in the block read at GPS {block.GetStart()}")
        conditioned = downsampling.Process(block)
        if conditioned is not None:
            return conditioned
