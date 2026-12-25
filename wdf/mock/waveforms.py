"""Waveform generators for mock data sets: compact-binary signals and glitches.

Every generator returns a zero-padded-free time series sampled at `sample_rate`,
with an arbitrary overall amplitude: injection code rescales it to a requested
signal-to-noise ratio, so only the shape carries meaning here.
"""
from __future__ import annotations

import numpy as np

from wdf.config.constants import (EIGHT_THIRDS, FIVE_THIRDS, INSPIRAL_RATE_COEFFICIENT, SOLAR_MASS_S,
                                  THREE_EIGHTHS)
from wdf.config.defaults import defaults

_MOCK = defaults("mock")
_CBC = defaults("mock.waveforms.cbc")
_TRACK = defaults("mock.waveforms.cbc_track")
_GAUSSIAN = defaults("mock.waveforms.gaussian")
_SINE_GAUSSIAN = defaults("mock.waveforms.sine_gaussian")
_BLIP = defaults("mock.waveforms.blip")
_CHIRPLIKE = defaults("mock.waveforms.chirplike")
_SCATTERED = defaults("mock.waveforms.scattered_light")
_CCSN = defaults("mock.waveforms.ccsn")

CBC_CLASSES = ("bbh", "bhns", "bns")
GLITCH_CLASSES = ("gaussian", "sine_gaussian", "blip", "chirplike", "scattered_light")


def cbc_polarisations(mass1, mass2, spin1z=0.0, spin2z=0.0, distance=_CBC["distance"],
                      inclination=_CBC["inclination"], f_lower=_CBC["f_lower"],
                      sample_rate=_MOCK["sample_rate"], approximant=_CBC["approximant"],
                      coa_phase=_CBC["coa_phase"], taper_s=_CBC["taper_s"]):
    """Plus and cross polarisations of a compact-binary coalescence.

    Defaults: ``[mock.waveforms.cbc]`` and ``[mock] sample_rate`` of
    wdf/config/defaults.toml.

    :type mass1: float
    :param mass1: primary mass, solar masses.
    :type mass2: float
    :param mass2: secondary mass, solar masses.
    :type spin1z: float
    :param spin1z: dimensionless aligned spin of the primary.
    :type spin2z: float
    :param spin2z: dimensionless aligned spin of the secondary.
    :type distance: float
    :param distance: luminosity distance, Mpc.
    :type inclination: float
    :param inclination: inclination angle, radians.
    :type f_lower: float
    :param f_lower: waveform starting frequency, Hz.
    :type sample_rate: int
    :param sample_rate: sampling rate, Hz.
    :type approximant: str
    :param approximant: any time-domain approximant known to pycbc.
    :type coa_phase: float
    :param coa_phase: phase at coalescence, radians.
    :type taper_s: float
    :param taper_s: half-cosine rise at the start (`tapered_start`), seconds,
        at most ``[mock.waveforms.cbc] taper_fraction`` of the waveform; zero
        leaves the start as the approximant gives it.
    :return: tuple -- (hp, hc) as pycbc TimeSeries, merger at t = 0
        (`arrival_index`).
    """
    from pycbc.waveform import get_td_waveform

    hp, hc = get_td_waveform(approximant=approximant, mass1=mass1, mass2=mass2,
                             spin1z=spin1z, spin2z=spin2z, distance=distance,
                             inclination=inclination, coa_phase=coa_phase,
                             delta_t=1.0 / sample_rate, f_lower=f_lower)
    if taper_s > 0.0:
        n = min(int(taper_s * sample_rate), int(_CBC["taper_fraction"] * len(hp)))
        for series in (hp, hc):
            series.data[:] = tapered_start(series.data, n)
    return hp, hc


def tapered_start(series, n):
    """A series whose first `n` samples rise from zero as half a cosine.

    :type series: array-like
    :param series: the samples.
    :type n: int
    :param n: samples of the rise; zero leaves the series as it is.
    :return: numpy.ndarray -- a copy.
    """
    out = np.array(series, dtype=float)
    n = min(int(n), out.size)
    if n > 0:
        out[:n] *= 0.5 * (1.0 - np.cos(np.pi * np.arange(n) / n))
    return out


def arrival_index(series):
    """Index of the sample at t = 0, the merger of `cbc_polarisations`.

    :type series: pycbc.types.TimeSeries
    :param series: a waveform with its own times.
    :return: int
    """
    return -int(round(float(series.start_time) / float(series.delta_t)))


def cut_start(series, arrival, before, taper):
    """A waveform cut at most `before` samples ahead of its arrival, its new
    start tapered (`tapered_start`); as it is when it begins later than that.

    :type series: array-like
    :param series: the samples.
    :type arrival: int
    :param arrival: index of the arrival (`arrival_index`).
    :type before: int
    :param before: samples kept ahead of it.
    :type taper: int
    :param taper: samples of the rise given to a start that was cut.
    :return: tuple -- (samples, index of the arrival among them).
    """
    cut = max(int(arrival) - int(before), 0)
    series = np.array(series, dtype=float)
    return (tapered_start(series[cut:], taper), int(arrival) - cut) if cut else (series, int(arrival))


def inspiral_frequency(chirp_mass, seconds):
    """The gravitational-wave frequency of a circular binary some time before
    its merger, at leading order: ``f = (8/3 K t)^(-3/8)`` with
    ``K = (96/5) pi^(8/3) (G Mc / c^3)^(5/3)``.

    :type chirp_mass: float
    :param chirp_mass: detector-frame chirp mass, solar masses.
    :type seconds: float
    :param seconds: time before the merger.
    :return: float -- Hz.
    """
    k = INSPIRAL_RATE_COEFFICIENT * np.pi ** EIGHT_THIRDS * (float(chirp_mass) * SOLAR_MASS_S) ** FIVE_THIRDS
    return float((EIGHT_THIRDS * k * float(seconds)) ** -THREE_EIGHTHS)


def cbc_track(hp, hc, sample_rate, start_offset, n_points=_TRACK["n_points"],
              amplitude_floor=_TRACK["amplitude_floor"]):
    """The time-frequency track of a compact binary, as its truth.

    The instantaneous frequency is read from the two polarisations together,
    as the rate the phase of ``hp + i hc`` turns at, which for a binary is the
    frequency of the dominant mode at every instant. It is kept from the first
    sample to the point after the peak where the amplitude has fallen to
    `amplitude_floor` of it: before, it is the inspiral; after, the ringdown
    fades into what no search could see and the phase of a vanishing signal
    carries no frequency. The phase is that of ``hp + i hc`` whichever sense it
    turns in. Numerical jitter is removed by keeping the running
    maximum, so the track is non-decreasing, and it is returned at `n_points`
    frequencies spaced evenly in their logarithm between where it starts and
    where it ends --- a chirp spends most of its time at the low end, and even
    spacing in time would leave the sweep through the band with a handful of
    points.

    The polarisations to pass are those of the binary seen face on. Seen at
    an inclination, ``hp + i hc`` traces an ellipse rather than a circle, and
    its phase turns fast along the narrow ends and slow along the wide ones:
    the running maximum would keep the fast parts, and edge on, where the
    cross polarisation vanishes, the phase carries nothing at all. The
    dominant mode's frequency does not depend on the inclination, so the
    face-on one is the track of every orientation.

    The track is the same in every detector up to a shift: projection changes
    the amplitude and the phase a detector receives but not the rate the phase
    turns at, so one detector's track is this one moved to its arrival time.

    :type hp: array-like
    :param hp: plus polarisation.
    :type hc: array-like
    :param hc: cross polarisation, on the same samples.
    :type sample_rate: float
    :param sample_rate: rate of both, Hz.
    :type start_offset: float
    :param start_offset: time of the first sample relative to the merger,
        seconds; negative for a series that begins before it.
    :type n_points: int
    :param n_points: points the track is returned at.
    :type amplitude_floor: float
    :param amplitude_floor: fraction of the peak amplitude at which the track
        ends after the peak.
    :return: tuple -- ``(time, frequency)``, arrays of `n_points`: seconds
        relative to the merger, and Hz.
    """
    hp = np.asarray(hp, dtype=float)
    hc = np.asarray(hc, dtype=float)
    delta_t = 1.0 / float(sample_rate)
    amplitude = np.hypot(hp, hc)
    peak = int(np.argmax(amplitude))
    # Generators pad with zeros, and the phase of zero is noise: the track
    # begins where the signal does, at `[mock.waveforms.cbc_track]
    # onset_fraction` of the peak.
    begin = int(np.argmax(amplitude > _TRACK["onset_fraction"] * amplitude[peak]))
    after = np.nonzero(amplitude[peak:] < amplitude_floor * amplitude[peak])[0]
    end = peak + (int(after[0]) if after.size else amplitude.size - peak)

    phase = np.unwrap(np.arctan2(hc[begin:end], hp[begin:end]))
    rate = np.diff(phase) / (2.0 * np.pi * delta_t)
    # The sense the phase turns in is a convention of the generator, not a
    # property of the source.
    frequency = np.clip(rate if np.median(rate) >= 0.0 else -rate, 0.0, None)
    times = (float(start_offset)
             + (begin + np.arange(frequency.size) + 0.5) * delta_t)
    frequency = np.maximum.accumulate(frequency)

    f_low = max(float(frequency[0]), _TRACK["min_frequency"])
    grid = np.geomspace(f_low, float(frequency[-1]), int(n_points))
    # First crossing of each grid frequency; a flat stretch of the running
    # maximum is resolved to where it begins.
    index = np.searchsorted(frequency, grid, side="left")
    index = np.clip(index, 0, frequency.size - 1)
    return times[index], grid


def gaussian(sigma_t=_GAUSSIAN["sigma_t"], sample_rate=_MOCK["sample_rate"],
             n_sigma=_GAUSSIAN["n_sigma"]):
    """Gaussian pulse. Defaults: ``[mock.waveforms.gaussian]``.

    :type sigma_t: float
    :param sigma_t: Gaussian width, seconds.
    :type sample_rate: int
    :param sample_rate: sampling rate, Hz.
    :type n_sigma: float
    :param n_sigma: half-length of the generated series, in units of `sigma_t`.
    :return: numpy.ndarray -- the pulse, centred in the array.
    """
    t = _symmetric_times(n_sigma * sigma_t, sample_rate)
    return np.exp(-0.5 * (t / sigma_t) ** 2)


def sine_gaussian(f0=_SINE_GAUSSIAN["f0"], q=_SINE_GAUSSIAN["q"], sample_rate=_MOCK["sample_rate"],
                  n_tau=_SINE_GAUSSIAN["n_tau"]):
    """Sine-Gaussian burst. Defaults: ``[mock.waveforms.sine_gaussian]``.

    :type f0: float
    :param f0: central frequency, Hz.
    :type q: float
    :param q: quality factor; larger means longer and narrower in frequency.
    :type sample_rate: int
    :param sample_rate: sampling rate, Hz.
    :type n_tau: float
    :param n_tau: half-length of the generated series, in decay times.
    :return: numpy.ndarray -- the burst, centred in the array.
    """
    tau = q / (2.0 * np.pi * f0)
    t = _symmetric_times(n_tau * tau, sample_rate)
    return np.exp(-0.5 * (t / tau) ** 2) * np.sin(2.0 * np.pi * f0 * t)


def blip(f0=_BLIP["f0"], q=_BLIP["q"], asymmetry=_BLIP["asymmetry"], sample_rate=_MOCK["sample_rate"],
         n_tau=_BLIP["n_tau"]):
    """Blip: a short, broadband burst with a fast rise and a slower decay.

    Defaults: ``[mock.waveforms.blip]``.

    :type f0: float
    :param f0: central frequency, Hz.
    :type q: float
    :param q: quality factor; low values give the broadband, teardrop shape.
    :type asymmetry: float
    :param asymmetry: ratio of decay to rise time.
    :type sample_rate: int
    :param sample_rate: sampling rate, Hz.
    :type n_tau: float
    :param n_tau: half-length of the generated series, in decay times.
    :return: numpy.ndarray -- the burst, centred in the array.
    """
    tau = q / (2.0 * np.pi * f0)
    t = _symmetric_times(n_tau * tau * asymmetry, sample_rate)
    width = np.where(t < 0, tau, tau * asymmetry)
    return np.exp(-0.5 * (t / width) ** 2) * np.sin(2.0 * np.pi * f0 * t)


def chirplike(f_start=_CHIRPLIKE["f_start"], f_end=_CHIRPLIKE["f_end"], duration=_CHIRPLIKE["duration"],
              sample_rate=_MOCK["sample_rate"]):
    """Frequency sweep under a Gaussian envelope, mimicking a chirping artefact.

    The envelope's width is ``[mock.waveforms.chirplike] envelope_width`` of
    the duration; the other defaults are in the same table.

    :type f_start: float
    :param f_start: frequency at the start of the sweep, Hz.
    :type f_end: float
    :param f_end: frequency at the end of the sweep, Hz.
    :type duration: float
    :param duration: sweep duration, seconds.
    :type sample_rate: int
    :param sample_rate: sampling rate, Hz.
    :return: numpy.ndarray -- the sweep, tapered at both ends.
    """
    t = np.arange(0.0, duration, 1.0 / sample_rate)
    rate = (f_end - f_start) / duration
    phase = 2.0 * np.pi * (f_start * t + 0.5 * rate * t ** 2)
    envelope = np.exp(-0.5 * ((t - 0.5 * duration) / (_CHIRPLIKE["envelope_width"] * duration)) ** 2)
    return envelope * np.sin(phase)


def scattered_light(f_peak=_SCATTERED["f_peak"], arch_period=_SCATTERED["arch_period"],
                    n_arches=_SCATTERED["n_arches"], sample_rate=_MOCK["sample_rate"]):
    """Scattered-light artefact: repeated low-frequency arches.

    Defaults: ``[mock.waveforms.scattered_light]``.

    The instantaneous frequency follows `f_peak * |sin(pi t / arch_period)|`,
    which traces the arch shape these artefacts show in a spectrogram.

    :type f_peak: float
    :param f_peak: highest instantaneous frequency reached by an arch, Hz.
    :type arch_period: float
    :param arch_period: duration of a single arch, seconds.
    :type n_arches: int
    :param n_arches: number of consecutive arches.
    :type sample_rate: int
    :param sample_rate: sampling rate, Hz.
    :return: numpy.ndarray -- the artefact, tapered at both ends.
    """
    duration = arch_period * n_arches
    t = np.arange(0.0, duration, 1.0 / sample_rate)
    f_inst = f_peak * np.abs(np.sin(np.pi * t / arch_period))
    phase = 2.0 * np.pi * np.cumsum(f_inst) / sample_rate
    envelope = np.sin(np.pi * t / duration) ** 2
    return envelope * np.sin(phase)


GLITCH_GENERATORS = {
    "gaussian": gaussian,
    "sine_gaussian": sine_gaussian,
    "blip": blip,
    "chirplike": chirplike,
    "scattered_light": scattered_light,
}


# A core-collapse supernova is not written down in closed form. Its waveform is
# the output of a hydrodynamic simulation, read from a catalogue, and what
# distinguishes one entry from another is the progenitor model and the direction
# the observer sits in relative to the simulation's axes --- the same explosion
# radiates differently along each. Both are drawn, since neither is known in
# advance for a real source.
CCSN_FILE_PATTERN = "*_strains_*.txt"
# The columns of a catalogue file, in order.
CCSN_COLUMNS = ("time", "h_plus", "h_cross")


def ccsn_catalogue(directory):
    """Index the core-collapse supernova waveforms a directory holds.

    The index is built from what is on disk rather than from a list written
    here: a catalogue is data, it is revised upstream, and an entry missing for
    one direction is a fact about the catalogue and not an error. Drawing from
    the index therefore draws only from waveforms that exist.

    File names are read as ``<model>_strains_<direction>.txt``.

    :type directory: str
    :param directory: the directory holding the strain files.
    :return: dict -- ``{model: {direction: path}}``, both keys sorted by the
        caller when a deterministic draw is needed.
    :raises FileNotFoundError: if the directory holds no file of that form.
    """
    import glob
    import os

    found = {}
    for path in sorted(glob.glob(os.path.join(directory, CCSN_FILE_PATTERN))):
        stem = os.path.basename(path)[: -len(".txt")]
        model, _, direction = stem.rpartition("_strains_")
        if not model or not direction:
            continue
        found.setdefault(model, {})[direction] = path

    if not found:
        raise FileNotFoundError(
            f"no file matching {CCSN_FILE_PATTERN} under {directory}")
    return found


def ccsn_polarisations(path, sample_rate=_MOCK["sample_rate"], high_pass_hz=_CCSN["high_pass_hz"],
                       taper_seconds=_CCSN["taper_seconds"]):
    """Plus and cross polarisations of one core-collapse supernova model.

    The file carries the time steps the simulation took, which are neither
    uniform nor the analysis rate: they can vary by more than an order of
    magnitude within one waveform. Interpolating straight onto the
    analysis grid would fold everything above its Nyquist frequency back into
    the band, where it would be indistinguishable from signal. The series is
    therefore put first on a uniform grid fine enough to resolve the steps the
    simulation actually took, band limited there, and only then read off at the
    requested rate. The filters' orders and the low pass's edge are those of
    ``[mock.waveforms.ccsn]``, with the defaults of the arguments.

    The overall scale is discarded, as for every generator here: the injection
    code rescales to a requested signal-to-noise ratio, so only the shape and
    the relation between the two polarisations carry meaning. Unlike a circular
    binary's, these two are neither in phase nor scaled copies of one another,
    which is why the amplitude a detector receives cannot be written as a
    function of an inclination.

    :type path: str
    :param path: the strain file, three columns --- time in seconds from core
        bounce, then the two polarisations.
    :type sample_rate: int
    :param sample_rate: rate to return the series at, Hz.
    :type high_pass_hz: float
    :param high_pass_hz: edge of the high pass applied before the read-off,
        Hz; zero or None leaves the series as the simulation wrote it. A
        supernova does not return to zero after the bounce: the strain settles
        on the memory, a permanent offset. Written into a frame that then
        stops, that offset is a step as large as the memory itself, and a step
        is wideband --- whitening, which amplifies where the noise is small,
        then makes the end of the injection the loudest thing in it, and a
        search ranks the injection on the edge rather than on the source. The
        memory lies below the band any detector responds in. What removing it
        costs inside the band is small and measured: at the default corner,
        a tenth of the amplitude in the lowest band a search of this kind
        looks in and nothing an octave above it. The filter is zero phase,
        so the waveform is not moved in time. Reading the catalogue as it is
        written, offsets and all, is what passing zero here is for; the
        generators do not pass it, and inject what a detector could respond
        to.
    :type taper_seconds: float
    :param taper_seconds: length of the cosine taper the end is brought to
        zero over, seconds; zero or None leaves the ends as the filter left them.
        The high pass removes the offset the waveform settles on, and leaves
        its own edge response in its place; the taper is what makes the array
        begin and end at zero, which is what stops the frame from taking a step
        at either edge. It touches a hundredth of a waveform seconds long.
    :return: tuple -- ``(hp, hc, start_offset)``, the two polarisations as
        arrays on a uniform grid at `sample_rate`, and the time of their first
        sample relative to core bounce, seconds. The reference time of the
        injection is the bounce, so `start_offset` is positive when the
        catalogue begins after it.
    :raises ValueError: if the file does not hold at least three columns, or
        holds fewer than two rows, or its time column does not increase.
    """
    from scipy.signal import butter

    from wdf.filtering import sosfiltfilt

    table = np.loadtxt(path)
    if table.ndim != 2 or table.shape[1] < len(CCSN_COLUMNS) or table.shape[0] < 2:
        raise ValueError(
            f"{path} must hold at least two rows of (time, h_plus, h_cross)")

    times = np.asarray(table[:, 0], dtype=float)
    steps = np.diff(times)
    if not np.all(steps > 0.0):
        raise ValueError(f"{path} has a time column that does not increase")

    sample_rate = float(sample_rate)

    # Fine enough to resolve the simulation's own typical step, and a whole
    # multiple of the target so the final read-off is a decimation of it.
    oversample = max(int(np.ceil(1.0 / (float(np.median(steps)) * sample_rate))), 1)
    fine_rate = oversample * sample_rate

    fine = np.arange(times[0], times[-1], 1.0 / fine_rate)
    columns = [np.interp(fine, times, np.asarray(table[:, k], dtype=float))
               for k in (1, 2)]

    if oversample > 1:
        # Below the target Nyquist, with the transition band inside it: what
        # leaving it in would add is power folded to a frequency it was never
        # emitted at.
        sos = butter(_CCSN["anti_alias_order"],
                     _CCSN["anti_alias_fraction_of_rate"] * sample_rate / (0.5 * fine_rate),
                     btype="lowpass", output="sos")
        columns = [sosfiltfilt(sos, column) for column in columns]

    if high_pass_hz:
        # Above the memory and below anything a detector responds to, applied
        # on the fine grid so the same filter serves whatever rate is asked
        # for. Zero phase, so the bounce stays where the simulation put it.
        sos = butter(_CCSN["high_pass_order"], float(high_pass_hz) / (0.5 * fine_rate),
                     btype="highpass", output="sos")
        columns = [sosfiltfilt(sos, column) for column in columns]

    if taper_seconds:
        # The end alone. What the high pass leaves of the memory is there, and
        # nothing else: these files begin after the bounce, at the amplitude
        # the emission already has, so a ramp at the start would take the
        # ringdown of the bounce with it, which can reach most of the
        # waveform's peak within the first milliseconds. The first sample is
        # small enough to leave alone.
        n_edge = min(int(round(float(taper_seconds) * fine_rate)),
                     max(len(columns[0]) // 2, 1))
        if n_edge > 1:
            ramp = 0.5 * (1.0 - np.cos(np.pi * np.arange(n_edge) / n_edge))
            window = np.ones(len(columns[0]))
            window[-n_edge:] = ramp[::-1]
            columns = [column * window for column in columns]

    coarse = np.arange(times[0], times[-1], 1.0 / sample_rate)
    hp, hc = (np.interp(coarse, fine, column) for column in columns)
    return hp, hc, float(times[0])


def _symmetric_times(half_length, sample_rate):
    """Time array symmetric about zero, spanning +/- `half_length` seconds."""
    n = int(round(half_length * sample_rate))
    return np.arange(-n, n + 1) / float(sample_rate)
