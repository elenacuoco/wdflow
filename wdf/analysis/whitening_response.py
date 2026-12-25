"""The response of a run's conditioning and whitening, measured once and applied
to any waveform.

For one noise model the chain from raw strain to whitened stream (band-pass,
decimation, zero-phase whitening, division by sigma:
`wdf.analysis.network_events.whitened_stream`) is linear and does not change
with time: it is a filter. A waveform as the search saw it is the difference
between the strain whitened with it and without it (`whitened_image`), which
reads and whitens the strain twice for every waveform. `measure_response` does
that once, with the image of a single sample at the stream's rate, and
`WhiteningResponse.whiten` then whitens a waveform by one convolution, with no
strain read.

The impulse is band-limited: at the raw rate it is a windowed-sinc low pass
centred on the sample, so that the decimation sees one sample of the lower
rate and nothing folds. A waveform given at the raw rate is brought to the
stream's rate in the same way before the convolution.

A response holds for the settings it was measured with and no other: the
conditioning, the length of the whitening, its low-frequency cut and the noise
model. `whitening_settings` lists them; they are written with the response, and
`WhiteningResponse.load` refuses a file measured with different ones.

Needs py4tsa, as the conditioning does; a stored response is read and applied
without it. Every default is in the table ``[whitening_response]`` of
wdf/config/defaults.toml.
"""
from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass

import numpy as np

from wdf.config.defaults import defaults

_D = defaults("whitening_response")


def _reader(read, waveform, rate, first):
    """``read`` with `waveform` added where it falls (as it is when None),
    refusing strain at another rate."""

    def strain(a, b):
        x, got, begin = read(a, b)
        if abs(float(got) - rate) > 1e-9:
            raise ValueError(f"the strain is at {got} Hz, the waveform at {rate} Hz")
        if waveform is None:
            return x, got, begin
        x = np.array(x, dtype=float)
        i = int(round((first - float(begin)) * rate))
        lo, hi = max(i, 0), min(i + waveform.size, x.size)
        if hi > lo:
            x[lo:hi] += waveform[lo - i:hi - i]
        return x, got, begin

    return strain


def whitened_image(read, par, history, segment, start, end, waveform, rate, first, settings=None):
    """A strain waveform as the run whitened it, over ``[start, end]``: the
    stream rebuilt from the strain with the waveform added, minus the stream
    rebuilt from the strain alone (`network_events.whitened_stream`).

    :param read: ``read(a, b) -> (samples, rate, gps of the first)``, the raw
        strain of the detector over ``[a, b)``; each stretch is read once.
    :param par: the run's configuration; not changed.
    :type history: hrss.ModelHistory
    :param history: the noise models the run applied.
    :param segment: ``(start, end)`` GPS of the run's valid data.
    :param start: GPS.
    :param end: GPS.
    :param waveform: strain samples.
    :param rate: their rate, Hz, that of the raw strain.
    :param first: GPS of the first of them.
    :param settings: `network_events.NetworkEventsSettings`.
    :return: tuple -- (GPS of the first sample, samples, rate).
    :raises ValueError: if the strain is at another rate than the waveform, or
        as `whitened_stream`.
    """
    from wdf.analysis.network_events import whitened_stream

    held = {}

    def once(a, b):
        if (a, b) not in held:
            held[a, b] = read(a, b)
        return held[a, b]

    waveform, rate, first = np.asarray(waveform, dtype=float), float(rate), float(first)
    begin, without, out_rate = whitened_stream(_reader(once, None, rate, first), copy.copy(par), history,
                                               segment, start, end, settings=settings)
    _, with_it, _ = whitened_stream(_reader(once, waveform, rate, first), copy.copy(par), history,
                                    segment, start, end, settings=settings)
    return begin, with_it - without, out_rate


def whitening_settings(par, history, gps):
    """What the response of a run depends on, with the noise model in force at
    `gps`: the conditioning as `BandPassDownSampling` resolves it from `par`,
    its block, the length of the whitening, the low-frequency cut the models
    were applied with, and the model itself (a digest of its coefficients, and
    sigma).

    :param par: the run's configuration; not changed.
    :type history: hrss.ModelHistory
    :param gps: GPS time.
    :return: dict -- numbers and names, as JSON holds them.
    """
    from wdf.processes.BandPassDownSampling import BandPassDownSampling

    band = BandPassDownSampling(copy.copy(par))
    model, cut = history.models[history.index_at(gps)], history.cut or {}
    ar = np.asarray(model["ar"], dtype="<f8")
    return dict(sampling=float(band.sampling), resampling=float(band.resampling), BandPassFilter=band.family,
                BandPassPhase=band.phase, low_edge_hz=float(band.low_freq_hp), high_edge_hz=float(band.cutoff_frequency),
                order=int(band.order), highpass_order=int(getattr(band, "highpass_order", 0)),
                lowpass_order=int(getattr(band, "lowpass_order", 0)), len=float(par.len),
                ZeroPhaseDuration=float(history.duration), MinFrequency=float(cut.get("low_cut", 0.0)),
                MinFrequencyTransition=float(cut.get("cut_width", 0.0)), ARorder=int(ar.size - 1),
                ar_sha256=hashlib.sha256(ar.tobytes()).hexdigest(), sigma=float(model["sigma"]))


@dataclass
class WhiteningResponse:
    """The whitened image of one sample of unit strain at the stream's rate.

    :param response: its samples, per unit strain.
    :param centre: index of the sample of the impulse among them.
    :param rate: Hz, the stream's rate.
    :param settings: `whitening_settings` it was measured with.
    """

    response: np.ndarray
    centre: int
    rate: float
    settings: dict

    def whiten(self, strain, rate, first, start, n):
        """A strain waveform whitened as the run whitens it.

        :param strain: the samples of the waveform.
        :param rate: their rate, Hz, a multiple of the stream's.
        :param first: GPS of the first of them.
        :param start: GPS of the first sample wanted, on the stream's sample
            grid (``k / rate`` from a whole second).
        :param n: number of samples wanted.
        :return: numpy.ndarray -- `n` whitened samples; zero beyond the reach
            of the response.
        :raises ValueError: if the rate is not a multiple of the stream's.
        """
        from scipy.signal import fftconvolve, resample_poly

        step = decimation(rate, self.rate)
        h, first = np.asarray(strain, dtype=float), float(first)
        lead = int(round(first * rate)) % step          # samples back to the stream's sample grid
        if lead:
            h, first = np.concatenate([np.zeros(lead), h]), first - lead / rate
        low = resample_poly(h, 1, step) if step > 1 else h
        full = fftconvolve(low, self.response, "full")
        i = int(round((start - first) * self.rate)) + self.centre
        out = np.zeros(int(n))
        lo, hi = max(i, 0), min(i + out.size, full.size)
        if hi > lo:
            out[lo - i:hi - i] = full[lo:hi]
        return out

    def save(self, path):
        """Write the response with its settings (``.npz``).

        :param path: file to write.
        :return: None
        """
        with open(path, "wb") as fh:
            np.savez(fh, response=self.response, centre=self.centre, rate=self.rate,
                     settings=json.dumps(self.settings, sort_keys=True))

    @classmethod
    def load(cls, path, settings):
        """Read a response written by `save`.

        :param path: file to read.
        :param settings: `whitening_settings` of the run it is to be applied
            to; None reads the file whatever it was measured with.
        :return: WhiteningResponse
        :raises ValueError: if it was measured with other settings.
        """
        with np.load(path, allow_pickle=False) as held:
            out = cls(held["response"], int(held["centre"]), float(held["rate"]), json.loads(str(held["settings"])))
        if settings is not None:
            keys = [k for k in sorted(set(settings) | set(out.settings)) if settings.get(k) != out.settings.get(k)]
            if keys:
                differ = ", ".join(f"{k} {out.settings.get(k)!r} there, {settings.get(k)!r} here" for k in keys)
                raise ValueError(f"{path} was measured with other whitening settings: {differ}")
        return out


def decimation(rate, stream_rate):
    """The whole number of raw samples to one of the stream's.

    :raises ValueError: if `rate` is not a multiple of `stream_rate`.
    """
    step = int(round(float(rate) / float(stream_rate)))
    if step < 1 or abs(step * float(stream_rate) - float(rate)) > 1e-9:
        raise ValueError(f"{rate} Hz is not a multiple of the stream's {stream_rate} Hz")
    return step


def measure_response(read, par, history, segment, at=None, margin_s=_D["margin_s"], taps=_D["taps"],
                     kaiser_beta=_D["kaiser_beta"], amplitude=_D["amplitude"], settings=None):
    """The response of the run's conditioning and whitening, measured on its
    strain at one time of a segment.

    It is kept half the whitening filter plus `margin_s` on each side of the
    impulse. The strain it is measured on does not matter, the chain being
    linear, beyond being finite.

    :param read: the raw strain, as `whitened_image` takes it.
    :param par: the run's configuration; not changed.
    :type history: hrss.ModelHistory
    :param segment: ``(start, end)`` GPS of the run's valid data.
    :param at: GPS of the impulse, rounded to a second; the middle of the
        segment when None. The noise model in force there is the one the
        response holds for.
    :param margin_s: s kept beyond the whitening filter, for the conditioning.
    :param taps: samples of the band-limited impulse at the raw rate, odd.
    :param kaiser_beta: its Kaiser window.
    :param amplitude: strain amplitude of the impulse, of the order of the
        noise's.
    :param settings: `network_events.NetworkEventsSettings`.
    :return: WhiteningResponse
    :raises ValueError: if the segment has no room for the response around
        `at`, or the noise model changes within it.
    """
    from scipy.signal import firwin

    rate, stream_rate = float(par.sampling), float(history.resampling)
    step = decimation(rate, stream_rate)
    centre = float(np.round(0.5 * (float(segment[0]) + float(segment[1])) if at is None else float(at)))
    reach = int(np.ceil((0.5 * history.duration + float(margin_s)) * stream_rate))
    a, b = centre - reach / stream_rate, centre + reach / stream_rate
    if a < float(segment[0]) or b > float(segment[1]):
        raise ValueError(f"no room for {reach / stream_rate} s on each side of {centre} in {tuple(segment)}")
    if history.index_at(a) != history.index_at(b):
        raise ValueError(f"the noise model changes within [{a}, {b}]: measure the response at another time")
    if step > 1:
        if int(taps) % 2 != 1:
            raise ValueError(f"taps {taps} must be odd: the impulse is centred on a sample")
        impulse = step * firwin(int(taps), 1.0 / step, window=("kaiser", float(kaiser_beta)))
    else:
        impulse = np.ones(1)
    begin, image, out_rate = whitened_image(read, par, history, segment, a, b, impulse * float(amplitude), rate,
                                            centre - (impulse.size // 2) / rate, settings=settings)
    i = int(round((centre - begin) * out_rate)) - reach
    if i < 0 or i + 2 * reach + 1 > image.size:
        raise ValueError(f"the whitened stream does not hold {reach / out_rate} s on each side of {centre}")
    return WhiteningResponse(image[i:i + 2 * reach + 1] / float(amplitude), reach, out_rate,
                             whitening_settings(par, history, centre))
