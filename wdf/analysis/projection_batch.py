"""Many waveforms whitened and projected on the data of a pair at once, on a
torch device.

`wdf.analysis.whitening_response` whitens one strain waveform by a convolution
and `wdf.analysis.projection` projects the data on it: the same quantities here
for a batch of aligned-spin binaries, each on its own window of data. A
waveform is not made in time and transformed: its frequency series is sampled
by the approximant on a few hundred frequencies, uniform in their logarithm
(`frequency_knots`), as an amplitude and as a phase from which the
post-Newtonian phase is taken away, both smooth, and interpolated on the
frequencies of the transform. Multiplied by the transfer function of the
whitening (`TransferFunction`) and brought to time once, its real and
imaginary parts are the two whitened quadratures.

To compare many waveforms on the same window of data (draws of a posterior, a
grid of templates) `candidate_energies` gives the energy each of them projects
without bringing any to time, the spectrum of the window computed once.

The projection does not depend on the scale of a whitened waveform, and the
functions above leave it out. How large the same waveform is in the
detectors, one against another, is given by `template_norms`, from the scale
`TransferFunction` divides out.

The waveform starts as pycbc starts a time-domain waveform made from a
frequency-domain approximant: a half-Kaiser rise from a lower frequency to
`f_lower`.

Needs torch and, for `frequency_knots`, pycbc and lalsimulation. Every default
is in the table ``[projection_batch]`` of wdf/config/defaults.toml.
"""
from __future__ import annotations

import numpy as np

from wdf.config.constants import (CUBIC_NODES, INSPIRAL_AMPLITUDE_POWER, SCIPY_RESAMPLE_HALF_LENGTH, SCIPY_RESAMPLE_KAISER,
                                  SOLAR_MASS_S, TAYLORF2_1PN, TAYLORF2_2PN, TAYLORF2_NEWTONIAN, TAYLORF2_POWERS,
                                  TAYLORF2_SPIN, TAYLORF2_TAIL, THIRD)
from wdf.analysis.projection import PHASES
from wdf.config.defaults import defaults

try:
    import torch
except ImportError as _e:  # pragma: no cover
    raise ImportError("wdf.analysis.projection_batch requires torch. Install with: pip install 'wdflow[flow]'") from _e

_D = defaults("projection_batch")
#: What a row of `frequency_knots` holds before the amplitudes and the phases.
HEADER = ("start", "f_lower", "stop", "mass_s", "newtonian", "one", "one_and_half", "two")
_MASS = HEADER.index("mass_s")


def _start_frequency(m1, m2, s1, s2, f_lower, stretch):
    """The frequency pycbc's conditioning starts the rise from: `f_lower`
    lowered by hundredths until the waveform is `stretch` times longer."""
    import lal
    import lalsimulation as ls

    def seconds(f):
        return ls.SimIMRPhenomDChirpTime(m1 * lal.MSUN_SI, m2 * lal.MSUN_SI, s1, s2, f)

    duration = longer = seconds(f_lower)
    f = f_lower
    while longer < duration * stretch:
        longer = seconds(f)
        f *= _D["rise_step"]
    return f


def post_newtonian(m1, m2, s1, s2):
    """The coefficients of the phase taken away before the interpolation: that
    of the stationary-phase approximation to second order, spins to 3/2.

    :return: tuple -- total mass in s, coefficients of ``v^-5, v^-3, v^-2, v^-1``.
    """
    total = m1 + m2
    eta = m1 * m2 / total ** 2
    spin = sum((TAYLORF2_SPIN[0] * (m / total) ** 2 + TAYLORF2_SPIN[1] * eta) * s for m, s in ((m1, s1), (m2, s2)))
    lead = TAYLORF2_NEWTONIAN / eta
    return (total * SOLAR_MASS_S, lead, lead * np.polyval(TAYLORF2_1PN[::-1], eta), lead * (spin - TAYLORF2_TAIL * np.pi),
            lead * np.polyval(TAYLORF2_2PN[::-1], eta))


def _phase(f, coefficients, exp, log):
    """The post-Newtonian phase at the frequencies `f`."""
    mass, *c = coefficients
    third = log(np.pi * mass * f) * THIRD
    return sum(a * exp(p * third) for a, p in zip(c, TAYLORF2_POWERS))


def frequency_knots(m1, m2, s1, s2, f_lower, f_upper, knots=_D["knots"], stretch=_D["stretch"]):
    """The frequency series of an aligned-spin binary (IMRPhenomD, face on)
    on frequencies uniform in their logarithm.

    :param m1: solar masses, detector frame.
    :param m2: solar masses.
    :param s1: aligned spin of the first.
    :param s2: of the second.
    :param f_lower: Hz, end of the rise at the start of the waveform.
    :param f_upper: Hz, largest frequency asked.
    :param knots: number of frequencies.
    :param stretch: how much longer the waveform with its rise is.
    :return: numpy.ndarray -- one row for `whitened_quadratures`: the start of
        the rise, `f_lower`, the last frequency, the five numbers of
        `post_newtonian`, the amplitudes and the phases left at the knots.
    """
    import lal
    import lalsimulation as ls

    start = _start_frequency(m1, m2, s1, s2, f_lower, stretch)
    pn = post_newtonian(m1, m2, s1, s2)
    stop = min(float(f_upper), _D["cutoff"] / pn[0])
    f = np.exp(np.linspace(np.log(start), np.log(stop), int(knots)))
    f[0], f[-1] = start, stop
    grid = lal.CreateREAL8Vector(f.size)
    grid.data = f
    h, _ = ls.SimInspiralChooseFDWaveformSequence(0.0, m1 * lal.MSUN_SI, m2 * lal.MSUN_SI, 0, 0, s1, 0, 0, s2, f_lower,
                                                  lal.PC_SI, 0.0, None, ls.IMRPhenomD, grid)
    h = h.data.data
    left = np.unwrap(np.angle(h * np.exp(1j * _phase(f, pn, np.exp, np.log))))
    size = np.abs(h) * f ** -INSPIRAL_AMPLITUDE_POWER
    return np.concatenate([[start, f_lower, stop], pn, size / size[0], left])


class TransferFunction:
    """The whitening of one detector and segment on the frequencies of a
    transform, with the decimation `WhiteningResponse.whiten` applies to a
    waveform given at the raw rate.

    :type response: wdf.analysis.whitening_response.WhiteningResponse
    :param size: samples of the transform at the stream's rate.
    :param raw_rate: Hz, rate the decimation starts from.
    :param with_scale: give also the size of the largest value, by which the
        others are divided.
    :return: numpy.ndarray (complex64) -- the values at ``k rate / size``, the
        largest of unit size: the projection does not depend on the scale. With
        `with_scale` a tuple: the values, the scale (float).
    """

    def __new__(cls, response, size, raw_rate, with_scale=False):
        from scipy.signal import firwin

        from wdf.analysis.whitening_response import decimation

        x = np.asarray(response.response, float)
        if x.size > size:
            raise ValueError(f"the response holds {x.size} samples, the transform {size}")
        held = np.zeros(int(size))
        held[:x.size] = x
        out = np.fft.rfft(np.roll(held, -int(response.centre)))
        step = decimation(raw_rate, response.rate)
        if step > 1:   # the filter of scipy.signal.resample_poly
            half = SCIPY_RESAMPLE_HALF_LENGTH * step
            taps = firwin(2 * half + 1, 1.0 / step, window=("kaiser", SCIPY_RESAMPLE_KAISER))
            f = np.arange(out.size) * response.rate / size
            out = out * (np.cos(2 * np.pi * np.outer(f / raw_rate, np.arange(-half, half + 1))) @ taps)
        largest = np.abs(out).max()
        values = (out / largest).astype(np.complex64)
        return (values, float(largest)) if with_scale else values


def _interpolated(values, place):
    """Cubic interpolation of the rows of `values`, sampled at 0, 1, ..., at
    `place` ``(rows, points)``, clamped to the samples."""
    last = values.shape[-1] - 1
    i = place.floor().long().clamp(1, last - 2)
    t = (place - i).to(values.dtype)
    out = 0
    for k in CUBIC_NODES:
        weight = 1
        for j in CUBIC_NODES:
            if j != k:
                weight = weight * (t - j) / (k - j)
        out = out + weight * values.gather(-1, i + k)
    return out


def whitened_quadratures(knots, transfer, arrivals, rate, size, window, beta=_D["beta"]):
    """The two whitened quadratures of a batch of waveforms in every detector.

    :param knots: tensor ``(n, len(HEADER) + 2 K)`` (float64), rows of `frequency_knots`.
    :param transfer: tensor ``(n, detectors, size // 2 + 1)``, `TransferFunction`.
    :param arrivals: tensor ``(n, detectors)`` (float64), s from the first
        sample of the window to the arrival.
    :param rate: Hz.
    :param size: samples of the transform: the waveform and the reach of the
        whitening beyond the window must fit in it.
    :param window: samples kept.
    :param beta: Kaiser parameter of the rise at the start.
    :return: tensor ``(n, detectors, 2, window)`` (float32), the two together
        of unit norm.
    """
    n, header, k = knots.shape[0], len(HEADER), (knots.shape[1] - len(HEADER)) // 2
    f = torch.arange(1, size // 2 + 1, device=knots.device, dtype=torch.float64) * float(rate) / size
    start, rise, stop = (knots[:, HEADER.index(name), None] for name in ("start", "f_lower", "stop"))
    where = (f >= start) & (f <= stop)
    log = torch.log(f)
    place = (log - torch.log(start)) / (torch.log(stop) - torch.log(start)) * (k - 1)
    size_f = _interpolated(knots[:, header:header + k], place) * torch.exp(INSPIRAL_AMPLITUDE_POWER * (log - torch.log(rise)))
    up = ((f - start) / (rise - start)).clamp(0, 1)
    size_f = size_f * where * torch.special.i0e(beta * torch.sqrt(up * (2 - up))) * torch.exp(
        beta * (torch.sqrt(up * (2 - up)) - 1)) / torch.special.i0e(torch.tensor(float(beta), dtype=torch.float64))
    phase = _interpolated(knots[:, header + k:], place) - _phase(f, [knots[:, j, None] for j in range(_MASS, header)], torch.exp, torch.log)
    spectrum = torch.zeros((n, transfer.shape[1], size), dtype=torch.complex64, device=knots.device)
    angle = phase[:, None] - 2 * np.pi * arrivals[:, :, None] * f
    spectrum[..., 1:size // 2 + 1] = torch.polar(size_f[:, None].float().expand(angle.shape), torch.remainder(
        angle, 2 * np.pi).float()) * transfer[..., 1:]
    out = torch.fft.ifft(spectrum)[..., :window]
    out = torch.stack([out.real, out.imag], 2)
    return out / out.square().sum(-1, keepdim=True).sum(2, keepdim=True).sqrt().clamp_min(torch.finfo(torch.float32).tiny)


def template_norms(knots, transfer, scale, rate, size):
    """The norm every whitened waveform has in every detector, for the same
    strain in all of them: the SNR it would have there at equal response of
    the detectors to its direction and polarisation.

    The norms of a row share a factor that is not given (the amplitudes of
    `frequency_knots` are relative to the first), so only the ratios between
    the detectors of a row have a meaning. The waveform is taken from its
    ``f_lower``, the rise before it left out: that frequency should be the one
    it has where the window of the projection starts.

    :param knots: tensor ``(n, len(HEADER) + 2 K)`` (float64), rows of `frequency_knots`.
    :param transfer: tensor ``(n, detectors, size // 2 + 1)``, `TransferFunction`.
    :param scale: tensor ``(n, detectors)`` (float64), the scale
        `TransferFunction` gives with `with_scale`.
    :param rate: Hz.
    :param size: samples of the transform.
    :return: tensor ``(n, detectors)`` (float64).
    """
    header, k = len(HEADER), (knots.shape[1] - len(HEADER)) // 2
    f = torch.arange(1, size // 2, device=knots.device, dtype=torch.float64) * float(rate) / size
    start, rise, stop = (knots[:, HEADER.index(name), None] for name in ("start", "f_lower", "stop"))
    log = torch.log(f)
    place = (log - torch.log(start)) / (torch.log(stop) - torch.log(start)) * (k - 1)
    amplitude = (_interpolated(knots[:, header:header + k], place) * torch.exp(INSPIRAL_AMPLITUDE_POWER * (log - torch.log(rise)))
                 * ((f >= rise) & (f <= stop)))
    weight = transfer[..., 1:size // 2].abs().double().square()
    return torch.einsum("nf,ndf->nd", amplitude.square(), weight).sqrt() * scale


def _pseudo_inverse(g):
    """The pseudo-inverse of symmetric 2 x 2 matrices, as `numpy.linalg.pinv`:
    one that spans a single dimension is inverted on it, a null one is null."""
    a, b, c = g[..., 0, 0], g[..., 0, 1], g[..., 1, 1]
    det, trace = a * c - b * b, a + c
    whole = det > torch.finfo(torch.float32).eps ** 2 * trace ** 2
    adjoint = torch.stack([c, -b, -b, a], -1).unflatten(-1, (2, 2))
    one = torch.where(trace > 0, trace, 1.0)[..., None, None] ** 2
    return torch.where(whole[..., None, None], adjoint / torch.where(whole, det, 1.0)[..., None, None], g / one)


def pair_projections(data, quadratures, offset_s, rate, max_shift, max_lag_s, statistic, energies=False, phase="real"):
    """The data of a pair projected on the quadratures of its two detectors:
    `projection.project_quadratures`, `best_pair_shift`, `shifted_projection`
    and `pair_coherence` for a batch.

    :param data: tensor ``(n, 2, samples)``, whitened.
    :param quadratures: tensor ``(n, 2, 2, samples)``.
    :param offset_s: tensor ``(n,)`` (float64), arrival in the first detector
        minus arrival in the second, neither waveform shifted.
    :param rate: Hz.
    :param max_shift: largest shift, samples.
    :param max_lag_s: largest delay between the two detectors, s.
    :param statistic: ``(first, last)`` samples of the window the coherence is
        computed on.
    :param energies: give also the energies of the two projections on that
        window, of which cc holds only the sum.
    :param phase: ``"real"`` or ``"free"``, as in `projection.pair_coherence`:
        free, X is the modulus of the cross-correlation of the analytic series
        (`projection.analytic_projection`), and the energies are theirs. The
        SNRs and the shifts do not depend on it.
    :return: tensor ``(n, 8)`` (float64) -- SNR in the first, in the second,
        of the two together, the shifts in s, rho_c, cc, the lag in s (first
        minus second). With `energies` ``(n, 10)``: E_A and E_B after them.
    """
    if phase not in PHASES:
        raise ValueError(f"phase {phase!r}: one of {PHASES}")
    n, samples, k = data.shape[0], data.shape[-1], int(max_shift)
    size = _fast_size(samples + k)
    moves = torch.arange(-k, k + 1, device=data.device)
    products = torch.fft.irfft(torch.fft.rfft(data, size)[:, :, None] * torch.fft.rfft(quadratures, size).conj(), size)
    products = products[..., moves % size].double()                                       # (n, 2, quadratures, shifts)
    gram = torch.einsum("ndqs,ndps->ndqp", quadratures, quadratures).double()
    coefficients = _pseudo_inverse(gram) @ products
    energy = (products * coefficients).sum(2)
    lag = offset_s[:, None, None] + (moves[:, None] - moves[None, :]) / float(rate)
    total = torch.where(lag.abs() <= max_lag_s + 1e-9, energy[:, 0, :, None] + energy[:, 1, None, :], -torch.inf).flatten(1)
    best = total.argmax(1)
    if not bool(torch.isfinite(total.gather(1, best[:, None])).all()):
        raise ValueError(f"no pair of shifts brings a delay within {max_lag_s} s")
    at = torch.stack([best // moves.numel(), best % moves.numel()], 1)                    # (n, 2)
    held = energy.gather(2, at[..., None])[..., 0].clamp_min(0)
    chosen = coefficients.gather(-1, at[:, :, None, None].expand(-1, -1, 2, 1))[..., 0]
    first, last = statistic
    index = torch.arange(first, last, device=data.device) - moves[at][..., None]          # the waveform moved later by the shift
    inside = (index >= 0) & (index < samples)
    parts = quadratures.gather(-1, index.clamp(0, samples - 1)[:, :, None].expand(-1, -1, 2, -1))
    series = (parts * chosen[..., None].float()).sum(2) * inside
    own = (series.double() ** 2).sum(-1)
    limit = min(int(np.floor(max_lag_s * rate + 1e-9)), last - first - 1)
    size = _fast_size(last - first + limit)
    lags = torch.arange(-limit, limit + 1, device=data.device)
    if phase == "free":   # the same estimate a quarter of a turn away: (a - i b)(p + i q)
        turned = (parts * torch.stack([-chosen[..., 1], chosen[..., 0]], -1)[..., None].float()).sum(2) * inside
        own = (own + (turned.double() ** 2).sum(-1)) / 2
        s = torch.fft.fft(torch.complex(series, turned), size)
        cross = torch.fft.ifft(s[:, 1] * s[:, 0].conj(), size)[:, lags % size].abs().double() / 2
    else:
        s = torch.fft.rfft(series, size)
        cross = torch.fft.irfft(s[:, 1] * s[:, 0].conj(), size)[:, lags % size].double()   # sum b(t + lag) a(t)
    top = cross.abs().argmax(1)
    x = cross.abs().gather(1, top[:, None])[:, 0]
    cc = 2 * x / own.sum(1).clamp_min(1e-12)
    return torch.stack([held[:, 0].sqrt(), held[:, 1].sqrt(), held.sum(1).sqrt(), moves[at[:, 0]] / float(rate),
                        moves[at[:, 1]] / float(rate), torch.sqrt(x * cc), cc, -lags[top] / float(rate),
                        *(own.unbind(1) if energies else ())], 1)


def candidate_energies(data, knots, transfer, arrivals, rate, size, max_shift, max_lag_s, block=_D["block"]):
    """The energy of the data of a pair projected on many waveforms, each
    window of data with its own: what `whitened_quadratures` and
    `pair_projections` give as the square of the SNR of the two detectors
    together, faster and approximate, to choose among waveforms.

    The products with a waveform at every shift are the transform of the
    spectrum of the data times that of the waveform. Only shifts up to
    `max_shift` are asked, so that spectrum is summed over blocks of
    frequencies first. The two quadratures are taken orthogonal and of the
    same norm, that of the whole waveform: a waveform should start where the
    window does.

    :param data: tensor ``(n, 2, samples)``, whitened, zero where there are none.
    :param knots: tensor ``(n, m, len(HEADER) + 2 K)`` (float64), rows of
        `frequency_knots` of the `m` waveforms of every window; the rise
        before ``f_lower`` is left out.
    :param transfer: tensor ``(n, 2, size // 2 + 1)``, `TransferFunction` at
        the frequencies ``k rate / size``.
    :param arrivals: tensor ``(n, m, 2)`` (float64), s from the first sample
        of the window to the arrival.
    :param rate: Hz.
    :param size: samples of the transform, not less than those of the window.
    :param max_shift: largest shift, samples.
    :param max_lag_s: largest delay between the two detectors, s, to the
        nearest sample.
    :param block: frequencies summed together: ``block / size * max_shift``
        well below one, and a power of two.
    :return: tensor ``(n, m)`` (float32).
    """
    if data.shape[-1] > size:
        raise ValueError(f"the window holds {data.shape[-1]} samples, the transform {size}")
    header, k, move = len(HEADER), (knots.shape[-1] - len(HEADER)) // 2, int(max_shift)
    groups = size // 2 // int(block)
    if 2 * groups * int(block) != size or 2 * move >= 2 * groups:
        raise ValueError(f"blocks of {block} frequencies do not divide a transform of {size} samples, or leave no room for {move} shifts")
    n, m = knots.shape[:2]
    f = torch.arange(size // 2, device=knots.device, dtype=torch.float64) * float(rate) / size
    log = torch.log(f.clamp_min(float(rate) / size))
    rows = knots.flatten(0, 1)
    rise, stop = (rows[:, HEADER.index(name), None] for name in ("f_lower", "stop"))
    start = rows[:, HEADER.index("start"), None]
    place = (log - torch.log(start)) / (torch.log(stop) - torch.log(start)) * (k - 1)
    amplitude = (_interpolated(rows[:, header:header + k], place) * torch.exp(INSPIRAL_AMPLITUDE_POWER * (log - torch.log(rise)))
                 * ((f >= rise) & (f <= stop))).float().unflatten(0, (n, m))
    phase = (_interpolated(rows[:, header + k:], place)
             - _phase(f.clamp_min(float(rate) / size), [rows[:, j, None] for j in range(_MASS, header)], torch.exp, torch.log)).unflatten(0, (n, m))
    filtered = torch.fft.rfft(data, size)[..., :-1] * transfer[..., :-1].conj()
    weight = transfer[..., :-1].abs().square()
    centre = f.unflatten(0, (groups, int(block))).mean(-1)
    turns = torch.exp(2j * np.pi * centre[0] * torch.arange(-move, move + 1, device=knots.device) / float(rate)).to(torch.complex64)
    held = []
    for d in range(2):
        angle = torch.remainder(2 * np.pi * arrivals[:, :, d, None] * f - phase, 2 * np.pi).float()
        spectrum = (torch.polar(amplitude, angle) * filtered[:, d, None]).unflatten(-1, (groups, int(block))).sum(-1)
        series = torch.fft.ifft(spectrum, 2 * groups, norm="forward")
        series = torch.cat([series[..., -move:], series[..., :move + 1]], -1) if move else series[..., :1]
        # each quadrature holds half the energy of the complex waveform
        norm = (amplitude.square() * weight[:, d, None]).sum(-1) * size / 2
        held.append((series * turns).abs().square() / norm.clamp_min(torch.finfo(torch.float32).tiny)[..., None])
    first, second = held
    reach = int(np.floor(max_lag_s * rate + 1e-9))
    # the best of the second detector within the delay of every shift of the first
    at = torch.arange(2 * move + 1, device=knots.device) + torch.round((arrivals[..., 0] - arrivals[..., 1]) * float(rate)).long()[..., None]
    inside = (at >= -reach) & (at <= 2 * move + reach)
    top = torch.nn.functional.max_pool1d(torch.nn.functional.pad(second, (2 * reach, 2 * reach)), 2 * reach + 1, 1)   # of the shifts -reach ... 2 move + reach
    total = first + top.gather(-1, (at + reach).clamp(0, top.shape[-1] - 1))
    return torch.where(inside, total, -torch.inf).amax(-1)


def _fast_size(n):
    """The smallest product of powers of 2, 3 and 5 not below `n`."""
    from scipy.fft import next_fast_len

    return int(next_fast_len(int(n), real=True))
