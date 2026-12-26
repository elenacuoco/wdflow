"""The batched whitening and projection (wdf.analysis.projection_batch) against
wdf.analysis.whitening_response and wdf.analysis.projection, one at a time."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from wdf.analysis import projection as one  # noqa: E402
from wdf.analysis import projection_batch as many  # noqa: E402
from wdf.analysis.whitening_response import WhiteningResponse  # noqa: E402

RATE, RAW, WINDOW, ARRIVAL = 2048.0, 4096.0, 8192, 3.0


def response():
    """A band-pass filter of two seconds as the response of a whitening."""
    from scipy.signal import firwin

    taps = firwin(4097, [30.0, 700.0], fs=RATE, pass_zero=False)
    return WhiteningResponse(taps, 2048, RATE, {})


@pytest.mark.parametrize("fill", ["whole", "one quadrature", "null"])
def test_the_projection_is_that_of_one_window(fill):
    rng = np.random.default_rng(0)
    n, w, shift, lag = 6, 3000, 60, 21 / RATE
    q = rng.standard_normal((n, 2, 2, w)) * np.hanning(w)
    if fill == "one quadrature":
        q[:, :, 1] = 0
    if fill == "null":
        q[:, 1] = 0
    x = rng.standard_normal((n, 2, w)) + 0.3 * q[:, :, 0]
    offset = rng.uniform(-0.01, 0.01, n)
    got = many.pair_projections(torch.tensor(x, dtype=torch.float32), torch.tensor(q, dtype=torch.float32), torch.tensor(offset),
                                RATE, shift, lag, (500, 2500)).numpy()
    for i in range(n):
        p = [one.project_quadratures(x[i, d], q[i, d], shift) for d in range(2)]
        b = one.best_pair_shift(*p, offset[i], RATE, lag)
        c = one.pair_coherence(*(one.shifted_projection(q[i, d], p[d], k)[500:2500] for d, k in enumerate((b.first, b.second))), RATE, lag)
        energy = [p[0].energy[b.first], p[1].energy[b.second]]
        assert got[i, :3] == pytest.approx([*np.sqrt(energy), np.sqrt(sum(energy))], abs=1e-3)
        assert got[i, 5:7] == pytest.approx([c.rho_c, c.cc], abs=1e-3)
        if fill == "whole":
            assert got[i, 3:5] == pytest.approx([p[0].shifts[b.first] / RATE, p[1].shifts[b.second] / RATE]) and got[i, 7] == pytest.approx(c.lag_s)


@pytest.mark.parametrize("m1, m2, spin, f_lower", [(30.0, 20.0, 0.5, 20.0), (80.0, 60.0, -0.3, 16.0), (4.0, 3.0, 0.0, 45.0)])
def test_the_quadratures_span_those_whitened_in_time(m1, m2, spin, f_lower):
    pytest.importorskip("pycbc")
    from wdf.mock.waveforms import arrival_index, cbc_polarisations

    held = response()
    hp, hc = cbc_polarisations(m1, m2, spin, spin, f_lower=f_lower, sample_rate=RAW, approximant="IMRPhenomD")
    arrival = 1000000000.0 + ARRIVAL + 37 / RAW
    reference = np.stack([held.whiten(h, RAW, arrival - arrival_index(h) / RAW, 1000000000.0, WINDOW) for h in (hp, hc)])
    size = int(32 * RATE)
    knots = torch.tensor(many.frequency_knots(m1, m2, spin, spin, f_lower, RATE / 2)[None])
    transfer = torch.tensor(many.TransferFunction(held, size, RAW))[None, None]
    got = many.whitened_quadratures(knots, transfer, torch.tensor([[arrival - 1000000000.0]], dtype=torch.float64), RATE, size, WINDOW)
    got = got[0, 0].double().numpy()
    basis = np.linalg.qr(got.T)[0]
    for q in reference:   # the part of the reference in the span of the two quadratures
        assert np.linalg.norm(basis.T @ q) / np.linalg.norm(q) > 0.999


def test_the_scale_and_the_energies_are_added_to_the_same_values():
    held, size = response(), int(16 * RATE)
    values = many.TransferFunction(held, size, RAW)
    same, scale = many.TransferFunction(held, size, RAW, with_scale=True)
    louder = many.TransferFunction(WhiteningResponse(3.0 * held.response, held.centre, RATE, {}), size, RAW, with_scale=True)
    assert np.array_equal(values, same) and louder[1] == pytest.approx(3.0 * scale)
    rng = np.random.default_rng(1)
    x, q = (torch.tensor(rng.standard_normal(shape), dtype=torch.float32) for shape in ((4, 2, 2000), (4, 2, 2, 2000)))
    args = x, q, torch.zeros(4, dtype=torch.float64), RATE, 20, 0.01, (300, 1700)
    short, long = many.pair_projections(*args), many.pair_projections(*args, energies=True)
    assert short.shape == (4, 8) and torch.equal(long[:, :8], short)
    for i in range(4):
        p = [one.project_quadratures(x[i, d].numpy(), q[i, d].numpy(), 20) for d in range(2)]
        b = one.best_pair_shift(*p, 0.0, RATE, 0.01)
        c = one.pair_coherence(*(one.shifted_projection(q[i, d].numpy(), p[d], k)[300:1700] for d, k in enumerate((b.first, b.second))), RATE, 0.01)
        assert long[i, 8:].numpy() == pytest.approx([c.energy_first, c.energy_second], rel=1e-3)


def test_the_free_phase_is_that_of_one_window():
    rng = np.random.default_rng(4)
    n, w, shift, lag, part = 6, 3000, 60, 21 / RATE, slice(500, 2500)
    # quadratures a quarter of a turn from each other, the second detector turned by a random phase
    t = np.arange(w) / RATE
    wave = np.exp(2j * np.pi * (40 * t + 30 * t ** 2)) * np.hanning(w) * rng.uniform(0.2, 1.0, (n, 2, 1))
    q = np.stack([wave.real, wave.imag], 2)
    x = rng.standard_normal((n, 2, w)) + 0.4 * (wave * np.exp(1j * rng.uniform(0, 2 * np.pi, (n, 2, 1)))).real
    offset = rng.uniform(-0.01, 0.01, n)
    args = torch.tensor(x, dtype=torch.float32), torch.tensor(q, dtype=torch.float32), torch.tensor(offset), RATE, shift, lag, (500, 2500)
    free, real, plain = (many.pair_projections(*args, energies=True, **k).numpy() for k in ({"phase": "free"}, {"phase": "real"}, {}))
    assert np.array_equal(real, plain) and np.array_equal(free[:, :5], real[:, :5])   # SNRs and shifts do not depend on it
    assert (free[:, 5] > real[:, 5] - 1e-2).all() and (free[:, 6] <= 1 + 1e-6).all()
    for i in range(n):
        p = [one.project_quadratures(x[i, d], q[i, d], shift) for d in range(2)]
        b = one.best_pair_shift(*p, offset[i], RATE, lag)
        c = one.pair_coherence(*(one.analytic_projection(q[i, d], p[d], k)[part] for d, k in enumerate((b.first, b.second))), RATE, lag, phase="free")
        assert free[i, 5:7] == pytest.approx([c.rho_c, c.cc], abs=1e-3)
        assert free[i, 7] == pytest.approx(c.lag_s, abs=1.5 / RATE) and free[i, 8:] == pytest.approx([c.energy_first, c.energy_second], rel=1e-3)
    with pytest.raises(ValueError, match="phase"):
        many.pair_projections(*args, phase="any")


@pytest.mark.parametrize("m1, m2, spin", [(30.0, 20.0, 0.5), (4.0, 3.0, 0.0)])
def test_the_norms_are_those_of_the_same_strain_whitened_in_each_detector(m1, m2, spin):
    pytest.importorskip("pycbc")
    from scipy.signal import firwin

    from wdf.mock.waveforms import arrival_index, cbc_polarisations, inspiral_frequency

    # three detectors: other scales, and the last with another band
    held = [WhiteningResponse(g * firwin(4097, band, fs=RATE, pass_zero=False), 2048, RATE, {})
            for g, band in ((1.0, [30.0, 700.0]), (0.25, [30.0, 700.0]), (2.0, [90.0, 300.0]))]
    seconds, size = 7.0, int(32 * RATE)
    begin = max(16.0, inspiral_frequency((m1 * m2) ** 0.6 / (m1 + m2) ** 0.2, seconds))
    knots = torch.tensor(many.frequency_knots(m1, m2, spin, spin, begin, RATE / 2, 256, stretch=1.0)[None])
    made = [many.TransferFunction(r, size, RAW, with_scale=True) for r in held]
    got = many.template_norms(knots, torch.tensor(np.stack([t for t, _ in made]))[None], torch.tensor([[s for _, s in made]], dtype=torch.float64), RATE, size)[0].numpy()
    hp, _ = cbc_polarisations(m1, m2, spin, spin, f_lower=16.0, sample_rate=RAW, approximant="IMRPhenomD")
    norms = np.array([np.linalg.norm(r.whiten(hp, RAW, -arrival_index(hp) / RAW, -seconds, int((seconds + 1) * RATE))) for r in held])
    assert got[1] / got[0] == pytest.approx(0.25)
    assert got / got[0] == pytest.approx(norms / norms[0], rel=0.01)


def candidates(n, m, size, seed=3):
    """Knots and arrivals of `m` binaries for each of `n` windows, starting
    about where a window of `WINDOW` samples does."""
    from wdf.mock import component_masses
    from wdf.mock.waveforms import inspiral_frequency

    rng = np.random.default_rng(seed)
    knots = np.empty((n, m), object)
    for i, j in np.ndindex(n, m):
        chirp, spin = rng.uniform(6.0, 30.0), rng.uniform(-0.5, 0.5)
        m1, m2 = component_masses(chirp, rng.uniform(1.0, 3.0))
        knots[i, j] = many.frequency_knots(m1, m2, spin, spin, max(16.0, inspiral_frequency(chirp, ARRIVAL)), RATE / 2, 256, stretch=1.0)
    first = ARRIVAL + rng.uniform(-0.05, 0.05, (n, m))
    arrivals = np.stack([first, first + rng.uniform(-0.01, 0.01, (n, m))], -1)
    transfer = torch.tensor(many.TransferFunction(response(), size, RAW))[None, None].expand(n, 2, -1)
    return torch.tensor(np.array(knots.tolist())), torch.tensor(arrivals), transfer


@pytest.mark.parametrize("shift, lag", [(100, 0.021), (10, 0.021), (0, 0.021)])
def test_the_energies_of_many_waveforms_are_those_of_their_projections(shift, lag):
    pytest.importorskip("pycbc")
    n, m, size = 3, 5, int(16 * RATE)
    knots, arrivals, transfer = candidates(n, m, size)
    # the reference: every waveform brought to time, its rise as short as the interpolation allows
    rows = knots.flatten(0, 1).clone()
    held = many.whitened_quadratures(torch.where(torch.arange(rows.shape[1]) == 1, rows * (1 + 1e-6), rows), transfer.repeat_interleave(m, 0),
                                     arrivals.flatten(0, 1), RATE, size, WINDOW)
    x = torch.randn((n, 2, WINDOW), generator=torch.Generator().manual_seed(0)) * 0.5
    x = x + 12 * held.unflatten(0, (n, m))[:, 2, :, 0]                       # the third waveform of every window is in the data
    offset = (arrivals[..., 0] - arrivals[..., 1]).flatten()
    exact = many.pair_projections(x.repeat_interleave(m, 0), held, offset, RATE, shift, lag, (0, WINDOW))[:, 2].reshape(n, m)
    got = many.candidate_energies(x, knots, transfer, arrivals, RATE, size, shift, lag).sqrt()
    assert (exact.gather(1, got.argmax(1)[:, None])[:, 0] > exact.amax(1) - 0.1).all()   # two of the waveforms may be close to each other
    assert got.double().numpy() == pytest.approx(exact.numpy(), rel=0.05, abs=0.15)


def test_the_energies_refuse_a_transform_that_does_not_fit():
    n, m, size = 1, 1, 4096
    zeros = torch.zeros
    args = zeros(n, m, len(many.HEADER) + 32, dtype=torch.float64), zeros(n, 2, size // 2 + 1), zeros(n, m, 2, dtype=torch.float64)
    with pytest.raises(ValueError, match="transform"):
        many.candidate_energies(zeros(n, 2, size + 1), *args, RATE, size, 10, 0.02)
    with pytest.raises(ValueError, match="blocks"):
        many.candidate_energies(zeros(n, 2, size), *args, RATE, size, 10, 0.02, block=3)
