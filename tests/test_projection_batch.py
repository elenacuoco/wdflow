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
