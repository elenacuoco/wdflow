"""The projection of whitened data on the quadratures of a waveform and the
coherent quantities of two detectors (wdf.analysis.projection)."""
import numpy as np
import pytest

from wdf.analysis import projection as pj

FS = 1024.0


def quadratures(n=4096, centre=2048, f0=80.0, width=0.05):
    """A sine-Gaussian and the same a quarter of a turn later, not normalised."""
    t = (np.arange(n) - centre) / FS
    envelope = np.exp(-0.5 * (t / width) ** 2)
    return np.stack([3.0 * envelope * np.cos(2 * np.pi * f0 * t), 3.0 * envelope * np.sin(2 * np.pi * f0 * t)])


@pytest.mark.parametrize("shift", [0, 17, -23])
def test_amplitude_phase_and_shift_are_recovered(shift):
    w, amplitude, phase = quadratures(), 0.7, 1.1
    signal = pj.shifted(amplitude * (np.cos(phase) * w[0] + np.sin(phase) * w[1]), shift)
    p = pj.project_quadratures(signal, w, 40)
    best = int(np.argmax(p.energy))
    assert p.shifts[best] == shift and p.energy.size == p.coefficients.shape[1] == 81
    assert np.hypot(*p.coefficients[:, best]) == pytest.approx(amplitude, rel=1e-6)
    assert np.arctan2(p.coefficients[1, best], p.coefficients[0, best]) == pytest.approx(phase, abs=1e-6)
    assert p.energy[best] == pytest.approx(signal @ signal, rel=1e-6)
    np.testing.assert_allclose(pj.shifted_projection(w, p, best), signal, atol=1e-6)


def test_the_energy_in_white_noise_has_two_degrees_of_freedom():
    rng, w = np.random.default_rng(4), quadratures()
    energy = [pj.project_quadratures(rng.standard_normal(w.shape[1]), w, 0).energy[0] for _ in range(2000)]
    assert np.mean(energy) == pytest.approx(2.0, abs=0.15) and np.var(energy) == pytest.approx(4.0, abs=0.8)


def test_proportional_quadratures_are_projected_on_the_one_they_span():
    w = quadratures()[0]
    p = pj.project_quadratures(2.0 * w, np.stack([w, w]), 3)
    assert np.isfinite(p.energy).all() and p.energy[3] == pytest.approx(4.0 * (w @ w), rel=1e-9)
    null = pj.project_quadratures(w, np.zeros((2, w.size)), 3)
    assert np.all(null.energy == 0) and np.all(null.coefficients == 0)


def test_the_projection_refuses_other_lengths_and_shifts():
    with pytest.raises(ValueError, match="samples"):
        pj.project_quadratures(np.zeros(10), np.zeros((2, 9)), 1)
    with pytest.raises(ValueError, match="max_shift"):
        pj.project_quadratures(np.zeros(10), np.zeros((2, 10)), 10)


def test_shifted_enters_zeros():
    x = np.arange(1.0, 6.0)
    assert pj.shifted(x, 2).tolist() == [0, 0, 1, 2, 3]
    assert pj.shifted(x, -2).tolist() == [3, 4, 5, 0, 0]
    assert pj.shifted(x, 0).tolist() == x.tolist()
    assert not pj.shifted(x, 9).any() and not pj.shifted(x, -9).any()


def test_the_pair_of_shifts_stays_within_the_delay():
    """Alone, each detector prefers a shift that puts the two too far apart."""
    shifts = np.arange(-10, 11)

    def held(peak):
        return pj.Projection(np.exp(-0.5 * (shifts - peak) ** 2 / 9.0), np.zeros((2, 21)), shifts)

    first, second = held(8), held(-8)
    free = pj.best_pair_shift(first, second, 0.0, FS, 1.0)
    assert (shifts[free.first], shifts[free.second]) == (8, -8) and free.lag_s == pytest.approx(16 / FS)
    bound = pj.best_pair_shift(first, second, 0.0, FS, 6 / FS)
    assert shifts[bound.first] - shifts[bound.second] == 6 and bound.energy < free.energy
    assert pj.best_pair_shift(first, second, -16 / FS, FS, 0.0).lag_s == pytest.approx(0.0)
    with pytest.raises(ValueError, match="no pair"):
        pj.best_pair_shift(first, second, 1.0, FS, 0.0)


def test_the_coherent_quantities_of_a_constructed_pair():
    """The same signal of amplitude ratio r, the first `delay` samples later
    and of opposite sign: X = r E, cc = 2 r / (1 + r^2)."""
    s, r, delay = quadratures()[0], 0.5, 7
    c = pj.pair_coherence(-pj.shifted(s, delay), r * s, FS, 10 / FS)
    energy = s @ s
    assert c.lag_s == pytest.approx(delay / FS) and c.sign == -1
    assert (c.energy_first, c.energy_second) == pytest.approx((energy, r ** 2 * energy), rel=1e-6)
    assert c.cross == pytest.approx(r * energy, rel=1e-6)
    assert c.cc == pytest.approx(2 * r / (1 + r ** 2), rel=1e-6)
    assert c.rho_c == pytest.approx(np.sqrt(c.cross * c.cc), rel=1e-12)
    # the lag is bounded, and one detector alone is not coherent
    assert abs(pj.pair_coherence(pj.shifted(s, delay), s, FS, 3 / FS).lag_s) <= 3 / FS
    alone = pj.pair_coherence(s, np.zeros_like(s), FS, 10 / FS)
    assert alone.cc == 0.0 and alone.rho_c == 0.0
    with pytest.raises(ValueError):
        pj.pair_coherence(s, s[:-1], FS, 0.0)


def test_coherence_is_the_formula_to_the_bit():
    rng = np.random.default_rng(1)
    x, a, b = rng.gamma(4.0, 3.0, (3, 1000))
    cc, rho = pj.coherence(x, a, b)
    expected = 2 * x / np.maximum(a + b, 1e-12)
    assert np.array_equal(cc, expected) and np.array_equal(rho, np.sqrt(x * expected))
    assert pj.coherence(0.0, 0.0, 0.0) == (0.0, 0.0)


def test_the_analytic_projection_is_the_estimate_and_its_quarter_turn():
    q = quadratures()
    held = pj.project_quadratures(np.cos(0.7) * q[0] + np.sin(0.7) * q[1], q, 10)
    z = pj.analytic_projection(q, held, 13)
    assert z.real == pytest.approx(pj.shifted_projection(q, held, 13), abs=1e-12)
    centre = pj.analytic_projection(q, held, 10)
    assert centre.imag == pytest.approx(np.cos(0.7) * q[1] - np.sin(0.7) * q[0], abs=1e-6)
    with pytest.raises(ValueError, match="two quadratures"):
        pj.analytic_projection(q[:1], held, 0)


@pytest.mark.parametrize("turn", [0.0, 0.5, np.pi / 2, 2.5, np.pi])
def test_a_free_phase_recovers_what_a_turn_between_the_detectors_takes(turn):
    """The same waveform in both, the second turned and `r` times as large: the
    real X falls as the cosine of the turn, the free one is r E."""
    q, r, delay = quadratures(width=0.2), 0.5, 7
    energy = q[0] @ q[0]
    first = pj.shifted(q[0], delay)
    second = r * (np.cos(turn) * q[0] + np.sin(turn) * q[1])
    held = [pj.project_quadratures(x, q, 20) for x in (first, second)]
    at = pj.best_pair_shift(*held, 0.0, FS, 10 / FS)
    pair = at.first, at.second
    # no lag beyond the delay kept: a lag would turn the phase of a waveform of one frequency
    series = [pj.shifted(pj.shifted_projection(q, h, k), -h.shifts[k]) for h, k in zip(held, pair)]
    real = pj.pair_coherence(*series, FS, 0.0)
    assert real.cross == pytest.approx(r * energy * abs(np.cos(turn)), abs=1e-3 * energy)
    free = pj.pair_coherence(*(pj.analytic_projection(q, h, k) for h, k in zip(held, pair)), FS, 10 / FS, phase="free")
    assert free.cross == pytest.approx(r * energy, rel=1e-3)
    assert free.cc == pytest.approx(2 * r / (1 + r ** 2), rel=1e-3)
    assert (free.energy_first, free.energy_second) == pytest.approx((energy, r ** 2 * energy), rel=1e-3)
    assert free.lag_s == pytest.approx(delay / FS, abs=1.5 / FS)


def test_a_free_phase_in_noise_leaves_only_the_balance_of_the_energies():
    """Two projections of noise on one waveform: free, X is the root of the
    product of the energies; real, it is that times the cosine of a phase at random."""
    q, rng = quadratures(width=0.2), np.random.default_rng(2)
    ratio = {"real": [], "free": []}
    for _ in range(300):
        held = [pj.project_quadratures(x, q, 0) for x in rng.standard_normal((2, q.shape[1]))]
        z = [pj.analytic_projection(q, h, 0) for h in held]
        for phase, pair in (("real", [s.real for s in z]), ("free", z)):
            c = pj.pair_coherence(*pair, FS, 0.0, phase=phase)
            assert c.cc <= 1 + 1e-9
            ratio[phase].append(c.cross / np.sqrt(c.energy_first * c.energy_second))
    assert np.array(ratio["free"]) == pytest.approx(1.0, abs=1e-6)
    assert np.mean(ratio["real"]) == pytest.approx(2 / np.pi, abs=0.06)


def test_the_phase_is_one_of_two_and_free_needs_analytic_series():
    s = quadratures()[0]
    with pytest.raises(ValueError, match="phase"):
        pj.pair_coherence(s, s, FS, 0.0, phase="any")
    with pytest.raises(ValueError, match="analytic"):
        pj.pair_coherence(s, s, FS, 0.0, phase="free")
    assert pj.pair_coherence(s, s, FS, 0.0) == pj.pair_coherence(s, s, FS, 0.0, phase="real")


@pytest.mark.parametrize("amplitude", [6.0, 12.0])
def test_the_shift_probability_covers_the_true_shift(amplitude):
    rng, w = np.random.default_rng(11), quadratures(width=0.02)
    w = w / np.sqrt((w ** 2).sum(1, keepdims=True))
    inside, spread, k = [], [], 40
    for _ in range(400):
        true = int(rng.integers(-15, 16))
        phase = rng.uniform(0, 2 * np.pi)
        x = pj.shifted(amplitude * (np.cos(phase) * w[0] + np.sin(phase) * w[1]), true) + rng.standard_normal(w.shape[1])
        p = pj.shift_probability(pj.project_quadratures(x, w, k))
        assert p.size == 2 * k + 1 and p.sum() == pytest.approx(1.0)
        order = np.argsort(-p)
        held = order[:int(np.searchsorted(np.cumsum(p[order]), 0.9)) + 1]
        inside.append(true + k in held)
        spread.append(np.sqrt(p @ np.arange(-k, k + 1.0) ** 2 - (p @ np.arange(-k, k + 1.0)) ** 2))
    assert 0.86 <= np.mean(inside) <= 0.99                     # whole samples: the region holds 0.9 or a little more
    assert np.median(spread) == pytest.approx(np.sqrt(2) * 0.02 * FS / amplitude, rel=0.35)
