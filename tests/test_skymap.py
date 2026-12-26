"""The sky region a network's arrival times imply, and what it must satisfy."""
import numpy as np
import pytest

from wdf.analysis.skymap import (
    arrival_delay, contains, credible_area, delays_closure, localise, localise_delays, sky_grid,
)
from wdf.analysis.detectors import light_travel_time

GPS = 1400000000.0


def _arrivals(ra, dec, ifos, gps=GPS):
    """The times a source at `(ra, dec)` would produce, exactly."""
    return {ifo: gps + float(arrival_delay(ra, dec, gps, ifo, ifos[0]))
            for ifo in ifos}


def test_no_delay_can_exceed_the_light_travel_time():
    """The model delay is a projection of a baseline, so it is bounded by it."""
    ra, dec = sky_grid(120, 60)
    delay = arrival_delay(ra, dec, GPS, "H1", "L1")
    assert np.abs(delay).max() <= light_travel_time("H1", "L1") * (1 + 1e-9)


def test_two_detectors_give_a_ring_and_three_give_a_patch():
    """A second baseline crosses the first, so the region shrinks."""
    ra_true, dec_true = 1.2, -0.4
    times = _arrivals(ra_true, dec_true, ("H1", "L1", "V1"))
    spreads = {ifo: 5e-4 for ifo in times}

    pair = localise({k: times[k] for k in ("H1", "L1")},
                    {k: spreads[k] for k in ("H1", "L1")}, 180, 90)
    triple = localise(times, spreads, 180, 90)

    assert credible_area(triple[2]) < 0.5 * credible_area(pair[2])


def test_the_true_position_is_inside_the_region():
    """The region is where the measurement puts the source, so it holds it."""
    rng = np.random.default_rng(0)
    inside = 0
    for _ in range(30):
        ra_true = rng.uniform(0.0, 2.0 * np.pi)
        dec_true = np.arcsin(rng.uniform(-1.0, 1.0))
        times = _arrivals(ra_true, dec_true, ("H1", "L1"))
        ra, dec, weight = localise(times, {ifo: 5e-4 for ifo in times}, 180, 90)
        inside += contains(ra_true, dec_true, ra, dec, weight, level=0.9)
    assert inside == 30


def test_a_common_shift_of_every_arrival_moves_nothing():
    """Only differences carry direction, so placing the event late is harmless."""
    times = _arrivals(0.7, 0.3, ("H1", "L1", "V1"))
    spreads = {ifo: 5e-4 for ifo in times}
    here = localise(times, spreads, 120, 60)[2]
    later = localise({ifo: t + 3.0 for ifo, t in times.items()}, spreads, 120, 60)[2]
    # The sky rotates with absolute time, so the map is compared at the same
    # orientation: a shift common to every detector leaves the differences, and
    # therefore the region relative to that orientation, unchanged.
    assert credible_area(here) == pytest.approx(credible_area(later), rel=0.05)


def test_a_wider_spread_gives_a_wider_region():
    times = _arrivals(0.7, 0.3, ("H1", "L1"))
    narrow = localise(times, {ifo: 2e-4 for ifo in times}, 180, 90)[2]
    wide = localise(times, {ifo: 2e-3 for ifo in times}, 180, 90)[2]
    assert credible_area(wide) > credible_area(narrow)


def test_one_detector_cannot_place_a_source():
    with pytest.raises(ValueError, match="at least two detectors"):
        localise({"H1": GPS}, {"H1": 1e-3})


def test_a_spread_that_is_not_positive_is_refused():
    with pytest.raises(ValueError, match="must be positive"):
        localise({"H1": GPS, "L1": GPS}, {"H1": 0.0, "L1": 1e-3})


def test_a_missing_spread_names_the_detector():
    with pytest.raises(KeyError, match="L1"):
        localise({"H1": GPS, "L1": GPS}, {"H1": 1e-3})


def test_the_arrival_delays_agree_with_an_independent_ephemeris():
    """The Earth's rotation is checked outside this module, not against itself.

    Every internal test of a sky map passes under a constant error in the
    sidereal angle, because such an error rotates the map and the source
    together. Only a reference computed elsewhere can catch it, so this test
    compares the predicted arrival-time differences with pycbc's detector
    ephemeris and is skipped where that is unavailable.
    """
    pycbc_detector = pytest.importorskip("pycbc.detector")

    ra, dec = np.deg2rad(197.450374), np.deg2rad(-23.381495)
    detectors = {ifo: pycbc_detector.Detector(ifo) for ifo in ("H1", "L1", "V1")}
    for gps in (1126259462.4, 1187008882.4, 1400000000.0):
        for a, b in (("H1", "L1"), ("H1", "V1"), ("L1", "V1")):
            mine = float(arrival_delay(ra, dec, gps, a, b))
            theirs = (detectors[a].time_delay_from_earth_center(ra, dec, gps)
                      - detectors[b].time_delay_from_earth_center(ra, dec, gps))
            # Tens of microseconds is the mean-sidereal approximation; a wrong
            # epoch constant showed up here as hundreds.
            assert abs(mine - theirs) < 100e-6, (gps, a, b, mine, theirs)


PAIRS = (("H1", "L1"), ("H1", "V1"), ("L1", "V1"))


def _draws_of_pairs(rng, sigma, modes=False, count=1500):
    """A source drawn over the sky and the posterior draws of its three delays.

    Every detector has its own timing error, shared by the pairs it is in. With
    `modes` a posterior has two values, a cycle apart, of probability 0.65 and
    0.35, and the true one is either of them with that probability. The draws
    are cut at the light travel time, as those of a posterior with the prior of
    an even sky.
    """
    ra, dec = rng.uniform(0.0, 2.0 * np.pi), np.arcsin(rng.uniform(-1.0, 1.0))
    error = {ifo: rng.normal(0.0, s) for ifo, s in sigma.items()}
    draws = {}
    for a, b in PAIRS:
        limit, spread = light_travel_time(a, b), np.hypot(sigma[a], sigma[b])
        centre = np.repeat(float(arrival_delay(ra, dec, GPS, a, b)) + error[a] - error[b], 2)
        if modes:
            centre[int(rng.random() < 0.65)] += rng.choice([-1, 1]) * 5e-3
        some = rng.choice(centre, 30 * count, p=[0.65, 0.35]) + spread * rng.standard_normal(30 * count)
        some = some[np.abs(some) <= limit][:count]
        draws[a, b] = some if some.size > 50 else rng.uniform(-limit, limit, count)
    return ra, dec, draws


@pytest.mark.parametrize("modes", [False, True])
@pytest.mark.parametrize("sigma", [{"H1": 1e-3, "L1": 1e-3, "V1": 1e-3},
                                   {"H1": 7e-4, "L1": 7e-4, "V1": 4e-3}])
def test_three_simulated_delays_hold_the_source_at_least_as_often_as_stated(sigma, modes):
    rng = np.random.default_rng(3)
    trials, inside, ring, areas = 150, 0, 0, []
    for _ in range(trials):
        ra, dec, draws = _draws_of_pairs(rng, sigma, modes)
        three = localise_delays(draws, GPS, 180, 90, 256)
        one = localise_delays({PAIRS[0]: draws[PAIRS[0]]}, GPS, 180, 90, 256)
        inside += contains(ra, dec, *three, level=0.9)
        ring += contains(ra, dec, *one, level=0.9)
        areas.append((credible_area(three[2]), credible_area(one[2])))
    # Three standard deviations of a binomial of 150 trials at 0.9.
    assert inside / trials > 0.9 - 0.074
    assert abs(ring / trials - 0.9) < 0.074
    three, one = np.median(areas, axis=0)
    assert three < 0.5 * one


def test_the_ring_of_gaussian_draws_is_that_of_the_times():
    rng = np.random.default_rng(1)
    draws = 2e-3 + 1e-3 * rng.standard_normal(20000)
    ring = localise_delays({("H1", "L1"): draws}, GPS)[2]
    spread = 1e-3 / np.sqrt(2)
    times = localise({"H1": GPS + 2e-3, "L1": GPS}, {"H1": spread, "L1": spread})[2]
    assert np.abs(ring - times).sum() < 0.1


def test_the_order_of_the_detectors_of_a_pair_does_not_matter():
    draws = 2e-3 + 1e-3 * np.random.default_rng(1).standard_normal(2000)
    here = localise_delays({("H1", "L1"): draws}, GPS, 90, 45)[2]
    there = localise_delays({("L1", "H1"): -draws}, GPS, 90, 45)[2]
    assert here == pytest.approx(there)


def test_draws_with_no_information_leave_the_whole_sky():
    limit = light_travel_time("H1", "L1")
    weight = localise_delays({("H1", "L1"): np.linspace(-limit, limit, 5001)}, GPS, 180, 90)[2]
    assert credible_area(weight) == pytest.approx(0.9 * 41253.0, rel=0.03)


def test_delays_that_cannot_be_used_are_refused():
    with pytest.raises(ValueError, match="no delay"):
        localise_delays({}, GPS)
    with pytest.raises(ValueError, match="draws within"):
        localise_delays({("H1", "L1"): [0.05, 0.06, 0.07]}, GPS)


def test_the_closure_tells_one_source_from_two():
    rng = np.random.default_rng(2)
    ab, bc, ac = (c + 5e-4 * rng.standard_normal(2000) for c in (3e-3, -9e-3, -6e-3))
    assert delays_closure(ab, bc, ac) > 0.5
    assert delays_closure(ab, bc, ac + 6e-3) < 1e-3
