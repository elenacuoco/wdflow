"""The conditional normalizing flow (wdf.analysis.flow): the network, its
training on a toy problem, its file, and the examples made from noise and a
bank of waveforms. Everything runs on the CPU with a tiny network."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("zuko")

from wdf.analysis import flow as fl  # noqa: E402

WINDOW = 128


def tiny(parameters=("amplitude", "place"), inputs=2, **kw):
    sizes = dict(channels=[8, 16], kernels=[8, 4], strides=[4, 4], groups=4, context=16, transforms=2, bins=4,
                 hidden=[32])
    return fl.FlowSettings(parameters=list(parameters), inputs=inputs, window=WINDOW, **dict(sizes, **kw))


def toy(n, generator):
    """A pulse of random amplitude and place in unit noise, in two channels."""
    amplitude = 5 + 5 * torch.rand(n, generator=generator)
    place = 32 + 64 * torch.rand(n, generator=generator)
    t = torch.arange(WINDOW)
    pulse = amplitude[:, None] * torch.exp(-0.5 * ((t - place[:, None]) / 4) ** 2)
    noise = torch.randn(n, 2, WINDOW, generator=generator)
    return noise + torch.stack([pulse, 0.5 * pulse], 1), torch.stack([amplitude, place], 1), amplitude


SHORT = dict(batch=64, epochs=3, steps=40, learning_rate=3e-3, validation_batches=2, validation_samples=64)


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    path = tmp_path_factory.mktemp("flow") / "flow.pt"
    model = fl.PosteriorFlow(tiny(), mean=[7.5, 64.0], std=[1.44, 18.5], device="cpu")
    before = fl.validate_flow(model, toy, fl.TrainingSettings(**SHORT))["loss"]
    seen = []
    history = fl.train_flow(model, toy, toy, fl.TrainingSettings(**SHORT), bands=[(5.0, 7.5), (7.5, 10.0), (20.0, 30.0)],
                            save_to=path, on_epoch=lambda row, m: seen.append(row["epoch"]))
    return model, before, history, seen, path


# ------------------------------------------------------------------ the network
def test_the_sizes_of_the_defaults_make_a_network():
    s = fl.FlowSettings(parameters=["a"], inputs=3, window=4096)
    assert len(s.channels) == len(s.kernels) == len(s.strides) and s.embedded() >= 1


@pytest.mark.parametrize("inputs, parameters", [(1, ["a"]), (3, ["a", "b", "c", "d"])])
def test_the_network_takes_any_number_of_detectors_and_parameters(inputs, parameters):
    model = fl.PosteriorFlow(tiny(parameters, inputs), device="cpu")
    x = np.random.default_rng(0).standard_normal((5, inputs, WINDOW))
    assert model.draws(x, samples=7, seed=0).shape == (5, 7, len(parameters))
    assert model.most_probable(x, samples=7, seed=0).shape == (5, len(parameters))
    assert model.draws(x[:0], samples=7).shape == (0, 7, len(parameters))
    with pytest.raises(ValueError, match="network reads"):
        model.draws(x[:, :, :-1])


def test_settings_that_do_not_fit_are_refused():
    for bad in (dict(parameters=[]), dict(parameters=["a", "a"]), dict(kernels=[8]), dict(channels=[6, 16]),
                dict(strides=[4, 0])):
        with pytest.raises(ValueError):
            tiny(**bad)
    with pytest.raises(ValueError, match="std"):
        fl.PosteriorFlow(tiny(), mean=[0.0, 0.0], std=[1.0, 0.0], device="cpu")
    with pytest.raises(ValueError):
        fl.TrainingSettings(steps=0)


def test_the_initial_weights_follow_the_seed_and_leave_torch_alone():
    torch.manual_seed(5)
    expected = torch.rand(3)
    torch.manual_seed(5)
    a, b, c = (fl.PosteriorFlow(tiny(seed=s), device="cpu").state_dict() for s in (1, 1, 2))
    assert torch.equal(torch.rand(3), expected)
    assert all(torch.equal(a[k], b[k]) for k in a) and any(not torch.equal(a[k], c[k]) for k in a)


# ------------------------------------------------------------------ training
def test_the_loss_decreases_on_a_toy_problem(trained):
    _, before, history, seen, _ = trained
    assert seen == [1, 2, 3]
    assert history[-1]["training_loss"] < history[0]["training_loss"]
    assert min(h["validation_loss"] for h in history) < before - 1.0


def test_the_validation_reads_each_band(trained):
    row = trained[2][-1]
    assert sum(row["n"]) == 128 and row["n"][2] == 0
    assert row["abs_error"].shape == row["coverage"].shape == (3, 2)
    assert (row["abs_error"][:2, 1] < 10).all() and np.isnan(row["abs_error"][2]).all()
    assert (row["coverage"][:2] > 0.5).all()
    with pytest.raises(ValueError, match="level"):
        fl.validate_flow(trained[0], lambda n, g: toy(n, g)[:2], fl.TrainingSettings(**SHORT), bands=[(0, 1)])


def test_the_model_is_left_with_the_best_epoch(trained):
    model, _, history, _, path = trained
    best = min(history, key=lambda h: h["validation_loss"])
    assert best["best"]
    assert fl.validate_flow(model, toy, fl.TrainingSettings(**SHORT))["loss"] == pytest.approx(
        best["validation_loss"], abs=1e-6)
    assert fl.read_notes(path) == dict(epoch=best["epoch"], validation_loss=best["validation_loss"])


def test_the_posterior_holds_the_truth(trained):
    x, truth, _ = toy(64, torch.Generator().manual_seed(99))
    found = trained[0].most_probable(x, samples=256, seed=1)
    assert np.median(np.abs(found[:, 1] - truth[:, 1].numpy())) < 5.0


# ------------------------------------------------------------------ the file
def test_a_saved_model_gives_the_same_draws(trained):
    model, path = trained[0], trained[4]
    held = fl.PosteriorFlow.load(path, device="cpu")
    assert held.settings == model.settings and held.settings.parameters == ["amplitude", "place"]
    x = toy(6, torch.Generator().manual_seed(3))[0]
    state = torch.get_rng_state()
    a = model.draws(x, samples=16, seed=11, batch=4)
    assert torch.equal(torch.get_rng_state(), state)
    assert np.array_equal(a, held.draws(x, samples=16, seed=11, batch=4))
    assert not np.array_equal(a, held.draws(x, samples=16, seed=12, batch=4))
    # the most probable is one of the draws of the same seed
    best = held.most_probable(x, samples=16, seed=11, batch=4)
    assert all((a[i] == best[i]).all(1).any() for i in range(6))


# ------------------------------------------------------------------ examples
def bank(rate=64.0):
    """Two sources in three detectors: one sample each, at the arrival."""
    waveforms = torch.zeros(2, 3, 40)
    waveforms[:, :, 10] = 1.0
    return fl.WaveformBank(waveforms, torch.tensor([[3.0, 4.0, 0.0], [1.0, 2.0, 2.0]]),
                           torch.tensor([[0.0, 0.125, -0.0625], [0.0, 0.0, 0.25]]), 10, rate)


def test_a_waveform_falls_at_its_arrival_in_every_detector():
    w = bank().windows(torch.tensor([0, 1]), torch.tensor([0.5, 1.0]), WINDOW)
    assert w.argmax(2).tolist() == [[32, 40, 28], [64, 64, 80]] and w.sum() == 6
    # outside the bank's samples: zeros, not a repeated edge
    assert not bank().windows(torch.tensor([0]), torch.tensor([5.0]), WINDOW).any()


def test_examples_have_the_network_snr_drawn_and_the_noise_under_them():
    noise = torch.randn(3, 1000, generator=torch.Generator().manual_seed(0))
    starts, arguments = torch.tensor([100, 300]), dict(n=200, window=WINDOW, spread=50, arrival_at=1.0, jitter=0.25,
                                                       snr_range=(5.0, 50.0))
    x, drawn = fl.draw_examples(noise, starts, bank(), torch.tensor([0, 1]), generator=torch.Generator().manual_seed(1),
                                **arguments)
    under = fl.noise_windows(noise, starts, 200, WINDOW, 50, torch.Generator().manual_seed(1))
    signal = x - under
    assert signal.pow(2).sum((1, 2)).sqrt().numpy() == pytest.approx(drawn["snr"].numpy(), rel=1e-4)
    assert drawn["snr"].min() >= 5 and drawn["snr"].max() <= 50 and drawn["shift_s"].abs().max() <= 0.25
    assert set(drawn["sign"].tolist()) == {-1, 1} and set(drawn["source"].tolist()) == {0, 1}
    # the proportion of the detectors, one sign, the arrival in the first
    first = drawn["source"] == 0
    peak = signal.abs().amax(2)
    assert (peak[first, 1] / peak[first, 0]).numpy() == pytest.approx(4 / 3, rel=1e-3)
    assert torch.equal(torch.sign(signal.sum(2)[:, 0]), drawn["sign"].float())
    assert torch.equal(signal[:, 0].abs().argmax(1), torch.round((1.0 + drawn["shift_s"]) * 64).long())


def test_the_common_size_of_the_norms_of_a_source_does_not_change_the_examples():
    noise, starts = torch.randn(3, 1000, generator=torch.Generator().manual_seed(0)), torch.tensor([100, 300])
    held = bank()

    # Examples of the same draws from a bank whose norms are multiplied by a factor.
    # -> windows
    def windows(factor):
        scaled = fl.WaveformBank(held.waveforms, held.norms * factor, held.arrivals, held.arrival, held.rate)
        return fl.draw_examples(noise, starts, scaled, torch.tensor([0, 1]), 50, WINDOW, 50, 1.0, 0.25, (5.0, 50.0),
                                torch.Generator().manual_seed(1))[0]

    expected = windows(1.0)
    for power in (-100, -10, 10, 100):
        assert torch.equal(windows(2.0 ** power), expected)
    for factor in (1e-31, 1e31):   # their squares are not in the range of single precision
        assert torch.allclose(windows(factor), expected, atol=1e-4)


@pytest.mark.parametrize("norms", [[0.0, 0.0], [float("nan"), 1.0], [float("inf"), 1.0]])
def test_a_source_without_a_finite_norm_is_refused(norms):
    with pytest.raises(ValueError, match="the first is 1"):
        fl.WaveformBank(torch.zeros(2, 2, 40), torch.tensor([[1.0, 0.0], norms]), torch.zeros(2, 2), 10, 64.0)


def test_the_examples_refuse_noise_that_does_not_hold_them():
    noise, g = torch.zeros(3, 1000), torch.Generator()
    for starts in (torch.tensor([900]), torch.tensor([-1]), torch.tensor([], dtype=torch.long)):
        with pytest.raises(ValueError, match="outside the noise"):
            fl.noise_windows(noise, starts, 4, WINDOW, 1, g)
    with pytest.raises(ValueError, match="detectors"):
        fl.draw_examples(noise[:2], torch.tensor([0]), bank(), torch.tensor([0]), 4, WINDOW, 1, 1.0, 0.1, (5, 50), g)


@pytest.mark.parametrize("inverse", ["passes", "ordered"])
def test_the_most_probable_draws_come_by_decreasing_density(inverse):
    model = fl.PosteriorFlow(tiny(), device="cpu")
    x = np.random.default_rng(2).standard_normal((5, 2, WINDOW))
    how = dict(samples=40, seed=3, batch=2, inverse=inverse)
    one, some, draws = model.most_probable(x, **how), model.most_probable(x, **how, count=6), model.draws(x, **how)
    assert some.shape == (5, 6, 2) and np.array_equal(some[:, 0], one)
    assert model.most_probable(x[:0], **how, count=6).shape == (0, 6, 2)
    p = model.flow(model.embed(torch.as_tensor(x, dtype=torch.float32)))     # mean 0 and deviation 1: the draws are the standardised ones
    with torch.no_grad():
        kept, every = (p.log_prob(torch.as_tensor(v).permute(1, 0, 2)).numpy() for v in (some, draws))
    assert kept == pytest.approx(-np.sort(-every, 0)[:6], abs=1e-3)
    with pytest.raises(ValueError, match="count"):
        model.most_probable(x, samples=4, count=5)


# ------------------------------------------------------------- the ordered inverse
@pytest.mark.parametrize("parameters, hidden", [(("a", "b"), [32]), (("a", "b", "c", "d", "e"), [40, 24, 40])])
def test_the_ordered_inverse_gives_the_draws_of_zuko(parameters, hidden):
    model = fl.PosteriorFlow(tiny(parameters, hidden=hidden, transforms=3), device="cpu")
    x = np.random.default_rng(1).standard_normal((9, 2, WINDOW))
    a, b = (model.draws(x, samples=200, seed=4, batch=5, inverse=k) for k in ("passes", "ordered"))
    assert np.median(np.abs(a - b)) < 1e-5 and np.percentile(np.abs(a - b), 99) < 1e-3
    a, b = (model.most_probable(x, samples=200, seed=4, batch=5, inverse=k) for k in ("passes", "ordered"))
    assert np.abs(a - b).max() < 1e-2
    context = model.embed(torch.as_tensor(x, dtype=torch.float32))
    with torch.no_grad():
        q, density = fl._OrderedInverse(model.flow, len(parameters))(context, 50)
        assert torch.allclose(density, model.flow(context).log_prob(q), atol=1e-2)
    with pytest.raises(ValueError, match="inverse"):
        model.draws(x, inverse="other")


def test_the_ordered_inverse_follows_the_weights():
    model = fl.PosteriorFlow(tiny(), device="cpu")
    x = np.random.default_rng(2).standard_normal((3, 2, WINDOW))
    before = model.draws(x, samples=20, seed=0, inverse="ordered")
    model.load_state_dict(fl.PosteriorFlow(tiny(seed=9), device="cpu").state_dict())
    after = model.draws(x, samples=20, seed=0, inverse="ordered")
    assert not np.allclose(before, after) and np.allclose(after, model.draws(x, samples=20, seed=0), atol=1e-3)
