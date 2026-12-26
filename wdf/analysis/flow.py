"""A conditional normalizing flow: the posterior of named parameters given the
whitened data of a detector network (neural posterior estimation).

The data are a window of the whitened streams of any number of detectors, one
channel each, on the same samples. A 1D convolutional embedding turns them into
a context vector, and a neural spline flow conditioned on it is the
distribution of the parameters, standardised by a mean and a standard deviation
that belong to the model (`PosteriorFlow`). The parameters are whatever the
caller names: the network only holds their number, their names and their scales.

Training minimises minus the log probability of the true parameters on examples
the caller makes: `train_flow` takes a function that returns a batch, so what is
injected, where and how loud is not decided here. `noise_windows`,
`WaveformBank` and `draw_examples` make examples from whitened noise and a bank
of whitened waveforms, with every range an argument.

A trained model gives posterior draws (`PosteriorFlow.draws`) and the most
probable of them (`PosteriorFlow.most_probable`) for a batch of windows, and is
written and read with its settings, parameter names and scales
(`PosteriorFlow.save`, `load`).

Every tensor and every random draw is on the device the caller names; with a
seed the results are reproducible on the same device. The sizes of the network
and the training schedule are in the tables ``[flow]`` and ``[flow.training]``
of wdf/config/defaults.toml.

Requires `pip install "wdflow[flow]"` (torch and zuko). Importing this module
without them raises ImportError with that instruction; the rest of the package
does not need them.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from wdf.config.defaults import defaults

try:
    import torch
    import torch.nn as nn
    import zuko
except ImportError as _e:  # pragma: no cover
    raise ImportError(
        "wdf.analysis.flow requires torch and zuko. Install with: pip install 'wdflow[flow]'"
    ) from _e

_D = defaults("flow")
_T = defaults("flow.training")


@dataclass
class FlowSettings:
    """The sizes of the network (table ``[flow]``).

    :param parameters: names of the parameters, in the order of the flow's
        features.
    :param inputs: channels of the input, one per detector.
    :param window: samples of each channel.
    :param channels: output channels of the convolutions of the embedding.
    :param kernels: their kernels, samples.
    :param strides: their strides, samples.
    :param groups: groups of the normalisation after each convolution; every
        entry of `channels` is a multiple of it.
    :param context: size of the context vector.
    :param transforms: spline transforms of the flow.
    :param bins: bins of each spline.
    :param hidden: hidden layers of the network of each transform.
    :param seed: torch seed of the initial weights.
    """

    parameters: list
    inputs: int
    window: int
    channels: list = field(default_factory=lambda: list(_D["channels"]))
    kernels: list = field(default_factory=lambda: list(_D["kernels"]))
    strides: list = field(default_factory=lambda: list(_D["strides"]))
    groups: int = _D["groups"]
    context: int = _D["context"]
    transforms: int = _D["transforms"]
    bins: int = _D["bins"]
    hidden: list = field(default_factory=lambda: list(_D["hidden"]))
    seed: int = _D["seed"]

    def __post_init__(self):
        self.parameters = [str(p) for p in self.parameters]
        for name in ("channels", "kernels", "strides", "hidden"):
            setattr(self, name, [int(v) for v in getattr(self, name)])
        if not self.parameters or len(set(self.parameters)) != len(self.parameters):
            raise ValueError(f"parameters {self.parameters}: at least one, each named once")
        if not self.channels or not len(self.channels) == len(self.kernels) == len(self.strides):
            raise ValueError("channels, kernels and strides must hold one entry per convolution, at least one")
        if any(c % int(self.groups) for c in self.channels):
            raise ValueError(f"channels {self.channels} must be multiples of groups, {self.groups}")
        if min([int(self.inputs), int(self.window)] + self.strides + self.kernels) < 1:
            raise ValueError("inputs, window, kernels and strides must be at least 1")

    def embedded(self):
        """Samples left of the window after the convolutions."""
        n = int(self.window)
        for k, s in zip(self.kernels, self.strides):
            n = (n + 2 * (k // 2) - k) // s + 1
        return n


class _OrderedInverse:
    """The inverse of an autoregressive spline flow, one feature after the
    other, every unit of the networks computed once.

    zuko inverts a transform by evaluating its whole network as many times as
    there are features. A unit of a masked network depends on the features
    before a place in the order, and a feature on the units of its place: here
    the units of a place are computed when the features they read are known,
    and the density comes from the same evaluation. The part of the first
    layer that reads the context is computed once for a window, not for every
    draw. The arithmetic is that of zuko 1.x's `MonotonicRQSTransform`; the
    sums are taken in another order, so the draws differ by rounding.

    :param flow: a `zuko.flows.NSF` in evaluation mode; its weights are copied.
    :raises ValueError: if a transform is not a masked autoregressive spline.
    """

    def __init__(self, flow, features):
        self.base, self.features, self.steps = flow.base, int(features), []
        for t in reversed(list(flow.transform.transforms)):
            order, layers = getattr(t, "order", None), [m for m in getattr(t, "hyper", []) if hasattr(m, "mask")]
            if order is None or len(layers) < 2 or 2 * len(layers) - 1 != len(t.hyper) or len(t.shapes) != 3:
                raise ValueError("the ordered inverse reads masked autoregressive splines without residual blocks")
            order = order.tolist()
            spline = t.univariate(*(torch.zeros(s) for s in t.shapes))
            bound = float(spline.vertical[..., -1])
            if not np.isclose(float(spline.horizontal[..., -1]), bound):
                raise ValueError("the ordered inverse reads splines of one bound")
            slope = float(t.univariate.keywords["slope"])
            places, device = sorted(set(order)), layers[0].mask.device
            reach, before, plan = torch.tensor(order, device=device) + 1, None, []   # the place after which an input is known
            for n, layer in enumerate(layers):
                last = n == len(layers) - 1
                reads = layer.mask[:, :self.features] if n == 0 else layer.mask
                place = torch.where(reads, reach[None, :], 0).max(1).values   # 0: the unit reads the context alone
                if int(place.max()) > places[-1]:
                    raise ValueError("a unit of the network reads the last feature")
                output = torch.tensor(order, device=device).repeat_interleave(t.total)
                if last and bool((place > output).any()):
                    raise ValueError("the outputs of the network do not follow the order of the features")
                weight, rows = layer.mask * layer.weight, []
                weight = weight if n == 0 else weight[:, before]   # its inputs in the order they are computed
                for p in places:
                    mine = torch.nonzero((output if last else place) == p).flatten()
                    rows.append((mine, weight[mine], layer.bias[mine]))
                reach, before = place, torch.cat([mine for mine, _, _ in rows])
                plan.append((rows, np.cumsum([mine.numel() for mine, _, _ in rows]).tolist()))
            self.steps.append((places, order, [int(s[0]) for s in t.shapes], bound, slope, plan))

    @staticmethod
    def _knots(raw, bound, slope):
        """The knots of a spline along one axis, from the network's output."""
        raw = raw / (1 + abs(2 * raw / np.log(slope)))
        return bound * (2 * torch.cumsum(nn.functional.pad(torch.softmax(raw, -1), (1, 0)), -1) - 1)

    def _spline(self, y, phi, shapes, bound, slope):
        """The inverse of the spline at `y` and the logarithm of the derivative
        of the spline there."""
        w, h, d = torch.split(phi, shapes, -1)
        xs, ys = self._knots(w, bound, slope), self._knots(h, bound, slope)
        ds = torch.exp(nn.functional.pad(d / (1 + abs(d / np.log(slope))), (1, 1)))
        k = torch.sum(ys < y[..., None], -1, keepdim=True) - 1
        inside = (k[..., 0] >= 0) & (k[..., 0] < shapes[0])
        k = k.clamp(0, shapes[0] - 1)
        x0, x1 = xs.gather(-1, k)[..., 0], xs.gather(-1, k + 1)[..., 0]
        y0, y1 = ys.gather(-1, k)[..., 0], ys.gather(-1, k + 1)[..., 0]
        d0, d1 = ds.gather(-1, k)[..., 0], ds.gather(-1, k + 1)[..., 0]
        s = (y1 - y0) / (x1 - x0)
        e, u = d0 + d1 - 2 * s, torch.where(inside, y - y0, 0.0)
        a, half, c = (y1 - y0) * (s - d0) + u * e, ((y1 - y0) * d0 - u * e) / 2, -s * u
        z = c / (-half - (half ** 2 - a * c).clamp_min(0).sqrt())
        q = z * (1 - z)
        ladj = torch.log(s ** 2 * (2 * s * q + d0 * (1 - z) ** 2 + d1 * z ** 2) / (s + e * q) ** 2)
        return torch.where(inside, x0 + z * (x1 - x0), y), torch.where(inside, ladj, 0.0)

    def __call__(self, context, samples):
        """Draws and their log density given the context.

        :param context: ``(windows, context)``.
        :param samples: draws per window; the random numbers are those zuko
            takes from torch for as many.
        :return: tuple -- draws ``(samples, windows, features)``, standardised,
            and their log density ``(samples, windows)``.
        """
        base = self.base(context).expand(context.shape[:-1])
        y = base.sample((int(samples),))
        log_density = base.log_prob(y)
        for places, order, shapes, bound, slope, plan in self.steps:
            x = torch.zeros_like(y)
            units = [y.new_empty(y.shape[:-1] + (ends[-1],)) for _, ends in plan[:-1]]
            for i, p in enumerate(places):
                for n, (rows, ends) in enumerate(plan):
                    mine, weight, bias = rows[i]
                    if n == 0:
                        out = x @ weight[:, :self.features].T + (context @ weight[:, self.features:].T + bias)
                    else:
                        known = plan[n - 1][1][i]
                        out = nn.functional.linear(units[n - 1][..., :known], weight[:, :known], bias)
                    if n < len(units):
                        units[n][..., ends[i] - mine.numel():ends[i]] = torch.relu(out)
                which = [j for j, o in enumerate(order) if o == p]
                value, ladj = self._spline(y[..., which], out.unflatten(-1, (len(which), -1)), shapes, bound, slope)
                x[..., which] = value
                log_density = log_density + ladj.sum(-1)
            y = x
        return y, log_density


class PosteriorFlow(nn.Module):
    """The posterior of the parameters given a window of whitened data.

    :type settings: FlowSettings
    :param mean: mean of each parameter over the training examples, in its
        units; zeros when None.
    :param std: their standard deviations; ones when None.
    :param device: torch device; CUDA when available if None.
    """

    def __init__(self, settings, mean=None, std=None, device=None):
        super().__init__()
        self.settings, n = settings, len(settings.parameters)
        mean = np.zeros(n) if mean is None else np.asarray(mean, dtype=float)
        std = np.ones(n) if std is None else np.asarray(std, dtype=float)
        if mean.shape != (n,) or std.shape != (n,) or not np.all(std > 0):
            raise ValueError(f"mean and std must hold one value per parameter ({n}), std above 0")
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(settings.seed))
            layers, c = [], int(settings.inputs)
            for o, k, s in zip(settings.channels, settings.kernels, settings.strides):
                layers += [nn.Conv1d(c, o, k, s, padding=k // 2), nn.GroupNorm(int(settings.groups), o), nn.GELU()]
                c = o
            context = int(settings.context)
            self.embed = nn.Sequential(*layers, nn.Flatten(), nn.Linear(c * settings.embedded(), 2 * context),
                                       nn.GELU(), nn.Linear(2 * context, context))
            self.flow = zuko.flows.NSF(features=n, context=context, bins=int(settings.bins),
                                       transforms=int(settings.transforms), hidden_features=list(settings.hidden))
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32), persistent=False)
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32), persistent=False)
        self.to(device or ("cuda" if torch.cuda.is_available() else "cpu"))

    @property
    def device(self):
        """The torch device of the model."""
        return self.mean.device

    def forward(self, x):
        """The distribution of the standardised parameters given the data.

        :param x: tensor ``(windows, inputs, window)``.
        :return: a torch distribution (``log_prob``, ``sample``).
        """
        return self.flow(self.embed(x))

    def loss(self, x, parameters):
        """Minus the mean log probability of the true parameters, standardised.

        :param x: tensor ``(windows, inputs, window)``.
        :param parameters: tensor ``(windows, parameters)``, in their units.
        :return: a scalar tensor.
        """
        return -self(x).log_prob((parameters - self.mean) / self.std).mean()

    def _ordered(self):
        """The ordered inverse of the flow as its weights are now, made again
        only when they have changed."""
        state = [(id(p), p._version, p.device) for p in self.flow.parameters()]
        if getattr(self, "_ordered_inverse", (None,))[0] != state:
            self._ordered_inverse = state, _OrderedInverse(self.flow, len(self.settings.parameters))
        return self._ordered_inverse[1]

    def _sampled(self, x, samples, seed, batch, inverse="passes"):
        """Per batch of windows, the standardised draws ``(samples, windows,
        parameters)`` and a function that gives their log density."""
        if int(samples) < 1 or int(batch) < 1:
            raise ValueError("samples and batch must be at least 1")
        if inverse not in ("passes", "ordered"):
            raise ValueError(f"inverse {inverse!r}: 'passes' or 'ordered'")
        shape = (int(self.settings.inputs), int(self.settings.window))
        if tuple(np.shape(x)[1:]) != shape:
            raise ValueError(f"the windows are {tuple(np.shape(x)[1:])}, the network reads {shape}")
        devices = [self.device] if self.device.type == "cuda" else []
        training = self.training
        self.eval()
        try:
            with torch.no_grad(), torch.random.fork_rng(devices=devices, enabled=seed is not None):
                if seed is not None:
                    torch.manual_seed(int(seed))
                ordered = self._ordered() if inverse == "ordered" else None
                for a in range(0, len(x), int(batch)):
                    part = torch.as_tensor(x[a:a + int(batch)], dtype=torch.float32, device=self.device)
                    if ordered is not None:
                        q, density = ordered(self.embed(part), samples)
                        yield q, lambda density=density: density
                    else:
                        p = self(part)
                        q = p.sample((int(samples),))
                        yield q, lambda p=p, q=q: p.log_prob(q)
        finally:
            self.train(training)

    def draws(self, x, samples=_D["samples"], seed=None, batch=_D["batch"], inverse=_D["inverse"]):
        """Posterior draws for every window.

        :param x: ``(windows, inputs, window)``, array or tensor of whitened
            data.
        :param samples: draws per window.
        :param seed: torch seed of the draws, which leaves torch's own state as
            it was; None continues from that state. The draws of a window
            depend on `batch` and on its place among the windows.
        :param batch: windows given to the network at once.
        :param inverse: how the flow is inverted. ``"passes"``: by zuko, the
            network of every transform evaluated once per parameter.
            ``"ordered"``: every unit of the network computed once, several
            times faster; the random numbers are the same and the draws differ
            by the rounding of single precision.
        :return: numpy.ndarray -- ``(windows, samples, parameters)``, in the
            units of the parameters.
        """
        out = [(q * self.std + self.mean).permute(1, 0, 2).cpu().numpy()
               for q, _ in self._sampled(x, samples, seed, batch, inverse)]
        return np.concatenate(out) if out else np.zeros((0, int(samples), len(self.settings.parameters)), np.float32)

    def most_probable(self, x, samples=_D["samples"], seed=None, batch=_D["batch"], inverse=_D["inverse"], count=None):
        """The posterior draw of largest probability density of every window,
        or the `count` of largest density.

        :param x: as `draws`.
        :param samples: as `draws`.
        :param seed: as `draws`.
        :param batch: as `draws`.
        :param inverse: as `draws`.
        :param count: how many draws of a window are kept, by decreasing
            density; None: the first alone. The random numbers do not depend
            on it.
        :return: numpy.ndarray -- ``(windows, parameters)``, or ``(windows,
            count, parameters)`` with `count`, in the units of the parameters.
        :raises ValueError: if `count` is below 1 or above `samples`.
        """
        if count is not None and not 1 <= int(count) <= int(samples):
            raise ValueError(f"count {count}: from 1 to the {samples} draws of a window")
        out, n = [], len(self.settings.parameters)
        for q, density in self._sampled(x, samples, seed, batch, inverse):
            best = density().argsort(dim=0, descending=True, stable=True)[:int(count or 1)]                  # (count, windows)
            held = (q[best, torch.arange(q.shape[1], device=q.device)] * self.std + self.mean).cpu().numpy()
            out.append(held[0] if count is None else held.swapaxes(0, 1))
        return np.concatenate(out) if out else np.zeros((0, n) if count is None else (0, int(count), n), np.float32)

    def save(self, path, **notes):
        """Write the weights with what rebuilds and reads them: the settings,
        the parameter names among them, and the scales.

        :param path: file to write.
        :param notes: anything else to keep with the model, numbers, strings
            and lists of them (`read_notes`).
        :return: None
        """
        torch.save(dict(model={k: v.cpu() for k, v in self.state_dict().items()}, settings=asdict(self.settings),
                        mean=self.mean.cpu(), std=self.std.cpu(), notes=notes), path)

    @classmethod
    def load(cls, path, device=None):
        """Rebuild a model written by `save`, in evaluation mode.

        :param path: file to read.
        :param device: torch device; CUDA when available if None.
        :return: PosteriorFlow
        """
        held = torch.load(path, map_location="cpu", weights_only=True)
        model = cls(FlowSettings(**held["settings"]), held["mean"].numpy(), held["std"].numpy(), device=device)
        model.load_state_dict(held["model"])
        return model.eval()


def read_notes(path):
    """What `PosteriorFlow.save` was asked to keep with a model.

    :param path: file to read.
    :return: dict
    """
    return torch.load(path, map_location="cpu", weights_only=True)["notes"]


# ------------------------------------------------------------------ training
@dataclass
class TrainingSettings:
    """The optimiser, its schedule and the validation (table ``[flow.training]``).

    AdamW with a one-cycle learning rate over ``epochs x steps`` batches.

    :param batch: examples of a batch.
    :param epochs: passes, each followed by a validation.
    :param steps: batches of an epoch.
    :param learning_rate: largest rate of the one-cycle schedule.
    :param weight_decay: of AdamW.
    :param gradient_clip: largest norm of the gradient.
    :param seed: seed of the training batches.
    :param validation_seed: seed of the validation batches and draws, the same
        examples at every epoch.
    :param validation_batches: batches of a validation.
    :param validation_samples: posterior draws per validation window.
    :param coverage: probability of the central interval whose coverage the
        validation measures.
    """

    batch: int = _T["batch"]
    epochs: int = _T["epochs"]
    steps: int = _T["steps"]
    learning_rate: float = _T["learning_rate"]
    weight_decay: float = _T["weight_decay"]
    gradient_clip: float = _T["gradient_clip"]
    seed: int = _T["seed"]
    validation_seed: int = _T["validation_seed"]
    validation_batches: int = _T["validation_batches"]
    validation_samples: int = _T["validation_samples"]
    coverage: float = _T["coverage"]

    def __post_init__(self):
        if min(int(self.batch), int(self.epochs), int(self.steps), int(self.validation_batches),
               int(self.validation_samples)) < 1:
            raise ValueError("batch, epochs, steps and the validation's sizes must be at least 1")
        if not 0.0 < float(self.coverage) < 1.0:
            raise ValueError(f"coverage {self.coverage} must lie in (0, 1)")


def validate_flow(model, examples, settings=None, bands=None):
    """The loss of a model on fixed examples, and how its posterior reads them.

    :type model: PosteriorFlow
    :param examples: ``examples(n, generator) -> (x, parameters)`` or
        ``(x, parameters, level)``: tensors on the model's device, `x`
        ``(n, inputs, window)``, `parameters` ``(n, parameters)`` in their
        units, `level` ``(n,)`` a number the results are split by (the loudness
        of the signal, say).
    :type settings: TrainingSettings
    :param bands: ``(low, high)`` ranges of `level`, low inclusive; None for
        all the examples together.
    :return: dict -- ``loss``; and per band (one row when `bands` is None)
        ``n``, the examples; ``abs_error``, the median absolute difference of
        the posterior median from the truth, in the units of each parameter;
        ``coverage``, the fraction of true values inside the central interval
        of `settings.coverage`. NaN for a band without examples.
    :raises ValueError: if `bands` is given and the examples carry no level.
    """
    settings = settings or TrainingSettings()
    g = torch.Generator(device=model.device).manual_seed(int(settings.validation_seed))
    tail = 0.5 * (1.0 - float(settings.coverage))
    levels = torch.tensor([tail, 0.5, 1.0 - tail], device=model.device, dtype=torch.float32)
    devices = [model.device] if model.device.type == "cuda" else []
    loss, error, inside, level = [], [], [], []
    training = model.training
    model.eval()
    with torch.no_grad(), torch.random.fork_rng(devices=devices):
        torch.manual_seed(int(settings.validation_seed))
        for _ in range(int(settings.validation_batches)):
            x, truth, *rest = examples(int(settings.batch), g)
            if bands is not None and not rest:
                raise ValueError("bands need the examples' level, the third value of `examples`")
            p, scaled = model(x), (truth - model.mean) / model.std
            loss.append(float(-p.log_prob(scaled).mean()))
            q = torch.quantile(p.sample((int(settings.validation_samples),)), levels, dim=0)
            error.append(((q[1] - scaled).abs() * model.std).cpu().numpy())
            inside.append(((scaled >= q[0]) & (scaled <= q[2])).cpu().numpy())
            if bands is not None:
                level.append(rest[0].cpu().numpy())
    model.train(training)
    error, inside = np.concatenate(error), np.concatenate(inside)
    if bands is None:
        kept = [np.ones(len(error), bool)]
    else:
        level = np.concatenate(level)
        kept = [(level >= lo) & (level < hi) for lo, hi in bands]
    none = np.full(error.shape[1], np.nan)
    return dict(loss=float(np.mean(loss)), n=[int(m.sum()) for m in kept],
                abs_error=np.array([np.median(error[m], 0) if m.any() else none for m in kept]),
                coverage=np.array([inside[m].mean(0) if m.any() else none for m in kept]))


def train_flow(model, training, validation, settings=None, bands=None, save_to=None, on_epoch=None):
    """Train a model on examples made by the caller, and leave it with the
    weights of the epoch of lowest validation loss.

    :type model: PosteriorFlow
    :param training: ``training(n, generator)``, a batch of `n` examples as
        `validate_flow` takes them; what it draws, it draws from `generator`
        (on the model's device).
    :param validation: the same, from examples `training` never gives.
    :type settings: TrainingSettings
    :param bands: as `validate_flow`.
    :param save_to: file the best model so far is written to at every
        improvement, with the notes ``epoch`` and ``validation_loss``; None
        writes nothing.
    :param on_epoch: called after every epoch with its row of the history and
        the model as it is then (a log, a copy of the weights).
    :return: list of dict -- one per epoch: ``epoch`` (from 1),
        ``training_loss``, ``best`` (whether it is the best so far), and what
        `validate_flow` returns, its loss as ``validation_loss``.
    :raises ValueError: if the loss stops being finite.
    """
    settings = settings or TrainingSettings()
    epochs, steps = int(settings.epochs), int(settings.steps)
    g = torch.Generator(device=model.device).manual_seed(int(settings.seed))
    optimiser = torch.optim.AdamW(model.parameters(), lr=float(settings.learning_rate),
                                  weight_decay=float(settings.weight_decay))
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, max_lr=float(settings.learning_rate),
                                                   total_steps=epochs * steps)
    history, lowest, best = [], np.inf, None
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for _ in range(steps):
            x, truth = training(int(settings.batch), g)[:2]
            loss = model.loss(x, truth)
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), float(settings.gradient_clip))
            optimiser.step()
            schedule.step()
            total += float(loss.detach())
        if not np.isfinite(total):
            raise ValueError(f"the training loss is not finite at epoch {epoch}")
        row = validate_flow(model, validation, settings, bands)
        row = dict(epoch=epoch, training_loss=total / steps, validation_loss=row.pop("loss"), **row)
        row["best"] = row["validation_loss"] < lowest
        if row["best"]:
            lowest = row["validation_loss"]
            best = {k: v.detach().clone() for k, v in model.state_dict().items()}
            if save_to is not None:
                model.save(save_to, epoch=epoch, validation_loss=lowest)
        history.append(row)
        if on_epoch is not None:
            on_epoch(row, model)
    if best is not None:
        model.load_state_dict(best)
    model.eval()
    return history


# ------------------------------------------------------------------ examples
@dataclass
class WaveformBank:
    """Whitened waveforms of sources, as every detector of the network sees them.

    :param waveforms: ``(sources, detectors, samples)``, whitened, each of
        unit norm.
    :param norms: ``(sources, detectors)``, the norm each had: its
        signal-to-noise ratio, in the proportion between detectors that is
        kept. Only the proportion is used, so their common size is free; the
        largest of a source must be a finite number above 0 in single
        precision.
    :param arrivals: ``(sources, detectors)``, s: the arrival in each detector
        after the arrival in the first (0 in the first column).
    :param arrival: index of the sample of the arrival in every waveform.
    :param rate: Hz.
    """

    waveforms: torch.Tensor
    norms: torch.Tensor
    arrivals: torch.Tensor
    arrival: int
    rate: float

    def __post_init__(self):
        for name in ("waveforms", "norms", "arrivals"):
            setattr(self, name, torch.as_tensor(getattr(self, name), dtype=torch.float32))
        if self.waveforms.ndim != 3 or not self.waveforms.shape[:2] == self.norms.shape == self.arrivals.shape:
            raise ValueError("waveforms (sources, detectors, samples), norms and arrivals (sources, detectors)")
        largest = self.norms.amax(1)   # not a number where any norm is
        bad = torch.nonzero(~(torch.isfinite(largest) & (largest >= torch.finfo(torch.float32).tiny))).flatten()
        if len(bad):
            raise ValueError(f"{len(bad)} sources without a finite norm above 0, the first is {int(bad[0])}")

    def to(self, device):
        """The bank on a torch device."""
        return WaveformBank(self.waveforms.to(device), self.norms.to(device), self.arrivals.to(device),
                            self.arrival, self.rate)

    def windows(self, sources, at, window):
        """The waveforms of some sources in windows of data, zero outside what
        the bank holds.

        :param sources: tensor of indices of sources.
        :param at: tensor ``(len(sources),)``, s: the arrival in the first
            detector after the start of the window.
        :param window: samples of a window.
        :return: tensor ``(len(sources), detectors, window)``, of unit norm
            over the whole waveform.
        """
        arrival = at[:, None] + self.arrivals[sources]
        first = int(self.arrival) - torch.round(arrival * float(self.rate)).long()
        index = first[:, :, None] + torch.arange(int(window), device=first.device)
        n = self.waveforms.shape[-1]
        held = torch.gather(self.waveforms[sources], 2, index.clamp(0, n - 1))
        return held * ((index >= 0) & (index < n))


def noise_windows(noise, starts, n, window, spread, generator):
    """Windows of whitened noise, the same samples in every detector.

    :param noise: tensor ``(detectors, samples)``.
    :param starts: tensor of the first samples a window may begin at.
    :param n: number of windows.
    :param window: samples of a window.
    :param spread: a window begins up to this many samples after its start,
        uniformly; at least 1 (exactly at it).
    :param generator: torch generator, on the device of the tensors.
    :return: tensor ``(n, detectors, window)``.
    :raises ValueError: if a window could reach outside the noise.
    """
    if not len(starts) or int(starts.min()) < 0 or int(starts.max()) + int(spread) - 1 + int(window) > noise.shape[1]:
        raise ValueError("a window reaches outside the noise, or there is no start")
    device = noise.device
    first = (starts[torch.randint(len(starts), (n,), generator=generator, device=device)]
             + torch.randint(int(spread), (n,), generator=generator, device=device))
    return noise[:, first[:, None] + torch.arange(int(window), device=device)].permute(1, 0, 2)


def draw_examples(noise, starts, bank, sources, n, window, spread, arrival_at, jitter, snr_range, generator):
    """Examples of a source in noise: whitened noise with a source of the bank
    added at a random arrival, network signal-to-noise ratio and sign.

    The arrival in the first detector is `arrival_at` plus a uniform shift
    within ``+-jitter``, and every other detector keeps its delay. The norms of
    the detectors keep their proportion and are scaled together to a network
    signal-to-noise ratio (the root of the sum of their squares) drawn uniform
    in its logarithm. The sign is common to the detectors.

    :param noise: as `noise_windows`.
    :param starts: as `noise_windows`: the training's or the validation's.
    :type bank: WaveformBank
    :param bank: on the device of the noise.
    :param sources: tensor of the indices of the bank a source is drawn from.
    :param n: number of examples.
    :param window: samples of a window.
    :param spread: as `noise_windows`.
    :param arrival_at: s after the start of the window.
    :param jitter: s.
    :param snr_range: (least, largest) network signal-to-noise ratio.
    :param generator: torch generator, on the device of the tensors.
    :return: tuple -- (x, drawn): the windows ``(n, detectors, window)`` and a
        dict of tensors ``(n,)``, ``source`` (index in the bank), ``shift_s``,
        ``snr`` and ``sign``, from which the caller makes the parameters.
    :raises ValueError: if the bank and the noise differ in detectors.
    """
    if bank.waveforms.shape[1] != noise.shape[0]:
        raise ValueError(f"the bank holds {bank.waveforms.shape[1]} detectors, the noise {noise.shape[0]}")
    device = noise.device
    x = noise_windows(noise, starts, n, window, spread, generator)
    source = sources[torch.randint(len(sources), (n,), generator=generator, device=device)]
    shift = torch.empty(n, device=device).uniform_(-float(jitter), float(jitter), generator=generator)
    lo, hi = np.log(np.asarray(snr_range, dtype=float))
    snr = torch.exp(torch.empty(n, device=device).uniform_(float(lo), float(hi), generator=generator))
    sign = torch.randint(2, (n,), generator=generator, device=device) * 2 - 1
    norm = bank.norms[source]
    # the squares of very small or very large norms leave single precision: each source by a power of two, which is exact
    norm = torch.ldexp(norm, -torch.frexp(norm.amax(1, keepdim=True)).exponent)
    amplitude = norm * (snr / norm.norm(dim=1) * sign)[:, None]
    signal = bank.windows(source, float(arrival_at) + shift, window) * amplitude[:, :, None]
    return x + signal, dict(source=source, shift_s=shift, snr=snr, sign=sign)
