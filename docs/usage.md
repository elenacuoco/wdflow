# Usage

## Configuration

A run is configured by one TOML file, read for one detector by
`wdf.config.Parameters.load_config(path, ifo, **overrides)`. A
`[detectors.<IFO>]` table overrides the top-level keys for that detector;
keyword arguments override both. The shipped configurations are in `configs/`:

| File | Flow |
|---|---|
| `online_default.toml` | online, causal whitening |
| `online_zerophase_default.toml` | online, zero-phase whitening at a fixed latency |
| `online_zerophase_track.toml` | as above, with `Reconstruction = "track"` |
| `offline_default.toml` | offline |
| `offline_c20.toml` | offline, 4096 Hz input, ridge from 20 Hz |
| `offline_events.toml` | the zero-phase online worker with noise models (`ARModelsFrom`) and glitch atoms (`GlitchAtomsFrom`) prepared before the search, then network events |

Every key is listed in the [configuration reference](configuration.md).

```python
from wdf.config.Parameters import load_config

par = load_config("configs/online_zerophase_default.toml", "H1",
                  file="H-H1_STRAIN.gwf", channel="H1:STRAIN", outdir="./out/")
```

## Online

```python
from wdf.processes.wdfUnitOnline import ArraySource, wdfUnitOnline

worker = wdfUnitOnline(par)
result = worker.segmentProcess((gps_start, gps_end))   # reads par.file, par.channel
# from an array instead of frames:
# result = worker.segmentProcess((gps_start, gps_end), ArraySource(x, t0, fs))
```

`WhiteningMode` selects the causal or the zero-phase whitening.

## Offline

```python
from wdf.processes.wdfUnitOffline import offline_network, wdfUnitOffline

wdfUnitOffline(par).segmentProcess((gps_start, gps_end))       # one detector
done = offline_network({"H1": par_h1, "L1": par_l1}, (gps_start, gps_end))
```

`offline_network` runs several detectors on one segment and returns the
workers (`done["workers"]`) and the network ridge (`done["network"]`).

## Outputs

Each detector writes to `<outdir>/<run>/<ifo>/<channel>_<gpsStart>/`: the
triggers (`WDFTriggers-*.parquet`) and the values the run used
(`parametersUsed-*.json`), both named with `SearchName`, and the other outputs
the configuration enables. `offline_network` writes the network ridge to
`<outdir>/<run>/network/<gpsStart>/`.

## Network stage

```python
import glob

from wdf.analysis.io import triggers_from_files
from wdf.analysis.network_driver import run_network

triggers = {ifo: triggers_from_files(sorted(glob.glob(d + "WDFTriggers-*.parquet")), ifo)
            for ifo, d in directories.items()}
network = run_network(par, triggers=triggers)
network.candidates            # ranked; with NetworkSlides > 0, with their false-alarm rate
```

## Parameter posteriors

`wdf.analysis.flow` (extra `flow`) trains a conditional normalizing flow on
examples the caller makes and draws the posterior of the named parameters from
windows of whitened data, one channel per detector:

```python
import torch

from wdf.analysis.flow import FlowSettings, PosteriorFlow, draw_examples, train_flow

model = PosteriorFlow(FlowSettings(parameters=names, inputs=len(detectors), window=window), mean, std)

def examples(starts, sources):
    def batch(n, generator):
        x, drawn = draw_examples(noise, starts, bank, sources, n, window, spread, arrival_at, jitter,
                                 snr_range, generator)
        return x, torch.stack([source_mass[drawn["source"]], drawn["shift_s"], drawn["snr"].log10()], 1)
    return batch

train_flow(model, examples(*training), examples(*validation), save_to="flow.pt")
theta = PosteriorFlow.load("flow.pt").most_probable(windows, seed=0)
```

`noise` is the whitened stream of the detectors and `bank` a `WaveformBank` of
waveforms whitened as the stream was. `wdf.analysis.whitening_response` gives
those without whitening the strain for every waveform, and
`wdf.analysis.projection` projects the data on the waveform of the parameters
found:

```python
from wdf.analysis.projection import project_quadratures
from wdf.analysis.whitening_response import WhiteningResponse, measure_response, whitening_settings

measure_response(read, par, history, segment).save(path)
response = WhiteningResponse.load(path, whitening_settings(par, history, gps))
quadratures = [response.whiten(h, rate, first, start, n) for h in (hp, hc)]
projection = project_quadratures(data, quadratures, max_shift)
```

`shift_probability(projection)` gives the probability of every shift, that is the
arrival time in that detector with its uncertainty, the waveform held fixed.

`wdf.analysis.signal_consistency.band_chi_squared(data, quadratures, rate, bands, shift)`
compares, band by band of frequency, what the data hold with what the projection
expects: about its degrees of freedom for noise with or without that waveform,
larger for a transient of another shape.

A constant-Q map of whitened data, with the sine-Gaussians the pursuits fit:

```python
from wdf.processes.glitch_subtraction import SineGaussianBank, constant_q_map, noise_energy

bank = SineGaussianBank([1.0], 1.0, rate, frequencies, qs)
q_map = constant_q_map(data, bank, start)
energy = q_map.energy / noise_energy(q_map.energy)
```

Every row is one atom (`q_map.q`, `q_map.frequency`), every column a sample
(`q_map.time`). The energy has mean 1 in white Gaussian noise; the first and last
`q_map.reach` samples of a row lack part of the data the atom needs.
