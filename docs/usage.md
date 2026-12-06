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
| `offline_c20.toml` | offline, from 20 Hz |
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
