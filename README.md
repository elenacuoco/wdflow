# wdflow

[![PyPI](https://img.shields.io/pypi/v/wdflow.svg)](https://pypi.org/project/wdflow/)
[![Documentation](https://readthedocs.org/projects/wdflow/badge/?version=latest)](https://wdflow.readthedocs.io/en/latest/)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.22025594-blue.svg)](https://doi.org/10.5281/zenodo.22025594)

wdflow is the Python pipeline of the Wavelet Detection Filter (WDF), an
unmodelled search for transient signals in gravitational-wave data. It
conditions and whitens the strain, generates triggers with the wavelet core
[p4TSA](https://github.com/elenacuoco/p4TSA) (imported as `py4tsa`), and turns
them into detector events and network candidates with their significance. It
runs online, block by block, or offline over whole segments.

## Install

Python 3.10 or newer.

```bash
pip install "wdflow[pipeline]"   # trigger generation (py4tsa) and the analysis layer
pip install wdflow               # the analysis layer (wdf.analysis) alone
```

Other extras: `gnn` (learned coincidence), `flow` (parameter posteriors with a
normalizing flow), `data` (gwpy), `mock` (simulated data), `tutorials`, `docs`,
`dev`, and `all`. The package imports as `wdf`:
do not install the retired `wdf` package beside it.

## Usage

A run is configured by one TOML file; `configs/` holds the shipped
configurations. The workers are `wdf.processes.wdfUnitOnline.wdfUnitOnline`
(online) and `wdf.processes.wdfUnitOffline.wdfUnitOffline` (offline); the
network stage is `wdf.analysis.network_driver.run_network`. See the
[documentation](https://wdflow.readthedocs.io/en/latest/): the
[usage guide](https://wdflow.readthedocs.io/en/latest/usage.html), the
[configuration reference](https://wdflow.readthedocs.io/en/latest/configuration.html),
the API reference and the tutorials (`tutorials/`).

## Citation

Use of this code in published work requires citation of:

- E. Cuoco, *The Wavelet Detection Filter: A Real Time Unmodeled Pipeline for
  Gravitational Wave Transients, Ranking Coincidences with a Graph Neural
  Network*, arXiv:2609.12797 (2026).
  [10.48550/arXiv.2609.12797](https://doi.org/10.48550/arXiv.2609.12797)

`CITATION.cff` lists this and the related references.

## License

GPL-3.0-or-later. See [`LICENSE`](https://github.com/elenacuoco/wdflow/blob/master/LICENSE).
