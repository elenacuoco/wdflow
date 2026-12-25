"""The shipped configurations: complete, commented, read by the code, and
building their workers."""
import glob
import os
import re

import pytest

from wdf.config.Parameters import load_config

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIGS = {name: os.path.join(ROOT, "configs", f"{name}_default.toml") for name in ("online", "online_zerophase", "offline")}
SOURCE = "\n".join(open(p).read() for p in glob.glob(os.path.join(ROOT, "wdf", "**", "*.py"),
                                                     recursive=True))
#: The 10 wavelet bases of the shipped configurations.
TEN_BASES = ["Haar", "DaubC4", "DaubC8", "Sym4", "DaubC16", "Sym8", "Coif3", "DaubC24", "Sym12",
             "Coif5"]
#: Keys the configurations set that only the run layout reads.
LAYOUT = {"run", "outdir"}


def assignments(path):
    for line in open(path):
        m = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\s*=", line)
        if m:
            yield m.group(1), line


@pytest.mark.parametrize("name", sorted(CONFIGS))
def test_every_value_is_commented_and_read_by_the_code(name):
    for key, line in assignments(CONFIGS[name]):
        assert "#" in line, f"{name}: {key} has no comment"
        if key not in LAYOUT:
            assert re.search(rf"[\"']{key}[\"']|\.{key}\b", SOURCE), f"{name}: nothing reads {key}"


@pytest.mark.parametrize("name", sorted(CONFIGS))
def test_the_detector_tables_apply(name):
    h1 = load_config(CONFIGS[name], "H1")
    v1 = load_config(CONFIGS[name], "V1")
    assert (h1.ARorder, v1.ARorder) == (3000, 16000)
    assert h1.itf == "H1" and v1.learn == 600
    assert h1.Bases == TEN_BASES
    assert (h1.window, h1.overlap, h1.threshold, h1.BlockRemainder) == (1024, 256, 5.0, "merge")
    assert h1.GlitchCensusLow == h1.RidgeLowFrequency == h1.HrssLowFrequency == h1.CompletionLowFrequency == 16.0
    with pytest.raises(KeyError):
        load_config(CONFIGS[name], "K1")


def test_the_modes_differ_where_they_must():
    on, off = load_config(CONFIGS["online"], "H1"), load_config(CONFIGS["offline"], "H1")
    assert on.BandPassPhase == "causal" and off.BandPassPhase == "zero"
    assert off.ZeroPhaseFilter == "truncated" and off.ZeroPhaseDuration == 16.0
    assert off.GlitchSubtraction is True and off.GlitchProtectCoincident is True
    assert not hasattr(on, "GlitchSubtraction") and not hasattr(on, "Gates")
    assert load_config(CONFIGS["offline"], "V1").ZeroPhaseDuration == 32.0


def test_online_zerophase_is_online_with_the_offline_whitening():
    """The same file as online_default.toml except the whitening, the band-pass
    phase and the names."""
    on, zp = load_config(CONFIGS["online"], "H1"), load_config(CONFIGS["online_zerophase"], "H1")
    off = load_config(CONFIGS["offline"], "H1")
    differ = {"ConfigFile", "SearchName", "run", "BandPassPhase", "WhiteningMode", "ZeroPhaseFilter",
              "ZeroPhaseDuration", "HoldOutsideBand"}
    a, b = vars(on), vars(zp)
    assert {k for k in set(a) | set(b) if a.get(k) != b.get(k)} == differ
    assert zp.WhiteningMode == "zerophase" and zp.BandPassPhase == off.BandPassPhase == "zero"
    for key in ("ZeroPhaseFilter", "ZeroPhaseDuration", "HoldOutsideBand"):
        assert getattr(zp, key) == getattr(off, key)
    assert load_config(CONFIGS["online_zerophase"], "V1").ZeroPhaseDuration == 32.0


def test_the_online_zerophase_latency_at_2048_hz():
    pytest.importorskip("py4tsa")
    from wdf.processes.wdfUnitOnline import wdfUnitOnline

    for sampling in (4096, 16384):
        par = load_config(CONFIGS["online_zerophase"], "H1", sampling=sampling,
                          ResamplingFactor=sampling // 2048, channel="H1:X", file="x.gwf")
        used = wdfUnitOnline(par).par
        assert (used.WhiteningLookahead_s, used.BandPassLookahead_s, used.Latency_s) == (8.0, 2.0, 10.0)


@pytest.mark.parametrize("sampling, order", [(4096, 8), (16384, 12)])
def test_the_band_pass_follows_the_rate(sampling, order):
    pytest.importorskip("py4tsa")
    from wdf.processes.BandPassDownSampling import BandPassDownSampling

    par = load_config(CONFIGS["offline"], "H1", sampling=sampling,
                      ResamplingFactor=sampling // 2048)
    par.resampling = 2048
    filt = BandPassDownSampling(par)
    assert filt.cutoff_frequency == pytest.approx(900.0) and filt.lowpass_order == order


@pytest.mark.parametrize("name", sorted(CONFIGS))
def test_the_workers_build(name):
    pytest.importorskip("py4tsa")
    from wdf.processes.wdfUnitOffline import wdfUnitOffline
    from wdf.processes.wdfUnitOnline import wdfUnitOnline

    par = load_config(CONFIGS[name], "L1", sampling=4096, channel="L1:X", file="x.gwf")
    worker = (wdfUnitOnline if name.startswith("online") else wdfUnitOffline)(par)
    assert worker.par.SearchName == name


def build(name, **kw):
    from wdf.processes.wdfUnitOffline import wdfUnitOffline
    from wdf.processes.wdfUnitOnline import wdfUnitOnline

    par = load_config(CONFIGS[name], "H1", sampling=4096, channel="H1:X", file="x.gwf", **kw)
    return (wdfUnitOnline if name.startswith("online") else wdfUnitOffline)(par)


@pytest.mark.parametrize("name", sorted(CONFIGS))
def test_the_ten_bases_remain_reachable(name):
    pytest.importorskip("py4tsa")
    assert build(name, Bases=TEN_BASES).par.Bases == TEN_BASES


@pytest.mark.parametrize("name", sorted(CONFIGS))
def test_a_local_cosine_beyond_the_block_cap_is_refused_before_running(name):
    """LocalCos128 needs window / 128 >= L: 1024 (L 7) passes, 512 (L 6) does
    not, and the error names Bases, the window and the largest M allowed."""
    pytest.importorskip("py4tsa")
    with pytest.raises(ValueError, match=r"Bases holds 'LocalCos128'.*window 512.*LocalCos64"):
        build(name, window=512, overlap=128, Bases=TEN_BASES + ["LocalCos128"])
    with pytest.raises(ValueError, match=r"Bases holds 'LocalCos256'.*window 1024.*LocalCos128"):
        build(name, Bases=TEN_BASES + ["LocalCos256"])
    build(name, window=512, overlap=128, Bases=TEN_BASES + ["LocalCos64"])
    build(name, window=512, overlap=128, ThresholdRule="dohonojohnston")


@pytest.mark.parametrize("window, basis", [(1024, "LocalCos128"), (1024, "LocalCos256"),
                                           (512, "LocalCos128"), (512, "LocalCos64"),
                                           (2048, "LocalCos256"), (1024, "HaarP4")])
def test_the_check_agrees_with_the_core(window, basis):
    """`check_bases` refuses exactly what p4TSA's SetBases refuses."""
    pytest.importorskip("py4tsa")
    from wdf.config.Parameters import Parameters, check_bases
    from wdf.processes.wdf import wdf

    par = Parameters(window=window, overlap=window // 4, Bases=["Haar", basis],
                     ThresholdRule="block", BlockLength=0, threshold=5.0, sampling=2048,
                     resampling=2048, Ncoeff=window, sigma=1.0)
    try:
        wdf(par)
        core = True
    except ValueError:
        core = False
    try:
        check_bases(par, [(window, window // 4)])
        ours = True
    except ValueError:
        ours = False
    assert ours == core


TRACK = os.path.join(ROOT, "configs", "online_zerophase_track.toml")


def test_the_track_configuration_is_the_zerophase_one_on_the_track_path():
    zp, tr = load_config(CONFIGS["online_zerophase"], "H1"), load_config(TRACK, "H1")
    a, b = vars(zp), vars(tr)
    assert {k for k in set(a) | set(b) if a.get(k) != b.get(k)} == {
        "ConfigFile", "SearchName", "run", "Reconstruction", "Coincidence", "RidgeBasis",
        "TrackBasis", "NetworkRankColumn", "TrackOverlapPolicy", "TrackSlotTolerance"}
    assert (tr.Reconstruction, tr.Coincidence, tr.RidgeBasis, tr.TrackBasis) == \
        ("track", "track", "LocalCos64", "LocalCos64")
    assert (zp.TrackOverlapPolicy, tr.TrackOverlapPolicy) == ("drop", "supersede")
    assert (zp.TrackSlotTolerance, tr.TrackSlotTolerance) == (0.0, 0.5)
    assert zp.TrackEventInstant == tr.TrackEventInstant == "peak"
    for key, line in assignments(TRACK):
        assert "#" in line, f"{key} has no comment"
        if key not in LAYOUT:
            assert re.search(rf"[\"']{key}[\"']|\.{key}\b", SOURCE), f"nothing reads {key}"


@pytest.mark.parametrize("name", sorted(CONFIGS))
def test_the_shipped_configurations_select_the_wavegram_path(name):
    from wdf.config.Parameters import network_path

    assert network_path(load_config(CONFIGS[name], "H1")) == ("wavegram", "wavegram", "classic")


def test_the_track_latency_at_2048_hz():
    pytest.importorskip("py4tsa")
    from wdf.processes.wdfUnitOnline import wdfUnitOnline

    for ifo, expected in (("H1", 11.46875), ("V1", 19.46875)):
        used = wdfUnitOnline(load_config(TRACK, ifo, sampling=4096, channel=f"{ifo}:X",
                                         file="x.gwf")).par
        assert used.TrackLatency_s == pytest.approx(expected)


ALL_CONFIGS = sorted(glob.glob(os.path.join(ROOT, "configs", "*.toml")))


def _kind(value):
    if isinstance(value, bool):
        return bool
    if isinstance(value, (int, float)):
        return float
    if isinstance(value, (list, tuple)):
        return tuple
    return type(value)


@pytest.mark.parametrize("path", ALL_CONFIGS, ids=os.path.basename)
def test_every_key_has_a_default_or_is_required(path):
    """Every key of a shipped configuration is a key of the defaults file
    (wdf/config/defaults.toml) or a key the run must give
    (`REQUIRED_KEYS`), and its value has the kind of the default's: a
    number for a number, a list for a list, a flag for a flag. A key whose
    default is "<unset>", or a string that a number may replace (e.g.
    "calibrate", "window"), takes any kind."""
    try:
        import tomllib
    except ModuleNotFoundError:  # Python 3.10
        import tomli as tomllib
    from wdf.config.Parameters import DETECTOR_TABLE, REQUIRED_KEYS
    from wdf.config.defaults import UNSET, tables

    held = {}
    for table in tables().values():
        for key, value in table.items():
            held.setdefault(key, []).append(value)
    with open(path, "rb") as fh:
        data = tomllib.load(fh)
    entries = list(data.items())
    for table in data.pop(DETECTOR_TABLE, {}).values():
        entries += list(table.items())
    for key, value in entries:
        if key == DETECTOR_TABLE:
            continue
        assert key in held or key in REQUIRED_KEYS, f"{key} has no default and is not required"
        defaults = [d for d in held.get(key, []) if d != UNSET and not isinstance(d, str)]
        if defaults:
            assert any(_kind(value) == _kind(d) for d in defaults), \
                f"{key} = {value!r}; its default is {held[key]}"


C20 = os.path.join(ROOT, "configs", "offline_c20.toml")


def test_the_offline_c20_configuration_is_the_offline_one_with_the_ridge_from_20_hz():
    """configs/offline_c20.toml is offline_default.toml with the ridge from 20 Hz, its
    map and the input rate, its keys commented and read, and it builds its worker."""
    off, c20 = load_config(CONFIGS["offline"], "H1"), load_config(C20, "H1")
    a, b = vars(off), vars(c20)
    assert {k for k in set(a) | set(b) if a.get(k) != b.get(k)} == {
        "ConfigFile", "SearchName", "run", "sampling", "RidgeLowFrequency", "HrssLowFrequency",
        "CompletionLowFrequency", "RidgeBasis"}
    assert (c20.sampling, c20.RidgeLowFrequency, c20.RidgeBasis) == (4096, 20.0, "LocalCos64")
    assert load_config(C20, "V1").ZeroPhaseDuration == 32.0
    for key, line in assignments(C20):
        assert "#" in line, f"{key} has no comment"
        if key not in LAYOUT:
            assert re.search(rf"[\"']{key}[\"']|\.{key}\b", SOURCE), f"nothing reads {key}"


def test_the_offline_c20_worker_builds_at_2048_hz():
    pytest.importorskip("py4tsa")
    from wdf.analysis.ridge_tracking import RidgeSettings
    from wdf.processes.wdfUnitOffline import wdfUnitOffline

    worker = wdfUnitOffline(load_config(C20, "L1", channel="L1:X", file="x.gwf"))
    assert worker.par.SearchName == "offline_c20" and float(worker.par.resampling) == 2048.0
    rs = RidgeSettings.from_parameters(worker.par, float(worker.par.resampling))
    assert rs.edges()[0] == 20.0


def test_a_removed_key_is_refused_by_name(tmp_path):
    """A frequency cut asked of the search is an error, not a key read by nothing; 0 asked for none."""
    path = tmp_path / "old.toml"
    path.write_text("window = 1024\nMinFrequency = 16.0\n")
    with pytest.raises(ValueError, match="MinFrequency = 16.0: the key was removed.*after the search"):
        load_config(path)
    assert load_config(path, MinFrequency=0.0).window == 1024


def test_the_workers_refuse_a_removed_key():
    pytest.importorskip("py4tsa")
    from wdf.processes.wdfUnitDSWorker import wdfUnitDSWorker
    from wdf.processes.wdfUnitOnline import wdfUnitOnline

    for worker, name in ((wdfUnitDSWorker, "offline"), (wdfUnitOnline, "online")):
        par = load_config(CONFIGS[name], "H1", sampling=4096, channel="H1:TEST")
        par.MinFrequency = 16.0
        with pytest.raises(ValueError, match="MinFrequency"):
            worker(par)
