"""The settings of p4TSA's searches a run configures by key: `UniversalFactor`,
`TieBreak`, `ClockTolerance`, and `StatisticDivisor` of `WDF2Reconstruct`."""
import os

import numpy as np
import pytest

pytest.importorskip("py4tsa")

from _synth import core_or_skip  # noqa: E402

from wdf.config.defaults import defaults  # noqa: E402
from wdf.config.Parameters import Parameters  # noqa: E402
from wdf.processes.wdf import reconstruct_search, use_setting, wdf  # noqa: E402

OTHER = dict(UniversalFactor=1.5, TieBreak="earlier", ClockTolerance=0.25)
CORE = dict(UniversalFactor=1.0, TieBreak="later", ClockTolerance=0.5, StatisticDivisor=2.0)


def parameters(**kw):
    return Parameters(**dict(dict(window=1024, overlap=256, threshold=0.1, sigma=1.0, Ncoeff=1024), **kw))


def test_the_defaults_are_the_core_s_own():
    core_or_skip("SetUniversalFactor")
    from py4tsa.tsa import WDF2Classify, WDF2Reconstruct

    for core in (WDF2Classify(1024, 256, 0.1, 1.0, 1024), WDF2Reconstruct(1024, 256, 0.1, 1.0, 1024)):
        for key, value in CORE.items():
            assert defaults("search")[key] == value
            if hasattr(core, f"Get{key}"):
                assert getattr(core, f"Get{key}")() == value


def test_a_value_reaches_the_search_and_is_recorded():
    core_or_skip("SetUniversalFactor")
    par = parameters(**OTHER)
    search = wdf(par).wdf2classify
    for key, value in OTHER.items():
        assert getattr(search, f"Get{key}")() == value == getattr(par, key)
    par = parameters()
    search = wdf(par).wdf2classify
    for key in OTHER:
        assert getattr(search, f"Get{key}")() == CORE[key] == getattr(par, key)


def test_reconstruct_takes_the_settings_of_the_search_and_its_divisor():
    core_or_skip("SetUniversalFactor")
    par = parameters(StatisticDivisor=1.0, Bases="Haar,LocalCos64", BlockRemainder="merge", **OTHER)
    search = reconstruct_search(par)
    assert search.GetStatisticDivisor() == 1.0 == par.StatisticDivisor
    assert search.GetBases() == "Haar,LocalCos64" and search.GetBlockRemainder().name == "merge"
    for key, value in OTHER.items():
        assert getattr(search, f"Get{key}")() == value
    assert reconstruct_search(parameters()).GetStatisticDivisor() == 2.0


def statistic(par):
    from py4tsa.tsa import EventFullFeatured
    from wdf.structures.array2SeqView import array2SeqView

    search, event = reconstruct_search(par), EventFullFeatured(1024)
    view = array2SeqView(0.0, 1024.0, 1024)
    view.Fill(0.0, np.random.default_rng(3).normal(size=1024) + 5.0 * np.sin(np.arange(1024) / 5.0))
    search(view.SV, 1.0)
    assert search(event) == 1
    return event.EnWDF if hasattr(event, "EnWDF") else event.mSNR


def test_the_divisor_scales_the_statistic():
    core_or_skip("SetUniversalFactor")
    assert statistic(parameters(StatisticDivisor=1.0)) == pytest.approx(2.0 * statistic(parameters()), rel=1e-12)


def test_a_refused_value_is_an_error():
    core_or_skip("SetUniversalFactor")
    for kw in (dict(UniversalFactor=0.0), dict(TieBreak="first"), dict(ClockTolerance=-1.0)):
        with pytest.raises(ValueError):
            wdf(parameters(**kw))


def test_a_core_without_the_setter_keeps_its_own_value_only():
    class Old:
        pass

    assert use_setting(Old(), "UniversalFactor", 1.0) == 1.0
    assert use_setting(Old(), "TieBreak", "later") == "later"
    with pytest.raises(RuntimeError, match="SetUniversalFactor"):
        use_setting(Old(), "UniversalFactor", 2.0)


def test_the_defaults_written_out_leave_a_run_identical(tmp_outdir):
    from py4tsa.tsa import WaveletThreshold
    from conftest import run_segment_process

    runs = {}
    for name, kw in dict(unset={}, given={k: CORE[k] for k in OTHER}, factor=dict(UniversalFactor=1.2)).items():
        if name == "factor":
            core_or_skip("SetUniversalFactor")
        os.makedirs(tmp_outdir + name)
        runs[name] = run_segment_process(tmp_outdir + name + "/", rule=WaveletThreshold.dohonojohnston, **kw)
    assert runs["unset"].equals(runs["given"]) or all(
        np.array_equal(a, b) if isinstance(a, np.ndarray) else a == b
        for c in runs["unset"] for a, b in zip(runs["unset"][c], runs["given"][c]))
    # a higher universal threshold keeps fewer coefficients
    kept = {name: sum(len(v) for v in run.wt_value) for name, run in runs.items()}
    assert kept["factor"] < kept["unset"]
