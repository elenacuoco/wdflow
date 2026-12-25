"""The samples pass between p4TSA's views and NumPy unchanged."""
import numpy as np
import pytest

pytest.importorskip("py4tsa")

from wdf.processes.BandPassDownSampling import SV_to_array
from wdf.structures.array2SeqView import array2SeqView


def test_the_views_carry_the_samples_exactly():
    x = np.random.default_rng(0).standard_normal(1000) * 1e-21
    view = array2SeqView(3.0, 128.0, x.size)
    held = view.SV
    held.SetScale(2.0)
    filled = view.Fill(5.0, x)
    assert np.array_equal(SV_to_array(filled), x)
    assert (held.GetStart(), held.GetSampling(), held.GetScale()) == (5.0, 1.0 / 128.0, 2.0)
    assert np.array_equal(SV_to_array(held), x)
    short = array2SeqView(0.0, 128.0, 10).Fill(0.0, x[:4])
    assert short.GetSize() == 10 and np.array_equal(SV_to_array(short)[:4], x[:4])
