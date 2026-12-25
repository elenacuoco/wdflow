"""The readers of frame files give p4TSA's samples, the missing ones as each of them states."""
import os
import shutil

import numpy as np
import pytest

pytest.importorskip("py4tsa")

from conftest import GPS0, NOISE_GWF, TEST_PARAMS

from wdf.processes.frame_stream import DecodedStrain, read_frames
from wdf.processes.noise_model import gwosc_frame_reader

CHANNEL = TEST_PARAMS["channel"]


def samples(start, stop):
    return DecodedStrain.read(NOISE_GWF, CHANNEL, start, stop).samples


def test_pieces_make_one_stretch():
    whole = read_frames([(NOISE_GWF, GPS0, GPS0 + 7.0), (NOISE_GWF, GPS0 + 7.0, GPS0 + 50.0)], CHANNEL,
                        GPS0 + 2.0, GPS0 + 20.0)
    assert whole.complete and whole.start == GPS0 + 2.0
    assert np.array_equal(whole.samples, samples(GPS0 + 2.0, GPS0 + 20.0))


def test_what_no_piece_holds_is_nan():
    parted = read_frames([(NOISE_GWF, GPS0, GPS0 + 5.0), (NOISE_GWF, GPS0 + 8.0, GPS0 + 9.0)], CHANNEL,
                         GPS0, GPS0 + 10.0)
    fs = round(1.0 / parted.step)
    held = np.repeat([True, False, True, False], [5 * fs, 3 * fs, fs, fs])
    assert np.array_equal(parted.available, held) and np.isnan(parted.samples[~held]).all()
    assert np.array_equal(parted.samples[held], samples(GPS0, GPS0 + 10.0)[held])
    assert read_frames([(NOISE_GWF, GPS0 + 500.0, GPS0 + 510.0)], CHANNEL, GPS0 + 500.0, GPS0 + 510.0) is None


def test_the_gwosc_reader(tmp_path):
    ifo = CHANNEL.split(":")[0]
    folder = tmp_path / ifo
    folder.mkdir()
    pattern = str(tmp_path / "{ifo}" / "*.gwf")
    shutil.copy(NOISE_GWF, folder / f"X-TEST-{int(GPS0)}-40.gwf")
    read = gwosc_frame_reader(pattern)
    values, rate = read(CHANNEL, GPS0 + 30, GPS0 + 50)
    n = int(10 * rate)
    assert np.array_equal(values[:n], samples(GPS0 + 30.0, GPS0 + 40.0)) and np.isnan(values[n:]).all()
    assert values.size == 2 * n
    assert read(CHANNEL, GPS0 + 100, GPS0 + 110) == (None, None)
    with pytest.raises(ValueError, match="does not hold"):
        read(f"{ifo}:NONE", GPS0, GPS0 + 10)
    shutil.copy(NOISE_GWF, folder / f"X-TEST-{int(GPS0) + 40}-4000.gwf")  # a name that promises more than the file
    with pytest.raises(ValueError, match="does not hold"):
        read(CHANNEL, GPS0 + 30, GPS0 + 1000)
