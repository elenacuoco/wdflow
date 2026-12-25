"""A segment decoded once gives the blocks, and the triggers, of the frame reader."""
import os
import shutil

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("py4tsa")

from conftest import GPS0, NOISE_GWF, TEST_PARAMS, run_segment_process
from py4tsa.tsa import FrameIChannel
from py4tsa.tsa import SeqView_double_t as SV

from wdf.processes import frame_stream
from wdf.processes.frame_stream import DecodedStrain, FrameStream

CHANNEL = TEST_PARAMS["channel"]


def same_view(a, b):
    assert (a.GetStart(), a.GetSampling(), a.GetScale()) == (b.GetStart(), b.GetSampling(), b.GetScale())
    assert (a.GetChannels(), a.GetSize()) == (b.GetChannels(), b.GetSize())
    for channel in range(a.GetChannels()):
        assert np.array_equal(a.to_array(channel), b.to_array(channel))


def counted(monkeypatch):
    """The reads asked of the frames, counted."""
    reads = []

    class Counted:
        def __init__(self, *arguments):
            self.reader = FrameIChannel(*arguments)

        def GetData(self, view, *stretch):
            reads.append(stretch)
            return self.reader.GetData(view, *stretch)

    monkeypatch.setattr(frame_stream, "FrameIChannel", Counted)
    return reads


def test_blocks_equal_the_readers(monkeypatch):
    decoded = DecodedStrain.read(NOISE_GWF, CHANNEL, GPS0, GPS0 + 60.0)
    assert decoded.complete
    reads = counted(monkeypatch)
    stream = FrameStream(NOISE_GWF, CHANNEL, 1.0, GPS0 + 3.0, decoded)
    reader = FrameIChannel(NOISE_GWF, CHANNEL, 1.0, GPS0 + 3.0)
    ours, theirs = SV(), SV()
    for length in (1.0, 1.0, 10.0, 0.5, 10.0):
        stream.SetDataLength(length)
        reader.SetDataLength(length)
        assert stream.GetData(ours) is reader.GetData(theirs) is True
        same_view(ours, theirs)
    assert reads == []


@pytest.mark.parametrize("decoded_span, first", [
    ((10.0, 30.0), 0.0),    # before the stretch, as a fit stretch taken before the segment
    ((10.0, 30.0), 5.0),    # across its start
    ((10.0, 30.0), 25.0),   # across its end
])
def test_a_block_outside_the_stretch_is_read_from_the_frames(monkeypatch, decoded_span, first):
    decoded = DecodedStrain.read(NOISE_GWF, CHANNEL, GPS0 + decoded_span[0], GPS0 + decoded_span[1])
    reads = counted(monkeypatch)
    ours, theirs = SV(), SV()
    assert FrameStream(NOISE_GWF, CHANNEL, 10.0, GPS0 + first, decoded).GetData(ours)
    FrameIChannel(NOISE_GWF, CHANNEL, 10.0, GPS0 + first).GetData(theirs)
    same_view(ours, theirs)
    assert len(reads) == 1


@pytest.mark.parametrize("span", [(80.0, 120.0), (-20.0, 20.0)])
def test_missing_data_are_reported_block_by_block(span):
    """A stretch the frames hold in part: every block returns, or raises,
    what the reader does, and moves on."""
    start, stop = GPS0 + span[0], GPS0 + span[1]
    decoded = DecodedStrain.read(NOISE_GWF, CHANNEL, start, stop)
    assert not decoded.complete
    stream = FrameStream(NOISE_GWF, CHANNEL, 8.0, start, decoded)
    outcomes = []
    for k in range(int((stop - start) // 8)):
        ours, theirs = SV(), SV()
        reader = FrameIChannel(NOISE_GWF, CHANNEL, 8.0, start + 8.0 * k)
        try:
            expected = reader.GetData(theirs)
        except RuntimeError:
            expected = None
        if expected is None:
            with pytest.raises(RuntimeError):
                stream.GetData(ours)
        else:
            assert stream.GetData(ours) is expected
            same_view(ours, theirs)
        outcomes.append(expected)
    assert set(outcomes) == {True, False, None}


def test_nothing_in_the_frames():
    assert DecodedStrain.read(NOISE_GWF, CHANNEL, GPS0 + 200.0, GPS0 + 210.0) is None


def test_a_modified_file_is_read_again(tmp_path, monkeypatch):
    path = str(tmp_path / "frames.gwf")
    shutil.copy(NOISE_GWF, path)
    decoded = DecodedStrain.read(path, CHANNEL, GPS0, GPS0 + 20.0)
    decoded.samples[:] = 0.0
    reads = counted(monkeypatch)
    stream = FrameStream(path, CHANNEL, 5.0, GPS0, decoded)
    ours, theirs = SV(), SV()
    stream.GetData(ours)
    assert reads == [] and not ours.to_array(0).any()
    later = os.stat(path).st_mtime + 10.0
    os.utime(path, (later, later))
    stream.GetData(ours)
    FrameIChannel(path, CHANNEL, 5.0, GPS0 + 5.0).GetData(theirs)
    same_view(ours, theirs)
    assert len(reads) == 1


@pytest.mark.parametrize("given", [False, True])
def test_the_triggers_are_the_same(tmp_path, monkeypatch, given):
    """`DecodeSegment`, and a strain given by the caller, change no value."""
    from wdf.processes.wdfUnitDSWorker import wdfUnitDSWorker

    folders = [str(tmp_path / name) + os.sep for name in ("blocks", "once")]
    for folder in folders:
        os.makedirs(folder)
    expected = run_segment_process(folders[0])
    decoded = DecodedStrain.read(NOISE_GWF, CHANNEL, GPS0, GPS0 + 90.0)
    reads = counted(monkeypatch)

    class Given(wdfUnitDSWorker):
        def segmentProcess(self, segment):
            super().segmentProcess(segment, strain=decoded)

    extra = dict(worker_class=Given) if given else dict(DecodeSegment=True)
    pd.testing.assert_frame_equal(run_segment_process(folders[1], **extra), expected, check_exact=True)
    assert len(reads) == (0 if given else 1)
