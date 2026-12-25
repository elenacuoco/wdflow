"""A channel of frame files read once, and served in blocks.

A frame file stores a channel as one compressed vector per frame, and reading
any part of it decompresses the whole of it. A chain that reads a segment in
short blocks therefore pays for the whole frame at every block. `DecodedStrain`
keeps a stretch decoded, and `FrameStream` serves blocks from it with the
interface of p4TSA's `FrameIChannel`: the samples, the times and the behaviour
where data are missing are the reader's own.
"""
import os

import numpy as np

from py4tsa.tsa import FrameIChannel
from py4tsa.tsa import SeqView_double_t as SV

from wdf.config.defaults import defaults

#: Largest distance between an asked start and the sample grid of a decoded
#: stretch, samples (`[worker] sample_grid_tolerance`).
_GRID_TOLERANCE = defaults("worker")["sample_grid_tolerance"]


def _modified(file):
    """Modification time of a file, None when it cannot be read."""
    try:
        return os.stat(file).st_mtime
    except OSError:
        return None


class DecodedStrain:
    """The samples of one channel over a stretch, decoded once.

    :type samples: numpy.ndarray
    :param samples: the samples, in time order.
    :type start: float
    :param start: GPS time of the first one.
    :type step: float
    :param step: sampling interval, seconds.
    :type available: numpy.ndarray or None
    :param available: true where the frames hold the sample; None when they
        hold all of them.
    :type file: str or None
    :param file: the file the samples come from; once it is modified the
        stretch serves no block.
    :type modified: float or None
    :param modified: modification time of `file` when it was read.
    """

    def __init__(self, samples, start, step, available=None, file=None, modified=None):
        self.samples = np.asarray(samples, dtype=np.float64)
        self.start, self.step = float(start), float(step)
        self.available = available
        self.file, self.modified = file, modified

    @classmethod
    def read(cls, file, channel, start, stop):
        """Decode ``[start, stop)`` of a channel.

        :type file: str
        :param file: frame file or frame-file list `FrameIChannel` reads.
        :type channel: str
        :param channel: the channel.
        :type start: float
        :param start: GPS time of the first sample.
        :type stop: float
        :param stop: GPS time of the end.
        :return: DecodedStrain or None -- None when the frames hold nothing of
            the stretch.
        """
        modified = _modified(file)
        view = SV()
        reader = FrameIChannel(file, channel, float(stop) - float(start), float(start))
        try:
            whole = reader.GetData(view)
        except RuntimeError:
            return None
        available = None if whole else view.to_array(1) == 1.0
        return cls(view.to_array(0) * view.GetScale(), view.GetStart(), view.GetSampling(), available, file, modified)

    @property
    def complete(self):
        """Whether the frames hold every sample of the stretch."""
        return self.available is None

    def current(self):
        """Whether the file is still the one the samples were read from."""
        if self.file is None or self.modified is None:
            return True
        now = _modified(self.file)
        return now is None or now <= self.modified

    def block(self, start, length):
        """The block of `length` seconds from `start`.

        :type start: float
        :param start: GPS time of the first sample.
        :type length: float
        :param length: seconds.
        :return: py4tsa.tsa.SeqView_double_t or None -- None when the stretch
            does not hold all of the block's samples, on its own sample grid.
        """
        position = (float(start) - self.start) / self.step
        size = float(length) / self.step
        first, n = int(round(position)), int(round(size))
        if abs(position - first) > _GRID_TOLERANCE or abs(size - n) > _GRID_TOLERANCE:
            return None
        if first < 0 or n < 1 or first + n > self.samples.size:
            return None
        if self.available is not None and not self.available[first:first + n].all():
            return None
        return SV.from_array(float(start), self.step, self.samples[first:first + n])


def read_frames(pieces, channel, start, stop):
    """One stretch of a channel held in several frame files.

    :type pieces: list[tuple[str, float, float]]
    :param pieces: ``(file, first, last)``: each file and the GPS span it is
        read over.
    :type channel: str
    :param channel: the channel.
    :type start: float
    :param start: GPS time of the first sample.
    :type stop: float
    :param stop: GPS time of the end.
    :return: DecodedStrain or None -- the stretch, NaN and not `available`
        where no file holds it; None when no file holds any of it.
    :raises ValueError: when the files have different sampling intervals.
    """
    samples = held = step = None
    for file, first, last in pieces:
        first, last = max(float(first), float(start)), min(float(last), float(stop))
        piece = DecodedStrain.read(file, channel, first, last) if first < last else None
        if piece is None:
            continue
        if samples is None:
            step = piece.step
            samples = np.full(int(round((float(stop) - float(start)) / step)), np.nan)
            held = np.zeros(samples.size, dtype=bool)
        elif piece.step != step:
            raise ValueError(f"{channel}: samples every {piece.step} s in {file}, every {step} s in the files before")
        at = int(round((piece.start - float(start)) / step))
        values = piece.samples[:samples.size - at]
        there = np.ones(values.size, dtype=bool) if piece.complete else piece.available[:values.size]
        samples[at:at + values.size][there] = values[there]
        held[at:at + values.size] |= there
    if samples is None:
        return None
    return DecodedStrain(samples, start, step, None if held.all() else held)


class FrameStream:
    """Consecutive blocks of a channel, with the interface of `FrameIChannel`.

    A block the decoded stretch holds is served from it. Any other one --
    outside the stretch, with samples missing, or after the file changed -- is
    read from the frames by `FrameIChannel`, which decides what it returns or
    raises.

    :type file: str
    :param file: frame file or frame-file list.
    :type channel: str
    :param channel: the channel.
    :type length: float
    :param length: seconds of a block.
    :type start: float
    :param start: GPS time of the first block.
    :type decoded: DecodedStrain or None
    :param decoded: the stretch already decoded; None reads every block from
        the frames.
    """

    def __init__(self, file, channel, length, start, decoded=None):
        self.file, self.channel = file, channel
        self.length, self.start = float(length), float(start)
        self.decoded = decoded
        self._reader = None

    def SetDataLength(self, length):
        """Set the seconds of the next blocks."""
        self.length = float(length)

    def SetStartTime(self, start):
        """Set the GPS time of the next block."""
        self.start = float(start)

    def GetData(self, view):
        """Fill `view` with the next block and move on by its length, also
        when the read fails.

        :type view: py4tsa.tsa.SeqView_double_t
        :param view: replaced by the block.
        :return: bool -- true when the frames hold all of the block.
        :raises RuntimeError: when they hold nothing of it.
        """
        start = self.start
        self.start += self.length
        if self.decoded is not None:
            block = self.decoded.block(start, self.length) if self.decoded.current() else None
            if block is not None:
                view.assign(block)
                return True
        if self._reader is None:
            self._reader = FrameIChannel(self.file, self.channel, self.length, start)
        return self._reader.GetData(view, start, self.length)
