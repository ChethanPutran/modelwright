"""Drawn frames as a small MP4 file, for the sample datasets of clips."""

from __future__ import annotations

import io

from PIL import Image


def encode_mp4(frames: list[Image.Image], bit_rate: int, rate: int = 8) -> bytes:
    """``frames`` (one size, even sides) at ``rate`` per second. The same frames give the same bytes."""
    import av

    buffer = io.BytesIO()
    with av.open(buffer, "w", format="mp4") as container:
        stream = container.add_stream("mpeg4", rate=rate)
        stream.width, stream.height = frames[0].size
        stream.pix_fmt = "yuv420p"
        stream.bit_rate = bit_rate
        stream.thread_count = 1  # several threads would not give the same bytes every time
        for image in frames:
            container.mux(stream.encode(av.VideoFrame.from_image(image)))
        container.mux(stream.encode())
    return buffer.getvalue()
