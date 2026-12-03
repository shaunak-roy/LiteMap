"""The MBot camera stream: ffmpeg over TCP, raw BGR frames.

Set the robot's address once with the MBOT_STREAM_URL environment variable, or pass --url
to any script that uses the stream.
"""
import os
import shutil
import subprocess
import threading

import numpy as np

DEFAULT_URL = os.environ.get("MBOT_STREAM_URL", "tcp://67.194.38.225:8888")


def find_ffmpeg():
    """ffmpeg on PATH, else the binary bundled with imageio-ffmpeg (no admin install needed)."""
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def stream_frames(url, w, h, ffmpeg="ffmpeg"):
    """Yield the latest BGR frame from the ffmpeg TCP stream.

    A background thread drains the pipe and keeps only the newest frame, so
    the preview never lags behind the camera. `ffmpeg` is the executable to run.
    """
    cmd = [ffmpeg, "-fflags", "nobuffer", "-flags", "low_delay",
           "-probesize", "32", "-analyzeduration", "0",
           "-i", url, "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL, bufsize=0)
    size = w * h * 3
    latest = {"frame": None, "id": 0, "done": False}
    cond = threading.Condition()

    def reader():
        try:
            while True:
                buf = bytearray()
                while len(buf) < size:
                    chunk = proc.stdout.read(size - len(buf))
                    if not chunk:
                        return
                    buf += chunk
                with cond:
                    latest["frame"], latest["id"] = buf, latest["id"] + 1
                    cond.notify()
        finally:
            with cond:
                latest["done"] = True
                cond.notify()

    threading.Thread(target=reader, daemon=True).start()
    seen = 0
    try:
        while True:
            with cond:
                cond.wait_for(lambda: latest["id"] != seen or latest["done"])
                if latest["id"] == seen:
                    return
                seen, buf = latest["id"], latest["frame"]
            yield np.frombuffer(buf, np.uint8).reshape(h, w, 3).copy()
    finally:
        proc.terminate()
