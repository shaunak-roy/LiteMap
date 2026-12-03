"""Minimal live view of the MBot camera stream. A starting point for live processing.

    python3 -m multi_sg.camera.view --url tcp://<mbot-ip>:8888

    q : quit
"""
import argparse

import cv2

from multi_sg.camera.stream import DEFAULT_URL, stream_frames


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default=DEFAULT_URL, help="ffmpeg stream URL")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    args = ap.parse_args()

    try:
        for frame in stream_frames(args.url, args.width, args.height):
            # --- your processing here ---
            cv2.imshow("mbot", frame)
            if cv2.waitKey(1) == ord("q"):
                break
        else:
            print("stream ended")
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
