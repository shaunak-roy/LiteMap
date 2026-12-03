"""Capture checkerboard images for intrinsics calibration from the MBot camera stream.

No image processing is done here - it just shows the stream and saves frames.
Run calibrate_intrinsics.py on the saved folder afterwards to get K.

    python3 -m multi_sg.camera.capture_images --url tcp://<mbot-ip>:8888

    SPACE / c : save current frame
    q / ESC   : quit
"""

import argparse
import os

import cv2

from multi_sg.camera.stream import DEFAULT_URL, stream_frames
from multi_sg.paths import CALIB_IMAGES


def next_index(folder):
    nums = [int(f[6:9]) for f in os.listdir(folder)
            if f.startswith("calib_") and f[6:9].isdigit()]
    return max(nums, default=0) + 1


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default=DEFAULT_URL, help="ffmpeg stream URL")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--out", default=str(CALIB_IMAGES),
                    help="folder to save images into")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    idx = next_index(args.out)  # don't overwrite earlier sessions
    saved, flash = 0, 0
    print(f"Saving to {args.out}  (SPACE/c = save, q = quit)")

    for frame in stream_frames(args.url, args.width, args.height):
        key = cv2.waitKey(1) & 0xFF
        if key in (ord(" "), ord("c")):
            path = os.path.join(args.out, f"calib_{idx:03d}.png")
            cv2.imwrite(path, frame)
            print("saved", path)
            idx, saved, flash = idx + 1, saved + 1, 3
        elif key in (ord("q"), 27):
            break

        view = frame
        if flash:  # brief white border as capture feedback (display only)
            view = frame.copy()
            cv2.rectangle(view, (0, 0), (view.shape[1] - 1, view.shape[0] - 1),
                          (255, 255, 255), 8)
            flash -= 1
        cv2.imshow("capture", view)
    else:
        print("stream ended")

    cv2.destroyAllWindows()
    print(f"Saved {saved} images this session.")


if __name__ == "__main__":
    main()
