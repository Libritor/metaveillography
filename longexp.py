"""A long exposure out of a video: every pixel keeps the brightest value it ever had.

This is the photograph of Mann's method. Stand a second camera (another phone,
a tablet) to the side in a dim room, film the lamp being carried through the
view of the camera under test, and give the film to this:

    python longexp.py film.mp4                       -> film_long_exposure.png
    python longexp.py film.mp4 --start 4 --seconds 60
    python longexp.py 1 --seconds 30                 camera number 1, live, for 30 s

The lamp's trail comes out green where the camera under test did not see it
and white to magenta where it did.
"""
import argparse
import os
import time

import cv2
import numpy as np


def long_exposure(source, start=0.0, seconds=0.0, every=1, progress=None):
    """Returns (picture uint8 BGR, number of frames used)."""
    live = isinstance(source, int)
    if live and os.name == "nt":
        cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)
    else:
        cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise OSError("could not open %r" % (source,))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if not live and start > 0:
        cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000.0)
    peak = None
    n = i = 0
    t0 = time.perf_counter()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        i += 1
        elapsed = time.perf_counter() - t0 if live else i / fps
        if seconds and elapsed > seconds:
            break
        if i % every:
            continue
        if peak is None:
            peak = frame.copy()
        else:
            np.maximum(peak, frame, out=peak)
        n += 1
        if progress and n % 300 == 0:
            progress(n)
    cap.release()
    if peak is None:
        raise OSError("no pictures in %r" % (source,))
    return peak, n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", help="a video file, or a camera number")
    ap.add_argument("--out", default="")
    ap.add_argument("--start", type=float, default=0.0, help="skip this many seconds of a file")
    ap.add_argument("--seconds", type=float, default=0.0, help="use this many seconds (0 = to the end)")
    ap.add_argument("--every", type=int, default=1, help="use every n-th picture")
    a = ap.parse_args()
    src = int(a.source) if a.source.isdigit() else a.source
    if isinstance(src, int) and not a.seconds:
        ap.error("a live camera needs --seconds")
    out = a.out or ("camera%d_long_exposure.png" % src if isinstance(src, int)
                    else os.path.splitext(src)[0] + "_long_exposure.png")
    img, n = long_exposure(src, a.start, a.seconds, max(1, a.every),
                           progress=lambda k: print("%d pictures" % k, flush=True))
    cv2.imwrite(out, img)
    print("%s: %d x %d from %d pictures" % (out, img.shape[1], img.shape[0], n))


if __name__ == "__main__":
    main()
