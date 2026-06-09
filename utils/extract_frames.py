#!/usr/bin/env python3
"""
extract_frames.py — turn a video into the 300 letterboxed 640x640 JPG frames
the benchmark app reads (f0001.jpg … f0300.jpg).

These frames are NOT committed to the repo (too heavy) — they live on Drive.
This script documents/reproduces exactly how they were made, in case you need to
regenerate them or use a different clip.

Letterbox (aspect-ratio-preserving + gray padding) is used on purpose: the YOLO
model was trained that way. Stretching to 640x640 would distort and hurt accuracy.

Usage (any python with opencv):
    python extract_frames.py --video CanlanIndoorSideHoopTripod_720p30_clip120-180.mp4 \
        --out frames/canlan --count 300
"""
import argparse
import os

import cv2

INPUT = 640
PAD = (114, 114, 114)  # Ultralytics letterbox gray


def letterbox(img, size=INPUT, color=PAD):
    h, w = img.shape[:2]
    s = min(size / h, size / w)
    nw, nh = round(w * s), round(h * s)
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    dw, dh = size - nw, size - nh
    l, r = dw // 2, dw - dw // 2
    t, b = dh // 2, dh - dh // 2
    return cv2.copyMakeBorder(resized, t, b, l, r, cv2.BORDER_CONSTANT, value=color)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True, help="input video path")
    ap.add_argument("--out", default="frames/canlan", help="output frames dir")
    ap.add_argument("--count", type=int, default=300, help="how many frames to extract")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f"could not open video: {args.video}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or args.count
    step = max(1, total // args.count)  # evenly spaced across the whole clip

    i = saved = 0
    while saved < args.count:
        ok, fr = cap.read()
        if not ok:
            break
        if i % step == 0:
            out = os.path.join(args.out, f"f{saved + 1:04d}.jpg")
            cv2.imwrite(out, letterbox(fr), [cv2.IMWRITE_JPEG_QUALITY, 90])
            saved += 1
        i += 1
    cap.release()
    print(f"saved {saved} letterboxed {INPUT}x{INPUT} frames to {args.out}/  (video had {total})")


if __name__ == "__main__":
    main()
