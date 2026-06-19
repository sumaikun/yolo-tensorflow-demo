#!/usr/bin/env python3
"""
extract_frames_all.py — extract EVERY consecutive frame as a 640x640 letterboxed
JPG (f0001.jpg, f0002.jpg, …), the format the benchmark app bundles.

Unlike extract_frames.py (which keeps only total//count frames → a decimated
~5 fps set that breaks the shot tracker), this keeps all frames in order so the
on-device tracker sees true 30 fps consecutive frames.

Letterbox (aspect-ratio-preserving + gray padding) is used on purpose: the YOLO
model was trained that way, and the app's working pixel space is 640x640.

Usage (any python with opencv):
    python extract_frames_all.py \
        --video /path/CanlanIndoorSideHoopTripod_720p30_clip120-180.mp4 \
        --out ../android/app/src/main/assets/frames/frames_canlan --clear
"""
import argparse
import glob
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
    ap.add_argument("--out", required=True, help="output frames dir")
    ap.add_argument("--quality", type=int, default=90, help="JPG quality (default 90)")
    ap.add_argument("--clear", action="store_true",
                    help="delete existing f*.jpg in --out first (avoids stale frames)")
    args = ap.parse_args()

    if not os.path.isfile(args.video):
        raise SystemExit(f"video not found: {args.video}")
    os.makedirs(args.out, exist_ok=True)

    if args.clear:
        old = glob.glob(os.path.join(args.out, "f*.jpg"))
        for p in old:
            os.remove(p)
        print(f"cleared {len(old)} existing frames in {args.out}")

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f"could not open video: {args.video}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"video has {total} frames → letterboxing all to {INPUT}x{INPUT}")

    saved = 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        out = os.path.join(args.out, f"f{saved + 1:04d}.jpg")
        cv2.imwrite(out, letterbox(fr), [cv2.IMWRITE_JPEG_QUALITY, args.quality])
        saved += 1
        if saved % 200 == 0:
            print(f"  saved {saved}/{total}...")
    cap.release()
    print(f"done: {saved} consecutive {INPUT}x{INPUT} letterboxed frames in {args.out}/")
    print(f"→ update src/clips.ts count to {saved}")


if __name__ == "__main__":
    main()
