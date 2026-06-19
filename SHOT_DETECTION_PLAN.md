# Shot Detection On-Device — Plan & Progress

> **Goal:** prove that real-time basketball shot counting (make/miss) is viable on a
> phone, running the **detector + tracking on-device** and the **classifier via API**
> only on the frames that matter.

**Reference logic:** `…/basket-5th-phase/improved_detector2.ipynb` (Python / Ultralytics YOLO).
This app (`RealTimeHoops`) is the React Native test bench.

---

## The idea (one sentence)

The display runs at 30 fps independently of inference. The **detector** (lightweight) runs
on-device asynchronously at its own rate (~15–20 fps); the **classifier** (heavy) runs
**via API** only during an active shot. Make/miss is resolved when the shot **closes**, so
network latency is hidden.

---

## Reference pipeline (what the notebook does)

```
EVERY frame:
  1. DETECTOR (YOLO11n, 2 classes: ball+rim)   ← already exported as ball_detector*.tflite
  2. Tracking (pure-CPU math, cheap):
       - match_balls_with_physics / _score_candidate  (velocity, gravity, size)
       - select_best_ball_id        → which one is THE ball
       - select_target_rim          → is it heading toward a rim? = triggers the "shot"
  3. Shot state machine (ShotTracker / _update_shot_state):
       - START: ball rises toward the rim → locks a rim "crop"
       - DURING: CLASSIFIER (yolov8s-cls, 12.8MB) on the crop + collects trajectory
       - END: ball passes below the rim / timeout (MAX_SHOT_FRAMES=90 ≈3s)
              → validate_shot_simple → make/miss
```

**Key insight:** the classifier only runs while a shot is active (~3s). The rest of the
time it does NOT. The device decides *when* there is a shot and *which crop* to send →
those are the "frames that matter" sent to the API.

---

## Architecture decision (validated as sound)

| Component | Where it runs | Why |
|---|---|---|
| Detector (YOLO11n → int8 320/416) | **On-device** | Lightweight; needed in real time for tracking |
| Tracking + physics + state machine | **On-device** | Pure arithmetic, cheap; holds shot state |
| Classifier (yolov8s-cls) | **API** | Heavy *and* only matters during a shot |
| Frame display | **30 fps, decoupled** | Does not depend on inference |

**Why network latency is not a problem:** make/miss is resolved in `_resolve_shot` at the
**end** of the shot, not per frame. Buffer the rim crops during the shot and send them in a
**batch** to the API at shot close → the API responds while the trajectory is already complete.

**Why "process first, skip second" works:** the physics already uses the real `frame_idx`
(`frames_gap = frame_idx - last_frame`), so skipping frames does not break the logic.

---

## ⚠️ Gotchas to handle in the TS port

- **A. Thresholds calibrated for 30 fps consecutive frames.** Hard rejects are NOT gap-aware:
  `BALL_MATCH_DISTANCE=150`, `max_jump=80`, `BALL_MAX_MISSING_FRAMES=30`.
  → Scale them by `frames_gap` (e.g. `max_distance * frames_gap`). Most delicate part.
- **B. Trajectory resolution during the shot.** Fewer fps = less accurate make/miss, exactly
  when it matters most. → **Adaptive detection:** throttle when there is NO shot; burst to
  max rate (~20 fps, the 50 ms ceiling) DURING the shot. Shots are rare.
- **C. The detector changes behavior during a shot:** it lowers `conf` to 0.05 and filters to
  the rim crop. Must be replicated on-device (just a parameter, but don't forget it).
- **D. The tracking port is ~600 lines of stateful logic** (deques, state machine). The
  detector is already in TFLite; this is pure TS work but substantial.

---

## Environment constraint

**Only an emulator is available — no real device.** The plan is ordered so that everything
that CAN be validated on the emulator comes first. The one thing that genuinely needs real
hardware (absolute INT8/NPU latency) is deferred as a known unknown and does NOT block any
other step. On the emulator use FP16/FP32 (float32 I/O, runs on the emulated x86 CPU); INT8
is for device NPUs and detects poorly on the emulator.

## Validation steps (in order)

| # | Step | What it proves | Emulator? | Status |
|---|------|----------------|-----------|--------|
| 1 | Playback 30 fps (double buffer + prefetch) | Display loop is decoupled & smooth | ✅ yes (capped by decode) | ✅ Done |
| 2 | **Port tracking + shot state machine to TS** | Logic runs on-device | ✅ yes | ✅ Done (`src/shotTracker.ts`) |
| 3 | **Reproduce notebook make/miss on `frames_canlan`** | Ported logic is correct vs Python ground truth | ✅ yes | ⏳ **Next (tune thresholds for 640² space)** |
| 4 | Async detector + decoupled display | Producer/consumer does not block 30 fps | ✅ yes (slower) | ⬜ Pending |
| 5 | Classifier via API, batched at shot end | make/miss without network pressure | ✅ yes | ⬜ Pending |
| 6 | Detector latency on real hardware (int8 320/416) | Absolute fps on a phone NPU | ❌ deferred | ⬜ Blocked on device |

**Step 2 done:** `src/shotTracker.ts` ports the full pipeline (physics ball tracking,
best-ball, target-rim trigger, shot state machine, geometric `validateShotSimple`).
Wired into `VideoBenchmark.tsx` as a **🏀 count** button next to ▶: runs the detector
per frame, feeds `ShotEngine`, shows live `shots / makes / misses`. Inference-paced
(~10 fps on emulator), NO classifier yet (make/miss is geometry-only).

**New make-or-break = Step 3:** the TS port must reproduce the notebook's make/miss on the
Canlan frames. `frames_canlan` (the bundled clip) is the same footage as the notebook's
default `CanlanIndoorSideHoopTripod`, so we can generate Python reference output and diff
against the TS port — fully on the emulator, no device needed.

**Step 6 (real-device latency) is NOT a blocker.** On the emulator we still get a relative
FP16 number (host x86 CPU) to compare resolutions and confirm the end-to-end pipeline runs.
The absolute phone-NPU latency just stays open until a device is available; it changes the
final fps, not whether the approach works.

*Step 1 note: on the emulator playback is capped at ~12 fps by JPG decode (emulated x86 CPU);
a real device would reach 30 fps. Implemented in `src/VideoBenchmark.tsx` (playback ▶ mode
with double-buffered `<Image>` + `Image.prefetch` lookahead).*

---

## Decisions / numbers to record (fill in as we go)

- [ ] Detector ms/frame on a real device — int8 @ 320: ____  · @ 416: ____
- [ ] Chosen effective detection fps: ____ (every-Nth-frame, N = ____)
- [ ] Classifier API endpoint / latency: ____
- [ ] Re-scaled thresholds (BALL_MATCH_DISTANCE, max_jump, BALL_MAX_MISSING_FRAMES): ____

---

## Relevant files

- `src/VideoBenchmark.tsx` — test bench: inference benchmark + playback ▶ mode.
- `src/clips.ts` — how frames are bundled/copied.
- `assets/models/ball_detector_*.tflite` — detector precision × resolution matrix.
- Reference notebook: `…/basket-5th-phase/improved_detector2.ipynb`.

---

*Last updated: 2026-06-16 · keep the status table current across sessions.*
