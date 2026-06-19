import React from 'react';
import {
  StyleSheet,
  View,
  Text,
  Image,
  Pressable,
  Dimensions,
  ScrollView,
  Platform,
} from 'react-native';
import { useTensorflowModel } from 'react-native-fast-tflite';
import { loadImage } from 'react-native-nitro-image';
import RNFS from 'react-native-fs';
import { CLIPS, ensureClipFrames, framePath, type Clip } from './clips';
import { ShotEngine, type Box, type Detection, type ShotState } from './shotTracker';

// Canonical per-frame log line — MUST match fmt_log() in phase-2/run_tflite.py so
// the on-device log diffs cleanly against the Python TFLite mirror. Columns:
//   f=frame b=#balls r=#rims best=ballId bc=ball center tgt=rimId rc=rim center
//   act=shotActive(0/1) shots=count
const SHOTLOG_HEADER = '# f b r best bc tgt rc act shots  (phone)';
const boxCtr = (box: Box | null) =>
  box ? `${Math.round((box[0] + box[2]) / 2)},${Math.round((box[1] + box[3]) / 2)}` : '-,-';
const fmtShotLog = (i: number, nb: number, nr: number, st: ShotState) =>
  `f=${String(i).padStart(4, '0')} b=${nb} r=${nr} best=${st.bestBallId ?? '-'} ` +
  `bc=${boxCtr(st.ballBox)} tgt=${st.targetRimId ?? '-'} rc=${boxCtr(st.rimBox)} ` +
  `act=${st.shotActive ? 1 : 0} shots=${st.shots}`;

// ── Model constants (ball_detector: 2-class ball+rim YOLO) ──
// INPUT/NUM are derived from the active model at runtime (different exports use
// different input resolutions → different grid sizes), so they're mutable.
let INPUT = 640;   // model input side (640 / 416 / 320)
let NUM = 8400;    // grid cells = (INPUT/8)² + (INPUT/16)² + (INPUT/32)²
const NUM_CLASSES = 2;
const ATTRS = 4 + NUM_CLASSES; // [1, ATTRS, NUM] channel-major output
const CONF_BALL = 0.3; // clase 0 - balón
const CONF_RIM  = 0.5; // clase 1 - aro
const IOU = 0.45;

// Full precision × resolution matrix. fp32/fp16 have float32 I/O (run on CPU /
// emulator); int8 (dynamic-range) is for real-device NPUs. Lower resolution =
// fewer FLOPs ≈ faster. INPUT/NUM are derived from the model at runtime.
const MODELS = {
  float32: {
    640: require('../assets/models/ball_detector_float32.tflite'),
    416: require('../assets/models/ball_detector_float32_416.tflite'),
    320: require('../assets/models/ball_detector_float32_320.tflite'),
  },
  float16: {
    640: require('../assets/models/ball_detector_float16.tflite'),
    416: require('../assets/models/ball_detector_float16_416.tflite'),
    320: require('../assets/models/ball_detector_float16_320.tflite'),
  },
  int8: {
    640: require('../assets/models/ball_detector_int8.tflite'),
    416: require('../assets/models/ball_detector_int8_416.tflite'),
    320: require('../assets/models/ball_detector_int8_320.tflite'),
  },
} as const;
const PRECISIONS = ['float32', 'float16', 'int8'] as const;
const RESOLUTIONS = [640, 416, 320] as const;
type Precision = (typeof PRECISIONS)[number];
type Resolution = (typeof RESOLUTIONS)[number];
const PREC_LABELS: Record<Precision, string> = { float32: 'FP32', float16: 'FP16', int8: 'INT8' };

// Frame stride: process every Nth frame. Source clips are 30 fps, so step N
// samples at 30/N fps (step 1 = every frame, 2 = half, 3 = every third…).
const SRC_FPS = 30;
const STEPS = [1, 2, 3, 5] as const;
type Step = (typeof STEPS)[number];

const W = Dimensions.get('window').width;
const PV = W; // frames are 640×640 → square preview
const FRAME = 640; // native frame size → working pixel space for the shot tracker

type Det = { x: number; y: number; w: number; h: number; score: number; cls: number };

// Per-pixel byte offsets for R,G,B and the stride, by raw pixel format.
const FMT: Record<string, [number, number, number, number]> = {
  RGBA: [0, 1, 2, 4], BGRA: [2, 1, 0, 4], ARGB: [1, 2, 3, 4], ABGR: [3, 2, 1, 4],
  XRGB: [1, 2, 3, 4], BGRX: [2, 1, 0, 4], XBGR: [3, 2, 1, 4], RGBX: [0, 1, 2, 4],
  RGB: [0, 1, 2, 3], BGR: [2, 1, 0, 3],
};

// Channel order modes: 'auto' = A/B test on first 3 frames, 'rgb' = force RGB, 'bgr' = force BGR
type ChannelMode = 'auto' | 'rgb' | 'bgr';
let SWAP_RB = false;

// Precomputed 0..255 → 0..1 table: replaces ~1.23M float divisions per frame
// with table lookups. Reused input buffer avoids a 1.23M-float alloc per frame.
const NORM = (() => {
  const t = new Float32Array(256);
  for (let i = 0; i < 256; i++) t[i] = i / 255;
  return t;
})();
// Reused input buffer; reallocated by syncModelShape() when INPUT changes.
let INPUT_BUF = new Float32Array(INPUT * INPUT * 3);

// Read the active model's tensor shapes so INPUT/NUM/the input buffer match
// whichever export (640/416/320) is selected. Input is [1,H,W,3]; output [1,6,N].
function syncModelShape(model: { inputs: { shape: number[] }[]; outputs: { shape: number[] }[] }) {
  const inShape = model.inputs[0]?.shape;
  const outShape = model.outputs[0]?.shape;
  if (inShape?.length === 4) INPUT = inShape[1];
  if (outShape?.length === 3) NUM = outShape[2];
  const need = INPUT * INPUT * 3;
  if (INPUT_BUF.length !== need) INPUT_BUF = new Float32Array(need);
}

// Load a local frame natively via nitro-image (no file:// / Skia). Frames are
// already 640×640, so resize is a no-op; toRawPixelData() gives the bytes.
async function frameToInput(
  path: string,
): Promise<{ input: Float32Array; loadMs: number; preMs: number; fmt: string }> {
  const t0 = performance.now();
  let image = await loadImage({ filePath: path });
  if (image.width !== INPUT || image.height !== INPUT) {
    image = image.resize(INPUT, INPUT);
  }
  const raw = image.toRawPixelData();
  const t1 = performance.now();

  const data = new Uint8Array(raw.buffer);
  const fmt = String(raw.pixelFormat || 'RGBA').toUpperCase();
  const [ro, go, bo, stride] = FMT[fmt] ?? FMT.RGBA;

  const input = INPUT_BUF;
  const rOff = SWAP_RB ? bo : ro;  // honor the channel test's verdict
  const bOff = SWAP_RB ? ro : bo;
  for (let p = 0, j = 0; j < input.length; p += stride, j += 3) {
    input[j] = NORM[data[p + rOff]];
    input[j + 1] = NORM[data[p + go]];
    input[j + 2] = NORM[data[p + bOff]];
  }
  const t2 = performance.now();
  return {
    input,
    loadMs: t1 - t0,
    preMs: t2 - t1,
    fmt,
    rawLen: data.length,
    rw: raw.width,
    rh: raw.height,
  };
}

function maxScoreOf(out: Float32Array): number {
  let m = 0;
  for (let k = 0; k < NUM; k++) {
    const s = Math.max(out[4 * NUM + k], out[5 * NUM + k]);
    if (s > m) m = s;
  }
  return m;
}

const chw = (out: Float32Array, a: number, i: number) => out[a * NUM + i];

function decode(out: Float32Array): Det[] {
  const dets: Det[] = [];
  for (let i = 0; i < NUM; i++) {
    const s0 = chw(out, 4, i);
    const s1 = chw(out, 5, i);
    const cls = s1 > s0 ? 1 : 0;
    const score = s1 > s0 ? s1 : s0;
    const threshold = cls === 0 ? CONF_BALL : CONF_RIM;
    if (score < threshold) continue;
    let xc = chw(out, 0, i);
    let yc = chw(out, 1, i);
    let w = chw(out, 2, i);
    let h = chw(out, 3, i);
    if (xc > 1 || yc > 1 || w > 1 || h > 1) {
      xc /= INPUT;
      yc /= INPUT;
      w /= INPUT;
      h /= INPUT;
    }
    dets.push({ x: xc - w / 2, y: yc - h / 2, w, h, score, cls });
  }
  dets.sort((a, b) => b.score - a.score);
  const sup = new Array(dets.length).fill(false);
  const kept: Det[] = [];
  for (let i = 0; i < dets.length; i++) {
    if (sup[i]) continue;
    const a = dets[i];
    kept.push(a);
    for (let j = i + 1; j < dets.length; j++) {
      if (sup[j] || dets[j].cls !== a.cls) continue;
      const b = dets[j];
      const x1 = Math.max(a.x, b.x);
      const y1 = Math.max(a.y, b.y);
      const x2 = Math.min(a.x + a.w, b.x + b.w);
      const y2 = Math.min(a.y + a.h, b.y + b.h);
      const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
      const union = a.w * a.h + b.w * b.h - inter;
      if (union > 0 && inter / union > IOU) sup[j] = true;
    }
  }
  return kept;
}

type Stats = {
  i: number;
  total: number;
  lastInfer: number;
  avgInfer: number;
  minInfer: number;
  maxInfer: number;
  lastLoad: number;
  lastPre: number;
  done: boolean;
  err?: string;
};

// Lightweight stats for pure playback mode (no inference).
type PlayInfo = {
  i: number;
  total: number;
  elapsedMs: number;
  fps: number;
  done: boolean;
  err?: string;
};

export function VideoBenchmark() {
  // Load only the selected model; the hook reloads when the source changes.
  // Default to FP16 @ 416 — runs on the emulator CPU (int8 is for device NPUs).
  const [precision, setPrecision] = React.useState<Precision>('float16');
  const [resolution, setResolution] = React.useState<Resolution>(416);
  const active = useTensorflowModel(MODELS[precision][resolution], []);
  const model = active.state === 'loaded' ? active.model : undefined;

  const [clip, setClip] = React.useState<Clip | null>(null);
  const [mode, setMode] = React.useState<'benchmark' | 'play' | 'count' | 'export'>('benchmark');
  const [imgUri, setImgUri] = React.useState<string | null>(null);
  const [dets, setDets] = React.useState<Det[]>([]);
  const [stats, setStats] = React.useState<Stats | null>(null);
  const [playInfo, setPlayInfo] = React.useState<PlayInfo | null>(null);
  const [shotState, setShotState] = React.useState<ShotState | null>(null);
  const [exportInfo, setExportInfo] = React.useState<
    {
      i: number; total: number; shots: number; done: boolean;
      elapsedMs: number; fps: number; avgInferMs: number;
      path?: string; err?: string;
    } | null
  >(null);
  const [channelMode, setChannelMode] = React.useState<ChannelMode>('auto');
  const [frameStep, setFrameStep] = React.useState<Step>(1);
  const runningRef = React.useRef(false);

  // ── Playback (▶) — show the bundled frames as a video, no model needed ──
  // RN's <Image> clears and re-decodes on every uri change, so swapping a single
  // <Image> at 30 fps just shows the black background between decodes. Instead we
  // double-buffer two stacked layers: load the next frame into the hidden layer
  // and only reveal it once its onLoad fires (decode done). Playback is therefore
  // load-paced — capped at 30 fps but never faster than the emulator can decode —
  // and the reported FPS is the real achievable display rate.
  const [playA, setPlayA] = React.useState<string | null>(null);
  const [playB, setPlayB] = React.useState<string | null>(null);
  const [playVis, setPlayVis] = React.useState<'a' | 'b'>('a');
  const playRef = React.useRef<{
    clip: Clip; count: number; stride: number; startWall: number;
    shown: number; i: number; pf: number; vis: 'a' | 'b'; loading: 'a' | 'b';
  } | null>(null);

  // Decode upcoming frames in the background (Fresco's thread pool) so they're in
  // the bitmap cache by the time we display them — pipelines decode against
  // display instead of serializing it. LOOKAHEAD is small to bound memory.
  const PLAY_LOOKAHEAD = 8;
  const pumpPrefetch = React.useCallback((st: NonNullable<typeof playRef.current>) => {
    const limit = Math.min(st.count, st.i + PLAY_LOOKAHEAD * st.stride);
    while (st.pf < limit) {
      Image.prefetch('file://' + framePath(st.clip, st.pf)).catch(() => {});
      st.pf += st.stride;
    }
  }, []);

  // Kick off the load of the next frame into the currently-hidden layer.
  const requestNextFrame = React.useCallback(() => {
    const st = playRef.current;
    if (!st || !runningRef.current || st.i >= st.count) {
      runningRef.current = false;
      setPlayInfo(s => (s ? { ...s, done: true } : s));
      return;
    }
    pumpPrefetch(st);
    const uri = 'file://' + framePath(st.clip, st.i);
    st.loading = st.vis === 'a' ? 'b' : 'a';
    if (st.loading === 'b') setPlayB(uri);
    else setPlayA(uri);
  }, [pumpPrefetch]);

  // Fired when a layer finishes decoding. Promote it to visible (so the previous
  // frame stays painted until now — no black gap), update stats, then pace the
  // next request to the 30 fps clock (or immediately if we're already behind).
  const onLayerLoaded = React.useCallback(
    (layer: 'a' | 'b') => {
      const st = playRef.current;
      if (!st || !runningRef.current || layer !== st.loading) return; // ignore stale loads
      st.vis = layer;
      setPlayVis(layer);
      st.shown += 1;
      const elapsedMs = performance.now() - st.startWall;
      setPlayInfo({
        i: st.i + 1,
        total: st.count,
        elapsedMs,
        fps: elapsedMs > 0 ? (st.shown * 1000) / elapsedMs : 0,
        done: false,
      });
      st.i += st.stride;
      const frameMs = 1000 / SRC_FPS; // 30 fps → 33.3 ms target per source frame
      const target = st.startWall + st.shown * frameMs * st.stride;
      const wait = target - performance.now();
      setTimeout(requestNextFrame, wait > 1 ? wait : 0);
    },
    [requestNextFrame],
  );

  const playClip = React.useCallback(
    async (c: Clip) => {
      if (runningRef.current) return;
      runningRef.current = true;
      setMode('play');
      setClip(c);
      setDets([]);
      setStats(null);
      setPlayInfo(null);
      setPlayA(null);
      setPlayB(null);
      setPlayVis('a');

      try {
        await ensureClipFrames(c);
      } catch (e) {
        setPlayInfo({ i: 0, total: c.count, elapsedMs: 0, fps: 0, done: true, err: String(e) });
        runningRef.current = false;
        return;
      }
      if (!runningRef.current) return; // user backed out during copy

      playRef.current = {
        clip: c, count: c.count, stride: frameStep, startWall: performance.now(),
        shown: 0, i: 0, pf: 0, vis: 'a', loading: 'b',
      };
      requestNextFrame();
    },
    [frameStep, requestNextFrame],
  );

  const runClip = React.useCallback(
    async (c: Clip) => {
      if (model == null || runningRef.current) return;
      setMode('benchmark');
      // Match INPUT/NUM/buffer to the selected model (640/416/320) before decoding.
      syncModelShape(model);
      console.log('▶ runClip', c.name, 'count', c.count, 'INPUT', INPUT, 'NUM', NUM);
      runningRef.current = true;

      // Copy bundled frames → writable Documents dir on first run (no-op after).
      try {
        await ensureClipFrames(c);
      } catch (e) {
        console.log('ensureClipFrames error:', String(e));
        setClip(c);
        setStats({
          i: 0,
          total: c.count,
          lastInfer: 0,
          avgInfer: 0,
          minInfer: 0,
          maxInfer: 0,
          lastLoad: 0,
          lastPre: 0,
          done: true,
          err: 'Failed to copy bundled frames: ' + String(e),
        });
        runningRef.current = false;
        return;
      }

      // Apply channel mode: force RGB/BGR or reset for auto-detection.
      if (channelMode === 'rgb') {
        SWAP_RB = true;
      } else if (channelMode === 'bgr') {
        SWAP_RB = false;
      } else {
        SWAP_RB = false; // auto will recalibrate below
      }

      setClip(c);
      setDets([]);
      setStats(null);
      const infers: number[] = [];

      // Accumulate A/B scores across the first CALIBRATION_FRAMES frames so the
      // channel-order decision is based on a majority vote, not a single frame.
      const CALIBRATION_FRAMES = 3;
      let sumAsIs = 0;
      let sumSwapped = 0;
      let processed = 0; // count of frames actually run (stride-independent)

      for (let i = 0; i < c.count; i += frameStep) {
        if (!runningRef.current) break;
        const path = framePath(c, i);
        try {
          if (processed === 0) console.log('first frame path:', path);
          const { input, loadMs, preMs, fmt, rawLen, rw, rh } = await frameToInput(path);

          // ── Calibration phase (first 3 processed frames, only in AUTO mode) ──
          if (channelMode === 'auto' && processed < CALIBRATION_FRAMES) {
            if (processed === 0) {
              console.log(`RAW: ${rw}x${rh} bytes=${rawLen} expected=${INPUT * INPUT * 4} fmt=${fmt}`);
            }
            const swap = new Float32Array(input.length);
            for (let k = 0; k < input.length; k += 3) {
              swap[k]     = input[k + 2];
              swap[k + 1] = input[k + 1];
              swap[k + 2] = input[k];
            }
            const scoreAsIs    = maxScoreOf(new Float32Array(model.runSync([input.buffer])[0]));
            const scoreSwapped = maxScoreOf(new Float32Array(model.runSync([swap.buffer])[0]));
            sumAsIs    += scoreAsIs;
            sumSwapped += scoreSwapped;
            console.log(`CALIBRATION frame ${i}: as-is=${scoreAsIs.toFixed(3)} swapped=${scoreSwapped.toFixed(3)}`);

            if (processed === CALIBRATION_FRAMES - 1) {
              SWAP_RB = sumSwapped > sumAsIs;
              console.log(
                `CHANNEL DECISION: sumAsIs=${sumAsIs.toFixed(3)} sumSwapped=${sumSwapped.toFixed(3)} ` +
                `→ SWAP_RB=${SWAP_RB} (using ${SWAP_RB ? 'RGB' : 'BGR'} order)`,
              );
            }
          }

          // ── Normal inference with the decided channel order ──
          const t0 = performance.now();
          const out = new Float32Array(model.runSync([input.buffer])[0]);
          const infer = performance.now() - t0;
          const maxScore = maxScoreOf(out);
          const kept = decode(out);
          infers.push(infer);

          if (processed < 3 || processed % 25 === 0) {
            console.log(
              `frame ${i}: sampleRGB=${input[0].toFixed(2)},${input[1].toFixed(2)},${input[2].toFixed(2)} ` +
                `maxScore=${maxScore.toFixed(3)} kept=${kept.length} infer=${infer.toFixed(0)}`,
            );
          }

          const sum = infers.reduce((a, b) => a + b, 0);
          setImgUri(path);
          setDets(kept);
          setStats({
            i: i + 1,
            total: c.count,
            lastInfer: infer,
            avgInfer: sum / infers.length,
            minInfer: Math.min(...infers),
            maxInfer: Math.max(...infers),
            lastLoad: loadMs,
            lastPre: preMs,
            done: false,
          });
        } catch (e) {
          console.log('frame', i, 'error:', String(e));
          setStats(s => ({
            i: i + 1,
            total: c.count,
            lastInfer: 0,
            avgInfer: s?.avgInfer ?? 0,
            minInfer: s?.minInfer ?? 0,
            maxInfer: s?.maxInfer ?? 0,
            lastLoad: 0,
            lastPre: 0,
            done: false,
            err: String(e),
          }));
        }
        processed++;
        await new Promise(r => setTimeout(r, 0)); // yield so React can paint
      }

      runningRef.current = false;
      setStats(s => (s ? { ...s, done: true } : s));
    },
    [model, channelMode, frameStep],
  );

  // Run the detector over the frames and feed the shot-tracking heuristics to
  // count attempts + geometric make/miss. Inference-paced (not 30 fps): on the
  // emulator each frame is decode+infer bound, so this advances at ~10 fps. The
  // point is to validate the heuristics, not real-time speed.
  const countShots = React.useCallback(
    async (c: Clip) => {
      if (model == null || runningRef.current) return;
      setMode('count');
      syncModelShape(model);
      runningRef.current = true;

      try {
        await ensureClipFrames(c);
      } catch (e) {
        console.log('countShots ensureClipFrames error:', String(e));
        setClip(c);
        runningRef.current = false;
        return;
      }
      if (!runningRef.current) return;

      setClip(c);
      setDets([]);
      setStats(null);
      setPlayInfo(null);
      setShotState(null);

      // Decide channel order: force per mode, or one-shot calibrate in auto.
      if (channelMode === 'rgb') SWAP_RB = true;
      else if (channelMode === 'bgr') SWAP_RB = false;
      else {
        SWAP_RB = false;
        const { input } = await frameToInput(framePath(c, 0));
        const swap = new Float32Array(input.length);
        for (let k = 0; k < input.length; k += 3) {
          swap[k] = input[k + 2];
          swap[k + 1] = input[k + 1];
          swap[k + 2] = input[k];
        }
        const asIs = maxScoreOf(new Float32Array(model.runSync([input.buffer])[0]));
        const swapped = maxScoreOf(new Float32Array(model.runSync([swap.buffer])[0]));
        SWAP_RB = swapped > asIs;
        console.log(`countShots channel: asIs=${asIs.toFixed(3)} swapped=${swapped.toFixed(3)} → SWAP_RB=${SWAP_RB}`);
      }

      // Convert a normalized detection (0..1) into a pixel-space Detection.
      const toPx = (d: Det): Detection => {
        const x1 = d.x * FRAME, y1 = d.y * FRAME;
        const x2 = (d.x + d.w) * FRAME, y2 = (d.y + d.h) * FRAME;
        return {
          bbox: [Math.round(x1), Math.round(y1), Math.round(x2), Math.round(y2)],
          center: [Math.round((x1 + x2) / 2), Math.round((y1 + y2) / 2)],
          conf: d.score,
        };
      };

      const engine = new ShotEngine(FRAME, FRAME, SRC_FPS);
      const logLines: string[] = [SHOTLOG_HEADER];
      for (let i = 0; i < c.count; i += frameStep) {
        if (!runningRef.current) break;
        const path = framePath(c, i);
        try {
          const { input } = await frameToInput(path);
          const out = new Float32Array(model.runSync([input.buffer])[0]);
          const kept = decode(out);
          const balls = kept.filter(d => d.cls === 0).map(toPx);
          const rims = kept.filter(d => d.cls === 1).map(toPx);
          const st = engine.process(balls, rims, i);
          logLines.push(fmtShotLog(i, balls.length, rims.length, st));
          setImgUri(path);
          setDets(kept);
          setShotState(st);
        } catch (e) {
          console.log('countShots frame', i, 'error:', String(e));
        }
        await new Promise(r => setTimeout(r, 0)); // yield so React can paint
      }

      runningRef.current = false;
      setShotState(s => (s ? { ...s, done: true } : s));

      // Write the per-frame log so it can be pulled and diffed against the Python
      // mirror (phase-2/run_tflite.py --log). Also dumped to the Metro console
      // between markers in case pulling the file is inconvenient.
      try {
        const logPath = `${RNFS.DocumentDirectoryPath}/shotlog_${PREC_LABELS[precision]}_${resolution}_step${frameStep}.txt`;
        await RNFS.writeFile(logPath, logLines.join('\n'), 'utf8');
        console.log(`SHOTLOG written: ${logPath} (${logLines.length - 1} frames)`);
        console.log('===SHOTLOG BEGIN===\n' + logLines.join('\n') + '\n===SHOTLOG END===');
      } catch (e) {
        console.log('SHOTLOG write error:', String(e));
      }
    },
    [model, channelMode, frameStep],
  );

  // Headless run: detector + shot tracker over every frame with NO per-frame UI
  // (no image/box rendering), just to produce the per-frame log file for diffing
  // against the Python mirror. Writes to an adb-pullable location.
  const exportLog = React.useCallback(
    async (c: Clip) => {
      if (model == null || runningRef.current) return;
      setMode('export');
      syncModelShape(model);
      runningRef.current = true;
      setClip(c);
      setDets([]);
      setShotState(null);
      const total = Math.ceil(c.count / frameStep);
      setExportInfo({ i: 0, total, shots: 0, done: false, elapsedMs: 0, fps: 0, avgInferMs: 0 });

      try {
        await ensureClipFrames(c);
      } catch (e) {
        setExportInfo({ i: 0, total, shots: 0, done: true, elapsedMs: 0, fps: 0, avgInferMs: 0, err: 'frames: ' + String(e) });
        runningRef.current = false;
        return;
      }
      if (!runningRef.current) return;

      // Channel order: force per mode, or one-shot calibrate in auto.
      if (channelMode === 'rgb') SWAP_RB = true;
      else if (channelMode === 'bgr') SWAP_RB = false;
      else {
        SWAP_RB = false;
        const { input } = await frameToInput(framePath(c, 0));
        const swap = new Float32Array(input.length);
        for (let k = 0; k < input.length; k += 3) {
          swap[k] = input[k + 2];
          swap[k + 1] = input[k + 1];
          swap[k + 2] = input[k];
        }
        const asIs = maxScoreOf(new Float32Array(model.runSync([input.buffer])[0]));
        const swapped = maxScoreOf(new Float32Array(model.runSync([swap.buffer])[0]));
        SWAP_RB = swapped > asIs;
      }

      const toPx = (d: Det): Detection => {
        const x1 = d.x * FRAME, y1 = d.y * FRAME;
        const x2 = (d.x + d.w) * FRAME, y2 = (d.y + d.h) * FRAME;
        return {
          bbox: [Math.round(x1), Math.round(y1), Math.round(x2), Math.round(y2)],
          center: [Math.round((x1 + x2) / 2), Math.round((y1 + y2) / 2)],
          conf: d.score,
        };
      };

      const engine = new ShotEngine(FRAME, FRAME, SRC_FPS);
      const logLines: string[] = [SHOTLOG_HEADER];
      let processed = 0;
      let inferSum = 0; // total ms spent in model.runSync (inference only)
      let lastSt: ShotState | null = null;
      const wallStart = performance.now(); // wall clock for the whole task
      for (let i = 0; i < c.count; i += frameStep) {
        if (!runningRef.current) break;
        try {
          const { input } = await frameToInput(framePath(c, i));
          const t0 = performance.now();
          const out = new Float32Array(model.runSync([input.buffer])[0]);
          inferSum += performance.now() - t0;
          const kept = decode(out);
          const balls = kept.filter(d => d.cls === 0).map(toPx);
          const rims = kept.filter(d => d.cls === 1).map(toPx);
          lastSt = engine.process(balls, rims, i);
          logLines.push(fmtShotLog(i, balls.length, rims.length, lastSt));
        } catch (e) {
          console.log('exportLog frame', i, 'error:', String(e));
        }
        processed++;
        // No per-frame setState/render. Update progress + yield occasionally so
        // the app stays responsive without paying the per-frame UI cost.
        if (processed % 50 === 0) {
          const shots = lastSt?.shots ?? 0;
          const elapsedMs = performance.now() - wallStart;
          setExportInfo(s =>
            s ? { ...s, i: processed, shots, elapsedMs, fps: (processed * 1000) / elapsedMs } : s,
          );
          await new Promise(r => setTimeout(r, 0));
        }
      }
      runningRef.current = false;
      const elapsedMs = performance.now() - wallStart;
      const fps = processed > 0 ? (processed * 1000) / elapsedMs : 0;
      const avgInferMs = processed > 0 ? inferSum / processed : 0;

      // Write to an adb-pullable path: Android external app dir if available
      // (/sdcard/Android/data/<pkg>/files, no run-as needed), else Documents.
      const baseDir =
        Platform.OS === 'android' && RNFS.ExternalDirectoryPath
          ? RNFS.ExternalDirectoryPath
          : RNFS.DocumentDirectoryPath;
      const logPath = `${baseDir}/shotlog_${PREC_LABELS[precision]}_${resolution}_step${frameStep}.txt`;
      console.log(
        `SHOTLOG ${processed} frames in ${(elapsedMs / 1000).toFixed(1)}s ` +
        `(${fps.toFixed(1)} fps, avg infer ${avgInferMs.toFixed(1)} ms)`,
      );
      try {
        await RNFS.writeFile(logPath, logLines.join('\n'), 'utf8');
        console.log(`SHOTLOG written: ${logPath} (${logLines.length - 1} frames)`);
        setExportInfo({
          i: processed, total, shots: lastSt?.shots ?? 0, done: true,
          elapsedMs, fps, avgInferMs, path: logPath,
        });
      } catch (e) {
        setExportInfo(s => (s ? { ...s, done: true, elapsedMs, fps, avgInferMs, err: String(e) } : s));
      }
    },
    [model, channelMode, frameStep, precision, resolution],
  );

  const back = () => {
    runningRef.current = false;
    playRef.current = null;
    setClip(null);
    setMode('benchmark');
    setStats(null);
    setPlayInfo(null);
    setShotState(null);
    setExportInfo(null);
    setPlayA(null);
    setPlayB(null);
    setDets([]);
    setImgUri(null);
  };

  if (clip == null) {
    return (
      <ScrollView contentContainerStyle={styles.menu}>
        <Text style={styles.h}>Pick a clip to benchmark</Text>
        <Text style={styles.sub}>
          {model == null
            ? `Loading ${PREC_LABELS[precision]} · ${resolution}²…`
            : `Model ready · ${PREC_LABELS[precision]} · ${resolution}²`}
        </Text>

        {/* Precision selector */}
        <Text style={styles.sectionLabel}>Precision</Text>
        <View style={styles.precRow}>
          {PRECISIONS.map(p => (
            <Pressable
              key={p}
              style={[styles.precBtn, precision === p && styles.precBtnActive]}
              onPress={() => setPrecision(p)}>
              <Text style={[styles.precText, precision === p && styles.precTextActive]}>
                {PREC_LABELS[p]}
              </Text>
              <Text style={styles.precMeta}>{p === 'int8' ? 'device NPU' : 'CPU/sim'}</Text>
            </Pressable>
          ))}
        </View>

        {/* Resolution selector */}
        <Text style={styles.sectionLabel}>Input resolution</Text>
        <View style={styles.precRow}>
          {RESOLUTIONS.map(r => (
            <Pressable
              key={r}
              style={[styles.precBtn, resolution === r && styles.precBtnActive]}
              onPress={() => setResolution(r)}>
              <Text style={[styles.precText, resolution === r && styles.precTextActive]}>
                {r}²
              </Text>
              <Text style={styles.precMeta}>{r === 640 ? 'baseline' : r === 416 ? '~2× faster' : '~3–4× faster'}</Text>
            </Pressable>
          ))}
        </View>

        {/* Frame sampling (stride) selector */}
        <Text style={styles.sectionLabel}>Frame sampling ({SRC_FPS} fps source)</Text>
        <View style={styles.precRow}>
          {STEPS.map(s => (
            <Pressable
              key={s}
              style={[styles.precBtn, frameStep === s && styles.precBtnActive]}
              onPress={() => setFrameStep(s)}>
              <Text style={[styles.precText, frameStep === s && styles.precTextActive]}>
                {s === 1 ? 'Every' : `1 / ${s}`}
              </Text>
              <Text style={styles.precMeta}>
                {Math.round(SRC_FPS / s)} fps · {Math.ceil(CLIPS[0].count / s)} frames
              </Text>
            </Pressable>
          ))}
        </View>

        {/* Channel order selector */}
        <Text style={styles.sectionLabel}>Color channel order</Text>
        <View style={styles.precRow}>
          {(['auto', 'rgb', 'bgr'] as ChannelMode[]).map(mode => (
            <Pressable
              key={mode}
              style={[styles.precBtn, channelMode === mode && styles.chanBtnActive]}
              onPress={() => setChannelMode(mode)}>
              <Text style={[styles.precText, channelMode === mode && styles.chanTextActive]}>
                {mode.toUpperCase()}
              </Text>
              <Text style={styles.precMeta}>
                {mode === 'auto' ? 'detect' : mode === 'rgb' ? 'force' : 'force'}
              </Text>
            </Pressable>
          ))}
        </View>

        {CLIPS.map(c => (
          <View key={c.name} style={styles.clipRow}>
            <Pressable
              style={[styles.clipBtn, styles.clipBtnGrow, model == null && styles.disabled]}
              disabled={model == null}
              onPress={() => runClip(c)}>
              <Text style={styles.clipLabel}>{c.label}</Text>
              <Text style={styles.clipMeta}>{c.count} frames · tap to benchmark</Text>
            </Pressable>
            {/* Pure playback — no model needed, enabled even while it loads. */}
            <Pressable style={styles.playBtn} onPress={() => playClip(c)}>
              <Text style={styles.playGlyph}>▶</Text>
              <Text style={styles.playBtnMeta}>{Math.round(SRC_FPS / frameStep)} fps</Text>
            </Pressable>
            {/* Run detector + shot heuristics → count shots. Needs the model. */}
            <Pressable
              style={[styles.countBtn, model == null && styles.disabled]}
              disabled={model == null}
              onPress={() => countShots(c)}>
              <Text style={styles.countGlyph}>🏀</Text>
              <Text style={styles.playBtnMeta}>count</Text>
            </Pressable>
            {/* Headless: inference + tracking with NO UI, export per-frame log. */}
            <Pressable
              style={[styles.exportBtn, model == null && styles.disabled]}
              disabled={model == null}
              onPress={() => exportLog(c)}>
              <Text style={styles.countGlyph}>📝</Text>
              <Text style={styles.playBtnMeta}>log</Text>
            </Pressable>
          </View>
        ))}
      </ScrollView>
    );
  }

  return (
    <View style={styles.root}>
      <View style={[styles.preview, { width: PV, height: PV }]}>
        {mode === 'play' ? (
          <>
            {playA != null && (
              <Image
                source={{ uri: playA }}
                style={[StyleSheet.absoluteFill, { opacity: playVis === 'a' ? 1 : 0 }]}
                resizeMode="cover"
                fadeDuration={0}
                onLoad={() => onLayerLoaded('a')}
              />
            )}
            {playB != null && (
              <Image
                source={{ uri: playB }}
                style={[StyleSheet.absoluteFill, { opacity: playVis === 'b' ? 1 : 0 }]}
                resizeMode="cover"
                fadeDuration={0}
                onLoad={() => onLayerLoaded('b')}
              />
            )}
          </>
        ) : (
          imgUri != null && (
            <Image
              source={{ uri: 'file://' + imgUri }}
              style={StyleSheet.absoluteFill}
              resizeMode="cover"
            />
          )
        )}
        {mode !== 'play' && dets.map((d, i) => (
          <View
            key={i}
            style={[
              styles.box,
              {
                left: d.x * PV,
                top: d.y * PV,
                width: d.w * PV,
                height: d.h * PV,
                borderColor: d.cls === 0 ? '#ff0' : '#0ff',
              },
            ]}
          />
        ))}
      </View>

      <View style={styles.panel}>
        {mode === 'export' ? (
          <>
            <Text style={styles.clipTitle}>
              {clip.label} · 📝 export log · {PREC_LABELS[precision]} · {resolution}² ·{' '}
              {Math.round(SRC_FPS / frameStep)} fps
            </Text>
            {exportInfo?.err && <Text style={styles.err}>{exportInfo.err}</Text>}
            {exportInfo && !exportInfo.err && (
              <>
                <Text style={styles.statBig}>
                  {exportInfo.done ? `${exportInfo.shots} shots · DONE` : 'running…'}
                </Text>
                <Text style={styles.stat}>
                  {exportInfo.i}/{exportInfo.total} frames ·{' '}
                  {(exportInfo.elapsedMs / 1000).toFixed(1)} s
                  {exportInfo.fps > 0 ? ` · ${exportInfo.fps.toFixed(1)} fps` : ''}
                </Text>
                {exportInfo.done && (
                  <Text style={styles.statDim}>
                    avg inference {exportInfo.avgInferMs.toFixed(1)} ms/frame (no UI render)
                  </Text>
                )}
                {exportInfo.done && exportInfo.path && (
                  <Text style={styles.statDim} selectable>
                    log: {exportInfo.path}
                  </Text>
                )}
                {!exportInfo.done && (
                  <Text style={styles.statDim}>headless inference + tracking…</Text>
                )}
              </>
            )}
            <Pressable style={styles.backBtn} onPress={back}>
              <Text style={styles.btnText}>← Back to menu</Text>
            </Pressable>
          </>
        ) : mode === 'count' ? (
          <>
            <Text style={styles.clipTitle}>
              {clip.label} · 🏀 shot count · {PREC_LABELS[precision]} · {resolution}²
            </Text>
            {shotState && (
              <>
                <Text style={styles.statBig}>
                  {shotState.shots} shots
                </Text>
                <Text style={styles.stat}>
                  frame {shotState.frameIdx + 1}/{clip.count}
                  {shotState.shotActive ? ' · 🎯 SHOT ACTIVE' : ''}
                  {shotState.done ? ' · DONE' : ''}
                </Text>
                <Text style={styles.statDim}>
                  best ball #{shotState.bestBallId ?? '–'} · target rim #{shotState.targetRimId ?? '–'}
                </Text>
                <Text style={styles.statDim}>count only — make/miss not tracked</Text>
              </>
            )}
            <Pressable style={styles.backBtn} onPress={back}>
              <Text style={styles.btnText}>← Back to menu</Text>
            </Pressable>
          </>
        ) : mode === 'play' ? (
          <>
            <Text style={styles.clipTitle}>
              {clip.label} · ▶ playback · {Math.round(SRC_FPS / frameStep)} fps target
            </Text>
            {playInfo?.err && <Text style={styles.err}>{playInfo.err}</Text>}
            {playInfo && !playInfo.err && (
              <>
                <Text style={styles.statBig}>
                  {playInfo.fps.toFixed(1)} FPS · {(playInfo.elapsedMs / 1000).toFixed(1)} s
                </Text>
                <Text style={styles.stat}>
                  frame {playInfo.i}/{playInfo.total} {playInfo.done ? '· DONE' : ''}
                </Text>
                <Text style={styles.statDim}>
                  Δt {(1000 / SRC_FPS * frameStep).toFixed(1)} ms/frame target ·{' '}
                  {playInfo.done ? 'finished' : 'playing'}
                </Text>
              </>
            )}
            <Pressable style={styles.backBtn} onPress={back}>
              <Text style={styles.btnText}>← Back to menu</Text>
            </Pressable>
          </>
        ) : (
          <>
        <Text style={styles.clipTitle}>
          {clip.label} · {PREC_LABELS[precision]} · {resolution}²
          {frameStep > 1 ? ` · ${Math.round(SRC_FPS / frameStep)} fps` : ''}
        </Text>
        {stats?.err && <Text style={styles.err}>{stats.err}</Text>}
        {stats && !stats.err && (
          <>
            <Text style={styles.statBig}>
              {stats.avgInfer.toFixed(0)} ms/frame · {(1000 / stats.avgInfer).toFixed(1)} FPS
            </Text>
            <Text style={styles.stat}>
              frame {stats.i}/{stats.total} · {dets.length} det {stats.done ? '· DONE' : ''}
            </Text>
            <Text style={styles.statDim}>
              infer last {stats.lastInfer.toFixed(0)} · min {stats.minInfer.toFixed(0)} · max{' '}
              {stats.maxInfer.toFixed(0)} ms
            </Text>
            <Text style={styles.statDim}>
              load {stats.lastLoad.toFixed(0)} ms · preprocess {stats.lastPre.toFixed(0)} ms
              (not in FPS)
            </Text>
          </>
        )}
        <Pressable style={styles.backBtn} onPress={back}>
          <Text style={styles.btnText}>← Back to menu</Text>
        </Pressable>
          </>
        )}
      </View>
    </View>
  );
}

const styles = StyleSheet.create({
  menu: { backgroundColor: '#000', padding: 20, paddingTop: 60, minHeight: '100%' },
  h: { color: '#fff', fontSize: 20, fontWeight: '800' },
  sub: { color: '#9f9', fontSize: 13, marginTop: 4, marginBottom: 20 },
  sectionLabel: { color: '#6b7280', fontSize: 12, fontWeight: '700', marginBottom: 8, letterSpacing: 1 },
  precRow: { flexDirection: 'row', flexWrap: 'wrap', gap: 10, marginBottom: 20 },
  precBtn: {
    flexGrow: 1, flexBasis: '30%', backgroundColor: '#1f2937', borderRadius: 12,
    paddingVertical: 14, paddingHorizontal: 8,
    alignItems: 'center', borderWidth: 2, borderColor: 'transparent',
  },
  precBtnActive: { borderColor: '#fbbf24', backgroundColor: '#2a2a1a' },
  chanBtnActive: { borderColor: '#34d399', backgroundColor: '#0d2a1f' },
  precText: { color: '#9ca3af', fontSize: 18, fontWeight: '800' },
  precTextActive: { color: '#fbbf24' },
  chanTextActive: { color: '#34d399' },
  precMeta: { color: '#6b7280', fontSize: 11, marginTop: 4 },
  clipRow: { flexDirection: 'row', gap: 10, marginBottom: 12 },
  clipBtn: { backgroundColor: '#1f2937', borderRadius: 12, padding: 18 },
  clipBtnGrow: { flex: 1 },
  playBtn: {
    backgroundColor: '#0d2a1f', borderRadius: 12, paddingHorizontal: 20,
    alignItems: 'center', justifyContent: 'center', borderWidth: 2, borderColor: '#34d399',
  },
  playGlyph: { color: '#34d399', fontSize: 22, fontWeight: '800' },
  countBtn: {
    backgroundColor: '#2a1a2a', borderRadius: 12, paddingHorizontal: 18,
    alignItems: 'center', justifyContent: 'center', borderWidth: 2, borderColor: '#c084fc',
  },
  exportBtn: {
    backgroundColor: '#1a2433', borderRadius: 12, paddingHorizontal: 16,
    alignItems: 'center', justifyContent: 'center', borderWidth: 2, borderColor: '#60a5fa',
  },
  countGlyph: { fontSize: 20 },
  playBtnMeta: { color: '#6b7280', fontSize: 11, marginTop: 2 },
  disabled: { opacity: 0.4 },
  clipLabel: { color: '#fff', fontSize: 16, fontWeight: '700' },
  clipMeta: { color: '#9ca3af', fontSize: 13, marginTop: 4 },
  root: { flex: 1, backgroundColor: '#000' },
  preview: { backgroundColor: '#111' },
  box: { position: 'absolute', borderWidth: 3 },
  panel: { flex: 1, padding: 18 },
  clipTitle: { color: '#fff', fontSize: 16, fontWeight: '700', marginBottom: 8 },
  statBig: { color: '#fbbf24', fontSize: 24, fontWeight: '800', marginBottom: 6 },
  stat: { color: '#fff', fontSize: 15, marginBottom: 4 },
  statDim: { color: '#9ca3af', fontSize: 13, marginBottom: 2 },
  err: { color: '#f87171', fontSize: 13, marginBottom: 8 },
  backBtn: {
    marginTop: 18,
    backgroundColor: '#374151',
    paddingVertical: 12,
    borderRadius: 10,
    alignItems: 'center',
  },
  btnText: { color: '#fff', fontSize: 15, fontWeight: '700' },
});
