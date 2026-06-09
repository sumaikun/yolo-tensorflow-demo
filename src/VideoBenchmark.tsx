import React from 'react';
import {
  StyleSheet,
  View,
  Text,
  Image,
  Pressable,
  Dimensions,
  ScrollView,
} from 'react-native';
import { useTensorflowModel } from 'react-native-fast-tflite';
import { loadImage } from 'react-native-nitro-image';
import { CLIPS, framePath, type Clip } from './clips';

// ── Model constants (ball_detector: 2-class ball+rim YOLO @ 640) ──
const INPUT = 640;
const NUM = 8400;
const NUM_CLASSES = 2;
const ATTRS = 4 + NUM_CLASSES; // [1, ATTRS, NUM] channel-major output
const CONF = 0.3;
const IOU = 0.45;

const MODELS = {
  float32: require('../assets/models/ball_detector_float32.tflite'),
  float16: require('../assets/models/ball_detector_float16.tflite'),
  int8: require('../assets/models/ball_detector_int8.tflite'),
} as const;
type Precision = keyof typeof MODELS;
const PRECISIONS = ['float32', 'float16', 'int8'] as const;

const W = Dimensions.get('window').width;
const PV = W; // frames are 640×640 → square preview

type Det = { x: number; y: number; w: number; h: number; score: number; cls: number };

// Per-pixel byte offsets for R,G,B and the stride, by raw pixel format.
const FMT: Record<string, [number, number, number, number]> = {
  RGBA: [0, 1, 2, 4], BGRA: [2, 1, 0, 4], ARGB: [1, 2, 3, 4], ABGR: [3, 2, 1, 4],
  XRGB: [1, 2, 3, 4], BGRX: [2, 1, 0, 4], XBGR: [3, 2, 1, 4], RGBX: [0, 1, 2, 4],
  RGB: [0, 1, 2, 3], BGR: [2, 1, 0, 3],
};

// nitro-image's reported pixelFormat doesn't always match the actual byte order
// (e.g. labels 'BGRA' but the bytes are RGBA). The frame-0 channel test sets this
// flag from whichever R/B order gives the higher detection score, so the rest of
// the run uses the correct order regardless of the (mis)reported format.
let SWAP_RB = false;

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

  const input = new Float32Array(INPUT * INPUT * 3);
  const rOff = SWAP_RB ? bo : ro;  // honor the channel test's verdict
  const bOff = SWAP_RB ? ro : bo;
  for (let p = 0, j = 0; j < input.length; p += stride, j += 3) {
    input[j] = data[p + rOff] / 255;
    input[j + 1] = data[p + go] / 255;
    input[j + 2] = data[p + bOff] / 255;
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
    if (score < CONF) continue;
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

export function VideoBenchmark() {
  // Load all models (hooks must run unconditionally); pick one at runtime.
  const mF32 = useTensorflowModel(MODELS.float32, []);
  const mF16 = useTensorflowModel(MODELS.float16, []);
  const mInt8 = useTensorflowModel(MODELS.int8, []);
  const loaders = { float32: mF32, float16: mF16, int8: mInt8 } as const;
  const [precision, setPrecision] = React.useState<Precision>('int8');
  const active = loaders[precision];
  const model = active.state === 'loaded' ? active.model : undefined;

  const [clip, setClip] = React.useState<Clip | null>(null);
  const [imgUri, setImgUri] = React.useState<string | null>(null);
  const [dets, setDets] = React.useState<Det[]>([]);
  const [stats, setStats] = React.useState<Stats | null>(null);
  const runningRef = React.useRef(false);

  const runClip = React.useCallback(
    async (c: Clip) => {
      if (model == null || runningRef.current) return;
      console.log('▶ runClip', c.name, 'count', c.count, 'model?', model != null);
      runningRef.current = true;
      setClip(c);
      setDets([]);
      setStats(null);
      const infers: number[] = [];

      for (let i = 0; i < c.count; i++) {
        if (!runningRef.current) break;
        const path = framePath(c, i);
        try {
          if (i === 0) console.log('first frame path:', path);
          const { input, loadMs, preMs, fmt, rawLen, rw, rh } = await frameToInput(path);

          const t0 = performance.now();
          const out = new Float32Array(model.runSync([input.buffer])[0]);
          const infer = performance.now() - t0;
          const maxScore = maxScoreOf(out);
          const kept = decode(out);
          infers.push(infer);

          if (i === 0) {
            // One-time diagnostics: buffer size (stride/padding?) + channel A/B test.
            console.log(
              `RAW: ${rw}x${rh} bytes=${rawLen} expected=${INPUT * INPUT * 4} fmt=${fmt}`,
            );
            const swap = new Float32Array(input.length);
            for (let k = 0; k < input.length; k += 3) {
              swap[k] = input[k + 2];
              swap[k + 1] = input[k + 1];
              swap[k + 2] = input[k];
            }
            const ms2 = maxScoreOf(new Float32Array(model.runSync([swap.buffer])[0]));
            console.log(`CHANNEL TEST: as-is=${maxScore.toFixed(3)} swapped=${ms2.toFixed(3)}`);
            // Lock in the better channel order for the rest of the run.
            SWAP_RB = ms2 > maxScore;
            console.log(`SWAP_RB=${SWAP_RB} → using ${SWAP_RB ? 'swapped (RGB)' : 'as-is'} order`);
          }
          if (i < 3 || i % 25 === 0) {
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
        await new Promise(r => setTimeout(r, 0)); // yield so React can paint
      }

      runningRef.current = false;
      setStats(s => (s ? { ...s, done: true } : s));
    },
    [model],
  );

  const back = () => {
    runningRef.current = false;
    setClip(null);
    setStats(null);
    setDets([]);
    setImgUri(null);
  };

  if (clip == null) {
    return (
      <ScrollView contentContainerStyle={styles.menu}>
        <Text style={styles.h}>Pick a clip to benchmark</Text>
        <Text style={styles.sub}>
          {model == null ? 'Loading model…' : `Model ready · 640×640 · ${precision.toUpperCase()}`}
        </Text>

        {/* Precision selector */}
        <View style={styles.precRow}>
          {PRECISIONS.map(p => {
            const ready = loaders[p].state === 'loaded';
            return (
              <Pressable
                key={p}
                style={[styles.precBtn, precision === p && styles.precBtnActive]}
                onPress={() => setPrecision(p)}>
                <Text style={[styles.precText, precision === p && styles.precTextActive]}>
                  {p === 'float32' ? 'FP32' : p === 'float16' ? 'FP16' : 'INT8'}
                </Text>
                <Text style={styles.precMeta}>{ready ? 'ready' : 'loading…'}</Text>
              </Pressable>
            );
          })}
        </View>

        {CLIPS.map(c => (
          <Pressable
            key={c.name}
            style={[styles.clipBtn, model == null && styles.disabled]}
            disabled={model == null}
            onPress={() => runClip(c)}>
            <Text style={styles.clipLabel}>{c.label}</Text>
            <Text style={styles.clipMeta}>{c.count} frames</Text>
          </Pressable>
        ))}
      </ScrollView>
    );
  }

  return (
    <View style={styles.root}>
      <View style={[styles.preview, { width: PV, height: PV }]}>
        {imgUri != null && (
          <Image
            source={{ uri: 'file://' + imgUri }}
            style={StyleSheet.absoluteFill}
            resizeMode="cover"
          />
        )}
        {dets.map((d, i) => (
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
        <Text style={styles.clipTitle}>{clip.label} · {precision.toUpperCase()}</Text>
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
      </View>
    </View>
  );
}

const styles = StyleSheet.create({
  menu: { backgroundColor: '#000', padding: 20, paddingTop: 60, minHeight: '100%' },
  h: { color: '#fff', fontSize: 20, fontWeight: '800' },
  sub: { color: '#9f9', fontSize: 13, marginTop: 4, marginBottom: 20 },
  precRow: { flexDirection: 'row', gap: 12, marginBottom: 20 },
  precBtn: {
    flex: 1, backgroundColor: '#1f2937', borderRadius: 12, padding: 16,
    alignItems: 'center', borderWidth: 2, borderColor: 'transparent',
  },
  precBtnActive: { borderColor: '#fbbf24', backgroundColor: '#2a2a1a' },
  precText: { color: '#9ca3af', fontSize: 18, fontWeight: '800' },
  precTextActive: { color: '#fbbf24' },
  precMeta: { color: '#6b7280', fontSize: 11, marginTop: 4 },
  clipBtn: { backgroundColor: '#1f2937', borderRadius: 12, padding: 18, marginBottom: 12 },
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
