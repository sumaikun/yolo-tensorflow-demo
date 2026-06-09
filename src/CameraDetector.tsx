import React from 'react';
import { StyleSheet, View, Text } from 'react-native';
import {
  Camera,
  useCameraDevice,
  useCameraPermission,
  useFrameProcessor,
} from 'react-native-vision-camera';
import { useTensorflowModel } from 'react-native-fast-tflite';
import { useResizePlugin } from 'vision-camera-resize-plugin';
import { NitroModules } from 'react-native-nitro-modules';

// ── Model constants (ball_detector: 2-class ball+rim YOLO @ 640) ──
const INPUT = 640; // model input size
const NUM = 8400; // YOLO predictions for a 640 input
const NUM_CLASSES = 2; // 0 = ball, 1 = rim/hoop
const CONF = 0.3; // confidence threshold (matches the notebook/native)
const IOU = 0.45; // NMS IoU threshold

type Det = { x: number; y: number; w: number; h: number; score: number; cls: number };

/**
 * STEP 1 — inference validation only. Runs the detector on the live camera and
 * logs how many boxes it finds per frame (watch `npx react-native log-android`).
 *
 * No on-screen boxes yet: VisionCamera v4's Skia frame processor relies on
 * react-native-skia's <Canvas onLayout>, which is unsupported on the new
 * architecture. Drawing moves to an RN overlay in Step 2. This step just proves
 * the Nitro TFLite model runs correctly inside the worklet.
 */
export function CameraDetector() {
  const device = useCameraDevice('back');
  const { hasPermission, requestPermission } = useCameraPermission();
  const { resize } = useResizePlugin();

  const objectModel = useTensorflowModel(
    require('../assets/models/ball_detector_float32.tflite'),
    [],
  );
  const model = objectModel.state === 'loaded' ? objectModel.model : undefined;

  // TfliteModel is a Nitro HybridObject (jsi::NativeState). VisionCamera v4's
  // worklet runtime can't access NativeState directly, so box it here and
  // unbox() inside the worklet. (Unnecessary in VisionCamera v5.)
  const boxedModel = React.useMemo(
    () => (model != null ? NitroModules.box(model) : undefined),
    [model],
  );

  React.useEffect(() => {
    if (!hasPermission) requestPermission();
  }, [hasPermission, requestPermission]);

  // One-time: log the model's REAL input/output tensor shapes. This tells us
  // whether the [1, 4+NUM_CLASSES, NUM] decode assumption is correct.
  React.useEffect(() => {
    if (model != null) {
      console.log('MODEL inputs :', JSON.stringify(model.inputs));
      console.log('MODEL outputs:', JSON.stringify(model.outputs));
    }
  }, [model]);

  const frameProcessor = useFrameProcessor(
    frame => {
      'worklet';
      if (boxedModel == null) return;
      const tflite = boxedModel.unbox();

      // 1) Resize to model input + RGB. Values come back 0..255 as float32.
      const resized = resize(frame, {
        scale: { width: INPUT, height: INPUT },
        pixelFormat: 'rgb',
        dataType: 'float32',
      });

      // 2) Normalize to 0..1 (Ultralytics models expect normalized input).
      const input = new Float32Array(resized.length);
      for (let i = 0; i < resized.length; i++) {
        input[i] = resized[i] / 255;
      }

      // 3) Inference. runSync takes ArrayBuffer[] and returns ArrayBuffer[].
      //    `input` is freshly allocated, so input.buffer is the exact buffer.
      const outputs = tflite.runSync([input.buffer]);
      const out = new Float32Array(outputs[0]);

      const fw = frame.width;
      const fh = frame.height;

      // 4) Decode predictions above the confidence threshold.
      //    Output layout is [1, 4 + NUM_CLASSES, NUM] (channel-major).
      const dets: Det[] = [];
      let maxScore = 0;
      for (let i = 0; i < NUM; i++) {
        const s0 = out[4 * NUM + i];
        const s1 = out[5 * NUM + i];
        const cls = s1 > s0 ? 1 : 0;
        const score = s1 > s0 ? s1 : s0;
        if (score > maxScore) maxScore = score;
        if (score < CONF) continue;

        let xc = out[i];
        let yc = out[NUM + i];
        let w = out[2 * NUM + i];
        let h = out[3 * NUM + i];

        // Defensive: handle exports that emit pixel coords (0..640) instead of 0..1.
        if (xc > 1 || yc > 1 || w > 1 || h > 1) {
          xc /= INPUT;
          yc /= INPUT;
          w /= INPUT;
          h /= INPUT;
        }

        dets.push({
          x: (xc - w / 2) * fw,
          y: (yc - h / 2) * fh,
          w: w * fw,
          h: h * fh,
          score,
          cls,
        });
      }

      // 5) Non-Max-Suppression (per class).
      dets.sort((a, b) => b.score - a.score);
      const suppressed: boolean[] = new Array(dets.length).fill(false);
      const kept: Det[] = [];
      for (let i = 0; i < dets.length; i++) {
        if (suppressed[i]) continue;
        const a = dets[i];
        kept.push(a);
        for (let j = i + 1; j < dets.length; j++) {
          if (suppressed[j] || dets[j].cls !== a.cls) continue;
          const b = dets[j];
          const x1 = Math.max(a.x, b.x);
          const y1 = Math.max(a.y, b.y);
          const x2 = Math.min(a.x + a.w, b.x + b.w);
          const y2 = Math.min(a.y + a.h, b.y + b.h);
          const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
          const union = a.w * a.h + b.w * b.h - inter;
          if (union > 0 && inter / union > IOU) suppressed[j] = true;
        }
      }

      // STEP 1: log instead of draw. maxScore proves inference ran (a real
      // number means the model produced output); kept>0 means it detected.
      console.log(
        `infer — in=${resized.length} sample=${input[0].toFixed(2)} ` +
          `out=${out.length} maxScore=${maxScore.toFixed(3)} kept=${kept.length}`,
      );
    },
    [boxedModel],
  );

  if (!hasPermission) return <Center text="Camera permission required" />;
  if (device == null) return <Center text="No camera device found" />;
  if (objectModel.state === 'loading') return <Center text="Loading model…" />;
  if (objectModel.state === 'error') {
    return <Center text={'Model failed: ' + String(objectModel.error)} />;
  }

  return (
    <View style={StyleSheet.absoluteFill}>
      <Camera
        style={StyleSheet.absoluteFill}
        device={device}
        isActive={true}
        frameProcessor={frameProcessor}
        pixelFormat="yuv"
      />
      <View style={styles.badge}>
        <Text style={styles.badgeText}>Step 1: detection counts → log-android</Text>
      </View>
    </View>
  );
}

function Center({ text }: { text: string }) {
  return (
    <View style={styles.center}>
      <Text style={styles.centerText}>{text}</Text>
    </View>
  );
}

const styles = StyleSheet.create({
  center: {
    flex: 1,
    backgroundColor: '#000',
    justifyContent: 'center',
    alignItems: 'center',
    padding: 24,
  },
  centerText: { color: '#fff', fontSize: 16, textAlign: 'center' },
  badge: {
    position: 'absolute',
    top: 48,
    alignSelf: 'center',
    backgroundColor: 'rgba(0,0,0,0.6)',
    paddingHorizontal: 12,
    paddingVertical: 6,
    borderRadius: 8,
  },
  badgeText: { color: '#fff', fontSize: 13, fontWeight: '700' },
});
