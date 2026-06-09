// Clips live as frame folders pushed onto the device (NOT bundled), loaded via
// file://. Push them with (PowerShell):
//   adb shell rm -rf /sdcard/Android/data/com.realtimehoops/files/frames
//   adb push C:\Dev\frames /sdcard/Android/data/com.realtimehoops/files/frames
export type Clip = { name: string; label: string; count: number };

// App's INTERNAL files dir — the app reads this fine, but adb (production build,
// no root) can't write here directly and scoped storage hides /sdcard pushes from
// the app. Reliable way to get frames in on a DEBUGGABLE app, no root:
//   adb push frames.tar /data/local/tmp/
//   adb shell "run-as com.realtimehoops sh -c 'cd files && mkdir -p frames/<clip> \
//     && cd frames/<clip> && tar xf /data/local/tmp/frames.tar'"
export const FRAMES_DIR =
  '/data/data/com.realtimehoops/files/frames';

// Single clip for the int8 performance test (frames letterboxed to 640x640).
export const CLIPS: Clip[] = [
  { name: 'CanlanIndoorSideHoopTripod_720p30_clip120-180', label: 'Canlan Indoor — int8 (300f)', count: 300 },
];

// frames are named f0001.jpg .. fNNNN.jpg (1-based, 4-digit)
export const framePath = (clip: Clip, i: number) =>
  `${FRAMES_DIR}/${clip.name}/f${String(i + 1).padStart(4, '0')}.jpg`;
