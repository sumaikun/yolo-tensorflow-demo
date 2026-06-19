import { Platform } from 'react-native';
import RNFS from 'react-native-fs';

export type Clip = { name: string; label: string; count: number };

// Frames ship INSIDE the app bundle (Android: src/main/assets/frames/<clip>,
// iOS: a "frames" folder reference in the Xcode bundle) and are copied once to
// the app's writable Documents dir on first run, because nitro-image's
// loadFromFile() needs a real on-disk path — it can't read an android_asset URI.
export const FRAMES_DIR = `${RNFS.DocumentDirectoryPath}/frames`;

// Single clip for the int8 performance test (frames letterboxed to 640x640).
export const CLIPS: Clip[] = [
  { name: 'frames_canlan', label: 'Canlan Indoor (1800f)', count: 1800 },
];

// frames are named f0001.jpg .. fNNNN.jpg (1-based, 4-digit)
const frameName = (i: number) => `f${String(i + 1).padStart(4, '0')}.jpg`;

export const framePath = (clip: Clip, i: number) =>
  `${FRAMES_DIR}/${clip.name}/${frameName(i)}`;

// Copy the bundled frames into the writable Documents dir if they aren't there
// yet. Keyed on clip.count via a marker file: if the count changes (e.g. the clip
// was re-extracted with a different number of frames), the old cache is wiped and
// fully re-copied — otherwise stale frames with the same names (f0001…) would be
// kept and mixed with the new ones, corrupting the sequence.
export async function ensureClipFrames(clip: Clip): Promise<void> {
  const destDir = `${FRAMES_DIR}/${clip.name}`;
  const marker = `${destDir}/.ready_${clip.count}`;
  if (await RNFS.exists(marker)) return;

  // Stale or partial cache from a previous build/count → remove it entirely so
  // we never mix old frames with new ones.
  if (await RNFS.exists(destDir)) await RNFS.unlink(destDir);
  await RNFS.mkdir(destDir);

  for (let i = 0; i < clip.count; i++) {
    const dest = `${destDir}/${frameName(i)}`;
    const assetRel = `frames/${clip.name}/${frameName(i)}`;
    if (Platform.OS === 'android') {
      await RNFS.copyFileAssets(assetRel, dest);
    } else {
      await RNFS.copyFile(`${RNFS.MainBundlePath}/${assetRel}`, dest);
    }
  }
  await RNFS.writeFile(marker, String(clip.count));
}
