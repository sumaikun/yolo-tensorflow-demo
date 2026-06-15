import { Platform } from 'react-native';
import RNFS from 'react-native-fs';

export type Clip = { name: string; label: string; count: number };

// iOS: uses the app's Documents directory (works on simulator AND physical device).
// Android: frames are pushed to the app's internal files dir via adb.
export const FRAMES_DIR = Platform.OS === 'ios'
  ? RNFS.DocumentDirectoryPath
  : '/data/data/com.realtimehoops/files/frames';

// Single clip for the int8 performance test (frames letterboxed to 640x640).
export const CLIPS: Clip[] = [
  { name: 'frames_canlan', label: 'Canlan Indoor — int8 (300f)', count: 300 },
];

// frames are named f0001.jpg .. fNNNN.jpg (1-based, 4-digit)
export const framePath = (clip: Clip, i: number) =>
  `${FRAMES_DIR}/${clip.name}/f${String(i + 1).padStart(4, '0')}.jpg`;
