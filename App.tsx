/**
 * RealtimeHoops — bounding-box test (camera + fast-tflite + Skia).
 * No trajectory / make-miss heuristics yet — just draws detector boxes.
 */
import React from 'react';
import { StatusBar } from 'react-native';
import { VideoBenchmark } from './src/VideoBenchmark';

function App() {
  return (
    <>
      <StatusBar barStyle="light-content" backgroundColor="#000" />
      <VideoBenchmark />
    </>
  );
}

export default App;
