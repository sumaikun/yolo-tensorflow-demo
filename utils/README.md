# utils — frames de prueba y cómo correr el benchmark

Esta carpeta tiene lo necesario para correr el benchmark de detección (ball+hoop)
sobre el clip Canlan, eligiendo precisión **FP32 / FP16 / INT8** en la app.

Los frames (300 imágenes 640×640) **no están en el repo** (pesan ~15 MB) — se
descargan del Drive:

> 📥 **Frames (Drive):** `<PEGÁ_ACÁ_EL_LINK_DE_DRIVE>`
> Bajá `frames_canlan.tar.gz` (o la carpeta `canlan/` con `f0001.jpg … f0300.jpg`).

`extract_frames.py` documenta cómo se generaron (letterbox 640×640) por si querés
regenerarlos o usar otro clip:

```bash
python extract_frames.py --video <clip>.mp4 --out frames/canlan --count 300
```

---

## Qué hace la app

`src/VideoBenchmark.tsx`: un botón corre el clip frame a frame con el modelo
elegido y muestra **ms/frame + FPS** y los bounding boxes. Selector arriba:
**FP32 / FP16 / INT8** (los 3 `.tflite` ya están en `assets/models/`).

Los frames se leen con `nitro-image`, que **solo abre paths de archivo reales**
(no URLs ni assets bundleados). Por eso hay que copiarlos a una carpeta que la app
pueda leer. El path lo define `src/clips.ts` → `FRAMES_DIR`.

---

## Android (emulador) — funciona

`FRAMES_DIR` apunta al dir interno de la app. Como es build de producción (sin
root) y el scoped storage esconde `/sdcard`, el truco es pasar por
`/data/local/tmp` + `run-as` (la app es debuggable):

```bash
ADB="/ruta/al/adb"          # en WSL: el adb.exe de Windows
PKG=com.realtimehoops
CLIP=CanlanIndoorSideHoopTripod_720p30_clip120-180

tar cf frames.tar -C frames/canlan .                       # empaquetar
"$ADB" push frames.tar /data/local/tmp/                     # push binario
"$ADB" shell "run-as $PKG sh -c 'rm -rf files/frames && mkdir -p files/frames/$CLIP \
   && cd files/frames/$CLIP && tar xf /data/local/tmp/frames.tar'"
"$ADB" shell "rm -f /data/local/tmp/frames.tar"
```

> Nota: el emulador **no tiene NPU** → el INT8 cae en kernels de referencia y va
> lento (no representativo). Sirve para ver que funciona y comparar relativo.

---

## iOS (iPhone físico) — guía

> ⚠️ Para iOS necesitás **Mac + Xcode**. El simulador corre en la CPU de la Mac
> (sin ANE), así que para el número real de rendimiento usá un **iPhone físico**.

### Por qué iOS necesita un pequeño ajuste

`FRAMES_DIR` actual (`/data/data/com.realtimehoops/files/frames`) es un path de
**Android** — no existe en iOS. Además iOS no tiene un path fijo hardcodeable (el
dir de la app cambia por instalación). Hay que resolver el path en runtime.

### Opción recomendada: frames bundleados + `resolveAssetSource`

En iOS, un `require()` de imagen se resuelve a un **archivo real dentro del bundle**
de la app, y `nitro-image` sí puede leerlo. Pasos cuando estés en la Mac:

1. **Bajá los frames del Drive** y poné la carpeta `canlan/` en `assets/frames/canlan/`.
2. **Generá el manifest de requires** (Metro necesita `require()` estáticos):
   ```bash
   cd utils && python make_manifest.py        # crea src/framesManifest.ts con 300 require()
   ```
   (script abajo)
3. **Cambio mínimo en `clips.ts`/`VideoBenchmark.tsx`** para resolver el path por
   plataforma (en vez de `FRAMES_DIR`):
   ```ts
   import { Image, Platform } from 'react-native';
   import { FRAMES } from './framesManifest';   // FRAMES[i] = require('../assets/frames/canlan/f0001.jpg')

   function framePathFor(i: number): string {
     if (Platform.OS === 'android') {
       return `${FRAMES_DIR}/${clip.name}/f${String(i + 1).padStart(4, '0')}.jpg`;
     }
     // iOS: el require() del bundle resuelve a un file:// real → quitar el prefijo
     return Image.resolveAssetSource(FRAMES[i]).uri.replace('file://', '');
   }
   ```
4. **Corré en Release** (en dev/Metro el asset sería una URL http que nitro-image no
   abre): `npx react-native run-ios --configuration Release --device "<tu iPhone>"`.
5. **Firma**: con un Apple ID gratis alcanza para tu propio iPhone (Xcode →
   Signing & Capabilities → tu cuenta personal).

### Qué medir en iOS

El ANE de Apple es **nativo en float16** → en iPhone probá **FP16** (suele ser el
más rápido ahí), además de INT8. En Android real el rey es el INT8. (En CPU/emulador
el FP32 suele ganar — confirma que la cuantización necesita hardware dedicado.)

---

## `make_manifest.py` (genera los require() para iOS)

```python
# utils/make_manifest.py
import os
n = 300
lines = ["// AUTO-GENERADO por utils/make_manifest.py", "export const FRAMES = ["]
for i in range(1, n + 1):
    lines.append(f"  require('../assets/frames/canlan/f{i:04d}.jpg'),")
lines += ["];", ""]
open(os.path.join(os.path.dirname(__file__), "..", "src", "framesManifest.ts"), "w").write("\n".join(lines))
print("wrote src/framesManifest.ts with", n, "requires")
```
