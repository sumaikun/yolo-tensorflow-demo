# Next Steps — Optimizaciones y cambios realizados

## Cambios realizados en esta sesión

### 1. Soporte iOS (Simulator y dispositivo físico)
- La app originalmente solo soportaba Android (rutas hardcodeadas a `/data/data/...`)
- Se agregó soporte para iOS usando `react-native-fs` para obtener la ruta de Documents dinámicamente
- Se creó `copy-frames.sh` para automatizar la copia de frames al simulador

### 2. Fix del orden de canales RGB/BGR
**Problema:** `react-native-nitro-image` reporta el `pixelFormat` incorrectamente en iOS (dice BGRA pero los bytes son RGBA), causando que el modelo YOLO reciba los canales de color en orden equivocado y no detecte objetos.

**Solución aplicada:**
- Se agregó variable `SWAP_RB` que se resetea al inicio de cada run (antes persistía entre runs)
- Se cambió el A/B test de 1 frame a 3 frames (calibración por mayoría)
- Se agregó selector manual en la UI: `AUTO / RGB / BGR` para forzar el orden si el auto-detect falla

### 3. Confidence por clase
**Problema:** El modelo usaba un solo threshold de confianza (0.3) para todas las clases.

**Solución aplicada:**
```ts
const CONF_BALL = 0.3  // clase 0 - balón (más fácil de detectar)
const CONF_RIM  = 0.5  // clase 1 - aro (más difícil, requiere mayor certeza)
```

### 4. Core ML Delegate activado
**Problema:** El modelo corría en CPU (~68ms/frame, ~10 FPS en iPhone físico).

**Solución aplicada:**
- Se activó `$EnableCoreMLDelegate = true` en el Podfile
- Esto permite que TensorFlow Lite use el **Neural Engine** de Apple
- Ganancia esperada: inferencia de 68ms → ~10-15ms

---

## Próximos pasos recomendados

### Prioridad Alta

#### Mover el preprocesamiento a nativo
**Problema:** El loop de normalización en JavaScript tarda ~75ms (640x640x3 = 1.2M operaciones en JS).
**Solución:** Implementar el preprocesamiento en C++ como plugin de Nitro Modules o usar `vision-camera-resize-plugin` que ya está instalado.
**Ganancia estimada:** 75ms → ~5ms

#### Pasar a cámara en vivo
El benchmark actual carga JPGs del disco (+ 4ms de I/O por frame). En producción con `react-native-vision-camera` (ya instalado) los frames llegan directo de la cámara eliminando ese overhead.

### Prioridad Media

#### Fix del bounding box del aro desplazado
El bounding box del balón es correcto pero el del aro aparece desplazado en iOS. Posibles causas:
- Diferencia en byte order afecta más la detección del aro que del balón
- NMS eligiendo candidato débil entre múltiples boxes del aro
- Investigar con logs: imprimir coordenadas crudas del aro antes y después del NMS

#### Agregar más clips
Actualmente hay un solo clip hardcodeado en `src/clips.ts`. Se puede extender para soportar múltiples carpetas de frames dinámicamente leyendo el directorio de Documents.

### Prioridad Baja

#### Eliminar UUID hardcodeado del simulador
El script `copy-frames.sh` actualiza el UUID automáticamente, pero sería mejor que el código nunca dependa de rutas hardcodeadas. Ya se resolvió para dispositivo físico con RNFS.

#### Tests de rendimiento por plataforma
Documentar FPS real en:
- iPhone 13 con Core ML Delegate
- iPhone 13 sin Core ML Delegate (baseline)
- Android (referencia original)

---

## Resumen de FPS esperado

| Configuración | Infer | Preprocess | Total | FPS estimado |
|---|---|---|---|---|
| Simulador (CPU) | 68ms | 75ms | ~150ms | ~7 FPS |
| iPhone físico sin Core ML | 68ms | 75ms | ~150ms | ~10 FPS |
| iPhone físico con Core ML | ~12ms | 75ms | ~90ms | ~11 FPS |
| iPhone físico con Core ML + preproceso nativo | ~12ms | ~5ms | ~20ms | ~47 FPS |
| iPhone físico en vivo (sin I/O de disco) | ~12ms | ~5ms | ~17ms | ~58 FPS |
