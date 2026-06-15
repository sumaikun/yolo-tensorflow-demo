#!/bin/bash
SIMULATOR_ID="97538652-1F4D-445D-A0DD-9F882E68FBC4"
FRAMES_SRC="$HOME/Documents/frames_canlan"
CLIP_NAME="CanlanIndoorSideHoopTripod_720p30_clip120-180"
CLIPS_TS="$(dirname "$0")/src/clips.ts"

PLIST=$(find ~/Library/Developer/CoreSimulator/Devices/$SIMULATOR_ID/data/Containers/Data/Application \
  -name ".com.apple.mobile_container_manager.metadata.plist" \
  | xargs grep -l "RealtimeHoops" 2>/dev/null | head -1)

if [ -z "$PLIST" ]; then
  echo "❌ App no encontrada. Corre 'npm run ios' primero."
  exit 1
fi

APP_UUID=$(echo "$PLIST" | sed 's|.*/Application/||' | sed 's|/.*||')
DEST="$HOME/Library/Developer/CoreSimulator/Devices/$SIMULATOR_ID/data/Containers/Data/Application/$APP_UUID/Documents/frames/$CLIP_NAME"

echo "✅ App encontrada: $APP_UUID"
mkdir -p "$DEST"
cp "$FRAMES_SRC"/*.jpg "$DEST/"
echo "📂 $(ls "$DEST" | wc -l | tr -d ' ') frames copiados"

NEW_PATH="\/Users\/jenifferfunez\/Library\/Developer\/CoreSimulator\/Devices\/$SIMULATOR_ID\/data\/Containers\/Data\/Application\/$APP_UUID\/Documents\/frames"
sed -i '' "s|/Users/jenifferfunez/Library/Developer/CoreSimulator/Devices/$SIMULATOR_ID/data/Containers/Data/Application/[A-Z0-9-]*/Documents/frames|/Users/jenifferfunez/Library/Developer/CoreSimulator/Devices/$SIMULATOR_ID/data/Containers/Data/Application/$APP_UUID/Documents/frames|g" "$CLIPS_TS"

echo "✅ clips.ts actualizado"
echo "👉 Recarga la app presionando R dos veces en el simulador"
