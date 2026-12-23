#!/bin/bash
# build.sh STAGE... : makes the film from nothing. Stages, in order: setup data land trees bake sound title render finish
#   ./build.sh setup data land trees bake sound title render finish
#   SCALE=25 SPP=8 ./build.sh title render finish        small and noisy, to try it out
# Needs Linux, Blender 5.2 (BLENDER=/path/to/blender), python3 with venv, git, curl, ffmpeg. A render that stops can be started again: finished frames are kept.
set -euo pipefail; cd "$(dirname "$0")"
BLENDER=${BLENDER:-blender}; PY=$PWD/.venv/bin/python; SCALE=${SCALE:-100}; SPP=${SPP:-}; mkdir -p assets build/fonts build/geo render tmp out
for c in git curl ffmpeg python3; do command -v $c > /dev/null || { echo "missing: $c"; exit 1; }; done
blend(){ "$BLENDER" -b --python-exit-code 1 -P "$@"; }

setup(){
  python3 -m venv .venv; .venv/bin/pip install -q -r requirements.txt
  local g=https://raw.githubusercontent.com/google/fonts/main/ofl
  curl -fsSL -o build/fonts/playfair.ttf "$g/playfairdisplay/PlayfairDisplay%5Bwght%5D.ttf"
  curl -fsSL -o build/fonts/inter.ttf "$g/inter/Inter%5Bopsz,wght%5D.ttf"
  blend shots/lut.py                                       # Blender's AgX view transform as a lookup table
}
data(){                                                     # see SOURCES.md for who made these and their licences
  mkdir -p assets/doc
  for f in tui-song-42 tui-song-50 46-tui-morning-chorus morepork-song; do
    curl -fsSL -o assets/doc/$f.mp3 "https://www.doc.govt.nz/globalassets/documents/conservation/native-animals/birds/bird-song/$f.mp3"; done
  [ -d assets/VSCO-2-CE ] || git clone -q --depth 1 --filter=blob:none --sparse https://github.com/sgossner/VSCO-2-CE assets/VSCO-2-CE
  git -C assets/VSCO-2-CE sparse-checkout set "Strings/Cello Section/susvib" "Strings/Viola Section/susvib" "Strings/Violin Section/susVib" "Strings/Harp" "Keys/Upright Nr1" "Brass/F Horn/sus"
  $PY tools/get_land.py; $PY tools/get_img.py
}
land(){ $PY tools/make_land.py; $PY tools/make_bush.py; }
trees(){ $PY lib/geo_poh.py; }
bake(){ $PY lib/film.py; $PY lib/geo_bough.py; }            # the performance, then the branches it sits on
sound(){ $PY audio/mix.py; $PY lib/film.py; }               # the mix writes the song's loudness; the second bake lets the throat follow it
title(){                                                    # the title shot works on its own copy of the bake
  mkdir -p title; rm -rf title/lib title/shots title/build title/brand; cp -r lib shots build brand title/
  $PY title/lib/intro.py prep; blend title/shots/film.py -- D 737:821 render/final "$SCALE" "${SPP:-96}"
}
render(){                                                   # shot, frames, samples per pixel
  blend shots/sky.py -- 1181:1284 render/sky "$SCALE" "${SPP:-16}"
  while read -r shot frames spp; do blend shots/film.py -- "$shot" "$frames" render/film "$SCALE" "${SPP:-$spp}" < /dev/null; done <<'S'
A 0:202 128
B 202:384 72
C 384:614 72
D 614:821 96
E 821:1085 72
F 1085:1181 128
F 1181:1565 96
F 1565:1769 80
S
}
finish(){
  export PNG=1; local O=$PWD/tmp/finish; rm -rf "$O"; mkdir -p "$O/png" "$O/soft"
  $PY title/lib/intro.py finish title/render/final "$O/png" "$SCALE"
  $PY lib/post.py render/film "$O/film" "$SCALE"
  $PY lib/nightpost.py render/film render/sky "$O/film" "$SCALE" 1181:1769 93
  $PY tools/join.py "$O"
  $PY tools/soften.py "$O/png" "$O/soft"; mv "$O"/soft/p*.png "$O/png/"      # eases the moments that failed tools/flash.py
  ffmpeg -v error -y -framerate 24 -i "$O/png/p%04d.png" -i audio/mix.wav -c:v libx264 -preset slow -crf 15 -pix_fmt yuv420p -colorspace bt709 -color_primaries bt709 -color_trc bt709 \
    -vf "scale=out_color_matrix=bt709:out_range=tv" -c:a aac -b:a 320k -shortest -movflags +faststart out/tui.mp4
  $PY tools/flash.py out/tui.mp4
}
[ $# -gt 0 ] || { sed -n 2,5p "$0"; exit 1; }
for s in "$@"; do case $s in setup|data|land|trees|bake|sound|title|render|finish) echo "== $s"; $s;; *) echo "no stage called $s"; exit 1;; esac; done
