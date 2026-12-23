# Christmas at Whangamatā, seen by a tūī

https://github.com/user-attachments/assets/7aeeeabc-cd29-4348-b688-fbdaec5667d9

**▶ Watch it properly:** [full quality, 1080p (235 MB)](https://pub-1294692ea9e24927b7d60709921d0e95.r2.dev/tui-film/tui.mp4) · [lighter copy for phones (23 MB)](https://pub-1294692ea9e24927b7d60709921d0e95.r2.dev/tui-film/tui-chat.mp4) · [downloads](https://github.com/thecolab-ai/tui-film/releases/tag/v1.0)

73 seconds, with sound. It has fast flying, and fireworks at the end.

## It's all just code

No camera. No filmed footage. No AI image or video generator. No bought 3D models.

Every leaf, feather, wave and firework is worked out by the Python in this repo and rendered in [Blender](https://www.blender.org/). The music is written in code too, and so is the sound of the surf, the wings and the bangs. It comes to about 2,500 lines, written by AI agents with a person directing.

What the code starts from is real:

- **The land** is the real Whangamatā, from public laser-scan (LiDAR) maps and aerial photos.
- **The birds you hear** are real tūī and ruru, recorded by the Department of Conservation.
- **The instruments** are real recorded notes from a free sample library.

The row of trees on the dune, the flock over the sea and the fireworks are made up.

## Storyboard

![Storyboard of the film: twelve stills with their times, from the title before the flight to the end card after the fireworks](docs/storyboard.jpg)

## How it's made

1. **The land.** `tools/get_land.py` and `get_img.py` download the height maps and aerial photos. `make_land.py` turns them into the beach, the dunes, the islands and the sea floor. `make_bush.py` puts bush wherever the photo is green enough on high ground.
2. **The trees.** `lib/geo_poh.py` grows each pōhutukawa: branches grow towards scattered points until the crown is full, then get leaves, buds and red flowers.
3. **The tūī.** `lib/bird.py` builds the bird feather by feather, with wings posed by their joints and a sheen that shifts with the angle.
4. **One performance.** `lib/film.py` is the whole act: flight path, head turns, blinks, wingbeats and 92 birds in the flock. It is worked out once and saved. The picture, the finishing and the sound all read that same file, which is why a wingbeat you see is a wingbeat you hear.
5. **The sea.** `lib/sea.py` makes swell that slows, steepens and breaks along the real shoreline. The sound of the surf comes from the same waves.
6. **The picture.** `shots/film.py` hands it all to Blender's Cycles renderer, 24 frames for each second.
7. **The fireworks.** `lib/fw.py` is one list of shells. Sparks, smoke, the light on the sand and feathers, the reflections in the sea and the bangs all come from that list. Blender never sees the sparks: `lib/fwdraw.py` draws them and `lib/water.py` works out their reflections afterwards, because that looked far better than letting the renderer do it.
8. **The sound.** `audio/mix.py` places the birdsong, plays the instruments, and makes the wind, wings, waves and fireworks from scratch.
9. **The finish.** `lib/post.py` and `lib/nightpost.py` add the colour, glow, grain and words. `tools/flash.py` measures flashing against the web accessibility limit (WCAG 2.3.1), and `tools/soften.py` eases the moments that were over it. That is our own check, not a certified test.

### Three things that caught us out

- **Every fourth frame of the beach flickered.** Blender 5.2.2 weighed lamps differently from one run to the next when light linking was on. Stills never showed it. `tools/passes5.py` finds such frames and `tools/deflick5.py` repairs them.
- **Haze made every frame slow** until its material was told not to count as a light source. Without that setting each frame took 20 seconds longer.
- **Red blossom rushing past counts as flashing.** The fireworks passed the check. The flight past the trees and over the dune did not.

## Build it yourself

You need Linux, an NVIDIA graphics card, Blender 5.2, Python 3.12 or newer, `git`, `curl` and `ffmpeg`. Allow about 5 GB of disk for the parts, and more for full-size frames.

```bash
export BLENDER=/path/to/blender
./build.sh setup data land trees bake sound      # downloads and builds everything
SCALE=25 SPP=8 ./build.sh title render finish    # a small, noisy version to try it
```

For the real thing, clear `render/` and `title/`, then run `./build.sh title render finish`. At 1080p that was about 9 seconds a frame on one RTX 3090, so four to five hours. If it stops, run it again: finished frames are kept.

**How far this has been checked.** On 24 December 2026 we ran it from a clean copy of this repo:

- The flight, the birds and the soundtrack came out the same as the film's.
- Nine test frames, at least one from each shot, matched the film's. One night frame was about 13% darker, which looks like the lamp bug above.
- The title was rendered again at quarter size, and the finishing was run on the film's own frames.
- The full render has not been repeated from start to end.

On a small version `tools/flash.py` can print FAIL. The softening is tuned for 1080p, where the film passes.

## Where things are

| Folder | What's in it |
|---|---|
| `lib/` | The bird, trees, land, sea, props, fireworks, performance, words and finishing |
| `shots/` | The scenes Blender renders, and small test scenes |
| `audio/` | The whole soundtrack |
| `tools/` | Map downloads, and the checks for flicker, flashing, motion and sound |
| `docs/` | The storyboard |
| `brand/` | TheColab.ai logo |
| `build.sh` | Runs it all in order |

The code is dense. It was written to make one film, not to be a library.

## Licence and credits

The code is [MIT](LICENSE). The maps, recordings, samples, fonts and logo keep their own licences: see [SOURCES.md](SOURCES.md).

- Bird recordings: Department of Conservation (NZ), CC BY 4.0
- Terrain and aerial imagery: LINZ and Waikato Regional Council, CC BY 4.0
- Instruments: VSCO 2 Community Edition, CC0

Made for [TheColab.ai](https://thecolab.ai), New Zealand's AI community. It's free to join: [thecolab.ai/join](https://thecolab.ai/join)
