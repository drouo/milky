# Milky 🌌

A **Milkdrop-style music visualizer** in pure Python (pygame + numpy), with
optional live-audio input. It recreates the classic Winamp/Milkdrop feel — a
warping feedback tunnel, reactive waveforms, bloom glow, kaleidoscopic mirrors
and auto-morphing presets — and piles a bunch of extra scenes and live controls
on top.

| | |
|:---:|:---:|
| ![starfield](shots/milky_20260707_182423.png) | ![aurora](shots/milky_20260707_182425.png) |
| ![vortex](shots/milky_20260702_211401.png) | ![aurora](shots/milky_20260707_215216.png) |

## Features

- **10 scenes** — `circle`, `horizon`, `dual`, `bars` (spectrum), `spokes`,
  `lissajous`, `ring`, `starfield`, `grid` (perspective tunnel), `particles`.
- **Feedback warp tunnel** — the core Milkdrop trick: every frame zooms +
  rotates the previous frame and blits it back, so everything trails into an
  endless morphing tunnel. Zoom/rotation react to the beat.
- **12 auto-morphing presets** that smoothly cross-fade one into the next —
  tuned across a range from crisp/poignant to loud/explosive.
- **Sharp mode** (`x` or `--sharp`) — dials any preset down to defined,
  anti-aliased lines on near-black: no beat flash, minimal glow, no particle
  spray. Presets **Contour / Minimal / Ink Scope / Blueprint** ship this way.
- **7 color palettes** — Rainbow, Fire, Ice, Toxic, Sunset, Neon, Mono.
- **Mirror / kaleidoscope** modes — none, left-right, quad, 6-fold kaleido.
- **Bloom glow** pass, **beat flash**, pulsing additive shapes, particle bursts.
- **Live audio** (optional) — reacts to whatever your PC is playing (or your
  microphone) via `soundcard`, with FFT spectrum bars. Falls back to a built-in
  synthetic beat engine.
- **Screenshots**, fullscreen, resizable window, live speed/zoom/decay tweaks.

## Install & run

Download or clone the repo, then:

- **Windows** — double-click **`Milky.bat`**.
- **macOS / Linux** — run `./milky.sh`.

The first launch creates a private `.venv` in the Milky folder and installs
everything into it (takes a minute); after that it starts straight away. If
Python 3.10+ isn't installed, `Milky.bat` offers to install it with `winget`;
on macOS/Linux install it from [python.org](https://www.python.org/downloads/)
or your package manager.

Options are passed straight through to Milky:

```bash
Milky.bat                        # synthetic beat engine, windowed  (./milky.sh on macOS/Linux)
Milky.bat --audio                # react to what your PC is playing (Spotify, YouTube...)
Milky.bat --mic                  # react to your microphone
Milky.bat --fullscreen
Milky.bat -W 1280 -H 720
Milky.bat --preset Supernova     # start on a named preset
Milky.bat --sharp                # crisp/defined look, calm the flash & glow
Milky.bat --list                 # list presets/scenes/palettes and exit
Milky.bat --nobloom              # disable bloom (faster on weak GPUs)
Milky.bat --gpu                  # GPU render path (moderngl) -- much faster
```

### Manual install

```bash
pip install -r requirements.txt
python milky.py
```

Milky uses [pygame-ce](https://pyga.me/), the community edition of pygame
(same `import pygame`, wheels for current Python versions). If the original
`pygame` is installed in the same environment, `pip uninstall pygame` first —
the two packages conflict.

### GPU render path

`--gpu` moves the feedback warp, bloom and mirror/kaleido onto the GPU as
fragment-shader passes (via `moderngl`); scenes are still drawn on the CPU and
uploaded once per frame. On a mid-range card it's roughly **4× faster** at 720p
and holds 60+ fps at 1080p, versus the pure-CPU path. It needs an OpenGL 3.3+
context; if your machine can't provide one, omit the flag and the CPU renderer
is used.

## Controls

| Key | Action | Key | Action |
|-----|--------|-----|--------|
| `Esc` / `q` | quit | `space` | next preset |
| `r` | random preset | `a` | toggle auto-cycle |
| `n` / `p` | next / prev scene | `c` | cycle palette |
| `m` | cycle mirror mode | `k` | toggle kaleidoscope |
| `x` | toggle sharp mode | `b` | toggle bloom |
| `t` | toggle beat flash | | |
| `[` / `]` | decay down / up | `-` / `=` | zoom down / up |
| `↑` / `↓` | speed up / down (0.02×–4×) | `0` | reset speed to 1× |
| `s` | save screenshot (PNG → `shots/`) | `h` | hide / show HUD |
| `f` | toggle fullscreen | | |

Speed steps multiplicatively, so you get fine control at the slow end — hold
`↓` and it eases all the way down to a near-frozen **0.02×** crawl (great for
the sharp presets). `0` snaps back to 1×. Start slow with `--speed 0.05`.

## How the live audio works

With `--audio`, Milky captures your speakers' output (WASAPI loopback on
Windows, the PulseAudio monitor on Linux) via `soundcard`; if that isn't
available (e.g. macOS) it falls back to the microphone. `--mic` uses the
microphone directly. A background thread fills a rolling sample buffer; each
frame Milky takes an FFT to build the spectrum bars and low/mid/high band
energies, and does simple energy-based beat detection. The HUD shows the source
— `SYS`, `MIC` or `synth`. With no input (or none found), a synthetic 125 BPM
engine with fills drives the visuals so it always looks alive.

## License

MIT — see [LICENSE](LICENSE).
