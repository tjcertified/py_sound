# py-sound

A real-time, 3-track Python synthesizer and 4-row color-coded oscilloscope for exploring sound waves, additive harmonics, physical modeling, and signal superposition hands-on—with zero external audio files.

## Features

- **4-Row Live Oscilloscope (`matplotlib`):**
  1. **Track 1 — Lead** (Cyan): Summed waveform plus individual `1f`–`7f` harmonic component overlays.
  2. **Track 2 — Bass** (Magenta): Independent bass/accompaniment voice.
  3. **Track 3 — Drums** (Amber): Synthesized percussion waveform.
  4. **Master Mix** (White): Point-by-point superposition of Tracks 1–3 (`0.35 * T1 + 0.35 * T2 + 0.50 * T3`, clipped to `[-1.0, 1.0]`).
- **Synthesis Engines:**
  - **Additive Instruments (`Flute`, `Clarinet`, `Brass`, `Organ`):** Weighted sums of sine harmonics (`1f`–`7f`) shaped by an exponential attack-decay envelope.
  - **Physical Modeling (`Guitar`):** Karplus-Strong plucked-string synthesis (`GuitarString`) with fractional-index linear interpolation for smooth pitch bends mid-ring.
  - **Formant Vocal Synth (`Voice`):** 12-harmonic glottal source shaped by Gaussian vocal-tract resonances ($F_1, F_2, F_3$) with a delayed `5.5 Hz` vibrato LFO and switchable vowels (`Ahh`, `Ooh`, `Eee`).
  - **Synthesized Drums:** Exponential pitch-chirp Kick (with `tanh` soft-clipping in `"Big Bass"` 808 mode), chirp + white-noise Snare, and difference high-pass filtered noise Hi-Hat across 4 patterns (`Syncopated`, `4-on-Floor`, `Breakbeat`, `Big Bass`).
- **Real-Time Performance Controls:**
  - **Beat Clock Quantization (`Tab`):** Double-buffered pending notes snap cleanly to the next eighth-note boundary.
  - **Trackball / Mouse Pitch Bend:** Spring-returning `±2.0` semitone bend on Track 1 via mouse movement or scroll wheel.

## Requirements

- Python `>= 3.14`
- Dependencies (declared in `pyproject.toml`): `numpy`, `sounddevice`, `matplotlib`, `pynput`

## Quick Start

Using `uv`:

```bash
uv sync
uv run python sound_explorations.py
```

Or with the existing virtual environment directly on Windows:

```powershell
.venv\Scripts\python.exe sound_explorations.py
```

## Controls

### Track 1 — Lead Melody
| Key / Input | Action |
| :--- | :--- |
| `A W S D R F T G H U J I K` | Play chromatic notes (`A4`–`A5`) |
| `Left` / `Right` | Cycle instrument (`Flute`, `Clarinet`, `Brass`, `Organ`, `Guitar`, `Voice`) |
| `Up` / `Down` | Shift octave (`-2` to `+2`) |
| `L-Alt` (hold) / `R-Shift` (hold) | Momentary `-1` / `+1` octave |
| `\` | Cycle `Voice` vowel (`Ahh` / `Ooh` / `Eee`) |
| `7` | Mute / unmute Track 1 |
| Mouse Move / Scroll | Pitch bend (`±2.0` semitones, spring-return) |
| `P` | Toggle trackball pitch bend ON/OFF |
| `0` / `Middle-Click` | Reset pitch bend to `0.00` |

### Track 2 — Bass / Accompaniment
| Key | Action |
| :--- | :--- |
| `Z X C V B N M ,` | Play natural notes (`A3`–`A4`) |
| `[` / `]` | Cycle instrument |
| `;` / `'` | Shift octave (`-2` to `+2`) |
| `8` | Mute / unmute Track 2 |

### Track 3 — Synthesized Drums
| Key | Action |
| :--- | :--- |
| `1` | `Syncopated` groove |
| `2` | `4-on-Floor` groove |
| `3` | `Breakbeat` groove |
| `4` | `Big Bass` (quarter-note 808 sub-bass kicks) |
| `9` | Mute / unmute Drums |

### Global & Timing
| Key | Action |
| :--- | :--- |
| `Tab` | Toggle beat clock (quantizes notes & plucks to 8th-note steps) |
| `-` / `=` | Decrease / increase tempo (`40`–`240` BPM in steps of `5`) |
| `Space` | Manual note / string pluck / drum trigger (when beat clock is OFF) |
| `?` | Reprint keymapping guide in the terminal |
| `Esc` | Quit |

## Architecture Overview

1. **Audio Thread (`sounddevice.OutputStream`):** Runs at `44100 Hz` mono (`blocksize=512`), advancing the shared beat clock, synthesizing Tracks 1–3, mixing them, and pushing samples into `1024`-sample (`~23.2 ms`) rolling visualization buffers.
2. **Input Listeners (`pynput`):** Non-blocking keyboard and mouse listeners update shared synthesis and pitch-bend state.
3. **GUI Thread (`matplotlib.animation.FuncAnimation`):** Blitted `~20 FPS` (`interval=50`) oscilloscope rendering the rolling buffers.
