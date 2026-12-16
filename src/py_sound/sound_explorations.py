from functools import lru_cache
import numpy as np
import sounddevice as sd
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from pynput import keyboard, mouse

# Disable all default Matplotlib keyboard shortcuts (Pylance/Pyright type-safe)
plt.rcParams.update({
    "keymap.fullscreen": [],
    "keymap.home": [],
    "keymap.back": [],
    "keymap.forward": [],
    "keymap.pan": [],
    "keymap.zoom": [],
    "keymap.save": [],
    "keymap.quit": [],
    "keymap.quit_all": [],
    "keymap.grid": [],
    "keymap.grid_minor": [],
    "keymap.yscale": [],
    "keymap.xscale": [],
    "keymap.copy": [],
})

sample_rate = 44100

# --- Track 1 State (Lead Melody: Home Row + Trackball Pitch Bend) ---
t1_freq = 440.0
t1_note = "A4"
t1_pending_freq = 440.0
t1_pending_note = "A4"
t1_phase = 0.0
t1_note_time = 0.0
t1_inst_idx = 5  # Starts on Voice so you can hear it right away!
t1_octave = 0
t1_muted = False

# Trackball Pitch-Bend State
bend_enabled = True
t1_bend_semitones = 0.0
BEND_RANGE = 2.0
BEND_SENSITIVITY = 0.004
BEND_SPRING_RETURN = 0.965
last_mouse_pos = None

alt_l_held = False
shift_r_held = False

# --- Track 2 State (Bass: Bottom Row) ---
t2_freq = 220.0
t2_note = "A3"
t2_pending_freq = 220.0
t2_pending_note = "A3"
t2_phase = 0.0
t2_note_time = 0.0
t2_inst_idx = 3  # Defaults to Organ (cycle with [ / ] to try Choir Bass Voice!)
t2_octave = 0
t2_muted = False

# --- Vocal Formant Presets (F1, F2, F3 center frequencies in Hz & bandwidths) ---
VOWELS = {
    "Ahh": [(730.0, 90.0, 1.0),  (1090.0, 110.0, 0.75), (2440.0, 170.0, 0.35)],
    "Ooh": [(300.0, 75.0, 1.0),  (870.0,  100.0, 0.55), (2240.0, 160.0, 0.25)],
    "Eee": [(270.0, 70.0, 1.0),  (2290.0, 120.0, 0.70), (3010.0, 180.0, 0.40)],
}
vowel_names = list(VOWELS.keys())
vowel_idx = 0

# --- Karplus-Strong Plucked String State (with continuous fractional pitch bending) ---
class GuitarString:
    def __init__(self):
        self.buf = np.zeros(100)
        self.read_pos = 0.0
        self.base_freq = 440.0

    def pluck(self, freq):
        self.base_freq = max(freq, 20.0)
        length = max(2, int(round(sample_rate / self.base_freq)))
        noise = np.random.uniform(-1.0, 1.0, length)
        self.buf = 0.5 * (noise + np.roll(noise, 1))
        self.read_pos = 0.0

    def render(self, frames, active_freq, decay=0.9965):
        out = np.zeros(frames)
        buf = self.buf
        n = len(buf)
        step_rate = max(active_freq, 20.0) / self.base_freq
        pos = self.read_pos

        for i in range(frames):
            i0 = int(pos) % n
            i1 = (i0 + 1) % n
            frac = pos - int(pos)
            out[i] = (1.0 - frac) * buf[i0] + frac * buf[i1]

            next_pos = pos + step_rate
            if int(next_pos) != int(pos):
                buf[i0] = decay * 0.5 * (buf[i0] + buf[i1])
            pos = next_pos % n

        self.read_pos = pos
        return out

t1_guitar = GuitarString()
t2_guitar = GuitarString()
t1_guitar.pluck(t1_freq)
t2_guitar.pluck(t2_freq)

# --- Track 3 State (Synthesized Drums) ---
t3_muted = False
kick_time = 10.0
snare_time = 10.0
hat_time = 10.0
kick_phase = 0.0
snare_phase = 0.0
hat_accent = 1.0

DRUM_PATTERNS = {
    "Syncopated": {
        "kick":  {0, 3, 4},
        "snare": {2, 6},
        "hat":   {0, 1, 2, 3, 4, 5, 6, 7},
        "sub_bass": False,
    },
    "4-on-Floor": {
        "kick":  {0, 2, 4, 6},
        "snare": {2, 6},
        "hat":   {1, 3, 5, 7},
        "sub_bass": False,
    },
    "Breakbeat": {
        "kick":  {0, 5},
        "snare": {2, 4, 7},
        "hat":   {0, 1, 2, 3, 4, 5, 6, 7},
        "sub_bass": False,
    },
    "Big Bass": {
        "kick":  {0, 2, 4, 6, 7},
        "snare": set(),
        "hat":   set(),
        "sub_bass": True,
    },
}
drum_pattern_names = list(DRUM_PATTERNS.keys())
drum_pat_idx = 0

# --- Shared Beat Clock ---
beat_enabled = False
bpm = 120.0
beat_samples = 0
step_index = 0

# --- Oscilloscope Buffers ---
vis_length = 1024
num_harmonics = 7
vis_t1 = np.zeros(vis_length)
vis_t1_harmonics = np.zeros((num_harmonics, vis_length))
vis_t2 = np.zeros(vis_length)
vis_t3 = np.zeros(vis_length)
vis_mix = np.zeros(vis_length)

TRACK1_KEYS = {
    'a': ("A4",  440.00),
    'w': ("A#4", 466.16),
    's': ("B4",  493.88),
    'd': ("C5",  523.25),
    'r': ("C#5", 554.37),
    'f': ("D5",  587.33),
    't': ("D#5", 622.25),
    'g': ("E5",  659.25),
    'h': ("F5",  698.46),
    'u': ("F#5", 739.99),
    'j': ("G5",  783.99),
    'i': ("G#5", 830.61),
    'k': ("A5",  880.00),
}

TRACK2_KEYS = {
    'z': ("A3", 220.00),
    'x': ("B3", 246.94),
    'c': ("C4", 261.63),
    'v': ("D4", 293.66),
    'b': ("E4", 329.63),
    'n': ("F4", 349.23),
    'm': ("G4", 392.00),
    ',': ("A4", 440.00),
}

INSTRUMENTS = {
    "Flute":    [1.0, 0.25, 0.05, 0.0,  0.0,  0.0,  0.0],
    "Clarinet": [1.0, 0.02, 0.75, 0.02, 0.50, 0.02, 0.25],
    "Brass":    [0.8, 0.90, 0.80, 0.65, 0.50, 0.35, 0.20],
    "Organ":    [1.0, 0.80, 0.0,  0.60, 0.0,  0.0,  0.40],
    "Guitar":   None,
    "Voice":    "FORMANT",
}
instrument_names = list(INSTRUMENTS.keys())

def print_controls():
    print("\n" + "=" * 74)
    print("  3-TRACK LIVE SYNTHESIZER — KEYMAPPING & TRACKBALL HELPER")
    print("=" * 74)
    print("  TRACK 1: LEAD MELODY (Cyan Sum + Colored Harmonic Overlays)")
    print("    Sharps :   [W]=A#4  [R]=C#5  [T]=D#5       [U]=F#5  [I]=G#5")
    print("    Natural: [A]=A4 [S]=B4 [D]=C5 [F]=D5 [G]=E5 [H]=F5 [J]=G5 [K]=A5")
    print("    Controls: [Left/Right] Instrument | [Up/Down] Octave | [7] Mute")
    print("              [\\] Cycle Voice Vowel (Ahh / Ooh / Eee)")
    print("              [L-Alt]   Hold -1 Oct   | [R-Shift] Hold +1 Oct")
    print("    Trackball: [P] Toggle Pitch Bend ON/OFF | [0] Reset Bend to 0.00")
    print("               Spin Up/Right = +2 st | Spin Down/Left = -2 st")
    print("-" * 74)
    print("  TRACK 2: BASS / ACCOMPANIMENT (Magenta)")
    print("    Natural: [Z]=A3 [X]=B3 [C]=C4 [V]=D4 [B]=E4 [N]=F4 [M]=G4 [,]=A4")
    print("    Controls: [ [ / ] ] Instrument    | [ ; / ' ] Octave -/+ | [8] Mute")
    print("-" * 74)
    print("  TRACK 3: SYNTHESIZED DRUMS (Amber)")
    print("    Grooves : [1] Syncopated | [2] 4-on-Floor | [3] Breakbeat | [4] Big Bass")
    print("    Controls: [9] Mute Drums")
    print("-" * 74)
    print("  GLOBAL & TIMING")
    print("    [Tab]   Toggle Beat Clock (quantizes note changes & plucks to beat)")
    print("    [- / =] Decrease / Increase Tempo (BPM)")
    print("    [Space] Manual Note / String Pluck / Drum Trigger (when Beat Clock is OFF)")
    print("    [?]     Reprint this keymapping guide")
    print("    [Esc]   Quit")
    print("=" * 74 + "\n")

def get_t1_base_freq():
    mod_octave = t1_octave + (-1 if alt_l_held else 0) + (1 if shift_r_held else 0)
    return t1_freq * (2.0 ** mod_octave)

def get_t1_active_freq():
    active_bend = t1_bend_semitones if bend_enabled else 0.0
    return get_t1_base_freq() * (2.0 ** (active_bend / 12.0))

def get_t2_active_freq():
    return t2_freq * (2.0 ** t2_octave)

@lru_cache(maxsize=256)
def compute_formant_weights(base_freq, vowel_name, max_harmonics=12):
    """Evaluates how strongly each harmonic n*f resonates inside the vocal tract formants."""
    formants = VOWELS[vowel_name]
    n = np.arange(1, max_harmonics + 1, dtype=np.float64)
    harm_freqs = n * base_freq
    # Glottal source naturally rolls off as 1/n
    glottal_amp = 1.0 / (n ** 0.75)
    resonance = np.full_like(harm_freqs, 0.05)
    for f_center, bandwidth, gain in formants:
        # Gaussian bell curve modeling each vocal tract resonance peak
        resonance += gain * np.exp(-0.5 * ((harm_freqs - f_center) / bandwidth) ** 2)
    return glottal_amp * resonance

def render_harmonics(phases, envelope, weights_arr, harmonics_out):
    """Vectorized additive harmonic synthesis."""
    norm = max(float(weights_arr.sum()), 1.0)
    n_harm = len(weights_arr)
    harm_idx = np.arange(1, n_harm + 1, dtype=np.float64)[:, None]
    comps = (weights_arr[:, None] / norm) * np.sin(harm_idx * phases[None, :]) * envelope[None, :]
    harmonics_out[:] = comps[:num_harmonics]
    return comps.sum(axis=0)

def synthesize_voice(frames, freq, phase, note_time, inst_idx, is_beat, current_bpm, guitar_obj):
    inst_name = instrument_names[inst_idx]
    harmonics_out = np.zeros((num_harmonics, frames))

    if inst_name == "Guitar":
        decay = 0.994 if is_beat else 0.997
        wave = guitar_obj.render(frames, freq, decay=decay)
        return wave, harmonics_out, phase, note_time + frames / sample_rate

    t_env = note_time + np.arange(frames) / sample_rate

    if inst_name == "Voice":
        # Gentle 5.5 Hz vocal vibrato that blooms after 120 ms
        vibrato_depth = 0.012 * np.minimum(t_env / 0.15, 1.0)
        vibrato = 1.0 + vibrato_depth * np.sin(2 * np.pi * 5.5 * t_env)
        inst_freqs = freq * vibrato
        incs = 2 * np.pi * inst_freqs / sample_rate
        phases = phase + np.cumsum(incs)
        new_phase = phases[-1] % (2 * np.pi)

        # Smooth vocal breath attack + sustained vowel envelope
        attack = np.minimum(t_env / 0.045, 1.0)
        decay_rate = (3.5 * (current_bpm / 120.0)) if is_beat else 1.1
        envelope = attack * np.exp(-decay_rate * np.maximum(t_env - 0.045, 0.0))

        weights_arr = compute_formant_weights(round(freq, 1), vowel_names[vowel_idx], max_harmonics=12)
        wave = render_harmonics(phases, envelope, weights_arr, harmonics_out)
        return wave, harmonics_out, new_phase, note_time + frames / sample_rate

    inc = 2 * np.pi * freq / sample_rate
    phases = phase + np.arange(frames) * inc

    attack = np.minimum(t_env / 0.015, 1.0)
    decay_rate = (6.0 * (current_bpm / 120.0)) if is_beat else 2.5
    envelope = attack * np.exp(-decay_rate * np.maximum(t_env - 0.015, 0.0))

    weights = INSTRUMENTS[inst_name]
    if isinstance(weights, list):
        weights_arr = np.asarray(weights, dtype=np.float64)
        wave = render_harmonics(phases, envelope, weights_arr, harmonics_out)
    else:
        wave = np.zeros(frames)

    new_phase = (phase + frames * inc) % (2 * np.pi)
    new_note_time = note_time + frames / sample_rate
    return wave, harmonics_out, new_phase, new_note_time

def synthesize_drums(frames):
    global kick_time, snare_time, hat_time, kick_phase, snare_phase

    pattern = DRUM_PATTERNS[drum_pattern_names[drum_pat_idx]]
    is_big_bass = pattern["sub_bass"]

    t_k = kick_time + np.arange(frames) / sample_rate
    if is_big_bass:
        kick_freqs = 34.0 + 96.0 * np.exp(-24.0 * t_k)
        kick_env = np.exp(-9.0 * t_k)
        kick_gain = 0.95
    else:
        kick_freqs = 45.0 + 105.0 * np.exp(-35.0 * t_k)
        kick_env = np.exp(-14.0 * t_k)
        kick_gain = 0.70

    kick_incs = 2 * np.pi * kick_freqs / sample_rate
    kick_phases = kick_phase + np.cumsum(kick_incs)
    raw_kick = np.sin(kick_phases) * kick_env
    kick_wave = np.tanh(1.5 * raw_kick) if is_big_bass else raw_kick
    kick_phase = kick_phases[-1] % (2 * np.pi)
    kick_time += frames / sample_rate

    t_s = snare_time + np.arange(frames) / sample_rate
    snare_freqs = 110.0 + 75.0 * np.exp(-25.0 * t_s)
    snare_incs = 2 * np.pi * snare_freqs / sample_rate
    snare_phases = snare_phase + np.cumsum(snare_incs)
    snare_body = np.sin(snare_phases) * np.exp(-22.0 * t_s)
    snare_noise = np.random.uniform(-1.0, 1.0, frames) * np.exp(-18.0 * t_s)
    snare_wave = 0.55 * snare_body + 0.65 * snare_noise
    snare_phase = snare_phases[-1] % (2 * np.pi)
    snare_time += frames / sample_rate

    t_h = hat_time + np.arange(frames) / sample_rate
    noise = np.random.uniform(-1.0, 1.0, frames + 1)
    hp_noise = np.diff(noise)
    hat_wave = hp_noise * np.exp(-45.0 * t_h) * hat_accent
    hat_time += frames / sample_rate

    return kick_gain * kick_wave + 0.55 * snare_wave + 0.25 * hat_wave

def trigger_drum_step(step):
    global kick_time, snare_time, hat_time, kick_phase, snare_phase, hat_accent
    pattern = DRUM_PATTERNS[drum_pattern_names[drum_pat_idx]]
    if step in pattern["kick"]:
        kick_time = 0.0
        kick_phase = 0.0
    if step in pattern["snare"]:
        snare_time = 0.0
        snare_phase = 0.0
    if step in pattern["hat"]:
        hat_time = 0.0
        hat_accent = 1.0 if (step % 2 == 1) else 0.55

def push_vis(buf, new_data):
    n = new_data.shape[-1]
    if n >= vis_length:
        buf[:] = new_data[..., -vis_length:]
    else:
        buf[..., :-n] = buf[..., n:]
        buf[..., -n:] = new_data

def audio_callback(outdata, frames, time, status):
    global t1_freq, t1_note, t1_phase, t1_note_time, t1_bend_semitones
    global t2_freq, t2_note, t2_phase, t2_note_time
    global beat_samples, step_index

    if beat_enabled:
        samples_per_step = int(sample_rate * (60.0 / bpm) / 2.0)
        beat_samples += frames
        if beat_samples >= samples_per_step:
            beat_samples %= samples_per_step
            t1_freq, t1_note = t1_pending_freq, t1_pending_note
            t2_freq, t2_note = t2_pending_freq, t2_pending_note
            t1_note_time = 0.0
            t2_note_time = 0.0
            t1_guitar.pluck(get_t1_base_freq())
            t2_guitar.pluck(get_t2_active_freq())
            trigger_drum_step(step_index)
            step_index = (step_index + 1) % 8

    if bend_enabled:
        t1_bend_semitones *= BEND_SPRING_RETURN
        if abs(t1_bend_semitones) < 0.005:
            t1_bend_semitones = 0.0
    else:
        t1_bend_semitones = 0.0

    voice1, t1_harms, t1_phase, t1_note_time = synthesize_voice(
        frames, get_t1_active_freq(), t1_phase, t1_note_time, t1_inst_idx, beat_enabled, bpm, t1_guitar
    )
    voice2, _, t2_phase, t2_note_time = synthesize_voice(
        frames, get_t2_active_freq(), t2_phase, t2_note_time, t2_inst_idx, beat_enabled, bpm, t2_guitar
    )
    drums = synthesize_drums(frames)

    if t1_muted:
        voice1.fill(0.0)
        t1_harms.fill(0.0)
    if t2_muted:
        voice2.fill(0.0)
    if t3_muted:
        drums.fill(0.0)

    signal = np.clip(0.35 * voice1 + 0.35 * voice2 + 0.50 * drums, -1.0, 1.0)
    outdata[:, 0] = signal

    push_vis(vis_t1, voice1)
    push_vis(vis_t1_harmonics, t1_harms)
    push_vis(vis_t2, voice2)
    push_vis(vis_t3, drums)
    push_vis(vis_mix, signal)

# --- Trackball Mouse Listener for Wave Bending ---
def on_move(x, y):
    global last_mouse_pos, t1_bend_semitones
    if bend_enabled and last_mouse_pos is not None:
        dx = x - last_mouse_pos[0]
        dy = y - last_mouse_pos[1]
        delta = (dx - dy) * BEND_SENSITIVITY
        t1_bend_semitones = float(np.clip(t1_bend_semitones + delta, -BEND_RANGE, BEND_RANGE))
    last_mouse_pos = (x, y)

def on_scroll(x, y, dx, dy):
    global t1_bend_semitones
    if bend_enabled:
        t1_bend_semitones = float(np.clip(t1_bend_semitones + dy * 0.15, -BEND_RANGE, BEND_RANGE))

def on_click(x, y, button, pressed):
    global t1_bend_semitones
    if pressed and button == mouse.Button.middle:
        t1_bend_semitones = 0.0

def on_press(key):
    global t1_freq, t1_note, t1_pending_freq, t1_pending_note, t1_note_time, t1_inst_idx, t1_octave, t1_muted
    global t2_freq, t2_note, t2_pending_freq, t2_pending_note, t2_note_time, t2_inst_idx, t2_octave, t2_muted
    global t3_muted, drum_pat_idx, bpm, alt_l_held, shift_r_held
    global beat_enabled, beat_samples, step_index, t1_bend_semitones, bend_enabled, vowel_idx

    if key in (keyboard.Key.alt_l, keyboard.Key.alt):
        if not alt_l_held:
            alt_l_held = True
            if not beat_enabled:
                t1_guitar.pluck(get_t1_base_freq())
    elif key == keyboard.Key.shift_r:
        if not shift_r_held:
            shift_r_held = True
            if not beat_enabled:
                t1_guitar.pluck(get_t1_base_freq())
    elif key == keyboard.Key.tab:
        beat_enabled = not beat_enabled
        beat_samples = 0
        step_index = 0
        t1_pending_freq, t1_pending_note = t1_freq, t1_note
        t2_pending_freq, t2_pending_note = t2_freq, t2_note
        if beat_enabled:
            t1_note_time = 0.0
            t2_note_time = 0.0
            t1_guitar.pluck(get_t1_base_freq())
            t2_guitar.pluck(get_t2_active_freq())
            trigger_drum_step(0)
            step_index = 1
    elif hasattr(key, 'char') and key.char:
        ch = key.char.lower()
        if ch in TRACK1_KEYS:
            note_name, freq = TRACK1_KEYS[ch]
            if beat_enabled:
                t1_pending_note, t1_pending_freq = note_name, freq
            else:
                t1_note = t1_pending_note = note_name
                t1_freq = t1_pending_freq = freq
                t1_note_time = 0.0
                t1_guitar.pluck(get_t1_base_freq())
        elif ch in TRACK2_KEYS:
            note_name, freq = TRACK2_KEYS[ch]
            if beat_enabled:
                t2_pending_note, t2_pending_freq = note_name, freq
            else:
                t2_note = t2_pending_note = note_name
                t2_freq = t2_pending_freq = freq
                t2_note_time = 0.0
                t2_guitar.pluck(get_t2_active_freq())
        elif ch == '[':
            t2_inst_idx = (t2_inst_idx - 1) % len(instrument_names)
            if not beat_enabled:
                t2_note_time = 0.0
                t2_guitar.pluck(get_t2_active_freq())
        elif ch == ']':
            t2_inst_idx = (t2_inst_idx + 1) % len(instrument_names)
            if not beat_enabled:
                t2_note_time = 0.0
                t2_guitar.pluck(get_t2_active_freq())
        elif ch == ';':
            t2_octave = max(-2, t2_octave - 1)
            if not beat_enabled:
                t2_guitar.pluck(get_t2_active_freq())
        elif ch == "'":
            t2_octave = min(2, t2_octave + 1)
            if not beat_enabled:
                t2_guitar.pluck(get_t2_active_freq())
        elif ch == '\\':
            vowel_idx = (vowel_idx + 1) % len(vowel_names)
        elif ch in ('1', '2', '3', '4'):
            idx = int(ch) - 1
            if idx < len(drum_pattern_names):
                drum_pat_idx = idx
                if not beat_enabled:
                    trigger_drum_step(0)
        elif ch == '7':
            t1_muted = not t1_muted
        elif ch == '8':
            t2_muted = not t2_muted
        elif ch == '9':
            t3_muted = not t3_muted
        elif ch == 'p':
            bend_enabled = not bend_enabled
            if not bend_enabled:
                t1_bend_semitones = 0.0
        elif ch == '0':
            t1_bend_semitones = 0.0
        elif ch in ('=', '+'):
            bpm = min(240.0, bpm + 5.0)
        elif ch in ('-', '_'):
            bpm = max(40.0, bpm - 5.0)
        elif ch in ('?', '/'):
            print_controls()
    elif key == keyboard.Key.right:
        t1_inst_idx = (t1_inst_idx + 1) % len(instrument_names)
        if not beat_enabled:
            t1_note_time = 0.0
            t1_guitar.pluck(get_t1_base_freq())
    elif key == keyboard.Key.left:
        t1_inst_idx = (t1_inst_idx - 1) % len(instrument_names)
        if not beat_enabled:
            t1_note_time = 0.0
            t1_guitar.pluck(get_t1_base_freq())
    elif key == keyboard.Key.up:
        t1_octave = min(2, t1_octave + 1)
        if not beat_enabled:
            t1_guitar.pluck(get_t1_base_freq())
    elif key == keyboard.Key.down:
        t1_octave = max(-2, t1_octave - 1)
        if not beat_enabled:
            t1_guitar.pluck(get_t1_base_freq())
    elif key == keyboard.Key.space:
        if not beat_enabled:
            t1_note_time = 0.0
            t2_note_time = 0.0
            t1_guitar.pluck(get_t1_base_freq())
            t2_guitar.pluck(get_t2_active_freq())
            trigger_drum_step(0)
    elif key == keyboard.Key.esc:
        plt.close('all')
        return False

def on_release(key):
    global alt_l_held, shift_r_held
    if key in (keyboard.Key.alt_l, keyboard.Key.alt):
        alt_l_held = False
        if not beat_enabled:
            t1_guitar.pluck(get_t1_base_freq())
    elif key == keyboard.Key.shift_r:
        shift_r_held = False
        if not beat_enabled:
            t1_guitar.pluck(get_t1_base_freq())

def main():
    # --- Set up the 4-Subplot Color-Coded Oscilloscope ---
    fig, axes = plt.subplots(4, 1, figsize=(11, 7.8), sharex=True)
    if fig.canvas.manager is not None:
        cid = fig.canvas.manager.key_press_handler_id
        if cid is not None:
            fig.canvas.mpl_disconnect(cid)

    fig.patch.set_facecolor("#121212")

    time_ms = np.arange(vis_length) / sample_rate * 1000
    track_configs = [
        (vis_t1,  "#00ffcc", "Track 1 (Lead)"),
        (vis_t2,  "#ff66cc", "Track 2 (Bass)"),
        (vis_t3,  "#ffaa00", "Track 3 (Drums)"),
        (vis_mix, "#ffffff", "Master Mix (Sum)"),
    ]

    lines = []
    labels = []
    for ax, (buf, color, name) in zip(axes, track_configs):
        ax.set_facecolor("#181818")
        ax.set_ylim(-1.05, 1.05)
        ax.set_xlim(0, time_ms[-1])
        ax.grid(True, color="#2a2a2a", linestyle="--")
        ax.tick_params(colors="#aaaaaa", labelsize=8)
        line, = ax.plot(time_ms, buf, color=color, linewidth=1.8, zorder=3)
        lbl = ax.text(
            0.01, 0.82, name, transform=ax.transAxes,
            color=color, fontsize=9, fontweight="bold", zorder=5
        )
        lines.append(line)
        labels.append(lbl)

    # Individual harmonic lines behind Track 1's main summed wave
    harmonic_colors = ["#ff5555", "#ffaa44", "#ffff55", "#55ff55", "#55aaff", "#aa66ff", "#ff66aa"]
    harmonic_lines = []
    for h_idx in range(num_harmonics):
        h_line, = axes[0].plot(
            time_ms,
            vis_t1_harmonics[h_idx],
            color=harmonic_colors[h_idx],
            linewidth=1.0,
            alpha=0.55,
            label=f"{h_idx + 1}f",
            zorder=2,
        )
        harmonic_lines.append(h_line)

    axes[0].legend(
        loc="upper right",
        ncol=7,
        fontsize=7,
        framealpha=0.25,
        facecolor="#121212",
        edgecolor="none",
        labelcolor="white",
    )

    axes[-1].set_xlabel("Time (milliseconds)", color="white", fontsize=9)
    fig.suptitle(
        "3-Track Live Synth  |  Beat Clock: [Tab]  |  BPM: [-/=]  |  Grooves: [1-4]  |  Vowel: [\\]  |  Mute: [7-9]",
        color="white",
        fontsize=10.5,
        fontweight="bold",
    )
    fig.subplots_adjust(left=0.07, right=0.98, top=0.92, bottom=0.08, hspace=0.18)

    last_label_texts = ["", "", "", ""]

    def update_plot(frame):
        for line, (buf, _, _) in zip(lines, track_configs):
            line.set_ydata(buf)

        raw_inst1 = instrument_names[t1_inst_idx]
        show_harms = not t1_muted and raw_inst1 != "Guitar"
        for h_idx, h_line in enumerate(harmonic_lines):
            h_line.set_visible(show_harms)
            if show_harms:
                h_line.set_ydata(vis_t1_harmonics[h_idx])

        raw_inst2 = instrument_names[t2_inst_idx]
        v_str = f" ({vowel_names[vowel_idx]})"

        inst1 = "MUTED" if t1_muted else (f"Voice{v_str}" if raw_inst1 == "Voice" else raw_inst1)
        inst2 = "MUTED" if t2_muted else (f"Voice{v_str}" if raw_inst2 == "Voice" else raw_inst2)
        pat3 = "MUTED" if t3_muted else f"[{drum_pat_idx + 1}] {drum_pattern_names[drum_pat_idx]}"

        t1_q = f"->{t1_pending_note}" if (beat_enabled and t1_pending_note != t1_note) else ""
        t2_q = f"->{t2_pending_note}" if (beat_enabled and t2_pending_note != t2_note) else ""
        beat_str = f"ON ({int(bpm)} BPM)" if beat_enabled else f"OFF ({int(bpm)} BPM)"
        bend_str = f"{t1_bend_semitones:+.2f} st" if bend_enabled else "OFF"

        new_texts = [
            (
                f"T1 Lead [{inst1}]  |  {t1_note}{t1_q} ({get_t1_active_freq():.1f} Hz)  |  "
                f"Oct: {t1_octave:+d}  |  Bend [P]: {bend_str}"
            ),
            f"T2 Bass [{inst2}]  |  {t2_note}{t2_q} ({get_t2_active_freq():.0f} Hz)  |  Oct: {t2_octave:+d}",
            f"T3 Drums {pat3}",
            f"Master Mix (T1 + T2 + T3 Superposition)  |  Beat Clock: {beat_str}",
        ]
        for idx, text in enumerate(new_texts):
            if text != last_label_texts[idx]:
                labels[idx].set_text(text)
                last_label_texts[idx] = text

        return [*lines, *harmonic_lines, *labels]

    print_controls()

    stream = sd.OutputStream(samplerate=sample_rate, blocksize=512, channels=1, callback=audio_callback)
    kb_listener = keyboard.Listener(on_press=on_press, on_release=on_release)
    mouse_listener = mouse.Listener(on_move=on_move, on_scroll=on_scroll, on_click=on_click)

    with stream:
        kb_listener.start()
        mouse_listener.start()
        ani = FuncAnimation(fig, update_plot, interval=50, blit=True, cache_frame_data=False)
        plt.show()
        kb_listener.stop()
        mouse_listener.stop()


if __name__ == "__main__":
    main()