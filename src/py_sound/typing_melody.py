import random
import threading
import time
import numpy as np
import sounddevice as sd
from pynput import keyboard, mouse

SAMPLE_RATE = 44100
BLOCK_SIZE = 512
MAX_VOICES = 20

# Feel & articulation tuning
SUSTAIN_CHANCE = 0.22
SLUR_CHANCE = 0.70
SLUR_RATE = 28.0  # Higher = faster pitch glide
HOLD_STEP_INTERVAL = 0.14  # Seconds between notes in held-key downward scale
SCROLL_STEP_INTERVAL = 0.11  # Seconds between scroll-wheel melody continuation notes
PHRASE_RAMP_STEPS = 12       # Number of inputs to swell from quiet to full volume
PHRASE_RESET_SECS = 1.75      # Idle gap that resets the phrase swell

# Musical scales (semitone offsets from root) so every key harmonizes
SCALES = {
    "Major Pentatonic": [0, 2, 4, 7, 9],
    "Minor Pentatonic": [0, 3, 5, 7, 10],
    "Lydian":           [0, 2, 4, 6, 7, 9, 11],
    "Dorian":           [0, 2, 3, 5, 7, 9, 10],
    "Hirajoshi":        [0, 2, 3, 7, 8],
    "Blues":            [0, 3, 5, 6, 7, 10],
}
SCALE_NAMES = list(SCALES.keys())
ROOT_KEYS = [("C4", 60), ("D4", 62), ("E4", 64), ("F4", 65), ("G4", 67), ("A3", 57), ("Bb3", 58)]
TIMBRES = ["Bell", "Rhodes", "Harp", "Flute"]

# Character groups shaped by English & programming frequency/function
VOWELS = list("eaoiu")
COMMON_CONSONANTS = list("tnshrdlcmwfgypb")
RARE_LETTERS = list("vkjxqz")
DIGITS = list("0123456789")
BRACKET_PAIRS = [("(", ")"), ("[", "]"), ("{", "}")]
OPERATORS = list("=+-*/<>!&|^~%@#")
PUNCTUATION = list(",.;:'\"\\?`")

voices_lock = threading.Lock()
active_voices: list[dict] = []
held_keys: set[object] = set()
key_to_degree: dict[str, int] = {}
scale_idx = 0
root_idx = 0
timbre_idx = 0
echo_enabled = True
last_bass_step = 0
last_char: str | None = None
double_toggle = False
last_press_time = 0.0
last_degree: int | None = None
last_freq: float | None = None
backspace_dir = -1
delete_deg: int | None = None
delete_dir = 1
hold_degree = 0
hold_last_time = 0.0
scroll_last_time = 0.0
scroll_dir = 1
last_scroll_sign = 0
phrase_step = 0

# Lightweight 320 ms warm feedback echo ring buffer
ECHO_LEN = int(SAMPLE_RATE * 0.32)
echo_buf = np.zeros(ECHO_LEN, dtype=np.float64)
echo_pos = 0
echo_prev = 0.0
echo_tail_samples = 0
paused = False

CTRL_KEYS = {keyboard.Key.ctrl, keyboard.Key.ctrl_l, keyboard.Key.ctrl_r}
ALT_KEYS = {keyboard.Key.alt, keyboard.Key.alt_l, keyboard.Key.alt_r, keyboard.Key.alt_gr}
SHIFT_KEYS = {keyboard.Key.shift, keyboard.Key.shift_l, keyboard.Key.shift_r}


def is_ctrl_held() -> bool:
    return any(k in held_keys for k in CTRL_KEYS)


def is_alt_held() -> bool:
    return any(k in held_keys for k in ALT_KEYS)


def is_shift_held() -> bool:
    return any(k in held_keys for k in SHIFT_KEYS)


def current_root_midi() -> int:
    return ROOT_KEYS[root_idx][1]


def midi_to_freq(midi_note: int) -> float:
    return 440.0 * (2.0 ** ((midi_note - 69) / 12.0))


def degree_to_freq(scale_name: str, degree: int) -> float:
    """Maps an integer scale degree (0 = current root) to a frequency."""
    intervals = SCALES[scale_name]
    n = len(intervals)
    oct_shift, idx = divmod(degree, n)
    return midi_to_freq(current_root_midi() + oct_shift * 12 + intervals[idx])


def randomize_keymap() -> None:
    """Assigns keys to scale degrees by English/code role for stepwise, melodic flow."""
    scale_name = SCALE_NAMES[scale_idx]
    n = len(SCALES[scale_name])
    key_to_degree.clear()

    # Vowels anchor on chord/stable tones across the core singing range (C4..G5)
    chord_degrees = [0, 2, 3, n, n + 2]
    random.shuffle(chord_degrees)
    for ch, deg in zip(VOWELS, chord_degrees):
        key_to_degree[ch] = deg

    # Frequent consonants sit on stepwise neighbors around the core range (A3..A5)
    neighbor_pool = list(range(-1, n + 4))
    random.shuffle(neighbor_pool)
    for idx, ch in enumerate(COMMON_CONSONANTS):
        key_to_degree[ch] = neighbor_pool[idx % len(neighbor_pool)]

    # Rare letters add expressive high/low leaps
    leap_pool = [-3, -2, n + 4, n + 5, n + 6, n + 7]
    random.shuffle(leap_pool)
    for ch, deg in zip(RARE_LETTERS, leap_pool):
        key_to_degree[ch] = deg

    # Digits form an ascending scale run
    for idx, ch in enumerate(DIGITS):
        key_to_degree[ch] = idx

    # Opening brackets step up, closing brackets resolve down
    for idx, (open_ch, close_ch) in enumerate(BRACKET_PAIRS):
        base = n + 1 + idx
        key_to_degree[open_ch] = base + 2
        key_to_degree[close_ch] = base

    # Operators sparkle in the upper octave
    for idx, ch in enumerate(OPERATORS):
        key_to_degree[ch] = n + 3 + (idx % 5)

    # Punctuation provides gentle mid-register cadence notes (period resolves to tonic)
    punct_degrees = [1, 0, 2, 3, 4, n, n - 1, n + 1, -1]
    for ch, deg in zip(PUNCTUATION, punct_degrees):
        key_to_degree[ch] = deg

    root_name = ROOT_KEYS[root_idx][0]
    print(f"[Scale: {scale_name} | Root: {root_name} | Timbre: {TIMBRES[timbre_idx]}] Loaded keymap.")


def add_voice(
    freq: float,
    duration: float = 0.65,
    gain: float = 0.21,
    kind: str = "bell",
    decay: float = 5.2,
    start_freq: float | None = None,
    attack_s: float = 0.014,
) -> None:
    voice = {
        "freq": freq,
        "start_freq": start_freq if start_freq is not None else freq,
        "phase": 0.0,
        "t": 0.0,
        "duration": duration,
        "gain": gain,
        "kind": kind,
        "decay": decay,
        "attack_s": attack_s,
    }
    with voices_lock:
        if len(active_voices) >= MAX_VOICES:
            active_voices.pop(0)
        active_voices.append(voice)


def trigger_space_pulse(dt: float = 0.2) -> None:
    global last_bass_step
    intervals = SCALES[SCALE_NAMES[scale_idx]]
    # Cycle through low root/fifth/fourth bass notes on word boundaries
    bass_choices = [intervals[0], intervals[min(3, len(intervals) - 1)], intervals[min(2, len(intervals) - 1)]]
    midi_note = current_root_midi() - 12 + bass_choices[last_bass_step % len(bass_choices)]
    is_bar_start = (last_bass_step % 4) == 0
    last_bass_step += 1
    p_gain = next_phrase_gain(dt)
    add_voice(midi_to_freq(midi_note), duration=0.95, gain=0.23 * p_gain, kind="warm", decay=3.4, attack_s=0.018)
    if is_bar_start:
        # Gentle fifth pad every 4th Space for a floating chord bed
        add_voice(midi_to_freq(midi_note + 7), duration=1.20, gain=0.09 * p_gain, kind="warm", decay=2.6, attack_s=0.035)


def trigger_enter_chord(dt: float = 0.2) -> None:
    intervals = SCALES[SCALE_NAMES[scale_idx]]
    chord_steps = [intervals[0], intervals[2 % len(intervals)], intervals[3 % len(intervals)]]
    root_midi = current_root_midi()
    p_gain = next_phrase_gain(dt)
    for idx, step in enumerate(chord_steps):
        add_voice(
            midi_to_freq(root_midi + step + (12 if idx == 2 else 0)),
            duration=1.50,
            gain=0.13 * p_gain,
            kind="bell",
            decay=2.2,
            attack_s=0.025,
        )


def render_voice(voice: dict, frames: int) -> np.ndarray:
    t = voice["t"] + np.arange(frames, dtype=np.float64) / SAMPLE_RATE
    kind = voice["kind"]
    freq = voice["freq"]
    start_freq = voice["start_freq"]
    phase = voice["phase"]
    attack = np.minimum(t / voice["attack_s"], 1.0)

    if start_freq != freq:
        # Smooth exponential pitch glide (slur) from previous note into target note
        inst_freqs = freq + (start_freq - freq) * np.exp(-SLUR_RATE * t)
        incs = 2.0 * np.pi * inst_freqs / SAMPLE_RATE
        phases = phase + np.cumsum(incs)
        voice["phase"] = float(phases[-1] % (2.0 * np.pi))
    else:
        inc = 2.0 * np.pi * freq / SAMPLE_RATE
        phases = phase + np.arange(frames, dtype=np.float64) * inc
        voice["phase"] = float((phase + frames * inc) % (2.0 * np.pi))

    if kind == "warm":
        env = attack * np.exp(-voice["decay"] * t)
        wave = (0.78 * np.sin(phases) + 0.22 * np.sin(2.0 * phases)) * env
    elif kind == "tap":
        env = attack * np.exp(-20.0 * t)
        wave = np.sin(phases) * env
    elif kind == "tock":
        # Soft tuned hand-drum / bass thump (paired with gentle pitch drop via start_freq)
        wave = (0.85 * np.sin(phases) + 0.15 * np.sin(2.0 * phases)) * attack * np.exp(-voice["decay"] * t)
    elif kind == "bass_pluck":
        # Muted upright / plucked bass string for middle click
        overtone_env = attack * np.exp(-16.0 * t)
        wave = (
            0.60 * np.sin(phases) * attack * np.exp(-voice["decay"] * t)
            + 0.28 * np.sin(2.0 * phases) * overtone_env
            + 0.12 * np.sin(3.0 * phases) * overtone_env
        )
    else:
        timbre = TIMBRES[timbre_idx]
        env = attack * np.exp(-voice["decay"] * t)
        if timbre == "Rhodes":
            # Warm detuned chorus electric piano + 4.5 Hz tremolo + soft tine ping
            tine_env = attack * np.exp(-18.0 * t)
            tremolo = 1.0 - 0.18 * (0.5 - 0.5 * np.cos(2.0 * np.pi * 4.5 * t))
            chorus = 0.50 * np.sin(phases) + 0.38 * np.sin(1.0035 * phases)
            wave = (chorus * env + 0.14 * np.sin(2.0 * phases) * tine_env) * tremolo
        elif timbre == "Harp":
            # Woody 6-harmonic plucked string: upper harmonics damp faster than fundamental
            h_weights = (0.46, 0.24, 0.14, 0.08, 0.05, 0.03)
            wave = np.zeros(frames, dtype=np.float64)
            for idx, w in enumerate(h_weights, start=1):
                h_env = attack * np.exp(-(voice["decay"] + (idx - 1) * 3.2) * t)
                wave += w * np.sin(idx * phases) * h_env
        elif timbre == "Flute":
            # Slow-blooming hollow woodwind (odd harmonics 1f/3f/5f + vibrato + soft breath)
            flute_attack = np.minimum(t / max(voice["attack_s"], 0.050), 1.0)
            flute_env = flute_attack * np.exp(-min(voice["decay"], 3.8) * t)
            vib = 0.08 * np.minimum(t / 0.10, 1.0) * np.sin(2.0 * np.pi * 5.2 * t)
            p_vib = phases + vib
            breath = np.random.uniform(-1.0, 1.0, frames) * 0.035 * np.exp(-22.0 * t)
            wave = (0.76 * np.sin(p_vib) + 0.18 * np.sin(3.0 * p_vib) + 0.06 * np.sin(5.0 * p_vib)) * flute_env + breath
        else:
            # Glassy Bell / Kalimba with fast-decaying 5.04f shimmer partial
            shimmer_env = attack * np.exp(-max(voice["decay"] * 3.5, 16.0) * t)
            bright_env = attack * np.exp(-max(voice["decay"] * 2.0, 10.0) * t)
            wave = (
                0.66 * np.sin(phases) * env
                + 0.18 * np.sin(2.0 * phases) * bright_env
                + 0.08 * np.sin(3.0 * phases) * bright_env
                + 0.08 * np.sin(5.04 * phases) * shimmer_env
            )

    fade_out_s = min(0.025, 0.25 * voice["duration"])
    release = np.clip((voice["duration"] - t) / fade_out_s, 0.0, 1.0)

    voice["t"] += frames / SAMPLE_RATE
    return wave * release * voice["gain"]


def apply_echo(dry: np.ndarray) -> np.ndarray:
    """Applies a gentle 320 ms low-passed feedback echo from a ring buffer."""
    global echo_pos, echo_prev
    n = len(dry)
    end = echo_pos + n
    if end <= ECHO_LEN:
        delayed = echo_buf[echo_pos:end].copy()
    else:
        first = ECHO_LEN - echo_pos
        delayed = np.concatenate((echo_buf[echo_pos:], echo_buf[: n - first]))

    # Gentle 1-pole low-pass on feedback so echoes fade warmly
    feedback = np.empty(n, dtype=np.float64)
    prev = echo_prev
    src = dry + 0.34 * delayed
    for i in range(n):
        prev = 0.55 * prev + 0.45 * src[i]
        feedback[i] = prev
    echo_prev = prev

    if end <= ECHO_LEN:
        echo_buf[echo_pos:end] = feedback
    else:
        first = ECHO_LEN - echo_pos
        echo_buf[echo_pos:] = feedback[:first]
        echo_buf[: n - first] = feedback[first:]
    echo_pos = end % ECHO_LEN

    return dry + 0.25 * delayed


def audio_callback(outdata, frames, time_info, status) -> None:
    global echo_tail_samples

    with voices_lock:
        has_voices = bool(active_voices)
        if not has_voices and (not echo_enabled or echo_tail_samples <= 0):
            outdata.fill(0.0)
            return

        mix = np.zeros(frames, dtype=np.float64)
        if has_voices:
            remaining = []
            for voice in active_voices:
                mix += render_voice(voice, frames)
                if voice["t"] < voice["duration"]:
                    remaining.append(voice)
            active_voices[:] = remaining
            echo_tail_samples = int(SAMPLE_RATE * 2.0)
        else:
            echo_tail_samples = max(0, echo_tail_samples - frames)

    if echo_enabled:
        mix = apply_echo(mix)

    outdata[:, 0] = np.tanh(mix)


stop_event = threading.Event()


def choose_articulation(ch: str, dt: float) -> tuple[float, float, float]:
    """Returns (duration, decay, attack_s) tuned for a flowing sound with staccato/sustain contrast."""
    if ch in OPERATORS:
        return 0.20, 14.0, 0.008  # Crisp staccato for operators
    if ch in PUNCTUATION or ch in (")", "]", "}"):
        return random.uniform(1.4, 2.2), random.uniform(1.9, 2.5), 0.022
    if random.random() < SUSTAIN_CHANCE:
        # Random overlapping sustain (1.6s - 3.0s) independent of typing speed
        return random.uniform(1.6, 3.0), random.uniform(1.5, 2.2), 0.024
    if dt > 0.38:
        return random.uniform(1.3, 1.9), 2.3, 0.022  # Sustain after a pause
    if dt < 0.09 or (ch in COMMON_CONSONANTS and random.random() < 0.14):
        return 0.22, 12.0, 0.010  # Gentle staccato on rapid bursts
    return 0.70, 4.8, 0.016        # Flowing default bell articulation


def next_phrase_gain(dt: float) -> float:
    """Swells volume from 0.12x (-18 dB) to 1.0x over PHRASE_RAMP_STEPS."""
    global phrase_step
    if dt > PHRASE_RESET_SECS:
        phrase_step = 0
    t_norm = min(phrase_step / PHRASE_RAMP_STEPS, 1.0)
    gain_scale = 0.12 + 0.88 * (t_norm ** 1.5)
    phrase_step = min(phrase_step + 1, PHRASE_RAMP_STEPS)
    return gain_scale


def trigger_backspace(scale_name: str, dt: float) -> None:
    global last_degree, last_freq, backspace_dir
    n = len(SCALES[scale_name])
    min_deg, max_deg = -n, n + 2
    deg = (last_degree + backspace_dir) if last_degree is not None else 0
    if deg <= min_deg:
        deg = min_deg
        backspace_dir = 1
    elif deg >= max_deg:
        deg = max_deg
        backspace_dir = -1
    freq = degree_to_freq(scale_name, deg)
    start_freq = last_freq if (dt < 0.18 and last_freq is not None) else None
    add_voice(
        freq,
        duration=0.40,
        gain=0.14 * next_phrase_gain(dt),
        kind="warm",
        decay=6.0,
        start_freq=start_freq,
        attack_s=0.020,
    )
    last_degree = deg
    last_freq = freq


def trigger_delete(scale_name: str, dt: float) -> None:
    global last_freq, delete_deg, delete_dir
    n = len(SCALES[scale_name])
    min_deg, max_deg = -n, 0
    if delete_deg is None:
        deg = min_deg + 2
    else:
        deg = delete_deg + delete_dir
        if deg >= max_deg:
            deg = max_deg
            delete_dir = -1
        elif deg <= min_deg:
            deg = min_deg
            delete_dir = 1
    freq = degree_to_freq(scale_name, deg)
    start_freq = last_freq if (dt < 0.18 and last_freq is not None) else None
    add_voice(
        freq,
        duration=0.50,
        gain=0.16 * next_phrase_gain(dt),
        kind="warm",
        decay=4.8,
        start_freq=start_freq,
        attack_s=0.018,
    )
    delete_deg = deg
    last_freq = freq


def on_press(key) -> bool | None:
    global scale_idx, root_idx, timbre_idx, echo_enabled, paused
    global last_char, double_toggle, last_press_time, last_degree, last_freq, backspace_dir
    global hold_degree, hold_last_time

    now = time.monotonic()
    scale_name = SCALE_NAMES[scale_idx]

    if key in held_keys:
        if paused or is_ctrl_held() or is_alt_held():
            return None
        if (now - hold_last_time) < HOLD_STEP_INTERVAL:
            return None
        if key == keyboard.Key.backspace:
            hold_last_time = now
            trigger_backspace(scale_name, HOLD_STEP_INTERVAL)
        elif key == keyboard.Key.delete:
            hold_last_time = now
            trigger_delete(scale_name, HOLD_STEP_INTERVAL)
        elif hasattr(key, "char") and key.char:
            hold_last_time = now
            n = len(SCALES[scale_name])
            hold_degree -= 1
            if hold_degree < -n:
                hold_degree = n + 3
            freq = degree_to_freq(scale_name, hold_degree)
            add_voice(
                freq,
                duration=0.45,
                gain=0.17 * next_phrase_gain(HOLD_STEP_INTERVAL),
                kind="bell",
                decay=5.5,
                start_freq=last_freq,
                attack_s=0.020,
            )
            last_degree = hold_degree
            last_freq = freq
        return None
    held_keys.add(key)

    if is_ctrl_held() and is_alt_held():
        if key == keyboard.Key.f7:
            paused = not paused
            print(f"[{'PAUSED' if paused else 'RESUMED'}]")
            return None
        if key == keyboard.Key.f8:
            root_idx = (root_idx + 1) % len(ROOT_KEYS)
            print(f"[Root Key: {ROOT_KEYS[root_idx][0]}]")
            return None
        if key == keyboard.Key.f9:
            scale_idx = (scale_idx + 1) % len(SCALE_NAMES)
            randomize_keymap()
            return None
        if key == keyboard.Key.f10:
            timbre_idx = (timbre_idx + 1) % len(TIMBRES)
            print(f"[Timbre: {TIMBRES[timbre_idx]}]")
            return None
        if key == keyboard.Key.f11:
            echo_enabled = not echo_enabled
            print(f"[Echo: {'ON' if echo_enabled else 'OFF'}]")
            return None
        if key == keyboard.Key.f12:
            stop_event.set()
            return False
        return None

    # Ignore sounds while paused or during Ctrl/Alt app shortcuts (Ctrl+C, Alt+Tab, etc.)
    if paused or is_ctrl_held() or is_alt_held():
        return None

    dt = now - last_press_time if last_press_time > 0.0 else PHRASE_RESET_SECS + 1.0
    last_press_time = now
    hold_last_time = now

    if key == keyboard.Key.space:
        last_char = None
        trigger_space_pulse(dt)
    elif key == keyboard.Key.enter:
        last_char = None
        trigger_enter_chord(dt)
    elif key == keyboard.Key.tab:
        last_char = None
        p_gain = next_phrase_gain(dt)
        n = len(SCALES[scale_name])
        for step in (n, n + 3):
            add_voice(degree_to_freq(scale_name, step), duration=0.55, gain=0.11 * p_gain, kind="bell", decay=4.8, attack_s=0.016)
    elif key == keyboard.Key.backspace:
        last_char = None
        trigger_backspace(scale_name, dt)
    elif key == keyboard.Key.delete:
        last_char = None
        trigger_delete(scale_name, dt)
    elif hasattr(key, "char") and key.char:
        ch = key.char.lower()
        degree = key_to_degree.get(ch)
        if degree is None:
            degree = (ord(ch) % 10) - 1
            key_to_degree[ch] = degree

        # Gentle melodic turn when typing double letters (ll, ee, ss, ==)
        if ch == last_char:
            double_toggle = not double_toggle
            degree += 1 if double_toggle else -1
        last_char = ch

        duration, decay, attack_s = choose_articulation(ch, dt)
        freq = degree_to_freq(scale_name, degree)

        # Slur (pitch glide + soft attack) on quick consecutive keystrokes
        use_slur = dt < 0.14 and last_freq is not None and random.random() < SLUR_CHANCE
        start_freq = last_freq if use_slur else None
        if use_slur:
            attack_s = max(attack_s, 0.024)

        p_gain = next_phrase_gain(dt)
        add_voice(
            freq,
            duration=duration,
            gain=0.21 * p_gain,
            kind="bell",
            decay=decay,
            start_freq=start_freq,
            attack_s=attack_s,
        )

        # Chording opportunities: punctuation cadences, Shift harmony, or fast two-hand rolls
        n = len(SCALES[scale_name])
        if ch in (".", "!", "?"):
            cadence = (0, 2) if ch == "." else ((3, n) if ch == "!" else (1, 4))
            for c_deg in cadence:
                add_voice(degree_to_freq(scale_name, c_deg), duration=1.55, gain=0.11 * p_gain, kind="bell", decay=2.2, attack_s=0.025)
        elif is_shift_held():
            harm_deg = degree + (3 if random.random() < 0.4 else 2)
            add_voice(degree_to_freq(scale_name, harm_deg), duration=max(duration, 0.75), gain=0.11 * p_gain, kind="bell", decay=min(decay, 4.5), attack_s=0.022)
        elif dt < 0.045:
            add_voice(degree_to_freq(scale_name, degree + 3), duration=0.65, gain=0.08 * p_gain, kind="bell", decay=4.5, attack_s=0.024)

        last_degree = degree
        last_freq = freq
        hold_degree = degree
        backspace_dir = -1
    else:
        last_char = None
        # Modifier / navigation / function keys get a subtle high harmonic tap
        degree = len(SCALES[scale_name]) + 4 + (hash(key) % 4)
        freq = degree_to_freq(scale_name, degree)
        add_voice(freq, duration=0.22, gain=0.09 * next_phrase_gain(dt), kind="tap", attack_s=0.010)

    return None


def on_release(key) -> None:
    held_keys.discard(key)


def on_scroll(x, y, dx, dy) -> None:
    """Steps up/down the active scale on scroll, bouncing smoothly within a warm range."""
    global scroll_last_time, scroll_dir, last_scroll_sign, last_degree, last_freq

    if paused or dy == 0:
        return

    now = time.monotonic()
    if now - scroll_last_time < SCROLL_STEP_INTERVAL:
        return
    scroll_last_time = now

    with voices_lock:
        has_active = bool(active_voices)

    scale_name = SCALE_NAMES[scale_idx]
    n = len(SCALES[scale_name])
    sign = 1 if dy > 0 else -1
    if sign != last_scroll_sign:
        scroll_dir = sign
        last_scroll_sign = sign

    deg = (last_degree + scroll_dir) if last_degree is not None else 0
    # Bounce smoothly inside a warm range (C3 .. ~D5) without jumping octaves
    min_deg, max_deg = -n, n + 1
    if deg >= max_deg:
        deg = max_deg
        scroll_dir = -1
    elif deg <= min_deg:
        deg = min_deg
        scroll_dir = 1

    freq = degree_to_freq(scale_name, deg)
    add_voice(
        freq,
        duration=0.55,
        gain=0.15 if has_active else 0.11,
        kind="bell",
        decay=5.2,
        start_freq=last_freq if has_active else None,
        attack_s=0.022 if has_active else 0.032,
    )
    last_degree = deg
    last_freq = freq


def on_click(x, y, button, pressed) -> None:
    """Plays a distinct bass complement to the most recent note for each mouse button."""
    if paused or not pressed:
        return

    scale_name = SCALE_NAMES[scale_idx]
    n = len(SCALES[scale_name])
    anchor = last_degree if last_degree is not None else 0
    # Keep bass complements 1-2 octaves below the melody (C2..B3 range)
    min_bass, max_bass = -2 * n, -1
    gain_scale = next_phrase_gain(0.2)

    if button == mouse.Button.right:
        # Deep sustained fifth-below bass pad
        deg = max(min_bass, min(max_bass, anchor - n - 2))
        freq = degree_to_freq(scale_name, deg)
        add_voice(freq, duration=0.24, gain=0.18 * gain_scale, kind="warm", decay=10.5, attack_s=0.012)
    elif button == mouse.Button.middle:
        # Muted upright-bass pluck a step above the octave bass
        deg = max(min_bass, min(0, anchor - n + 1))
        freq = degree_to_freq(scale_name, deg)
        add_voice(freq, duration=0.20, gain=0.18 * gain_scale, kind="bass_pluck", decay=13.0, attack_s=0.008)
    else:
        # Left click: soft octave-below hand-drum thump
        deg = max(min_bass, min(max_bass, anchor - n))
        freq = degree_to_freq(scale_name, deg)
        add_voice(
            freq,
            duration=0.16,
            gain=0.18 * gain_scale,
            kind="tock",
            decay=16.0,
            start_freq=freq * 1.20,
            attack_s=0.010,
        )


def randomize_startup_preset() -> None:
    """Picks a random scale, root key, and timbre, then builds the keymap."""
    global scale_idx, root_idx, timbre_idx
    scale_idx = random.randrange(len(SCALE_NAMES))
    root_idx = random.randrange(len(ROOT_KEYS))
    timbre_idx = random.randrange(len(TIMBRES))
    randomize_keymap()


def main() -> None:
    randomize_startup_preset()
    print("Typing Melody Maker is active (no GUI, minimal CPU).")
    print(
        f"  Active preset: Scale={SCALE_NAMES[scale_idx]} | "
        f"Root={ROOT_KEYS[root_idx][0]} | "
        f"Timbre={TIMBRES[timbre_idx]} | "
        f"Echo={'ON' if echo_enabled else 'OFF'}"
    )
    print("  Space = bass pulse (+ 5th pad every 4th) | Enter = chord | Tab = 5th dyad")
    print("  Backspace = step back (bounces) | Delete = low bass scale")
    print("  Shift + key / . ! ? / fast rolls = harmony & cadences")
    print("  Scroll = step melody up/down | Click = distinct bass complement (L/R/M)")
    print("  [Ctrl+Alt+F7] Pause/Resume | [Ctrl+Alt+F8] Root Key | [Ctrl+Alt+F9] Scale")
    print("  [Ctrl+Alt+F10] Timbre      | [Ctrl+Alt+F11] Echo    | [Ctrl+Alt+F12] or [Ctrl+C] Quit\n")

    stream = sd.OutputStream(
        samplerate=SAMPLE_RATE,
        blocksize=BLOCK_SIZE,
        channels=1,
        callback=audio_callback,
    )
    listener = keyboard.Listener(on_press=on_press, on_release=on_release)
    mouse_listener = mouse.Listener(on_scroll=on_scroll, on_click=on_click)

    with stream:
        listener.start()
        mouse_listener.start()
        try:
            while not stop_event.is_set():
                time.sleep(0.1)
        except KeyboardInterrupt:
            pass
        finally:
            listener.stop()
            mouse_listener.stop()


if __name__ == "__main__":
    main()
