import numpy as np
import pytest
from pynput.keyboard import Key, KeyCode
from pynput.mouse import Button

from py_sound import typing_melody as tm


@pytest.fixture(autouse=True)
def reset_state():
    tm.active_voices.clear()
    tm.held_keys.clear()
    tm.key_to_degree.clear()
    tm.scale_idx = 0
    tm.root_idx = 0
    tm.timbre_idx = 0
    tm.echo_enabled = True
    tm.echo_buf.fill(0.0)
    tm.echo_pos = 0
    tm.echo_prev = 0.0
    tm.echo_tail_samples = 0
    tm.paused = False
    tm.last_bass_step = 0
    tm.last_char = None
    tm.double_toggle = False
    tm.last_press_time = 0.0
    tm.last_degree = None
    tm.last_freq = None
    tm.backspace_dir = -1
    tm.delete_deg = None
    tm.delete_dir = 1
    tm.hold_degree = 0
    tm.hold_last_time = 0.0
    tm.scroll_last_time = 0.0
    tm.scroll_dir = 1
    tm.last_scroll_sign = 0
    tm.phrase_step = 0
    tm.randomize_keymap()
    yield
    tm.active_voices.clear()
    tm.held_keys.clear()


def test_all_scales_and_roots_populate_keymap():
    expected_keys = (
        tm.VOWELS
        + tm.COMMON_CONSONANTS
        + tm.RARE_LETTERS
        + tm.DIGITS
        + tm.OPERATORS
        + tm.PUNCTUATION
        + [ch for pair in tm.BRACKET_PAIRS for ch in pair]
    )
    for r_idx, (_, root_midi) in enumerate(tm.ROOT_KEYS):
        tm.root_idx = r_idx
        for s_idx, scale_name in enumerate(tm.SCALE_NAMES):
            tm.scale_idx = s_idx
            tm.randomize_keymap()
            for ch in expected_keys:
                assert ch in tm.key_to_degree
            assert tm.degree_to_freq(scale_name, 0) == pytest.approx(tm.midi_to_freq(root_midi))
            for open_ch, close_ch in tm.BRACKET_PAIRS:
                assert tm.key_to_degree[open_ch] > tm.key_to_degree[close_ch]


def test_polyphony_cap_evicts_oldest():
    for i in range(tm.MAX_VOICES + 5):
        tm.add_voice(220.0 + i * 10.0)
    assert len(tm.active_voices) == tm.MAX_VOICES
    assert tm.active_voices[0]["freq"] == pytest.approx(220.0 + 5 * 10.0)


def test_all_timbres_render_bounded_audio():
    out = np.zeros((tm.BLOCK_SIZE, 1), dtype=np.float64)
    for t_idx in range(len(tm.TIMBRES)):
        tm.active_voices.clear()
        tm.timbre_idx = t_idx
        tm.add_voice(440.0, duration=0.8, kind="bell", start_freq=392.0)
        for _ in range(5):
            tm.audio_callback(out, tm.BLOCK_SIZE, None, None)
            assert out.shape == (tm.BLOCK_SIZE, 1)
            assert np.all(np.isfinite(out))
            assert np.max(np.abs(out)) <= 1.0
            assert np.max(np.abs(out)) > 0.0


def test_idle_bypass_zeroes_output_without_echo():
    out = np.ones((tm.BLOCK_SIZE, 1), dtype=np.float64)
    tm.audio_callback(out, tm.BLOCK_SIZE, None, None)
    assert np.all(out == 0.0)


def test_phase_continuity_across_blocks():
    tm.echo_enabled = False
    tm.add_voice(440.0, duration=1.0, kind="bell", decay=1.0, attack_s=0.001)
    b1 = np.zeros((tm.BLOCK_SIZE, 1), dtype=np.float64)
    b2 = np.zeros((tm.BLOCK_SIZE, 1), dtype=np.float64)
    tm.audio_callback(b1, tm.BLOCK_SIZE, None, None)
    tm.audio_callback(b2, tm.BLOCK_SIZE, None, None)
    # 440 Hz max sample-to-sample step at 44.1 kHz is ~2*pi*440/44100 * gain (~0.015)
    assert abs(float(b2[0, 0] - b1[-1, 0])) < 0.03


def test_articulation_rules():
    op_dur, op_dec, _ = tm.choose_articulation("+", 0.25)
    punct_dur, punct_dec, _ = tm.choose_articulation(".", 0.25)
    assert op_dur < 0.3 and op_dec > 10.0
    assert punct_dur > 1.0 and punct_dec < 3.5


def test_backspace_bounces_upward_at_floor():
    tm.last_degree = 0
    freqs = []
    for _ in range(16):
        tm.on_press(Key.backspace)
        tm.on_release(Key.backspace)
        assert tm.last_freq is not None
        freqs.append(tm.last_freq)
    assert min(freqs) >= 125.0
    assert freqs[-1] > min(freqs)


def test_held_key_cascades_downward_and_wraps():
    k = KeyCode.from_char("e")
    tm.on_press(k)
    assert tm.last_freq is not None
    freqs = [tm.last_freq]
    for _ in range(12):
        tm.hold_last_time -= tm.HOLD_STEP_INTERVAL + 0.05
        tm.on_press(k)
        freqs.append(tm.last_freq)
    tm.on_release(k)
    assert len(set(round(f, 2) for f in freqs)) > 4
    assert min(freqs) >= 125.0


def test_ctrl_alt_hotkeys_and_shortcut_suppression():
    # Plain Ctrl+C should not trigger any sound
    tm.on_press(Key.ctrl_l)
    tm.on_press(KeyCode.from_char("c"))
    tm.on_release(KeyCode.from_char("c"))
    tm.on_release(Key.ctrl_l)
    assert len(tm.active_voices) == 0

    # Ctrl+Alt+F7 pauses and resumes; Ctrl+Alt+F8..F11 cycle controls
    tm.on_press(Key.ctrl_l)
    tm.on_press(Key.alt_l)

    tm.on_press(Key.f7)
    tm.on_release(Key.f7)
    assert tm.paused is True

    tm.on_press(Key.f8)
    tm.on_release(Key.f8)
    assert tm.root_idx == 1

    tm.on_press(Key.f10)
    tm.on_release(Key.f10)
    assert tm.timbre_idx == 1

    tm.on_press(Key.f11)
    tm.on_release(Key.f11)
    assert tm.echo_enabled is False

    tm.on_release(Key.ctrl_l)
    tm.on_release(Key.alt_l)

    # While paused, typing adds no voices
    tm.on_press(KeyCode.from_char("a"))
    tm.on_release(KeyCode.from_char("a"))
    assert len(tm.active_voices) == 0


def test_scroll_plays_and_respects_pause_and_throttle():
    # Plays even from silence, stepping up/down in scale
    tm.on_scroll(0, 0, 0, 1)
    assert len(tm.active_voices) == 1
    assert tm.last_degree == 0

    # Throttled immediate scroll should be ignored
    tm.on_scroll(0, 0, 0, 1)
    assert len(tm.active_voices) == 1

    # After throttle interval, scroll up steps up, scroll down steps down
    tm.scroll_last_time -= tm.SCROLL_STEP_INTERVAL + 0.02
    tm.on_scroll(0, 0, 0, 1)
    assert tm.last_degree == 1
    assert len(tm.active_voices) == 2

    tm.scroll_last_time -= tm.SCROLL_STEP_INTERVAL + 0.02
    tm.on_scroll(0, 0, 0, -1)
    assert tm.last_degree == 0
    assert len(tm.active_voices) == 3

    # Continuing to scroll up past max_deg (n + 1) bounces smoothly downward
    n = len(tm.SCALES[tm.SCALE_NAMES[tm.scale_idx]])
    for _ in range(n + 4):
        tm.scroll_last_time -= tm.SCROLL_STEP_INTERVAL + 0.02
        tm.on_scroll(0, 0, 0, 1)
    assert tm.last_degree <= n + 1
    assert tm.scroll_dir == -1

    # Paused state ignores scrolling
    count_before = len(tm.active_voices)
    tm.paused = True
    tm.scroll_last_time -= tm.SCROLL_STEP_INTERVAL + 0.02
    tm.on_scroll(0, 0, 0, 1)
    assert len(tm.active_voices) == count_before


def test_mouse_click_plays_tock():
    # Release events should not trigger a sound
    tm.on_click(0, 0, Button.left, False)
    assert len(tm.active_voices) == 0

    tm.on_press(KeyCode.from_char("e"))
    tm.on_release(KeyCode.from_char("e"))
    melody_freq = tm.last_freq
    assert melody_freq is not None
    tm.active_voices.clear()

    for btn in (Button.left, Button.right, Button.middle):
        tm.on_click(0, 0, btn, True)
    assert len(tm.active_voices) == 3
    # Each mouse button has a distinct timbre and sits in the bass register below the melody
    assert len({v["kind"] for v in tm.active_voices}) == 3
    assert len({round(v["freq"], 2) for v in tm.active_voices}) == 3
    assert all(v["freq"] < melody_freq for v in tm.active_voices)

    out = np.zeros((tm.BLOCK_SIZE, 1), dtype=np.float64)
    tm.audio_callback(out, tm.BLOCK_SIZE, None, None)
    assert np.all(np.isfinite(out))
    assert np.max(np.abs(out)) > 0.0

    # Paused state ignores clicks
    tm.active_voices.clear()
    tm.paused = True
    tm.on_click(0, 0, Button.left, True)
    assert len(tm.active_voices) == 0


def test_every_voice_fades_in_and_out_smoothly():
    for kind in ("bell", "warm", "tap", "tock"):
        voice = {
            "freq": 440.0,
            "start_freq": 440.0,
            "phase": 0.0,
            "t": 0.0,
            "duration": 0.14,
            "gain": 0.20,
            "kind": kind,
            "decay": 4.0,
            "attack_s": 0.014,
        }
        total_samples = int(tm.SAMPLE_RATE * 0.14)
        rendered = tm.render_voice(voice, total_samples)
        assert rendered[0] == pytest.approx(0.0, abs=1e-6)
        assert abs(float(rendered[-1])) < 0.005


def test_phrase_swell_ramps_over_keystrokes_and_resets_after_pause():
    gains = [tm.next_phrase_gain(0.1) for _ in range(tm.PHRASE_RAMP_STEPS + 1)]
    assert gains[0] == pytest.approx(0.12)
    assert gains[-1] == pytest.approx(1.0)
    assert all(gains[i] <= gains[i + 1] for i in range(len(gains) - 1))

    # After a long idle gap, phrase swell resets back to quiet 0.12x
    assert tm.next_phrase_gain(tm.PHRASE_RESET_SECS + 0.5) == pytest.approx(0.12)


def test_held_delete_and_backspace_repeat():
    tm.on_press(Key.delete)
    assert len(tm.active_voices) == 1
    for _ in range(3):
        tm.hold_last_time -= tm.HOLD_STEP_INTERVAL + 0.02
        tm.on_press(Key.delete)
    tm.on_release(Key.delete)
    assert len(tm.active_voices) == 4
    assert len({round(v["freq"], 2) for v in tm.active_voices}) == 4

    tm.active_voices.clear()
    tm.on_press(Key.backspace)
    for _ in range(3):
        tm.hold_last_time -= tm.HOLD_STEP_INTERVAL + 0.02
        tm.on_press(Key.backspace)
    tm.on_release(Key.backspace)
    assert len(tm.active_voices) == 4


def test_chording_opportunities():
    # Shift + letter adds a harmony voice
    tm.on_press(Key.shift_l)
    tm.active_voices.clear()
    tm.on_press(KeyCode.from_char("A"))
    tm.on_release(KeyCode.from_char("A"))
    tm.on_release(Key.shift_l)
    assert len(tm.active_voices) == 2

    # Punctuation cadences (., !, ?) add 2 chord voices on top of the note
    for p in (".", "!", "?"):
        tm.active_voices.clear()
        tm.on_press(KeyCode.from_char(p))
        tm.on_release(KeyCode.from_char(p))
        assert len(tm.active_voices) == 3

    # Tab plays a 2-note dyad
    tm.active_voices.clear()
    tm.on_press(Key.tab)
    tm.on_release(Key.tab)
    assert len(tm.active_voices) == 2

    # First Space (bar start) layers a fifth pad on top of the bass pulse
    tm.active_voices.clear()
    tm.on_press(Key.space)
    tm.on_release(Key.space)
    assert len(tm.active_voices) == 2


def test_randomize_startup_preset_picks_valid_indices():
    for _ in range(10):
        tm.randomize_startup_preset()
        assert 0 <= tm.scale_idx < len(tm.SCALE_NAMES)
        assert 0 <= tm.root_idx < len(tm.ROOT_KEYS)
        assert 0 <= tm.timbre_idx < len(tm.TIMBRES)
        assert len(tm.key_to_degree) > 0
