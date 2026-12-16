import numpy as np
import pytest
from pynput.keyboard import Key, KeyCode

from py_sound import sound_explorations as se


@pytest.fixture(autouse=True)
def reset_synth_state():
    se.t1_freq = 440.0
    se.t1_note = "A4"
    se.t1_pending_freq = 440.0
    se.t1_pending_note = "A4"
    se.t1_phase = 0.0
    se.t1_note_time = 0.0
    se.t1_inst_idx = 5  # Voice
    se.t1_octave = 0
    se.t1_muted = False
    se.bend_enabled = True
    se.t1_bend_semitones = 0.0
    se.alt_l_held = False
    se.shift_r_held = False

    se.t2_freq = 220.0
    se.t2_note = "A3"
    se.t2_pending_freq = 220.0
    se.t2_pending_note = "A3"
    se.t2_phase = 0.0
    se.t2_note_time = 0.0
    se.t2_inst_idx = 3  # Organ
    se.t2_octave = 0
    se.t2_muted = False

    se.t3_muted = False
    se.drum_pat_idx = 0
    se.beat_enabled = False
    se.bpm = 120.0
    se.beat_samples = 0
    se.step_index = 0
    se.vowel_idx = 0
    se.t1_guitar.pluck(se.t1_freq)
    se.t2_guitar.pluck(se.t2_freq)
    yield


def test_big_bass_808_pattern():
    pat = se.DRUM_PATTERNS["Big Bass"]
    assert pat["sub_bass"] is True
    assert {0, 2, 4, 6}.issubset(pat["kick"])
    assert pat["snare"] == set()
    assert pat["hat"] == set()


def test_all_instruments_render_bounded_audio():
    out = np.zeros((512, 1), dtype=np.float64)
    for idx in range(len(se.instrument_names)):
        se.t1_inst_idx = idx
        se.t1_note_time = 0.0
        se.t1_guitar.pluck(440.0)
        se.audio_callback(out, 512, None, None)
        assert out.shape == (512, 1)
        assert np.all(np.isfinite(out))
        assert np.max(np.abs(out)) <= 1.0
        assert np.max(np.abs(out)) > 0.0


def test_all_tracks_muted_outputs_silence():
    se.t1_muted = True
    se.t2_muted = True
    se.t3_muted = True
    out = np.ones((512, 1), dtype=np.float64)
    se.audio_callback(out, 512, None, None)
    assert np.all(out == 0.0)


def test_guitar_string_decays_and_handles_pitch_bend():
    gs = se.GuitarString()
    gs.pluck(440.0)
    first = gs.render(512, 440.0, decay=0.994)
    for _ in range(15):
        later = gs.render(512, 493.88, decay=0.994)
    assert np.sqrt(np.mean(later ** 2)) < np.sqrt(np.mean(first ** 2))
    assert np.all(np.isfinite(later))


def test_formant_weights_peak_near_f1():
    weights = se.compute_formant_weights(220.0, "Ahh", max_harmonics=12)
    assert len(weights) == 12
    assert np.all(weights > 0.0)
    # 3*220 = 660 Hz is near Ahh F1 (730 Hz), stronger than 6*220 = 1320 Hz
    assert weights[2] > weights[5]


def test_l_alt_and_r_shift_octave_modifiers():
    base = se.get_t1_base_freq()
    assert base == pytest.approx(440.0)

    se.on_press(Key.alt_l)
    assert se.get_t1_base_freq() == pytest.approx(220.0)
    se.on_release(Key.alt_l)
    assert se.get_t1_base_freq() == pytest.approx(440.0)

    se.on_press(Key.shift_r)
    assert se.get_t1_base_freq() == pytest.approx(880.0)
    se.on_release(Key.shift_r)
    assert se.get_t1_base_freq() == pytest.approx(440.0)


def test_beat_clock_quantizes_pending_note():
    se.beat_enabled = True
    se.bpm = 120.0
    se.beat_samples = 0
    se.on_press(KeyCode.from_char("k"))  # A5 (880 Hz)
    assert se.t1_freq == pytest.approx(440.0)
    assert se.t1_pending_freq == pytest.approx(880.0)

    out = np.zeros((512, 1), dtype=np.float64)
    # At 120 BPM, 8th note = 22050 samples -> 44 blocks of 512 samples
    for _ in range(44):
        se.audio_callback(out, 512, None, None)
    assert se.t1_freq == pytest.approx(880.0)
