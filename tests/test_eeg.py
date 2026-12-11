import numpy as np

import pytest

from latent_listening.eeg import SyntheticEEG, FileEEG, Reader, Calibration, HOP, pick_channels


def test_muse_channels_are_found_under_either_labelling():
    openmuse = ['EEG_TP9', 'EEG_AF7', 'EEG_AF8', 'EEG_TP10', 'AUX_1', 'AUX_2', 'AUX_3', 'AUX_4']
    assert pick_channels(openmuse, 'muse') == [0, 1, 2, 3]
    assert pick_channels(['TP9', 'AF7', 'AF8', 'TP10', 'Right AUX'], 'muse') == [0, 1, 2, 3]
    assert pick_channels(['AF8', 'TP9', 'TP10', 'AF7'], 'muse') == [1, 3, 0, 2]
    assert pick_channels(openmuse, ['EEG_AF7', '5']) == [1, 5]
    assert pick_channels(openmuse, None) == list(range(8))
    with pytest.raises(SystemExit):
        pick_channels(['Fz', 'Cz', 'Pz'], 'muse')
    with pytest.raises(SystemExit):
        pick_channels(openmuse, ['O1'])


def test_synthetic_eeg_is_deterministic_and_eeg_sized():
    a = np.concatenate([SyntheticEEG(seed=7).take(512) for _ in range(1)])
    b = SyntheticEEG(seed=7).take(512)
    assert np.array_equal(a, b)
    x = SyntheticEEG(seed=1, blinks=False).take(256*30)
    assert 5 < x[256:].std() < 80                       # microvolts, like a dry-electrode headset


def run(reader, source, seconds, chunk=64):
    out = []
    for _ in range(int(seconds*source.rate/chunk)):
        out += reader.push(source.take(chunk))
    return out


def test_calibration_then_flight_with_unit_mixtures():
    src = SyntheticEEG(seed=2)
    rd = Reader(src.rate, 4, calibration_seconds=30, mixtures=6)
    out = run(rd, src, 90)
    phases = [r['phase'] for r in out]
    assert phases[0] == 'calibration' and phases[-1] == 'flight'
    assert phases.count('calibration') == int(30/HOP)
    cal = rd.calibration
    Z = (np.asarray(cal.rows)-cal.center)/cal.scale
    M = Z@cal.components.T
    assert np.allclose(M.std(0, ddof=1), 1, atol=.35)   # each mixture has about unit spread on calibration
    flying = [r for r in out if r['phase'] == 'flight']
    assert all(r['mixtures'] is None or len(r['mixtures']) == 6 for r in flying)


def test_the_gate_rejects_a_blink_sized_window():
    cal = Calibration(seconds=10, mixtures=4)
    rng = np.random.default_rng(0)
    for _ in range(int(10/HOP)):
        cal.add(rng.normal(size=20), np.abs(rng.normal(60, 5, size=4)))
    assert cal.ready
    assert cal.accept(np.array([62., 58., 61., 60.]))
    assert not cal.accept(np.array([62., 300., 280., 60.]))


def test_file_source_replays_an_npz(tmp_path):
    data = SyntheticEEG(seed=3).take(256*5)
    np.savez(tmp_path/'eeg.npz', eeg=data, rate=256., channels=np.array(['a', 'b', 'c', 'd']))
    src = FileEEG(tmp_path/'eeg.npz')
    assert src.rate == 256 and src.channels == ['a', 'b', 'c', 'd']
    assert np.array_equal(np.concatenate([src.take(1000), src.take(1000)]), data[:2000])
