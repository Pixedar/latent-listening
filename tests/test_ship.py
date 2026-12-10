import numpy as np

from latent_listening.ship import Ship, Wiring, SPEED_LIMIT


def test_wiring_is_fixed_by_the_seed_and_unit_length():
    a, b, c = Wiring(8, 8, 1).matrix, Wiring(8, 8, 1).matrix, Wiring(8, 8, 2).matrix
    assert np.array_equal(a, b)
    assert not np.allclose(a, c)
    assert np.allclose(np.linalg.norm(a, axis=0), 1)


def test_a_held_ship_drifts_home():
    ship = Ship(seed=3)
    ship.q = np.full(8, 2.)
    r0 = ship.radius()
    for i in range(200):
        ship.step(i*.5, .5, None)
    assert ship.radius() < .5*r0


def test_never_beyond_the_hard_limit_and_never_too_fast():
    ship = Ship(seed=4)
    push = np.full(8, 50.)                     # absurdly strong, constant EEG
    last = ship.q.copy()
    for i in range(2000):
        s = ship.step(i*.5, .5, push)
        assert s['radius'] <= ship.hard+1e-9
        assert np.linalg.norm(s['q']-last) <= SPEED_LIMIT*.5+1e-9
        last = s['q']


def test_calm_eeg_stays_near_home_and_lasting_change_moves_the_ship():
    calm, moved = Ship(seed=5), Ship(seed=5)
    rng = np.random.default_rng(0)
    for i in range(240):
        calm.step(i*.5, .5, rng.normal(scale=.05, size=8))
        moved.step(i*.5, .5, np.r_[2., np.zeros(7)])
    assert calm.radius() < 1.
    assert moved.radius() > 3.
