"""The ship: a point in the sound model's meaning space, pushed by the EEG.

    position  where the ship is: coordinates along the space's natural directions (spreads)
    engine    the EEG. Each mixture pushes along its own fixed direction (the wiring), in proportion to how
              far it sits from this session's calibration. A calm, unchanging EEG lets the ship drift
              home; a lasting change of state carries it somewhere new.
    walls     a pull home that grows with the square of the distance, and a damped outward motion past the
              soft wall, keep the ship where the generator still makes real sounds. In many dimensions
              random steps add up outward: without the pull a ship sits at the wall most of the time.
    current   an optional slow random drift of the ship's own, for exploring without much EEG change.
    navigator the place where learned steering plugs in (see Navigator). None is included here.

The general wiring is fixed and random (seeded): the same seed gives the same wiring every session, so a
listener could, in principle, learn to drive it. Nothing about which direction "means" what is assumed.
"""
from __future__ import annotations

import numpy as np

CRUISE = .4          # spreads per second when the mixtures sit about one spread from calibration
SPEED_LIMIT = .6     # spreads per second, whatever pushes
SHARPEN = 3          # each mixture points mainly at a few directions, so the ship can arrive somewhere
CURRENT_SECONDS = 20.
SATURATE = 3.        # mixtures beyond three spreads push no harder (a burst of noise is not a destination)


class Wiring:
    """Which way each mixture pushes: random, sharpened towards a few directions, unit length, fixed."""

    def __init__(self, dims, k, seed):
        rng = np.random.default_rng(seed)
        w = rng.normal(size=(dims, k))
        w = np.sign(w)*np.abs(w)**SHARPEN
        self.matrix = w/np.maximum(np.linalg.norm(w, axis=0, keepdims=True), 1e-12)


class Navigator:
    """Learned steering, the second half of the idea.

    The engine alone only lets the EEG push the ship. The fuller idea closes the loop: the ship notices how
    the EEG answers the sounds it has just flown through, learns which directions of the space this brain
    responds to, and steers there. That needs a way to measure the response separately from the push that
    caused it, and a learner that does not fool itself with overlapping readings or the body's own
    rhythms. The research version of this project explores that. It is not included here, and this class
    only marks where it would plug in.

    observe(t, heard_position, mixtures): called for every reading, with the position whose sound was
        being heard at that moment.
    steer(t, position, mixtures): an extra velocity (spreads per second) added to the engine's push.
    """

    def observe(self, t, heard_position, mixtures):
        pass

    def steer(self, t, position, mixtures):
        return np.zeros(len(position))


class Ship:
    def __init__(self, dims=8, k=8, seed=20260927, soft=10., hard=12., cruise=CRUISE,
                 speed_limit=SPEED_LIMIT, current=0., navigator=None):
        self.dims, self.k = int(dims), int(k)
        self.soft, self.hard = float(soft), float(hard)
        self.cruise, self.speed_limit, self.current = float(cruise), float(speed_limit), float(current)
        self.wiring = Wiring(self.dims, self.k, seed)
        self.navigator = navigator or Navigator()
        self.rng = np.random.default_rng(int(seed)+7919)
        self.drift = self.rng.normal(size=self.dims)
        self.q = np.zeros(self.dims)

    def radius(self):
        return float(np.linalg.norm(self.q))

    def wall(self, v):
        r = self.radius()
        if r < 1e-9:
            return v
        u = self.q/r
        out = float(v@u)
        if r > self.soft and out > 0:
            v = v-min(1., (r-self.soft)/max(self.hard-self.soft, 1e-9))*out*u
        return v-self.cruise*(r/self.soft)**2*u

    def push(self, mixtures):
        """The engine: velocity from the EEG mixtures (spreads per second)."""
        m = np.zeros(self.k) if mixtures is None else np.asarray(mixtures, float)[:self.k]
        m = np.tanh(m/SATURATE)*SATURATE
        v = self.cruise*(self.wiring.matrix@m)/np.sqrt(self.k)
        n = float(np.linalg.norm(v))
        return v*min(1., 2*self.cruise/n) if n > 0 else v

    def step(self, t, dt, mixtures=None):
        """Advance dt seconds. mixtures None = held (no EEG push): the walls and the current still act."""
        engine = self.push(mixtures) if mixtures is not None else np.zeros(self.dims)
        steer = self.navigator.steer(t, self.q.copy(), mixtures) if mixtures is not None else np.zeros(self.dims)
        a = np.exp(-dt/CURRENT_SECONDS)
        self.drift = a*self.drift+np.sqrt(1-a*a)*self.rng.normal(size=self.dims)
        current = self.cruise*self.current*np.sqrt(2/self.dims)*self.drift
        v = self.wall(engine+steer+current)
        speed = float(np.linalg.norm(v))
        if speed > self.speed_limit:
            v *= self.speed_limit/speed
        self.q = self.q+v*dt
        r = self.radius()
        if r > self.hard:
            self.q *= self.hard/r
        return {'q': self.q.copy(), 'speed': min(speed, self.speed_limit), 'engine': float(np.linalg.norm(engine)),
                'radius': self.radius(), 'held': mixtures is None}
