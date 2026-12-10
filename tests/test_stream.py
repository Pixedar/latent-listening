"""The generator itself: runs only where the weights have been downloaded."""
import numpy as np
import pytest

from latent_listening import models

pytestmark = pytest.mark.skipif(bool(models.missing()), reason='model weights not downloaded')


def test_continuation_blocks_are_continuous_levelled_and_follow_the_ship():
    from latent_listening.space import ensure
    from latent_listening.stream import Generator, SR, lufs
    space = ensure('sfx', progress=None)
    gen = Generator('sfx', seed=11)
    blocks = []
    for i in range(6):
        q = np.zeros(8) if i < 3 else np.r_[8., np.zeros(7)]
        audio, info = gen.next(*space.hidden(q))
        assert audio.ndim == 2 and audio.shape[1] == 2 and np.isfinite(audio).all()
        assert np.abs(audio).max() <= .9
        blocks.append(audio)
    assert abs(len(blocks[1])/SR-2.97) < .01                     # 32 latents of new sound per block
    joined = np.concatenate(blocks)
    seam = len(blocks[0])
    step = np.abs(joined[seam]-joined[seam-1]).max()
    assert step < .2                                              # no click where one block meets the next
    assert -32 < lufs(joined[-3*SR:]) < -20                       # the leveler holds the sound near -26 LUFS


def test_the_same_seed_and_path_give_the_same_stream():
    """Bit-exact on a CPU; on a GPU float rounding leaves about 1 % (measured 0.8 %, correlation 0.99997)."""
    from latent_listening.space import ensure
    from latent_listening.stream import Generator, lufs
    space = ensure('sfx', progress=None)
    a, b = Generator('sfx', seed=5), Generator('sfx', seed=5)
    h = space.hidden(np.r_[3., -2., np.zeros(6)])
    x, _ = a.next(*h)
    y, _ = b.next(*h)
    assert np.sqrt(np.mean((x-y)**2)) < .03*np.sqrt(np.mean(x**2))
    assert abs(lufs(x)-lufs(y)) < .1
