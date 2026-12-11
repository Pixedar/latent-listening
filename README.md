# Latent Listening

Wiktor Tomasik · Flying through a sound generator's latent space with your EEG

**What if your brain could steer a generative model the way a pilot steers a ship, through the space of
everything the model can imagine?** Here the model makes sound. You close your eyes and put on headphones and
an EEG headset. A text-conditioned audio model plays an endless soundscape that never stops and never loops.
Its position in its own space of meanings is a ship. Your EEG is the ship's engine. When your state of mind
changes, the ship moves, and the sound slowly becomes another place: dripping water, then mud, sand, rustling,
distant percussion. What you hear is a path through the model's latent space, and the path is being drawn by
your brain while you listen.

<img src="docs/figures/idea.svg" alt="A loop. You, eyes closed, wear an EEG headset and headphones. Your EEG is the engine that pushes a ship through the sound model's space of meanings, where every point is a different sound. The ship's position conditions an endless stream of generated sound, each three seconds continuing the last. You hear it, and your brain answers. A dashed arrow marks the fuller idea: the brain's answer teaches the ship where to go (learned steering, research version).">

The loop does not end at your ears. You hear the sound, and your brain answers it. A ship that notices how
the EEG responds to the places it flies through could learn **which directions of the space this particular
brain answers**, and steer there. The map from brain to model would then be trained by the brain's own responses
to what the model makes. That fuller loop is what this research is about. This repository contains the first
half: the space, the stream, and a ship with a general mapping you can fly. [How it works](docs/how-it-works.md)

## Three parts

**The space.** The generator is conditioned on a text encoder's state. A place in the space is that state,
moved away from a home prompt (*a vast cavern opening into a misty forest, water dripping into a still pool,
soft wind, distant birds*) along a few directions. The directions are not chosen by hand. The home prompt is
varied twelve hundred times by swapping random words, and the principal directions of the variants are kept:
the ways in which this prompt's meaning actually varies. No place in the space has a name. Distances are in
*spreads*, and beyond about ten of them the generator stops making real sounds, so the ship has a soft wall.

**The ship.** Every half second the last four seconds of EEG are described by their power in five classic
bands per channel. A one-minute calibration at the start (the ship stays home) sets this session's own units,
and the session's main patterns of co-variation become *mixtures*. Each mixture pushes the ship along its own
fixed direction, in proportion to how far it sits from calibration. A calm, unchanging EEG lets the ship drift
home. A lasting change of state carries it somewhere new. Blinks and movement hold it. The wiring is random but
fixed by a seed, so the same seed flies the same way every session, and nothing assumes what any direction
"means".

**The stream.** Stable Audio 3 small generates sound in blocks. Each block keeps the last 1.5 s it already
played and invents the next 3 s from where the ship is at that moment, so the sound changes place without a
cut. A further 1.5 s is generated and thrown away, so a block never closes like a finished clip. A leveler
keeps the loudness steady (a sudden change of loudness would startle you and swamp everything else), and a
block that fell silent starts afresh instead of continuing the silence. These details were measured, not
guessed: [stream notes](docs/how-it-works.md#the-stream).

## Try it

**Look at a real flight first (no installation beyond Python).** The [demo](demo/eyes-closed-2026-11) is nine
minutes of a real eyes-closed session with a Muse S Athena headset, recorded with the research version:

```
git clone https://github.com/Pixedar/latent-listening
cd latent-listening
python -m latent_listening view
```

The viewer shows the ship's track through the space, the fifteen EEG mixtures that pushed it, and the sound
that was heard, all on one clock.

**Fly without a headset.** Install the requirements, fetch the model once (1.8 GB), and fly offline from
synthetic EEG. Any computer works, slowly on a CPU; a laptop NVIDIA GPU renders five to seven times faster
than real time.

```
pip install -r requirements.txt
python -m latent_listening download
python -m latent_listening render --eeg synthetic --minutes 3 --out runs/first
python -m latent_listening view runs/first
```

Synthetic EEG is noise with wandering rhythms, not a brain: the ship moves, but nothing is listening.

**Fly with your own EEG, live.** With a **Muse S Athena**, stream it over Bluetooth with
[OpenMuse](https://github.com/DominiqueMakowski/OpenMuse) and fly
([guide for Athena owners](docs/muse-athena.md)):

```
OpenMuse stream --address <your-muse-address>
python -m latent_listening fly --eeg muse --minutes 8
```

Any other headset that reaches the computer as a [Lab Streaming Layer](https://labstreaminglayer.org) stream
works with `--eeg lsl`: an older Muse through muselsl, an OpenBCI board, anything BrainFlow can stream. Live
sound needs an NVIDIA GPU (a laptop RTX 3050 Ti makes 3 s of sound in 0.35–1.1 s) and `pip install pylsl`.

Quiet room, headphones, eyes closed. The sound plays at home for the one-minute calibration, then the ship is
free. It ends by itself; Ctrl+C ends it early. A recording file works too: `--eeg file:session.csv` (a Mind
Monitor CSV) or `file:eeg.npz`, and `render` flies it offline. If you fly with your own headset, please say how
it went in an [issue](https://github.com/Pixedar/latent-listening/issues): which headset, how you streamed it,
what you heard.

## Hardware

Everything here was built and tested with:

- **EEG: Muse S Athena** (InteraXon), firmware 3.1.29. Four dry electrodes, behind the ears (TP9, TP10) and on
  the forehead (AF7, AF8), reference at Fpz, 256 samples per second. The author's sessions, including the demo,
  were read over the headband's USB cable with the author's own decoder (not included). The public route is
  Bluetooth through OpenMuse.
- **Headphones:** Bluetooth over-ear headphones worn over the headband (Sony WH-1000XM6). Measured: they add no
  noise to the EEG, playing or silent.
- **Computer:** a Windows 11 laptop with an NVIDIA RTX 3050 Ti (4 GB) running the generator.

## What is here, and what is not

| In this repository | In the research version (not public) |
|---|---|
| The endless stream and its leveler | The same |
| The meaning space and how it is built | Spaces measured for this listener |
| General EEG features and mixtures, a simple blink gate | A richer EEG description, chosen by tests against the EEG's own noise, with eye, muscle and other body signals measured separately |
| A fixed, random wiring from mixtures to directions | Learned steering from the brain's responses, and the tests that keep a learner from fooling itself |
| A path viewer | Analyses of how the brain answers the generated sound |
| One demo flight, as derived numbers and sound | Every recording |

`Navigator` in [ship.py](latent_listening/ship.py) marks where learned steering plugs in. If you want to work
on that loop, or on how the brain answers generated sound, the author would like to hear from you:
[open an issue](https://github.com/Pixedar/latent-listening/issues).

### Available on request

Some parts stay out of the repository but can be shared for research and collaboration:

- **The trained EEG transformation** behind the demo's fifteen mixtures: a matrix fitted on the author's own
  eyes-closed recordings, which turns about a hundred EEG measures from the four electrodes into the mixtures
  that steered the ship.
- More recorded flights, and the research version's learned steering and analyses, for collaborations.

Ask in an [issue](https://github.com/Pixedar/latent-listening/issues), or privately through the contact
details on [pixedar.github.io](https://pixedar.github.io).

## Status, and honest limits

This is a research prototype, developed and tested with one listener, the author. In exploratory analyses of
about a dozen eyes-closed sessions, the clearest EEG response was to *how much* the sound changed, rather than to
*what kind* of sound it was. That has not yet been confirmed with predictions fixed in advance, and the
analyses are not part of this repository.

- A consumer headset has four dry electrodes on the forehead and behind the ears. It does not read thoughts,
  emotions or images. Eye movements, the jaw and the face also change its signals; the gate here catches only
  the largest of them.
- With a fixed wiring, the EEG decides *where* the ship goes, not *what* you will hear there. The generator
  also changes the sound by itself from block to block, often more than a short move of the ship does.
- Nothing here is a medical or diagnostic device.

## Licences and credits

Code: [AGPL-3.0-only](LICENSE). Documentation and figures: [CC BY-SA 4.0](LICENSE-DATA). The demo flight's
numbers and sound: CC BY-NC-SA 4.0 ([demo/eyes-closed-2026-11](demo/eyes-closed-2026-11/README.md)). See
[LICENSING.md](LICENSING.md), and [AGENTS.md](AGENTS.md) for AI assistants.

**Powered by Stability AI.** The generator is Stable Audio 3 small (ONNX, from
`stabilityai/stable-audio-3-optimized`), downloaded by you under the Stability AI Community License; its
T5Gemma text encoder is provided under the Gemma Terms of Use. No model weights are part of this repository.
[Third-party notices](THIRD_PARTY_NOTICES.md).

Cite: Wiktor Tomasik, *Latent Listening* (2026), https://github.com/Pixedar/latent-listening ([CITATION.cff](CITATION.cff)).
