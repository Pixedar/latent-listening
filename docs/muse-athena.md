# Flying with a Muse S Athena

Latent Listening was built with a **Muse S Athena** headband (InteraXon). Any EEG that reaches the computer as a
[Lab Streaming Layer](https://labstreaminglayer.org) stream works, but the Athena is what every recorded flight so
far used.

## The headband

| | |
|---|---|
| EEG | four dry electrodes: behind the ears (TP9, TP10) and on the forehead (AF7, AF8), reference at Fpz, 256 samples per second |
| Also on board | optical sensors (fNIRS and pulse), accelerometer and gyroscope. Latent Listening does not use them |
| Firmware of the recorded flights | 3.1.29 |

The author's own sessions, including the [demo flight](../demo/eyes-closed-2026-11), were read over the
headband's USB cable with the author's own decoder, which is not part of this repository. The public route is
Bluetooth through [OpenMuse](https://github.com/DominiqueMakowski/OpenMuse), an open Python decoder for the
Athena by Dominique Makowski. It publishes the EEG as an LSL stream.

## Two commands

Install OpenMuse and find your headband (power it on first; a light appears on the front):

```
pip install https://github.com/DominiqueMakowski/OpenMuse/zipball/main
OpenMuse find
```

Stream it, and leave this terminal running:

```
OpenMuse stream --address <your-muse-address>
```

`OpenMuse view` in a second terminal shows the live signals. Check that all four channels look like EEG
rather than flat lines or large swings before you fly. Then, in a second terminal, from the repository folder:

```
pip install pylsl
python -m latent_listening fly --eeg muse --minutes 8
```

`--eeg muse` picks the four scalp electrodes from OpenMuse's stream (`EEG_TP9`, `EEG_AF7`, `EEG_AF8`,
`EEG_TP10`) and leaves out its four AUX inputs. It also recognises the plain `TP9 ... TP10` labels that
muselsl and other Muse streamers use, so a Muse 2 or an earlier Muse S should work the same way.

**Tested so far:** this route has been tested with a simulated LSL stream of the same layout, not yet with
OpenMuse and a headband. If you try it, please report what happened in an
[issue](https://github.com/Pixedar/latent-listening/issues), whether it worked or not.

## What helps

These come from the author's own sessions with the Athena.

- **Eyes closed, quiet room.** Eye movements reach the forehead electrodes even with the lids closed. With the
  eyes open, every blink moves them far more than the brain's own rhythms do.
- **A relaxed jaw.** TP9 and TP10 sit over the jaw muscles. Clenching, swallowing or a dropped jaw shows up
  there as fast activity.
- **Over-ear headphones are fine.** Bluetooth over-ear headphones worn over the headband added no measurable
  noise, either playing or silent. Touching the laptop during a flight does add noise.
- **Stay cool.** In longer or warmer sessions, sweat can slowly drift all four electrodes together. Flights of
  eight to fifteen minutes worked best.
- **Let it end by itself.** The seconds in which you open your eyes and reach for the keyboard are not
  clean EEG. A flight ends on its own clock, and Ctrl+C is for emergencies.
- **One minute of calibration.** The sound plays at home while the session measures your EEG's own range.
  Settle in during it; the ship moves only afterwards.

## What it cannot do

Four dry electrodes do not read thoughts, emotions or images. With a fixed wiring, the EEG decides where the
ship goes, not what you will hear there. This is a research instrument, not a medical device.
