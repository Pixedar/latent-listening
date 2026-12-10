# How it works

The [README](../README.md) tells the idea. This page gives the mechanics and the measurements behind them.
Code references are to the `latent_listening` package.

## The stream

`stream.py`. Stable Audio 3 small (May 2026) in Stability AI's ONNX exports: a T5Gemma text encoder (256
tokens x 768), a diffusion transformer over a 256-channel latent at 44.1 kHz / 4096 samples, so 10.77 latents
per second, sampled in 8 rectified-flow "pingpong" steps, and the SAME-S decoder to stereo audio. Two
transformers share the rest: `sfx` (sound effects and field recordings) and `music`.

The model can inpaint. Given a mask and latents it must keep (`local_add_cond`), it generates the rest so that
it continues them. Each block generates a window of 64 latents:

```
| context 16 (1.5 s, already heard, kept) | new 32 (3 s, will be heard) | margin 16 (1.5 s, thrown away) |
```

What was measured on one laptop (RTX 3050 Ti), and why the numbers are these:

| Choice | Measurement |
|---|---|
| 16 latents of context, not 32 | With 32 the stream drifts away from its meaning within 90 s (CLAP fidelity 0.81 → 0.71) or locks into one tone. With 16 it holds (0.90 → 0.90), as close to the prompt as fresh clips |
| 32 new latents per block | A step costs almost the same for 48 or 64 latents, so 3 s of new sound per block halves the cost per second |
| A thrown-away margin | Without it the end of each window is heard, where a generated clip tends to close, and the stream pulses |
| Every window 64 latents | The fp16 transformer overflows at some lengths (sfx 18, 22, 30, 40; music 40, 56). Every block is also checked (latent SD below 3) and resampled if it blew up |
| No classifier-free guidance | It adds nothing in a stream and explodes at higher scales |
| Decoding with 4 latents of padding | Decoding in short padded windows differs from one whole-sequence decode by at most 7e-4 against a peak of 0.19; padded by 1 it is 30x worse |
| A fresh start after silence | A stream that continues itself keeps continuing a silence: a 12-minute flight on real EEG sat near-silent 9 % of the time, although no single clip of its space was. After a block below -50 LUFS, or a quiet noise-like one, the next block starts afresh |

Block k's noise comes from (seed, k), so a stream is a function of its seed and of where the ship was for
each block.

**The leveler.** The raw stream's short-term loudness wanders between about -52 and -17 LUFS at a fixed place
and differs by tens of dB between places. Loudness is the strongest thing a listener hears; with the eyes
closed a jump startles, tenses the face, and would swamp everything else. Before each block plays, its gain
moves towards -26 LUFS minus the loudness of the last 3 s (ITU-R BS.1770 K-weighting), within +24 / -18 dB,
smoothed over 2.5 s so events inside a sound keep their shape. Noise-like blocks are raised at most 6 dB:
turning a quiet hiss up 17 dB makes static. A 50-ms loudness ceiling (+12 LU) catches sudden bangs, and a peak
limiter holds -1 dBFS.

## The space

`space.py`. The home prompt is tokenized; its 16 single-token words are the slots. 1,200 variants replace 1–12
random slots with random words from the 8,000 most frequent whole-word pieces of the tokenizer (a blocklist
removes unsafe imagery and sounds that would startle a listener whose eyes are closed). The variants share the
home prompt's token layout, so they differ only in meaning. The principal directions of their encoder states,
and the standard deviation along each (one *spread*), define the coordinates. The ship uses the first 8.

A position c is the home state plus Σ c_k · sd_k · direction_k. The prompt that worked best was chosen by
measurement: a long prompt full of anchors kept every place windy and reverberant; a minimal one fell into
silence and static a fifth of the time. Measured on the research version's space (built the same way, with a
slightly different word list), the sfx model's places keep spreading apart to about 18 spreads with at most
6 % described as noise, static or silence, and 12 % by 24. The ship's soft wall is at 10 and its hard limit
at 12, the settings used in the live sessions.

Building the space takes 21 s on the laptop GPU and is done once, on the first flight.

## The EEG

`eeg.py`. Every 0.5 s: the last 4 s of each channel, band-passed 1–45 Hz with mains notches, described by log
power in delta, theta, alpha, beta and gamma (Welch, 2-s segments). The first 60 s are calibration: each
number's median and robust spread set its units, the amplitude gate is set at the calibration median plus six
spreads per channel, and the principal components of the calibration become the mixtures (8 by default, each
with unit spread on calibration). After calibration a window over the gate is not used; the mixtures are the
mean of the accepted windows of the last 8 s, and with no accepted window for 4 s the ship is held.

## The ship

`ship.py`. Positions in spreads, 8 directions.

- **Engine.** v = cruise · W · tanh(m/3)·3 / √k, where m are the mixtures and W the wiring (one random,
  sharpened, unit column per mixture, fixed by the seed). Cruise is 0.4 spreads/s.
- **Walls.** A pull home of cruise · (r/soft)², and outward motion damped past the soft wall. In many
  dimensions random steps add up outward: with a wall alone, a 30-minute flight of EEG-like input sat at the
  wall 80–99 % of the time. With the pull, ten-minute flights of synthetic EEG here sit at a median of 5–6
  spreads.
- **Speed limit** 0.6 spreads/s. **Current** (off by default): a slow random drift of the ship's own.
- **Navigator.** The hook for learned steering. It receives every reading with the position whose sound was
  being heard at that moment, and may add a velocity. Nothing is included.

## Timing

A block is made from where the ship is when the queue of sound runs low, and heard 1–4 s later. Live, a block
is made when less than 1.6 times the recent making time plus 0.5 s of sound is waiting. Each reading
summarises the last 4 s of EEG, averaged over 8 s. Everything is logged on one clock: steps at reading time,
blocks at the moment they began to play.

## The session format

A flight folder holds `audio.wav` (or `.ogg`), `session.json` and, for flights made here, `log.jsonl` (the same
records as they happened). `session.json`:

| Field | Content |
|---|---|
| `format` | `latent-listening-session/1` |
| `kind`, `prompt`, `seed` | the sound model, its home prompt, the seed of sound and wiring |
| `eeg`, `ship` | the source and settings |
| `audio_offset` | the session time at which second 0 of the audio was heard |
| `flight_start` | the session time calibration ended |
| `steps` | `t`, `q` (position, spreads), `mixtures` (or null when held), `held`, one per reading |
| `blocks` | `t` (began to play), `q` (the position that made it), `lufs`, `brightness_hz`, `flatness`, `fresh` |
