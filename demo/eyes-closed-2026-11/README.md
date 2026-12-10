# Demo flight: eyes closed, November 2026

Nine minutes of a real session, after calibration. One listener (the author), eyes closed, in a quiet room,
wearing a Muse S Athena headset (four dry electrodes) and headphones. It was recorded with the research version
of Latent Listening in its direct-feedback mode: the EEG pushed the ship along fixed directions of the sfx
model's meaning space, with no learned steering. Replay it with

```
python -m latent_listening view
```

## What is in it

- `audio.ogg`: the sound sent to the headphones during the flight, peak-normalised. Calibration and spoken
  cues are not included.
- `session.json`, in the [session format](../../docs/how-it-works.md#the-session-format):
  - `steps`: one per EEG reading that passed the quality checks (about two per second): time, the ship's
    position (8 directions, in spreads) and the 15 EEG mixtures that pushed it. Gaps are moments the ship was
    held.
  - `blocks`: one per 3-s block of sound: when it began to play, the position that made it, and its loudness,
    brightness and noisiness.

Times count from the start of the audio. The EEG mixtures are anonymous: each is a combination of many EEG
measures from the research version's private measurement basis, in units of this session's calibration
spread. Two slow optical inputs also pushed the ship; they are not published.

## What is not in it

Raw EEG, optical, heart or motion signals, the time of day, notes, and every other session.

## Licence

The sound and the numbers in this folder are licensed under
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), © 2026 Wiktor Tomasik. The sound was made
with Stable Audio 3 small (Powered by Stability AI). Please do not try to identify or profile the listener from
these values, and do not use them for model training ([AI_POLICY.md](../../AI_POLICY.md)).
