# The music

Six candidates for the run's music were made on Comfy Cloud, each kept as delivered and made into
what the app plays by `prep_music.sh` (`music-1` to `music-6`): three from ACE-Step (1 to 3,
below) and three from Sonilo (4 to 6, "Sonilo", below). **The app plays `music-6`**, the owner's
pick by ear at Review 2 (2026-11-08); it is copied to `data/music.qoa`. The tools that made the
committed file, and what another version may change, are under "The tools", below.

**Only `music-6` is in the tree.** The other five candidates' files (`music-1` to `music-5`, the
`.mp3` as delivered and the `.qoa`) were removed at the owner's request at Review 3 (2026-11-08).
They were then removed from the repository's history too, before its first push, so git no longer
holds them. This file keeps all six as history:
the prompts, settings, jobs, hashes, costs and checks below describe them as they were.

The objective checks in "The checks" were made on the ACE-Step three
before anyone had listened; they picked `music-3` as the default, and the owner's pick supersedes
that.

## ACE-Step: how they were made (2026-11-07, 22:32-22:33 UTC)

Comfy Cloud's template `audio_ace_step1_5_xl_turbo` (ACE-Step 1.5 XL Turbo, text to music), run three
times with one prompt and three seeds. The brief named it or Sonilo (`api_sonilo_t2m`) to start with.
Sonilo is a paid partner API node (Comfy Cloud's estimate: 143 credits for a 210 s track), and Comfy
Cloud asks the owner himself to confirm such a spend before it runs; no such confirmation was given
to this task, so all three are ACE-Step's, which runs on Comfy Cloud's GPUs with no paid API node.

The prompt, ACE-Step's `tags` (node 94, TextEncodeAceStepAudio1.5):

```
calm orchestral instrumental, pastoral film score, warm legato strings, soft woodwinds, flute melody, clarinet, oboe, gentle French horn, light harp arpeggios, slow and unhurried, peaceful, serene, hopeful, dawn over a river valley, gentle gradual build, soft dynamics, smooth and flowing, strings and woodwinds only, ambient orchestral, clean soft ending on a sustained major chord
```

| Setting | Value |
|---|---|
| `lyrics` | `[Instrumental]` |
| `bpm`, `timesignature`, `keyscale`, `language` | 72, 4, D major, en |
| `duration` (node 94) and `seconds` (node 98, the latent) | 210 |
| `generate_audio_codes`, `cfg_scale`, `temperature` | true, 2.0, 0.85 (the template's) |
| `top_p`, `top_k`, `min_p` | 0.9, 0, 0 (the template's) |
| Sampler (node 3) | 8 steps, cfg 1.0, euler, simple, denoise 1.0; ModelSamplingAuraFlow shift 3.0 (the template's) |
| Models | `acestep_v1.5_xl_turbo_bf16.safetensors`; `qwen_0.6b_ace15.safetensors` + `qwen_4b_ace15.safetensors`; `ace_1.5_vae.safetensors` |
| Output (node 111) | SaveAudioAdvanced, MP3 V0, prefix `audio/meander_music_N` |
| Seed (node 109, the sampler's and the text encoder's) | 1, 2, 3 for `music-1` to `music-3` |

Each MP3 carries the workflow that made it: `ffprobe -v error -show_entries format_tags=prompt FILE`.

| File | Job (prompt id) | GPU time | Delivered | sha256 |
|---|---|---|---|---|
| `music-1.mp3` | b135b1eb-0751-49eb-bfa0-7e150ff1f8c1 | 20.72 s | 210.000 s, 48 kHz stereo MP3, 6,607,545 B | 901bf145cd6b771c1bb99187e95e0f0839dc7cd80f3bfbd67ed484a9189cd0ac |
| `music-2.mp3` | 0b49584d-8f7a-4212-951b-0729e5e175f8 | 16.72 s | 210.000 s, 48 kHz stereo MP3, 6,503,385 B | a663d660c5b545e2515dc87976ebcea725802849d6614f8584e599dc650c9fc5 |
| `music-3.mp3` | 7927af4d-2d62-482b-833b-8b24804a7412 | 16.92 s | 210.000 s, 48 kHz stereo MP3, 6,552,537 B | f4b9d5d7773c4c03cfc8d13bf0578d3bbd932a8c6507c4327a21f0d6949afc15 |

**Cost:** 0 API credits (no paid API node); 54.36 GPU-seconds on an RTX Pro 6000, from Comfy Cloud's
billing feed, billed as its GPU time (not in its invoice-backed usage report yet when this was
written: that ran to 22:00 UTC). Nothing was regenerated.

**Length:** 210 s, longer than the timed run. The music starts just before the first frame, the run
takes about 178 s on the device (`t16-music`), and the results screen's fade ends the music by about
182 s, so a run never reaches the track's last half minute and never loops it (`stream_loops` 0).

## ACE-Step: the QOA files (`tools/assets/prep_music.sh`)

Mono (the mean of the channels), measured by ffmpeg's loudnorm, gained to -16 LUFS with the true
peak at most -1.5 dBTP, resampled to 22,050 Hz, encoded by `qoaconv`: 1,873,928 B each. loudnorm
applies one gain to the whole track where the peaks allow it (linear) and rides the gain otherwise
(dynamic):

| | measured (mono) | normalised | true peak | mode |
|---|---|---|---|---|
| `music-1.qoa` | -20.00 LUFS | -16.07 LUFS | -5.02 -> -1.50 dBTP | dynamic |
| `music-2.qoa` | -30.49 LUFS | -16.46 LUFS | -3.13 -> -1.50 dBTP | dynamic |
| `music-3.qoa` | -23.25 LUFS | -15.97 LUFS | -10.72 -> -3.44 dBTP | linear |

## ACE-Step: the checks, and the default they picked (history)

Each file decoded by ffmpeg to mono at 22,050 Hz (for a QOA, what the device plays). Silences: 50 ms
windows under -50 dBFS for at least 0.5 s. Clipping: samples at full scale. Loudness and true peak:
ffmpeg's `ebur128`. Low end: the energy under 60 and 120 Hz. Transients: onsets, a 10 ms window at
least 9 dB over the median of the 300 ms before it (in 40-200 Hz for drums and timpani, 2-8 kHz for
cymbals and clicks), sudden rises in each octave band, and the percussive share of the energy by
median-filter harmonic-percussive separation (a drum-led track measured the same way: 27.1%).
Stereo: the left-right correlation of the delivered MP3, since the device plays the mono mix. And
a spectrogram of each QOA.

| | `music-1` | `music-2` | `music-3` |
|---|---|---|---|
| Duration | 210.0 s | 210.0 s | 210.0 s |
| Silences over 0.5 s | 197.9 s to the end (12 s) | none | 208.4 s to the end (1.7 s) |
| Short dips (20 dB under the 2 s around) | none | none | 199.7 s, 0.4 s: a phrase break |
| Samples at full scale | 0 | 0 | 0 |
| Loudness, QOA (LRA) | -16.0 LUFS (7.9 LU) | -16.4 LUFS (6.9 LU) | -15.9 LUFS (4.3 LU) |
| Loudness by 30 s, MP3 (dBFS RMS) | -22.8 -19.0 -18.8 -16.5 -14.5 -14.1 -18.3 | -32.6 -29.4 -28.6 -27.5 -26.8 -29.7 -22.6 | -22.3 -20.3 -18.6 -18.8 -18.9 -19.0 -20.6 |
| The ending | fades from -19 dBFS at 194 s to -62 by 198.5 s; then silence | a sudden attack at 197.3 s (+22 dB in 0.2 s, low and high bands at once), then 9 s of decay | a last chord from 200 s, decaying from 206.5 s to -64 dBFS at 208.3 s |
| Energy under 60 / 120 Hz | 0.01% / 0.03% | 0.01% / 2.3% | 0.01% / 0.9% |
| Percussive share | 8.6% | 10.7% | 9.2% |
| Onsets, 40-200 Hz | 40: pairs every 6.6 s, its chord changes | 20 | 8 |
| Onsets, 2-8 kHz | 0 | 2, both the attack at 197.9 s | 0 |
| Sudden rises by octave band, 40 Hz-10 kHz (50 ms, 15 dB over the 2 s before) | 32 | 12 | 7, three of them the last chord's onset at 200 s |
| Left-right correlation (side to mid) | 0.19 (-1.6 dB) | 0.14 (-1.2 dB) | 0.47 (-4.4 dB) |
| Spectrogram | block chords, changed every 6.6 s with hard edges | a held drone; a struck, bell-like note near 1.1 kHz at 82, 95, 108, 121 and 133 s, 30 dB over its band | held chords; from 108 s two chords alternate every 6.6 s with soft low swells |

None clips, none has a long silence inside the run's 182 s, none has a sub-bass or drum-led low end,
and all are well under the drum-led track's percussive share. **These checks picked `music-3` as the default (history; superseded by the owner's pick of `music-6`):**

- The only one normalised with one gain, so its own build (-22.3 to -18.6 dBFS over the first
  90 s) is kept as made; the other two needed loudnorm's dynamic mode, `music-2` 14 dB of it.
- The fewest transients: 8 low onsets, no high ones, 7 sudden rises against 12 and 32. `music-2`
  ends on a struck attack at 197.3 s, the kind of hit the prompt ruled out, and strikes a bell-like
  note five times mid-track; `music-1`'s chord changes have hard edges every 6.6 s.
- The device plays the mono mix, and `music-3` is the most correlated (0.47), so it loses the least
  in the fold. `music-1` and `music-2` are wide (0.19, 0.14): their mono mixes measured 5.2 and
  5.5 dB under their stereo loudness, against 4.4 dB for `music-3`.
- Its ending is a chord that dies away by 208 s, so a run that grew longer (a slower world) would
  still have music to its end; `music-1` is silent from 198 s.

Against it: `music-3` is the most static of the three (an LRA of 3.1 LU as delivered), its build
is mostly in the first minute and a half, and from 108 s it rocks between two chords. Whether that
is calm or dull needs ears.

## Sonilo (2026-11-08, about 02:25-02:28 UTC)

At Review 2 the owner listened to the ACE-Step three and asked for Sonilo candidates. Comfy Cloud's
template `api_sonilo_t2m` (a paid partner API node), one batch of three runs. The owner approved the
spend himself, in the session, for three tracks.

| Setting | Value |
|---|---|
| Node 726 `SoniloTextToMusic` `duration` | 210 |
| Node 726 `seed` | 1, 2, 3 for `music-4` to `music-6` |
| Node 728 `SaveAudioAdvanced` | mp3, V0, `filename_prefix` `audio/meander_music_N` |

The prompt (node 726):

```
Calm pastoral orchestral film score, instrumental. Warm legato strings, soft woodwinds with a gentle flute melody, clarinet and oboe, a soft French horn and light harp arpeggios. Slow and unhurried, about 72 BPM, in D major. Peaceful, serene and hopeful, like dawn over a quiet river valley, with a gentle gradual build and a clean, soft ending on a sustained major chord. No percussion, no vocals.
```

| File | Job (prompt id) | Delivered | sha256 (MP3) | sha256 (QOA, 1,874,144 B) |
|---|---|---|---|---|
| `music-4.mp3` | 8d971584-13e8-4eac-a48a-789653528c9f | 210.02 s, 44.1 kHz stereo MP3 | d72ef15e0e0926bf727ea32cae03a23ab3d20c752d6ae87d2f38130f2b86df08 | c2aaaf0e3da185b2ea7060164f4d70bc174a64f694fe8d6991c70b74fc16f45a |
| `music-5.mp3` | 8eb9faeb-5417-495c-86fb-9d72f98ba20c | 210.02 s, 44.1 kHz stereo MP3 | 2935413be6365b7ac8d04c796ea25ff5ddbb0d1993b8486dfdae789c8b41664b | 9a702ed385d9633a00488b0155ec4fc8b77f61bdfc41db191ccaca1a59b95b1d |
| `music-6.mp3` | 74e0dbb4-21d4-45eb-8845-9aab361400c2 | 210.02 s, 44.1 kHz stereo MP3 | 6576cc06da1bf457690d8d0a742b52308db38be797b1d724d529e4cb4059cc39 | 5ba4799a82fbb3ddcf7277f835993f8974809919a790e9d7017b9aaa070ad9d9 |

**Cost:** 142.57 credits each, 427.71 in all (Comfy Cloud's billing feed, `api_usage_completed`).
Nothing was regenerated.

`prep_music.sh` on them (the script's own output; the same QOA settings as above):

| | measured (mono) | normalised | true peak | mode |
|---|---|---|---|---|
| `music-4.qoa` | -17.97 LUFS | -16.00 LUFS | -2.36 -> -1.50 dBTP | dynamic |
| `music-5.qoa` | -18.16 LUFS | -15.97 LUFS | -2.75 -> -1.50 dBTP | dynamic |
| `music-6.qoa` | -18.13 LUFS | -16.09 LUFS | -2.54 -> -1.50 dBTP | dynamic |

The ACE-Step objective checks above were not repeated on these.

## The choice

At Review 2 (2026-11-08) the owner heard `music-6` on the device's speaker and `music-4` and
`music-5` on his computer, and chose `music-6`: "Music's good, lets go with 6". `data/music.qoa` is
`music-6.qoa` (5ba4799a...). The ACE-Step checks above picked `music-3`; that was a guess without
ears and the owner's pick replaces it.

## The tools

The committed `data/music.qoa` and `assets/src/music-6.qoa` were made with:

- ffmpeg 8.1.3 (`ffmpeg -version`; Fedora 44's `ffmpeg-8.1.3-1.fc44`, libswresample 6.3.103,
  built `--enable-libsoxr`), for the mono mix, loudnorm and the resampling;
- soxr 0.1.3 (`soxr-0.1.3-21.fc44`: ffmpeg does not report it, the package does), the resampler;
- `qoaconv` built from https://github.com/phoboslab/qoa at commit bc05897 (2026-09-27; it has no
  version flag), the encoder.

Rerun with these on 2026-11-08, `prep_music.sh` made both files again byte for byte (sha256
5ba4799a..., above). A rerun with other versions may differ in its bytes, and slightly in its
loudness: loudnorm's measurement and gain, the resampler and the encoder are theirs. The
`.mp3` hashes above are the check on the sources; the `.qoa` hashes hold only for these tools.

## Switching

Only `music-6` is in `assets/src/`, and git no longer holds the others. To play another candidate,
make it again from its settings above and save it as `assets/src/music-N.mp3`. The Sonilo ones are
paid calls (142.57 credits each); the ACE-Step ones cost GPU time only. A remade file may not match
the delivered one byte for byte: compare it with the hash above before trusting the figures here. Then:

```
tools/assets/prep_music.sh 3     # music-3.qoa made; data/music.qoa from music-3 (every QOA remade, byte for byte)
make stage                       # build/stage/meander/music.qoa
```

then the PicoDeck MCP's `push_app(build/stage/meander)` (the install at `/apps/meander`). To change
only the device's copy: `put_file(assets/src/music-3.qoa, /apps/meander/music.qoa)`. To make one the
committed default, set `DEFAULT` in `prep_music.sh` (now 6), run it and commit `data/music.qoa` and the
new candidate's files. Do not commit a switch by accident: `git status` shows `data/music.qoa` changed.
