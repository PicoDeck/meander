#!/usr/bin/env bash
# Makes the music the app plays from the candidate mp3s in assets/src/ (tools/assets/music.md).
# One candidate is left in the tree: music-6 (Sonilo), the owner's pick. The other five (ACE-Step 1-3,
# Sonilo 4-5) were removed at Review 3 (2026-11-08), from the tree and from git's history; music.md
# records how each was made. Put another candidate's mp3 in assets/src/ (as music-N.mp3) and this script
# makes a music-N.qoa beside it; `prep_music.sh N` makes it data/music.qoa.
#
#   assets/src/music-N.qoa  each assets/src/music-N.mp3 as 22.05 kHz mono QOA, loudness-normalised
#   data/music.qoa          a copy of the default candidate's, which `make stage` puts beside main.elf
#
#   tools/assets/prep_music.sh [N]    N: the candidate data/music.qoa takes (default: DEFAULT below)
#
# 22.05 kHz mono, not 44.1 kHz stereo: the fileplayer's cost on Core 1 is about half, and the
# handheld's speaker loses little (the controller's ruling for Task 16). Each candidate is mixed to
# mono (the mean of its channels, so nothing clips), measured by ffmpeg's loudnorm, and then gained to
# -16 LUFS integrated with its true peak at most -1.5 dBTP in a second pass. The second pass is
# linear where the track allows it (one gain for the whole track, so the music's own build is kept);
# loudnorm falls back to its dynamic mode otherwise, and the script says which it did. Then it is
# resampled to 22,050 Hz and encoded by qoaconv (https://github.com/phoboslab/qoa: ffmpeg decodes
# QOA but has no encoder). The same inputs give the same files, byte for byte, with the same
# ffmpeg, soxr and qoaconv: tools/assets/music.md ("The tools") names the versions that made
# the committed data/music.qoa; others may differ in bytes.
set -euo pipefail

DEFAULT=6  # the owner's pick, by ear (tools/assets/music.md)

here="$(cd "$(dirname "$0")/../.." && pwd)"
src="$here/assets/src"
pick="${1:-$DEFAULT}"
command -v ffmpeg >/dev/null || { echo "prep_music: ffmpeg is needed" >&2; exit 1; }
command -v qoaconv >/dev/null || { echo "prep_music: qoaconv is needed (https://github.com/phoboslab/qoa)" >&2; exit 1; }
[ -f "$src/music-$pick.mp3" ] || { echo "prep_music: no candidate $pick ($src/music-$pick.mp3)" >&2; exit 1; }

target="I=-16:TP=-1.5:LRA=11"
mono="pan=mono|c0=0.5*c0+0.5*c1"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT

shopt -s nullglob
made=0
for f in "$src"/music-*.mp3; do
    name="$(basename "$f" .mp3)"
    # Pass 1: measure. loudnorm prints its JSON last on stderr.
    ffmpeg -hide_banner -nostats -i "$f" -af "$mono,loudnorm=$target:print_format=json" -f null - 2>"$tmp/pass1.txt"
    measured="$(python3 -I -c '
import json, sys
text = open(sys.argv[1]).read()
m = json.loads(text[text.rindex("{"):text.rindex("}") + 1])
print("measured_I=%s:measured_TP=%s:measured_LRA=%s:measured_thresh=%s:offset=%s"
      % (m["input_i"], m["input_tp"], m["input_lra"], m["input_thresh"], m["target_offset"]))
' "$tmp/pass1.txt")"
    # Pass 2: apply, resample (loudnorm's own output is at 192 kHz) and write 16-bit PCM.
    ffmpeg -hide_banner -nostats -y -i "$f" \
        -af "$mono,loudnorm=$target:$measured:linear=true:print_format=json,aresample=22050:resampler=soxr" \
        -ac 1 -ar 22050 -c:a pcm_s16le -map_metadata -1 -fflags +bitexact -flags:a +bitexact "$tmp/$name.wav" \
        2>"$tmp/pass2.txt"
    how="$(python3 -I -c '
import json, sys
text = open(sys.argv[1]).read()
m = json.loads(text[text.rindex("{"):text.rindex("}") + 1])
print("%s, %s LUFS -> %s LUFS, true peak %s -> %s dBTP"
      % (m["normalization_type"], m["input_i"], m["output_i"], m["input_tp"], m["output_tp"]))
' "$tmp/pass2.txt")"
    qoaconv "$tmp/$name.wav" "$src/$name.qoa" >/dev/null
    echo "prep_music: $name.qoa ($(stat -c %s "$src/$name.qoa") bytes): $how"
    made=$((made + 1))
done
mkdir -p "$here/data"
cp "$src/music-$pick.qoa" "$here/data/music.qoa"
echo "prep_music: $made candidates; data/music.qoa is music-$pick.qoa"
