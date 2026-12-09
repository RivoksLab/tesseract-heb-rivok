#!/usr/bin/env bash
# Turn the four files made by ../v2/train_2.2.sh (steps "release nf") into the 2.2 release: give them their
# public names (heb_rivok, heb_rivok_lite) and a version string that says 2.2 and its licence, with
# `combine_tessdata -o`. Nothing else in the files changes: the script checks the trained files against their
# recorded SHA-256, checks that every other component (network, character set, recoder, dictionaries, the 2.1
# noise-filter config) is byte-identical, and compares the results with SHA256SUMS in this folder.
#
#   bash build_2.2.sh OUT SRC
#
#   OUT   output folder; gets tessdata/ and tessdata_best/ with both models, and release/ with the GitHub
#         release files (heb_rivok.traineddata, heb_rivok_lite.traineddata, tessdata_best.zip, SHA256SUMS.txt),
#         laid out as in the v2.0 and v2.1 releases
#   SRC   the release folder written by train_2.2.sh ($WORK/v2/release): tessdata/ and tessdata_best/ holding
#         heb_rivok_c.traineddata and heb_rivok_lite_c.traineddata (the training run's internal names)
#
# Needs combine_tessdata (Tesseract 5), sha256sum, zip. Checked with Tesseract 5.5.0 (Ubuntu 26.04).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="${1:?usage: build_2.2.sh OUT SRC}"
SRC="${2:?usage: build_2.2.sh OUT SRC}"
CONFIG="$HERE/../2.1/noise_filter_off.config"
MODELS=(heb_rivok heb_rivok_lite)
DIRS=(tessdata tessdata_best)
DATE=2026-12-09            # release date in the version string; changing it changes every SHA-256 below

# the files the training run wrote (8 Dec 2026, train_2.2.sh "release nf")
declare -A SHATRAIN=(
  [tessdata/heb_rivok]=40ba1701447f05d23ab750cccdee31e32e64dab53cbfb52a53365506abd70216
  [tessdata/heb_rivok_lite]=da190f584be14959ff5376ac79eb07e5fe4b251d42da9a5837c6cca2d8103162
  [tessdata_best/heb_rivok]=935ff67d6bdc66f2295521251f56471412c6620630a950d38f42d1e2742ca012
  [tessdata_best/heb_rivok_lite]=a1f50913455e313c3248cafead3bedd6733e3864a13027b65443294eeff8e502
)

CHANGE="retrained with the heb_rivok 2.0 recipe from heb_rivok 1.0 without the Torat Emet Mishnah (CC BY-NC-SA 2.5), whose share of the vowelled lines went to Project Ben-Yehuda texts (public domain); with 2.1's built-in config that turns off Tesseract's noise filter (textord_noise_rejwords 0, textord_noise_rejrows 0). Licence: CC BY-SA 4.0 (see NOTICE)"
declare -A VERSION=(
  [heb_rivok]="heb_rivok 2.2 ($DATE, Rivok Labs): tessdata_best script/Hebrew fine-tuned (through heb_rivok 1.0) on real old-print lines (Hebrew Wikisource) and synthetic Hebrew, Hebrew/English and vowelled lines; 23 unused Hebrew characters added to the unicharset so Tesseract lays pages out right to left; $CHANGE"
  [heb_rivok_lite]="heb_rivok_lite 2.2 ($DATE, Rivok Labs): tessdata_best heb fine-tuned (through heb_rivok_lite 1.0) on real old-print lines (Hebrew Wikisource) and synthetic Hebrew and vowelled lines; Hebrew only, use with +eng; $CHANGE"
)

mkdir -p "$OUT"
OUT="$(cd "$OUT" && pwd)"
TMP="$(mktemp -d)"
trap 'rm -rf -- "$TMP"' EXIT

# 1. the trained files, checked
for d in "${DIRS[@]}"; do
  mkdir -p "$TMP/train/$d" "$OUT/$d"
  for m in "${MODELS[@]}"; do
    cp -- "$SRC/$d/${m}_c.traineddata" "$TMP/train/$d/$m.traineddata"
    got=$(sha256sum < "$TMP/train/$d/$m.traineddata" | cut -d' ' -f1)
    [ "$got" = "${SHATRAIN[$d/$m]}" ] || { echo "$d/${m}_c is not the trained file (sha256 $got)" >&2; exit 1; }
  done
done
echo "trained files: sha256 OK"

# 2. the public version string
for d in "${DIRS[@]}"; do
  for m in "${MODELS[@]}"; do
    f="$OUT/$d/$m.traineddata"
    cp -- "$TMP/train/$d/$m.traineddata" "$f"
    printf '%s' "${VERSION[$m]}" > "$TMP/$m.version"          # no trailing newline, as in 2.0 and 2.1
    combine_tessdata -o "$f" "$TMP/$m.version" > /dev/null
    rm -f -- "$f.__tmp__"                                      # combine_tessdata -o leaves a backup
  done
done

# 3. every component except version is byte-identical to the trained file; the config is 2.1's
for d in "${DIRS[@]}"; do
  for m in "${MODELS[@]}"; do
    a="$TMP/u/$d/$m/train" b="$TMP/u/$d/$m/2.2"
    mkdir -p "$a" "$b"
    combine_tessdata -u "$TMP/train/$d/$m.traineddata" "$a/x." > /dev/null
    combine_tessdata -u "$OUT/$d/$m.traineddata" "$b/x." > /dev/null
    [ "$(cd "$a" && ls)" = "$(cd "$b" && ls)" ] || { echo "$d/$m: components differ in number" >&2; exit 1; }
    for c in "$a"/x.*; do
      n=$(basename "$c")
      [ "$n" = x.version ] && continue
      cmp -s "$c" "$b/$n" || { echo "$d/$m: component ${n#x.} differs from the trained file" >&2; exit 1; }
    done
    cmp -s "$b/x.config" "$CONFIG" || { echo "$d/$m: config component is not $CONFIG" >&2; exit 1; }
  done
done
echo "2.2 files: every component but version byte-identical to the trained files; config = 2.1's"

# 4. GitHub release files, laid out as v2.0's and v2.1's
R="$OUT/release"
rm -rf -- "$R"; mkdir -p "$R"
cp -- "$OUT/tessdata/heb_rivok.traineddata" "$OUT/tessdata/heb_rivok_lite.traineddata" "$R/"
chmod 644 "$OUT"/tessdata_best/*.traineddata
TZ=UTC touch -d "${DATE}T00:00:00Z" "$OUT"/tessdata_best/*.traineddata
(cd "$OUT" && TZ=UTC zip -X -q "$R/tessdata_best.zip" tessdata_best/heb_rivok.traineddata tessdata_best/heb_rivok_lite.traineddata)
(cd "$R" && sha256sum heb_rivok.traineddata heb_rivok_lite.traineddata tessdata_best.zip
 cd "$OUT" && sha256sum tessdata_best/heb_rivok.traineddata tessdata_best/heb_rivok_lite.traineddata) > "$TMP/SUMS"
mv -- "$TMP/SUMS" "$R/SHA256SUMS.txt"
cat "$R/SHA256SUMS.txt"

# 5. the expected checksums, when recorded
if [ -f "$HERE/SHA256SUMS" ]; then
  (cd "$OUT" && sha256sum -c --quiet "$HERE/SHA256SUMS") && echo "matches $HERE/SHA256SUMS"
fi
