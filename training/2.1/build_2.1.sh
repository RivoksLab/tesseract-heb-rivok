#!/usr/bin/env bash
# Turn the four released 2.0 files into 2.1: add a config component (noise_filter_off.config) and a new
# version string with `combine_tessdata -o`. Nothing else in the files changes: the script checks that
# every other component (network, character set, recoder, dictionaries) is byte-identical to 2.0, and
# that the results match SHA256SUMS in this folder.
#
#   bash build_2.1.sh OUT [SRC]
#
#   OUT   output folder; gets tessdata/ and tessdata_best/ with both models, and release/ with the
#         GitHub release files (heb_rivok.traineddata, heb_rivok_lite.traineddata, tessdata_best.zip,
#         SHA256SUMS.txt), laid out as in the v2.0 release
#   SRC   folder holding the 2.0 files as tessdata/ and tessdata_best/; default: the v2.0 tag of
#         this repository (git show). The release files of v2.0 work too, once tessdata_best.zip is
#         unzipped next to the two integer files placed in tessdata/.
#
# Needs combine_tessdata (Tesseract 5), sha256sum, zip. Checked with Tesseract 5.5.0 (Ubuntu 26.04).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="${1:?usage: build_2.1.sh OUT [SRC]}"
SRC="${2:-}"
CONFIG="$HERE/noise_filter_off.config"
MODELS=(heb_rivok heb_rivok_lite)
DIRS=(tessdata tessdata_best)
DATE=2026-12-10

# 2.0 files, as released on 2026-11-13
declare -A SHA20=(
  [tessdata/heb_rivok]=09ef1830f3393c590791abf9c18deca14450c8e5d3b556249d63b0183cf7a426
  [tessdata/heb_rivok_lite]=59da073ad0bca9449fa5a965996e49d0e2bee3c17e8b0b4e2769d67a7ce34c40
  [tessdata_best/heb_rivok]=673a4193be1f77565942a69480f3c28c7de9633f25f1fa318162f18fa258ba1b
  [tessdata_best/heb_rivok_lite]=3e70e4bdaac955add0cf25f4666ece244795cf7d523f4a4d3dfe52fa1b8b13d5
)

CHANGE="with a built-in config that turns off Tesseract's noise filter (textord_noise_rejwords 0, textord_noise_rejrows 0), so lines dense with vowel marks are no longer dropped before recognition; applies when it is the first language; network, character set and dictionaries identical to 2.0"
declare -A VERSION=(
  [heb_rivok]="heb_rivok 2.1 ($DATE, Rivok Labs): heb_rivok 2.0 $CHANGE. 2.0: tessdata_best script/Hebrew fine-tuned on real old-print lines (Hebrew Wikisource) and synthetic Hebrew, Hebrew/English and vowelled lines; 23 unused Hebrew characters added to the unicharset so Tesseract lays pages out right to left"
  [heb_rivok_lite]="heb_rivok_lite 2.1 ($DATE, Rivok Labs): heb_rivok_lite 2.0 $CHANGE. 2.0: tessdata_best heb fine-tuned on real old-print lines (Hebrew Wikisource) and synthetic Hebrew and vowelled lines; Hebrew only, use with +eng"
)

mkdir -p "$OUT"
OUT="$(cd "$OUT" && pwd)"
TMP="$(mktemp -d)"
trap 'rm -rf -- "$TMP"' EXIT

# 1. the 2.0 files, checked
for d in "${DIRS[@]}"; do
  mkdir -p "$TMP/v2.0/$d" "$OUT/$d"
  for m in "${MODELS[@]}"; do
    f="$d/$m.traineddata"
    if [ -n "$SRC" ]; then cp -- "$SRC/$f" "$TMP/v2.0/$f"
    else git -C "$HERE" show "v2.0:$f" > "$TMP/v2.0/$f"; fi
    got=$(sha256sum < "$TMP/v2.0/$f" | cut -d' ' -f1)
    [ "$got" = "${SHA20[$d/$m]}" ] || { echo "$f is not the 2.0 file (sha256 $got)" >&2; exit 1; }
  done
done
echo "2.0 files: sha256 OK"

# 2. add the config and the version string
for d in "${DIRS[@]}"; do
  for m in "${MODELS[@]}"; do
    f="$OUT/$d/$m.traineddata"
    cp -- "$TMP/v2.0/$d/$m.traineddata" "$f"
    cp -- "$CONFIG" "$TMP/$m.config"
    printf '%s' "${VERSION[$m]}" > "$TMP/$m.version"          # no trailing newline, as in 2.0
    combine_tessdata -o "$f" "$TMP/$m.config" "$TMP/$m.version" > /dev/null
    rm -f -- "$f.__tmp__"                                      # combine_tessdata -o leaves a backup
  done
done

# 3. every component except config and version is byte-identical to 2.0
for d in "${DIRS[@]}"; do
  for m in "${MODELS[@]}"; do
    a="$TMP/u/$d/$m/2.0" b="$TMP/u/$d/$m/2.1"
    mkdir -p "$a" "$b"
    combine_tessdata -u "$TMP/v2.0/$d/$m.traineddata" "$a/x." > /dev/null
    combine_tessdata -u "$OUT/$d/$m.traineddata" "$b/x." > /dev/null
    for c in "$a"/x.*; do
      n=$(basename "$c")
      [ "$n" = x.version ] && continue
      cmp -s "$c" "$b/$n" || { echo "$d/$m: component ${n#x.} differs from 2.0" >&2; exit 1; }
    done
    cmp -s "$b/x.config" "$CONFIG" || { echo "$d/$m: config component is not $CONFIG" >&2; exit 1; }
    extra=$(cd "$b" && ls | grep -vxF -f <(cd "$a" && ls) || true)
    [ "$extra" = x.config ] || { echo "$d/$m: unexpected new components: $extra" >&2; exit 1; }
  done
done
echo "2.1 files: every component but config and version byte-identical to 2.0 (lstm included)"

# 4. GitHub release files, laid out as v2.0's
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
