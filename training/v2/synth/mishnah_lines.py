#!/usr/bin/env python3
"""Rebuild synth_text/mishnah_toratemet_lines.txt (heb_rivok 2.0's Mishnah lines) from the Sefaria files.

The line dataset (Rivok/tesseract-heb-rivok-v2-lines) no longer carries this file: the Torat Emet Mishnah is
CC BY-NC-SA 2.5 (non-commercial; Torat Emet's own terms), so it was removed from the CC BY-SA 4.0 dataset on
9 Dec 2026. heb_rivok 2.0 and 2.1 were trained with it, so an exact rebuild of 2.0 needs it back:

    python3 fetch_v2_sources.py --out V2_SOURCES --only text      # the 63 Sefaria JSON files (sha256 in text_sources.tsv)
    python3 -I synth/mishnah_lines.py V2_SOURCES/text/mishnah OUT.txt

One mishnah per line, in file-name order, cleaned as for every vowelled source (cantillation and bidi controls
removed, NFC). The output is checked against the sha256 of the file the models were trained with. Use of the
text is under Torat Emet's terms (non-commercial); train_v2.sh calls this only when the dataset lacks the file.
"""
import hashlib
import html
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent.parent)]
from gen_lines_v2 import clean_vowelled  # noqa: E402

SHA256 = "0ed40b81cddd4acbc8a4208e40d908ca58eb86b70cab230dfc8f75274ea312b8"     # 4,187 lines, as trained on
INVISIBLE = dict.fromkeys(map(ord, "͏​‌‍⁠﻿­︎️↩̇"))
PUNCT = str.maketrans({"…": "...", "−": "-", "‑": "-", "‐": "-", "‒": "-", "„": '"',
                       "‘": "'", "·": "", " ": " "})
HEB = re.compile(r"[א-ת]")


def clean(s):
    return clean_vowelled(html.unescape(re.sub(r"<[^>]+>", " ", s)).translate(INVISIBLE).translate(PUNCT))


def main():
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    lines = []
    for f in sorted(src.glob("*.json")):
        for v in json.load(open(f, encoding="utf-8")).get("versions", []):
            stack = [v.get("text")]
            while stack:
                x = stack.pop(0)
                if isinstance(x, list):
                    stack = list(x) + stack
                elif isinstance(x, str):
                    s = clean(x)
                    if HEB.search(s):
                        lines.append(s)
    data = "".join(l + "\n" for l in lines).encode("utf-8")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(data)
    got = hashlib.sha256(data).hexdigest()
    print(f"{out}: {len(lines):,} lines, sha256 {got}")
    if got != SHA256:
        sys.exit(f"sha256 differs from the file heb_rivok 2.0 was trained with ({SHA256})")


if __name__ == "__main__":
    main()
