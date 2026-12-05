# heb_rivok 2.1: the 2.0 files plus a built-in config

2.1 is a settings release. Each of the four files is the 2.0 file with two changes made by
`combine_tessdata -o`:

- a `config` component, [`noise_filter_off.config`](noise_filter_off.config):
  ```
  textord_noise_rejwords 0
  textord_noise_rejrows 0
  ```
  These turn off the part of Tesseract's page analysis that throws away rows of small specks. A line
  dense with vowel marks (niqqud) and cantillation looks like specks to it, so Tesseract dropped the
  whole line before the model saw it.
- a new `version` string that says 2.1 and what changed (`combine_tessdata -d FILE` prints it).

The network, character set, recoder and dictionaries are byte-identical to 2.0; nothing was retrained.
[`../v2/`](../v2/) rebuilds the 2.0 files.

```bash
# from the v2.0 tag of this repository (git show), into OUT/
bash build_2.1.sh OUT
# or from the files of the v2.0 GitHub release (heb_rivok*.traineddata in SRC/tessdata/,
# tessdata_best.zip unzipped in SRC/)
bash build_2.1.sh OUT SRC
```

The script checks the 2.0 files against their published SHA-256, checks that every component other than
`config` and `version` is byte-identical to 2.0, writes the GitHub release files to `OUT/release/`
(laid out as in the v2.0 release), and compares everything with [`SHA256SUMS`](SHA256SUMS). Checked with
Tesseract 5.5.0's `combine_tessdata` (Ubuntu 26.04); both routes give the same bytes.

The config only applies when `heb_rivok` (or `heb_rivok_lite`) is the **first** language: Tesseract
reads the config of the first language only. `-l heb_rivok+eng` gets it; `-l eng+heb_rivok` does not.
The same settings can be given to 2.0 (or any model) on the command line:
`-c textord_noise_rejwords=0 -c textord_noise_rejrows=0`.
