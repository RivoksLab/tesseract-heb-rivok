---
license: cc-by-sa-4.0
pipeline_tag: image-to-text
language:
  - he
  - en
tags:
  - ocr
  - tesseract
  - hebrew
  - traineddata
  - printed-text
  - niqqud
---

# heb_rivok: better Hebrew models for Tesseract

**[Article with examples](https://rivoklabs.com/research/tesseract-hebrew?ref=readme-tesseract)** · [Hebrew OCR benchmark: 11 free engines compared](https://rivoklabs.com/research/hebrew-ocr-benchmark?ref=readme-tesseract) · [GitHub release](https://github.com/RivoksLab/tesseract-heb-rivok/releases/tag/v2.2) · [Hugging Face](https://huggingface.co/Rivok/tesseract-heb-rivok)

heb_rivok makes Tesseract 5 read printed Hebrew better, with nothing new to install: each model is
one file that you copy next to Tesseract's own, and it works wherever Tesseract does, OCRmyPDF and
Paperless-ngx included. It is for anyone who runs Tesseract on Hebrew: modern documents, old books
and vowelled text (niqqud).

**Version 2.2** (2026-12-09) is retrained without the Mishnah text of 2.0 and 2.1, whose licence
(Torat Emet, CC BY-NC-SA 2.5) does not allow commercial use, and is released under **CC BY-SA 4.0**, the
licence of most of its training text. It reads like 2.1, with 2.1's built-in settings. See [Version 2.2](#version-22).

**Version 2.1** (2026-12-08; non-commercial licence, see [Licence and credits](#licence-and-credits)) keeps lines that Tesseract used to throw away before the model saw
them: lines dense with vowel marks, as in prayer books, the Bible and poetry. Tesseract's noise
filter takes such lines for specks; 2.1 turns it off inside the model file, so `-l heb_rivok` is all
it takes. The network is the same as 2.0's. On the vowelled 1885 Selichot, read line by line
(`--psm 7`, float file, Tesseract 5.5.0), the character error rate fell from 66% to 9%. See [Version 2.1](#version-21).

**Version 2.0** reads old print and vowelled text (niqqud) far better than the Google models it was
fine-tuned from, and modern documents better too. On 1,087 lines from four Hebrew books printed between
1872 and 1922, Google's `script/Hebrew` (tessdata_best) gets **7.8%** of characters wrong and
`heb_rivok` 2.0 **2.6%** (its int8 file 2.7%). On a vowelled 1885 prayer book it reads **82%** of the
vowel marks, against 56%. Ubuntu's `heb`, the smaller model most people have installed, gets 11.3% and
23%. See [Results](#results) and [Changes](#changes).

Two models, fine-tuned by [Rivok Labs](https://rivoklabs.com/?ref=readme-tesseract) from Google's own Hebrew models:

- **`heb_rivok`**: Hebrew, English and digits in one model, with niqqud. Fine-tuned from Google's
  `script/Hebrew` (tessdata_best). The more accurate of the two; start here.
- **`heb_rivok_lite`**: Hebrew and digits, with niqqud, fine-tuned from Google's `heb`
  (tessdata_best). About as fast as Ubuntu's `heb`; use it with `+eng` for English.

## If you use this, please credit

A line like this in your README, docs or About page is all we ask:

```text
Uses heb_rivok by Rivok Labs (https://github.com/RivoksLab/tesseract-heb-rivok)
```

To cite it in a paper, use [CITATION.cff](https://github.com/RivoksLab/tesseract-heb-rivok/blob/main/CITATION.cff)
(GitHub's "Cite this repository" button reads it). DOI (all versions):
[10.5281/zenodo.24981733](https://doi.org/10.5281/zenodo.24981733); version 2.2:
[10.5281/zenodo.25024055](https://doi.org/10.5281/zenodo.25024055). Licences of what the models are built on:
[Licence and credits](#licence-and-credits).

## Quick start

```bash
# check the hash first (table below), then copy the file next to Tesseract's other models
# (`tesseract --list-langs` prints the folder)
sha256sum heb_rivok.traineddata
sudo cp heb_rivok.traineddata /usr/share/tesseract-ocr/5/tessdata/

tesseract page.png out -l heb_rivok
ocrmypdf -l heb_rivok scanned.pdf searchable.pdf

tesseract page.png out -l heb_rivok_lite+eng       # the lite model needs eng for English
```

Or with pip: `pip install tesseract-heb-rivok`, then
`tesseract page.png out --tessdata-dir "$(python -m tesseract_heb_rivok)" -l heb_rivok`.

- **No `+eng` with `heb_rivok`.** English is already in the model.
- **Put our model first** when you combine languages: `-l heb_rivok_lite+eng`, not
  `eng+heb_rivok_lite` (and `heb_rivok+deu`, not `deu+heb_rivok`). Tesseract applies the settings
  built into a model only for the first language (see [Version 2.1](#version-21)).
- **Vowelled pages with the lite model:** use `heb_rivok_lite` alone, without `+eng`. On vowelled
  pages, `+eng` wrote Latin letters over vowelled lines in our test.
- **Line crops:** use `--psm 13` for crops that hold one line (see Limits).

| file (2.2) | size | use | SHA-256 |
|---|---:|---|---|
| `tessdata/heb_rivok.traineddata` | 5.7 MB | recognition (int8) | `48119fd81f779b3644103b5726f7e08bedfd33cc7f34fa33e13d8cc13ec56d3e` |
| `tessdata/heb_rivok_lite.traineddata` | 3.5 MB | recognition (int8), with `+eng` | `d606c41338b838c6c7b43a4659c64b497d6b27125894808735cdd4c2df242840` |
| `tessdata_best/heb_rivok.traineddata` | 12.4 MB | the most accurate (float); further fine-tuning | `b4d3bcfc235a0ea28d911f7f91d1f822a849e324070352eac9ed1c051fbc03af` |
| `tessdata_best/heb_rivok_lite.traineddata` | 6.1 MB | further fine-tuning (float) | `231e7e2e4785ba69a2e44b12e0ea3ae1da76deecf68821d335be33f81ade48fb` |

The 2.0 and 2.1 files stay available, unchanged, on the [v2.0](https://github.com/RivoksLab/tesseract-heb-rivok/releases/tag/v2.0)
and [v2.1](https://github.com/RivoksLab/tesseract-heb-rivok/releases/tag/v2.1) releases (SHA-256 under
[Changes](#changes)). For fine-tuning, 2.0 and 2.1 are the same network; 2.2 is a different one.

The float `heb_rivok` reads vowels a little better than the int8 file (below) at about 1.3× its time
per line. Use either with `-l heb_rivok`; put the one you want in your tessdata folder.

## Version 2.2

2.0 and 2.1 were trained partly on the Mishnah as published by Torat Emet. We first listed that text as
public domain; Torat Emet's own terms put it under CC BY-NC-SA 2.5, which does not allow commercial use
(`training/v2/README.md`). 2.2 is trained without it:

- **Same recipe as 2.0, one source fewer.** `training/v2/train_2.2.sh` is `train_v2.sh` with the Mishnah
  left out and its weight in the vowelled mix (3) given to the Project Ben-Yehuda texts (public domain,
  4 → 7), so vowelled lines keep the same share. Like 2.0, it starts from the 1.0 models, not from 2.0.
  The Mishnah was 3,134 of the 78,963 distinct lines `heb_rivok` 2.0 trained on (4.0%).
- **2.1's settings are built in** (the noise filter off; see [Version 2.1](#version-21)).
- **Licence: CC BY-SA 4.0** (`LICENSE-CC-BY-SA-4.0`). Most of the training text is CC BY-SA 4.0 (Hebrew
  Wikisource, Miqra according to the Masorah, Hebrew Wikipedia), so 2.2 is released under the same
  licence, with the credits in `NOTICE`. If you share the model files, or a model trained from them,
  keep that licence and the credits. The code in this repository stays Apache-2.0. 2.0 and 2.1 are now
  offered under CC BY-NC-SA 4.0 (non-commercial); see [Licence and credits](#licence-and-credits).
- **Not a byte-for-byte rebuild.** Tesseract's training is not bit-identical from one machine to another,
  so 2.2 is a new training run, not 2.0 minus a file. Its released files are averages of the last
  8 (`heb_rivok`) and 6 (`heb_rivok_lite`) checkpoints, as in 2.0, with no choice made on development
  scores. `training/2.2/build_2.2.sh` turns the trained files into the released ones (it changes only the
  version string).

Measured with Tesseract 5.5.5, `--psm 7`, one line per image, 2.1 → 2.2, each file against the 2.1 file of
the same kind. CER as printed / with vowel marks removed; in brackets, the 95% interval of the difference
(as printed), resampling whole pages.

| test | heb_rivok (int8) | difference | heb_rivok_lite (int8) | difference |
|---|---:|---:|---:|---:|
| Four old books, 1,087 lines | 2.82 / 1.77 → 2.81 / 1.77 | −0.02 [−0.10..+0.05] | 4.74 / 2.38 → 4.74 / 2.42 | −0.00 [−0.14..+0.14] |
| … of which the vowelled Selichot 1885, 155 lines | 9.00 / 4.39 → 8.77 / 4.26 | −0.22 [−0.55..+0.11] | 19.64 / 9.43 → 19.45 / 9.62 | −0.19 [−0.89..+0.54] |
| Milhamot Hashem 1923 (the dataset's development lines), 1,494 lines | 2.80 / 2.70 → 3.06 / 2.95 | +0.26 [+0.20..+0.33] | 2.39 / 2.34 → 2.39 / 2.32 | +0.00 [−0.06..+0.05] |
| A vowelled 19th-century prayer book (development lines), 281 lines | 64.56 / 1.81 → 64.57 / 1.91 | +0.01 [−0.21..+0.28] | 59.45 / 6.12 → 59.19 / 6.14 | −0.26 [−0.83..+0.35] |
| [HaZefira](https://github.com/omilab/historical_press) newspaper, 1874/1887: 4,013 lines | 4.81 / 4.69 → 4.88 / 4.75 | +0.07 [+0.01..+0.14] | 6.61 / 6.48 → 6.53 / 6.40 | −0.07 [−0.19..+0.02] |

- **Float files,** difference as printed: `heb_rivok` old books +0.02 [−0.06..+0.09], Selichot +0.01,
  Milhamot +0.22 [+0.17..+0.28]; `heb_rivok_lite` old books −0.05 [−0.15..+0.05], Selichot −0.47
  [−0.84..−0.04], Milhamot +0.07 [+0.02..+0.13].
- **The prayer book's as-printed numbers** (about 60%) come from the vowel marks in its reference text; read
  the column without marks there.
- **GlotOCR-bench Hebrew** (`--psm 6`, Tesseract 5.5.0, as in [Version 2.1](#version-21); mean CER, 100 lines;
  in brackets, the 95% interval of the difference, resampling lines): `heb_rivok` clean images 10.03 → 10.08
  (+0.05 [−0.37..+0.45]), "old document" images 22.63 → 23.18 (+0.55 [−0.01..+1.13]); `heb_rivok_lite` clean
  12.42 → 12.73 (+0.32 [−0.12..+0.78]), "old document" 25.61 → 26.25 (+0.64 [−0.08..+1.35]).
- **Not rerun with 2.2:** the [Results](#results) below (2.0), HaZefira pages, and the private line sets.

## Version 2.1

**Licence:** 2.0 and 2.1 are offered under CC BY-NC-SA 4.0 (non-commercial); for
commercial use, use 2.2. See [Licence and credits](#licence-and-credits).

Before the model reads anything, Tesseract analyses the page, and one step of that, a noise filter,
removes rows of small specks. A line dense with vowel marks (niqqud) and cantillation looks like
specks to it, so Tesseract dropped the whole line, and the output had an empty line where the text
was. The model itself reads vowels well. Two settings turn the filter off:
`-c textord_noise_rejwords=0 -c textord_noise_rejrows=0`. 2.1 builds them into the model file (its
`config` component), so everyone who uses `-l heb_rivok` gets them: Tesseract, OCRmyPDF, tesseract.js.
Nothing else changed: the network, character list and word lists are byte for byte those of 2.0, and
`training/2.1/` turns the 2.0 files into 2.1.

- **It applies only when the model is the first language.** `-l heb_rivok_lite+eng` gets the settings;
  `-l eng+heb_rivok_lite` does not, and drops the same lines as 2.0 (checked for all four files).
- **With 2.0, or any other model,** pass the two `-c` settings yourself.

Measured with Tesseract 5.5.0 (Ubuntu 26.04) on tests from the Results below, each model against
itself: 2.0 → 2.1. CER, lower is better; in brackets, lines that came back empty.

| test | heb_rivok (float) | heb_rivok (int8) | heb_rivok_lite (float) | heb_rivok_lite (int8) |
|---|---:|---:|---:|---:|
| Four old books, 1,087 lines, `--psm 7` | 13.40 → 2.78 (101 → 0) | 13.48 → 3.02 (101 → 0) | 13.99 → 4.84 (101 → 0) | 14.02 → 4.94 (101 → 0) |
| … of which the vowelled Selichot 1885, 155 lines, `--psm 7` | 66.17 → 8.95 | 66.48 → 10.16 | 69.23 → 20.25 | 69.31 → 20.75 |
| GlotOCR-bench Hebrew, clean images (`--psm 6`) | 11.05 → 10.24 | 10.85 → 10.03 | 13.72 → 12.98 | 13.17 → 12.42 |
| GlotOCR-bench Hebrew, "old document" images (`--psm 6`) | 24.55 → 21.76 | 25.03 → 22.63 | 27.37 → 24.97 | 27.80 → 25.61 |
| Four old books, 1,087 lines, `--psm 13` (as in Results) | 2.64 → 2.64 | 2.73 → 2.73 | 4.67 → 4.67 | 4.79 → 4.79 |

On 65 fully vowelled pages of the 1885 Selichot (none trained on; reference text from Hebrew
Wikisource, which leaves out running heads, so every engine's numbers are inflated: compare the two
columns), character error without the vowel marks:

| page mode | heb_rivok 2.0 → 2.1 | pages better / same / worse |
|---|---:|---:|
| `--psm 3` (Tesseract's command-line default), float | 29.15 → 23.62 | 39 / 22 / 4 |
| `--psm 6` (Tesseract's library default, as in tesseract.js), int8 | 47.96 → 11.90 | 65 / 0 / 0 |

- At `--psm 6`, 2.0 lost about a third of the lines of a vowelled page (974 lines output, against
  1,643 with 2.1). The "worse" pages at `--psm 3` print text that the reference leaves out (a running
  head, two lines at the foot of a page), which 2.1 now reads.
- **Unvowelled text:** on our 9 test pages (page by page) and 300 synthetic lines mixing Hebrew and
  English, 2.1 scored the same as 2.0 with Tesseract 5.5.0. With Tesseract 5.5.5 (float `heb_rivok`)
  one difference appeared: one junk line at the foot of one page (the 1922 travel book page went from
  1.3% to 2.1%; the 9-page mean from 1.17% to 1.36%). We did not
  rerun HaZefira or the private line sets with 2.1.
- **Other models gain from the same settings,** so compare like with like: Google's tessdata_best
  `heb` (`+eng` on pages) with the two settings went from 33.47% to 32.14% on GlotOCR "old document"
  images and from 77.57% to 40.40% on the Selichot lines at `--psm 7`.
- **Upstream:** the same filter drops dotted Arabic-script lines
  ([tesseract-ocr/tesseract#4582](https://github.com/tesseract-ocr/tesseract/issues/4582)), and
  [PR #4638](https://github.com/tesseract-ocr/tesseract/pull/4638) would bring most of those lines back
  in a future Tesseract release. Built from that PR in our test, Tesseract still dropped 11 of the 155
  Selichot lines (15.2% CER); with the settings off, none (8.9%). On Tesseract without that fix (5.5.5
  and earlier, and tesseract.js), 2.1's settings are the whole fix.

## Results

Character error rate (CER: the share of characters read wrong, missed or added; lower is
better) unless marked. "Words found" is word F1 against the page's own text; higher is better.

Each model is compared with the Google tessdata_best model it was fine-tuned from, float against
float, with our int8 file (`tessdata/`, the one for everyday use) next to it. The last column is
Ubuntu's `heb`, what most people have installed today (Ubuntu, Debian, Homebrew): Google's
tessdata_fast model, a smaller, separately trained network (last layer 128 units against 192 in
tessdata_best `heb`), not an int8 copy of tessdata_best.

**`heb_rivok` 2.0**, fine-tuned from `script/Hebrew` (on the public tests rerun with 2.1, only GlotOCR changes; see [Version 2.1](#version-21). We did not rerun HaZefira or the private sets with 2.1):

| test | Google `script/Hebrew` (tessdata_best, float) | **heb_rivok 2.0 (float)** | heb_rivok 2.0 (int8) | Ubuntu `heb` (tessdata_fast) |
|---|---:|---:|---:|---:|
| 150 lines from real documents, Hebrew only | 4.0% | **1.2%** | 1.2% | 4.7% |
| 253 lines from real documents, with numbers | 3.5% | **1.6%** | 1.6% | 4.5% |
| Four old books (1872–1922): 1,087 lines | 7.8% | **2.6%** | 2.7% | 11.3% |
| … the vowelled Selichot 1885: vowel marks read (higher is better) | 56% | **82%** | 82% | 23% |
| [GlotOCR-bench](https://huggingface.co/datasets/cis-lmu/GlotOCR-bench) Hebrew, clean images (many with niqqud) | 20.7% | **11.0%** | 10.9% | 21.2% |
| GlotOCR-bench Hebrew, "old document" images | 31.8% | **24.5%** | 25.0% | 34.0% |
| [HaZefira](https://github.com/omilab/historical_press) newspaper, 1874/1887: 4,013 lines | 14.3% | **4.8%** | 4.8% | 17.5% |
| HaZefira: 34 pages, words found (higher is better) | 75.5% | **92.2%** | 92.1% | 67.6% |
| 209 lines mixing Hebrew and English | 16.4% | **14.4%** | 14.3% | 19.3% |

**`heb_rivok_lite` 2.0**, fine-tuned from `heb` (for 2.1, see the note above the first table):

| test | Google `heb` (tessdata_best, float) | **heb_rivok_lite 2.0 (float)** | heb_rivok_lite 2.0 (int8) | Ubuntu `heb` (tessdata_fast) |
|---|---:|---:|---:|---:|
| 150 lines from real documents, Hebrew only | 4.0% | **1.7%** | 1.7% | 4.7% |
| 253 lines from real documents, with numbers | 4.3% | **1.5%** | 1.5% | 4.5% |
| Four old books (1872–1922): 1,087 lines | 11.2% | **4.7%** | 4.8% | 11.3% |
| … the vowelled Selichot 1885: vowel marks read (higher is better) | 17% | **61%** | 61% | 23% |
| GlotOCR-bench Hebrew, clean images | 24.6% | **13.7%** | 13.2% | 21.2% |
| GlotOCR-bench Hebrew, "old document" images | 33.5% | **27.4%** | 27.8% | 34.0% |
| HaZefira newspaper: 4,013 lines | 17.7% | **6.4%** | 6.3% | 17.5% |
| HaZefira: 34 pages, words found (higher is better) | 69.7% | **91.0%** | 91.0% | 67.6% |
| 209 lines mixing Hebrew and English | 19.8% | **14.7%** | 15.1% | 19.3% |

- **`+eng`:** `heb`, `heb_rivok_lite` and Ubuntu `heb` run with `+eng` on pages and mixed lines;
  `script/Hebrew` and `heb_rivok` include English and run alone.
- **Float or int8:** the two files of each model are within half a point of each other on every test.
- **Vowels:** Google's `heb` can output only 6 of the marks (shva, hiriq, segol, patah, qamats,
  dagesh), so on vowelled text the lite model's gain is mostly marks the start model cannot write at
  all. On unvowelled old print the lite model is close to `heb_rivok`; on vowelled text `heb_rivok`
  stays well ahead.
- **Not the word list:** `heb_rivok_lite`'s built-in word list is larger than Google's `heb`. With
  every model's word list removed, the gaps stay as large (lite against `heb` on real document lines
  1.7% against 4.1%, on the old books 4.9% against 11.0%).

### Vowels (niqqud) in detail

On 862 vowelled lines (a 19th-century prayer book, the 1885 Selichot and Tanakh text), share of the
vowel marks each model reads (and, of the marks it outputs, the share that are right):

| model | marks read | marks right | words exact, vowels included |
|---|---:|---:|---:|
| Ubuntu `heb` (tessdata_fast) | 30% | 56% | 5% |
| Google `heb` (tessdata_best, float) | 21% | 55% | 3% |
| Google `script/Hebrew` (tessdata_best, float) | 62% | 74% | 22% |
| heb_rivok 1.0 (int8) | 60% | 77% | 29% |
| **heb_rivok_lite 2.0** (float / int8) | **73%** / 73% | **86%** / 86% | **50%** / 49% |
| **heb_rivok 2.0** (float / int8) | **88%** / 85% | **93%** / 92% | **69%** / 66% |

Google's `heb` can output only 6 of these marks (shva, hiriq, segol, patah, qamats, dagesh), so most of
its gap to the lite model is marks it cannot write at all, not misreads.

Reliable (85% or more read): shva, qamats, patah, hiriq, holam, segol, dagesh, hataf patah, shin
and sin dots. Tsere and hataf segol are read most of the time. Weak: qamats qatan (in most fonts the
same shape as qamats), qubuts, meteg and hataf qamats.

Reading the vowels off the page also beats reading the letters and adding vowels with a vowelling
model: given the correct letters, Dicta's vowelling model (dictabert-large-char-menaked) gets 53% of
these words exactly right, against 66% for `heb_rivok` 2.0. Old prints and prayer books often vowel
differently from modern Hebrew.

### Settings and data

- **Settings:** line tests use `--psm 13`; pages use Tesseract's default; GlotOCR uses `--psm 6`, as its authors do. `heb` (and `heb_rivok_lite`) run with `+eng` on pages and mixed lines.
- **Public, rerunnable:** GlotOCR-bench (LMU Munich; evaluation-only licence) and HaZefira (OmiLab, Open University of Israel; real scans with transcriptions). Scripts are in `eval/`; they download the data, which is not redistributed here.
- **Four old books:** pages of four public-domain books (Vilna 1872, 1883, 1885; Warsaw 1922) scanned on Wikimedia Commons, with the validated Hebrew Wikisource transcriptions (CC BY-SA 4.0) split into printed lines and checked by hand. No page of these books was used in training. Ask us if you want the set.
- **Ours, private:** the 150 + 253 + 209 lines are cut from real documents whose owners did not agree to publication.
- **No overlap:** none of the test images were used in training.

## Examples

See them line by line, with errors marked, in the
[article](https://rivoklabs.com/research/tesseract-hebrew?ref=readme-tesseract#examples); `examples/` regenerates them:
whole pages read by Ubuntu's `heb` and by `heb_rivok`, default settings.

| page | Ubuntu `heb` | heb_rivok 1.0 | heb_rivok 2.0 |
|---|---:|---:|---:|
| A novel, printed in Vilna in 1872 (real scan) | 10.5% | 4.4% | **1.2%** |
| A travel book, printed in Warsaw in 1922 (real scan) | 6.2% | 1.3% | **1.1%** |
| A bank letter, faxed (text we wrote) | 6.7% | 1.4% | **0.3%** |
| A rental agreement, photocopied (same) | 4.3% | 0.8% | 1.3% |

- **We chose these pages** to show what the model fixes. Across all seven documents we wrote, the rates were 4.5% (Ubuntu `heb`), 1.0% (1.0) and 1.1% (2.0).
- **Fonts:** the documents we wrote use fonts that 1.0 never saw in training. 2.0's training fonts include them (with other texts), so for 2.0 they test unseen text in known fonts.
- **Scoring:** typographic variants (״ for ") and spaces before punctuation are not counted.
- **Real scans:** public domain via Wikimedia Commons (National Library of Israel scans). Their reference text comes from Hebrew Wikisource (validated pages, CC BY-SA 4.0).

## Limits

- **Pages with more than one column** come out right column first since 1.0.1.
  - Tesseract decides whether a model reads right to left by counting its characters (`UNICHARSET::major_right_to_left`). `heb_rivok` knows the 52 English letters, so its character list is padded with 23 Hebrew characters it never outputs (presentation forms; `training/pad_rtl.py`). The lite model has no English letters and needs no padding.
  - Upstream, tesseract-ocr/tesseract#4629 proposes a setting that would make the padding unnecessary.
- **Short lines that mix Hebrew and English.**
  - When a line is read on its own (`--psm 7`/`13`), or forms its own paragraph on a page (a heading, a table cell), Tesseract picks its direction from its words, and a tie goes to left-to-right. `הרצאה על Machine Learning` then comes out as `Machine Learning הרצאה על`.
  - This is Tesseract's code (`ResultIterator::CurrentParagraphIsLtr`), not the model, and stock models do the same. Reported upstream as [tesseract-ocr/tesseract#4680](https://github.com/tesseract-ocr/tesseract/issues/4680); `examples/direction/` reproduces it.
  - On the 209 real mixed lines, nearly all of `heb_rivok` 2.0's 14.3% is word order: counting characters regardless of order, 1.7%.
  - Long paragraphs are not affected.
- **To fix the word order and keep Tesseract: [ocrmypdf-hebrew](https://github.com/RivoksLab/ocrmypdf-hebrew)** (`pip install ocrmypdf-hebrew`).
  - With OCRmyPDF: `ocrmypdf --hebrew-tess-order -l heb_rivok scanned.pdf searchable.pdf` puts the words of mixed lines back in Hebrew reading order.
  - Without OCRmyPDF, the `hebrew-tess-order` command does the same to Tesseract's TSV or hOCR: `tesseract page.png - -l heb_rivok tsv | hebrew-tess-order > page.txt`.
  - On 20 synthetic pages with `heb_rivok` 1.0.1, OCRmyPDF's text output went from 10.8% to 2.7% character error.
- **Many mixed lines? Try [paddleocr-hebrew](https://github.com/RivoksLab/paddleocr-hebrew).**
  - It is our deep-learning Hebrew OCR. It assembles each line in Hebrew reading order: 3.6% on the same 209 lines.
  - It is much slower on a CPU (about 55 s per page) and fast on an NVIDIA GPU. On old print `heb_rivok` 2.0 is now ahead (HaZefira lines: 4.8% against 9.9%).
- **`--psm 7` and line crops.** With 2.0, Tesseract threw away 101 of the 1,087 old-book line crops at `--psm 7` before the model saw them (96 of them in the vowelled Selichot); 2.1 keeps every one. `--psm 13`, which skips Tesseract's page analysis, still reads these crops a little better (2.6% against 2.8%, float).
- **Niqqud:** see Vowels above. Holam haser for vav (U+05BA) comes out as holam (U+05B9); cantillation marks (טעמים) are not read.
- **Stray vowel marks on text without niqqud:** about one mark every 100 words for `heb_rivok` (the same as Google's `script/Hebrew`) and one every 240 for the lite model (Ubuntu's `heb`: one every 320).
- **Not trained for:** Rashi script, handwriting, decorative display fonts.
- **Speed** (Intel Core i7-10700T desktop, one thread, the model loaded once):
  - `heb_rivok`: 3.5 s per newspaper page (HaZefira) against 2.4 s for Ubuntu's `heb` alone and 4.5 s for `heb+eng`, which Hebrew pages with English need; 0.07 s per line against 0.06 s. The float file: 5.9 s per page, 0.09 s per line.
  - `heb_rivok_lite`: the same as Ubuntu's `heb` (2.4 s per newspaper page, 0.06 s per line); with `+eng` 4.0 s.
  - Loading `heb_rivok`'s larger file takes about 0.1 s more each time Tesseract starts, so on many small images one process per image is about 3× slower than Ubuntu's `heb`.

## How they were trained

- **Fine-tuning only.** Tesseract's `lstmtraining` continued training the 1.0 models (themselves fine-tuned from Google's) at learning rate 1e-4, on a CPU: about 4.5 hours for `heb_rivok` and 2 hours for the lite model. The released files are averages of the weights of the last training checkpoints, chosen on held-out development pages.
- **Real lines (new in 2.0):** 15,663 printed lines for `heb_rivok` and 14,291 for `heb_rivok_lite`, drawn from a pool of about 24,600 lines from public-domain Hebrew books of the 19th and early 20th century (scans on Wikimedia Commons, proofread Hebrew Wikisource transcriptions), cleaned of modernised spellings. The test books were kept out.
- **Synthetic lines:** modern documents, Hebrew with English (for `heb_rivok`), vowelled text (Tanakh, Mishnah in 2.0 and 2.1 only, Project Ben-Yehuda, and modern text vowelled with Dicta's model), look-alike letters, signs and document numbers, rendered in about 165 open fonts and damaged to look scanned, faxed, faded or photographed.
- **Character list:** 2.0 adds hataf vowels, qubuts, qamats qatan, meteg and rafe; the lite model also gains tsere, holam and the shin/sin dots it lacked.
- **Dictionary:** both models keep Tesseract's word, punctuation and number lists, built from langdata_lstm as in 1.0: for `heb_rivok`, the Hebrew word list plus the 150,000 most frequent English words; for the lite model, the Hebrew lists. 2.0 adds only the words that carry its new marks.
- **Want the details?** Everything 2.0 was trained on is public. `training/v2/` lists every document and source file, with a script that downloads them, and `train_v2.sh` repeats the training step by step. The lines, training lists and checkpoints are in the dataset [Rivok/tesseract-heb-rivok-v2-lines](https://huggingface.co/datasets/Rivok/tesseract-heb-rivok-v2-lines); from them, the released files rebuild byte for byte. The 1.0 recipe is in `training/`. 2.2: `training/v2/train_2.2.sh` and `training/2.2/` (see [Version 2.2](#version-22)).

## Changes

- **2.2** (2026-12-09): both models retrained without the Torat Emet Mishnah (CC BY-NC-SA 2.5); its share of the vowelled lines went to Project Ben-Yehuda texts. 2.1's built-in settings kept. Licence CC BY-SA 4.0. Within 0.7 points of 2.1 on every test we reran (old books, Selichot, HaZefira, GlotOCR). See [Version 2.2](#version-22).
- **2.1** (2026-12-08): a built-in config turns off Tesseract's noise filter (`textord_noise_rejwords 0`, `textord_noise_rejrows 0`), which dropped lines dense with vowel marks; applies when the model is the first language. The network, character list and word lists are unchanged from 2.0. See [Version 2.1](#version-21). Offered under CC BY-NC-SA 4.0, non-commercial (see [Licence and credits](#licence-and-credits)).
- **2.0** (2026-11-13): both models retrained with real old-print lines and much more vowelled text. Old print and niqqud are far better (`heb_rivok` 1.0 → 2.0, int8: four old books 8.1% → 2.7%, HaZefira lines 9.9% → 4.8%, Selichot vowel marks read 50% → 82%); modern documents are about the same. New characters: hataf vowels, qubuts, qamats qatan, meteg, rafe (and, in the lite model, tsere, holam and the shin/sin dots). The float `heb_rivok` is now offered for recognition too. Known regression: two of the seven example documents lose a few characters (Examples). Offered under CC BY-NC-SA 4.0, non-commercial (see [Licence and credits](#licence-and-credits)).
- **1.0.1** (2026-11-07): `heb_rivok` lays pages out right to left, so pages with columns come out in the right order (see Limits). Only its character list changed.
- **1.0** (2026-11-07): first release.

2.0 files ([v2.0 release](https://github.com/RivoksLab/tesseract-heb-rivok/releases/tag/v2.0)), SHA-256:
`tessdata/heb_rivok` `09ef1830f3393c590791abf9c18deca14450c8e5d3b556249d63b0183cf7a426`,
`tessdata/heb_rivok_lite` `59da073ad0bca9449fa5a965996e49d0e2bee3c17e8b0b4e2769d67a7ce34c40`,
`tessdata_best/heb_rivok` `673a4193be1f77565942a69480f3c28c7de9633f25f1fa318162f18fa258ba1b`,
`tessdata_best/heb_rivok_lite` `3e70e4bdaac955add0cf25f4666ece244795cf7d523f4a4d3dfe52fa1b8b13d5`.

2.1 files ([v2.1 release](https://github.com/RivoksLab/tesseract-heb-rivok/releases/tag/v2.1)), SHA-256:
`tessdata/heb_rivok` `18a701d0b4c34d09350f977e6e273ef509395f256cdef10f22ac8c2842622cad`,
`tessdata/heb_rivok_lite` `c349313a2b8cf99731998527678bcf35774f15ad4903e0a08283e32c9d992de2`,
`tessdata_best/heb_rivok` `cd408839e5d1a3ac81b0dbd298c25be93f4fc3640110e4a09afcfe83c9a0ec98`,
`tessdata_best/heb_rivok_lite` `821d6cd6209fa6ce72d733b9eda9ef435bd30cac08845f66c04b27818805679e`.

## Used by

- [**Otzaria**](https://github.com/Otzaria/Otzaria_Website), the open-source Jewish library
  ([otzaria.org](http://www.otzaria.org/)): the book editor on its website runs `heb_rivok_lite`
  in the browser with tesseract.js, so the page images stay on the user's machine. In their own
  test on 44 lines from 8 Otzaria scans, word errors fell from 24.6% to 9.4%
  ([commit](https://github.com/Otzaria/Otzaria_Website/commit/4a8d6b8)).
- [**Otzar Seforim**](https://github.com/dakulefsky/PDF) ([live app](https://dakulefsky.github.io/PDF/)):
  a browser PDF reader for studying seforim. Its Hebrew OCR runs `heb_rivok` in the browser with
  tesseract.js.
- [**Sefer OCR**](https://github.com/gav1256/sefer-scanner), the OCR and layout engine behind
  [Preserved Translations](https://github.com/gav1256/Preserved-Translations): it reads scanned
  sefarim, Talmud pages and Chumash with Rashi into text with its reading order and commentary
  streams. `heb_rivok` is its default Hebrew model, downloaded from a pinned release and checked
  against its SHA-256 ([pull request](https://github.com/gav1256/sefer-scanner/pull/6)).

Using these models in a project or product? We'd love to hear about it: open an issue or write to
[ronen@rivoklabs.com](mailto:ronen@rivoklabs.com), and we'll add you here.

## Licence and credits

- **Licence of the models, by version:**
  - **2.2:** CC BY-SA 4.0 (`LICENSE-CC-BY-SA-4.0`), with the credits in `NOTICE`. Commercial use is allowed.
  - **2.0 and 2.1: CC BY-NC-SA 4.0, non-commercial** ([licence](https://creativecommons.org/licenses/by-nc-sa/4.0/)). They were first released under Apache-2.0 (2.0 on 2026-11-13, 2.1 on 2026-12-08), which was a mistake. They were trained partly on the Mishnah as published by Torat Emet, whose terms (CC BY-NC-SA 2.5) do not allow commercial use and which we had wrongly listed as public domain, and on CC BY-SA 4.0 text (Hebrew Wikisource, Miqra according to the Masorah, Hebrew Wikipedia). The files are unchanged (same SHA-256). **For commercial use, use 2.2**, which reads the same and is trained without the Mishnah.
  - **1.0 and 1.0.1:** Apache-2.0. They were trained only from Google's Apache-2.0 models and langdata_lstm text, on rendered images.
  - **Code** in this repository (training, evaluation, examples, the pip package's code): Apache-2.0 (`LICENSE`).
- **Based on:** Google's tessdata_best `script/Hebrew` and `heb`, and the langdata_lstm training text, all Apache-2.0 (see `NOTICE`).
- **Training text and images (2.2):** Hebrew Wikisource transcriptions (CC BY-SA 4.0) of public-domain scans on Wikimedia Commons; Miqra according to the Masorah (Hebrew Wikisource, CC BY-SA 4.0); Project Ben-Yehuda (public domain); Hebrew Wikipedia (CC BY-SA 4.0), modern text vowelled with dicta-il/dictabert-large-char-menaked (CC BY 4.0). No Mishnah.
- **Training text and images (2.0 and 2.1):** Hebrew Wikisource transcriptions (CC BY-SA 4.0) of public-domain scans on Wikimedia Commons; Miqra according to the Masorah (Hebrew Wikisource, CC BY-SA 4.0); Mishnah (Torat Emet, CC BY-NC-SA 2.5, non-commercial; earlier versions of this README said public domain, see `training/v2/README.md`); Project Ben-Yehuda (public domain); Hebrew Wikipedia (CC BY-SA 4.0), modern text vowelled with dicta-il/dictabert-large-char-menaked (CC BY 4.0). Full list: `training/v2/`.
- **Fonts:** used only to render training images (Google Fonts and SIL, OFL-1.1; Culmus, GPL-2.0: 16 of its 45 font files carry the font exception, 29 do not, see `training/v2/fonts.tsv`); no font is distributed here.
- **Made by:** Rivok Labs. Contact: ronen@rivoklabs.com
- **Credit:** If you use it, a credit or a link back to this repository is appreciated.
