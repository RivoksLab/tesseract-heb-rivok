# tesseract-heb-rivok

[heb_rivok](https://github.com/RivoksLab/tesseract-heb-rivok) and heb_rivok_lite are
Tesseract 5 models for printed Hebrew, fine-tuned by [Rivok Labs](https://rivoklabs.com/?ref=pypi-tesseract).
This package installs them with pip and tells Tesseract where they are. You still need
Tesseract itself (`apt install tesseract-ocr`, `brew install tesseract`, or the Windows
installer).

```bash
pip install tesseract-heb-rivok
```

| model | for | version |
|---|---|---|
| `heb_rivok` | Hebrew documents with English words and numbers, old print and niqqud. English is in the model, so no `+eng` | 2.2 |
| `heb_rivok_lite` | Hebrew and niqqud, about as fast as Ubuntu's `heb`; add `+eng` for English | 2.2 |

**New in 2.2 (package 2.2.0):** both models are retrained without the Mishnah text of 2.0 and 2.1
(Torat Emet, CC BY-NC-SA 2.5, no commercial use) and released under **CC BY-SA 4.0**. They read like
2.1 (within 0.7 points on our tests) and keep 2.1's built-in settings. Details:
[Version 2.2](https://github.com/RivoksLab/tesseract-heb-rivok#version-22).

**In 2.1 (package 2.1.0):** the models turn off Tesseract's noise filter, which threw away lines
dense with vowel marks (prayer books, the Bible, poetry) before the model saw them. The settings are
built into the files and apply when our model is the first language: `-l heb_rivok_lite+eng`, not
`eng+heb_rivok_lite`. The network is the same as 2.0's. On the vowelled 1885 Selichot, read line by
line (`--psm 7`, Tesseract 5.5.0), `heb_rivok`'s character error rate fell from 66% to 9%. Details:
[Version 2.1](https://github.com/RivoksLab/tesseract-heb-rivok#version-21).

Using `heb_rivok` in a project or product? We'd love to hear about it: [ronen@rivoklabs.com](mailto:ronen@rivoklabs.com).

The files are the integer ("fast") models from the
[GitHub release](https://github.com/RivoksLab/tesseract-heb-rivok/releases). The float
models are there too: `heb_rivok`'s float file reads vowels a little better, at about 1.3× the
time per line, and both are the starting point for further fine-tuning.

## Use

`python -m tesseract_heb_rivok` prints the folder that holds the two models:

```bash
tesseract page.png out --tessdata-dir "$(python -m tesseract_heb_rivok)" -l heb_rivok
```

From Python with [pytesseract](https://pypi.org/project/pytesseract/):

```python
import pytesseract
import tesseract_heb_rivok

text = pytesseract.image_to_string(
    "page.png", lang="heb_rivok",
    config=f'--tessdata-dir "{tesseract_heb_rivok.tessdata_dir()}"')
```

**When Tesseract needs more than these two models.** Some uses need Tesseract's own files
as well: another language (`-l heb_rivok_lite+eng`), page rotation (`osd`) or output
configs (`hocr`, `pdf`). OCRmyPDF and Docling need them too. For these, use the merged
folder: `--merged` builds a folder in your cache that links these models and everything in
your system's tessdata.

```bash
export TESSDATA_PREFIX="$(python -m tesseract_heb_rivok --merged)"
ocrmypdf -l heb_rivok scanned.pdf searchable.pdf
tesseract page.png out -l heb_rivok_lite+eng hocr
```

[Docling](https://github.com/docling-project/docling), with its Tesseract command-line
engine:

```python
import os
import tesseract_heb_rivok
from docling.datamodel.pipeline_options import OcrMode, PdfPipelineOptions, TesseractCliOcrOptions

tessdata = tesseract_heb_rivok.merged_tessdata_dir()
os.environ["TESSDATA_PREFIX"] = tessdata          # Docling lists languages without --tessdata-dir
opts = PdfPipelineOptions()
opts.ocr_options = TesseractCliOcrOptions(lang=["heb_rivok"], path=tessdata, mode=OcrMode.FULL_PAGE)
```

`python -m tesseract_heb_rivok --check` verifies the files and that Tesseract loads them.

## Results

Character error rate, lower is better; Tesseract 5.5.0. Each model against the Google tessdata_best
model it was fine-tuned from; this package installs our int8 files. The last column is Ubuntu's `heb`,
what most people have installed: Google's tessdata_fast model, a smaller, separately trained network,
not an int8 copy of tessdata_best.

| test | Google `script/Hebrew` (tessdata_best, float) | **heb_rivok** (int8) | Google `heb` (tessdata_best, float) | **heb_rivok_lite** (int8) | Ubuntu `heb` (tessdata_fast) |
|---|---:|---:|---:|---:|---:|
| 150 line crops from real Hebrew documents | 4.0% | **1.2%** | 4.0% | **1.7%** | 4.7% |
| Four old books (1872–1922), 1,087 lines | 7.8% | **2.7%** | 11.2% | **4.8%** | 11.3% |
| … the vowelled Selichot 1885: vowel marks read (higher is better) | 56% | **82%** | 17% | **61%** | 23% |
| [GlotOCR-bench](https://huggingface.co/datasets/cis-lmu/GlotOCR-bench) Hebrew, clean images | 20.7% | **10.9%** | 24.6% | **13.2%** | 21.2% |
| [HaZefira](https://github.com/omilab/historical_press) newspaper, 4,013 line crops | 14.3% | **4.8%** | 17.7% | **6.3%** | 17.5% |

The table was measured with 2.0. With 2.1, only the GlotOCR row changes among the tests we reran
(heb_rivok 10.0%, heb_rivok_lite 12.4%; GlotOCR runs at `--psm 6`, where Tesseract's noise filter
works); we did not rerun HaZefira or the 150 private crops. 2.2 was measured against 2.1 on line tests only
(see the model card); these rows were not rerun with it.

Google's `heb` can output only 6 vowel marks (shva, hiriq, segol, patah, qamats, dagesh), so most of
the lite model's vowel gain is marks it cannot write at all, not marks it misreads.

Method, more tests and how the models were trained are in the
[model card](https://github.com/RivoksLab/tesseract-heb-rivok#readme). The 150 crops come
from private documents; the four old books are public-domain scans with Hebrew Wikisource
transcriptions; GlotOCR-bench and HaZefira are public, and the repository's `eval/` scripts
rerun those numbers.

## Files

| file | SHA-256 |
|---|---|
| `heb_rivok.traineddata` (5.7 MB) | `48119fd81f779b3644103b5726f7e08bedfd33cc7f34fa33e13d8cc13ec56d3e` |
| `heb_rivok_lite.traineddata` (3.5 MB) | `d606c41338b838c6c7b43a4659c64b497d6b27125894808735cdd4c2df242840` |

## Licence

The model files (2.2) are licensed CC BY-SA 4.0 (`LICENSE-CC-BY-SA-4.0`), with the credits in `NOTICE`:
if you share them, or a model trained from them, keep that licence and the credits. The package's
code is Apache-2.0 (`LICENSE`). Package versions 2.0.0 to 2.1.0 ship the 2.0 and 2.1 models, which are offered under CC BY-NC-SA 4.0
(non-commercial); for commercial use, install 2.2.0 or later.
