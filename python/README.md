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
| `heb_rivok` | Hebrew documents with English words and numbers, old print and niqqud. English is in the model, so no `+eng` | 2.1 |
| `heb_rivok_lite` | Hebrew and niqqud, about as fast as the standard `heb` model; add `+eng` for English | 2.1 |

**New in 2.1 (package 2.1.0):** the models turn off Tesseract's noise filter, which threw away lines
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
works); we did not rerun HaZefira or the 150 private crops.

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
| `heb_rivok.traineddata` (5.7 MB) | `18a701d0b4c34d09350f977e6e273ef509395f256cdef10f22ac8c2842622cad` |
| `heb_rivok_lite.traineddata` (3.5 MB) | `c349313a2b8cf99731998527678bcf35774f15ad4903e0a08283e32c9d992de2` |

## Licence

Apache-2.0, like the tessdata_best models and langdata_lstm text they are built on.
