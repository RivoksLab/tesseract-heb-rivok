# heb_rivok 2.2: the 2.0 recipe without the Torat Emet Mishnah

2.2 is a new training run. It reruns the 2.0 recipe from the 1.0 models, with one source left out:

- **Training:** [`../v2/train_2.2.sh`](../v2/train_2.2.sh) is [`../v2/train_v2.sh`](../v2/train_v2.sh) with
  these changes:
  - The `--vowelled mishnah=…:3` source is removed. Its weight goes to the Project Ben-Yehuda vowelled lines
    (`poetry` 4 → 7), so the vowelled share of the mix stays the same.
  - The Mishnah file is never unpacked from the dataset.
  - `latin` is split in two: `latingen` runs before training and `latinadd` after `train1a`, as in 2.0. This
    lets both models train side by side.
  - `release` writes the files under the run's internal names, `heb_rivok_c` and `heb_rivok_lite_c`.
  - A new step, `nf`, adds 2.1's [`noise_filter_off.config`](../2.1/noise_filter_off.config) to all four
    files.

  The script is kept exactly as it ran.
- **Run:** 8 Dec 2026, on one Intel i7-10700T machine:
  ```bash
  bash train_2.2.sh synth link prep lists1 latingen rare
  bash train_2.2.sh train1a latinadd train1b stage2 train2   # heb_rivok, in parallel with:
  bash train_2.2.sh lite trainlite                          # heb_rivok_lite
  bash train_2.2.sh release nf
  ```
  It used Tesseract 5.5.0's training tools.
- **Release files:** `bash build_2.2.sh OUT SRC` does the following:
  - takes the four trained files from `SRC`, which is the run's `$WORK/v2/release`;
  - checks their SHA-256;
  - renames them to `heb_rivok` and `heb_rivok_lite`;
  - writes a version string that says 2.2 and its licence (`combine_tessdata -o`);
  - checks that every other component is byte-identical, with the config equal to 2.1's;
  - lays out the GitHub release files as in v2.0 and v2.1;
  - compares everything with [`SHA256SUMS`](SHA256SUMS).

`lstmtraining` does not give bit-identical results across machines. A rerun of `train_2.2.sh` gives a model
that reads about the same, not the same bytes. Only `build_2.2.sh` reproduces the released files exactly,
and only from the trained files.

Licence of the 2.2 model files: CC BY-SA 4.0 (`../../LICENSE-CC-BY-SA-4.0`, credits in `../../NOTICE`).
Code in this folder: Apache-2.0, as the repository.
