# PanoMix: detect-then-verify vs. end-to-end language-guided object search in 360° panoramas

Code, benchmark annotations and per-command predictions for the ICAART 2027 paper

> H.-D.-K. Nguyen, X.-N. Cao. *Detect-then-Verify versus End-to-End Models for Language-Guided Object Search in 360-Degree Panoramas.* ICAART 2027.

This repository is the exact state used for the paper's numbers. Code comments are in Vietnamese.

## What is here

| Path | Content |
|---|---|
| `mix/suites/S1..S6_test.jsonl` | PanoMix test suites (2,862 commands): ERP image path, command, initial heading, expected outcome (`one`/`all`/`none`/`ask`), target BFOVs `[yaw, pitch, x_fov, y_fov]` in degrees |
| `mix/train.jsonl`, `mix/dev.jsonl` | shared training set (18,079 commands) and development split |
| `mix/s56_train.jsonl` | S5/S6-style training commands built from PANDORA |
| `mix/review/s2hard.csv` | manually checked S2-hard (S2H) ids (`keep=1`) |
| `mix/*.py` | conversion of the source datasets to PanoMix (`convert.py`, `absent_multi.py`, `s2_hard.py`, `build.py`) and the main table (`table.py`) |
| `pipeline/` | the detect-then-verify pipeline: parser (`parse.py`), proposals on perspective views (`propose.py`), verifier (`verify.py`), `find.py`, evaluation (`eval_vi.py`), oracle analysis (`oracle_dev.py`), dev-set tuning (`tune_dev.py`) |
| `pipeline/parse_cache.jsonl` | cached outputs of the LLM command parser for every command, so no API key is needed to reproduce |
| `train/` | detector fine-tuning (`det_data.py`, `train_gdino.py`) and verifier LoRA data and training (`verify_data.py`, `lf_verify_v2.yaml`, `run_verify_v2.sh`) |
| `competitors/` | end-to-end baselines under the same budget: PanoWorld, EAGLE-360, HVS-3B, PanoSeeker-like, zero-shot VLM |
| `experiments/` | the preliminary detector study (Section 1) |
| `results/mix_<suite>_<method>.json` | per-command predictions and correctness of every method in the paper |
| `tests/` | unit tests |

Main methods in `results/`: `ours_train_v3` (Ours-train in the paper, the detect-then-verify pipeline), `panoworld_sft`, `eagle360_sft2048`, `hvs_sft`, `panoseeker_sft`, `vlm_erp_zs`; `*_zs` are zero-shot; `d2_*` and `ours_train_no*` are the ablations.

## Reproduce the main table from the released predictions

```bash
git clone https://github.com/Sansju/EAGLE-360 repos/EAGLE-360        # metric code (tested at 1afb0d6)
git clone https://github.com/wcpcp/PanoWorld repos/PanoWorld          # BFOV IoU code (tested at ec427d9)
pip install numpy pillow torch transformers pytest
PYTHONPATH=repos/EAGLE-360:repos/PanoWorld/train_copy python mix/table.py --ours ours_train_v3
PYTHONPATH=repos/EAGLE-360:repos/PanoWorld/train_copy python -m pytest -q tests
```

This prints accuracy with Wilson 95% intervals per suite and the McNemar tests (e.g. `ours_train_v3` 77.0 mean, `panoworld_sft` 83.7).

## Rerun the pipeline

Images are **not** redistributed. Download them from the original datasets and place them so that the `image` paths in the JSONL files resolve:

| Folder | Source |
|---|---|
| `data/aprs/{train,test}` | APRS, https://huggingface.co/datasets/FudanCVL/APRS_dataset |
| `data/eagle360_test/images` | EAGLE-360 test set, https://github.com/Sansju/EAGLE-360 |
| `data/panospace/images` | PanoSpace-Bench, https://huggingface.co/datasets/wcccp/PanoSpace-Bench |
| `data/hstar_bench/hos_bench`, `data/hstar_train` | H*Bench / HVS, https://github.com/humanoid-vstar/hstar |
| `data/pandora/PANDORA` | PANDORA (Xu et al., ECCV 2022) |
| `data/panoworld_img/images` | PanoWorld data, https://huggingface.co/datasets/wcccp/Pano_dataset (`mix/fetch_panoworld.py`) |

Trained weights (verifier LoRA adapter for Qwen3-VL-4B-Instruct and the fine-tuned Grounding DINO-tiny) are on Zenodo: https://doi.org/10.5281/zenodo.25119689. Unzip them into `train/ckpt/` as `qwen_verify_v2_lora/` and `gdino_mix/` (see the README there).

Then, e.g. for S1 (shell scripts assume a Linux GPU server; edit the paths at their top):

```bash
cd pipeline
python eval_vi.py --method ours_train_v3 --ann ../mix/suites/S1_test.jsonl --model ../train/ckpt/gdino_mix
```

`competitors/run_test.sh` runs every method on every suite; `competitors/sft_*.sh` and `train/run_verify_v2.sh` train the models within the 10 GPU-hour budget.

## Licence

Code: MIT (`LICENSE`). Annotations in `mix/` and predictions in `results/`: CC BY-NC 4.0 (`DATA_LICENSE`), because part of the training set is derived from the PanoWorld data (CC BY-NC 4.0). The source datasets keep their own licences; obtain and use their images under those terms.

## Citation

```bibtex
@inproceedings{nguyen2027detectverify,
  author    = {Nguyen, Hoang-Dang-Khoa and Cao, Xuan-Nam},
  title     = {Detect-then-Verify versus End-to-End Models for Language-Guided Object Search in 360-Degree Panoramas},
  booktitle = {Proceedings of the 19th International Conference on Agents and Artificial Intelligence (ICAART)},
  year      = {2027}
}
```
