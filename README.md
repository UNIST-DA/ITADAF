# ITADAF: An Iterative Framework for Active Domain Adaptation in Heterogeneous Image Streams

**Authors:** Thien Le, Jae Hun Cho, Kyubo Shin, Gi-Soo Kim, Jae Hoon Moon, Sungil Kim
(UNIST · THYROSCOPE INC. · Seoul National University Bundang Hospital)

## Overview

A model trained on standardized DSLR images often performs worse on photos that patients take with their own smartphones. ITADAF adapts such a model as target images arrive in streams and only a few of them can be annotated. Each time a new stream arrives, it runs one step:

1. **Split.** All target images received so far are split by patient into training (75%) and validation (25%) sets.
2. **Select and annotate.** CLUE (clustering with uncertainty-weighted embeddings) picks which unlabeled training images to annotate.
3. **Adapt.** MME-style semi-supervised domain adaptation updates the model using the source data, the labeled target images and the unlabeled target images. A soft-F1 loss and class-weighted sampling handle class imbalance.
4. **Choose.** M = 10 candidate models, plus the previous model left unchanged, compete on the validation set. The best one is the starting point of the next step.

![ITADAF framework](assets/fig_framework.png)

## Datasets

| | TAO (private) | Fundus (public) |
|---|---|---|
| Source | 2,040 DSLR images, 1,020 patients | Alibaba Tianchi, 35,126 images (5 DR grades → Normal / Abnormal) |
| Target | 2,400 smartphone images, 100 patients, 6 phone models | BiDR, 2,838 images (Normal / Abnormal) |
| Signs *S* | 5: RC, IC, CE, RE, SE | 1: DR |

The eye and eyelid regions are cropped and resized to 224 × 224. RC, IC and CE are predicted from the eye region, and RE and SE from the eyelid region:

![Preprocessing](assets/fig_preprocess.png)

The positive ratio varies strongly between signs (left). Pixel intensities differ between DSLR images and smartphone images, and also between phone models (right):

<p float="left">
  <img src="assets/fig_tao_dataset.png" width="42%" />
  <img src="assets/fig_device_shift.png" width="56%" />
</p>

The TAO data cannot be shared (SNUBH IRB). The Fundus datasets can be downloaded from their sources.

## Results

All numbers are Weighted F1-scores on the held-out test stream, averaged over 10 runs. Step 0 is the source-only model and Step 4 is the model after the last adaptation step. Non-Iter (B) is a single adaptation on the merged streams with the same total labeling budget.

| Dataset | Sign | Step 0 | Step 4 (ITADAF) | Non-Iter (B) |
|---|---|---|---|---|
| TAO | RC | 0.466 | **0.715** | 0.684 |
| TAO | IC | 0.667 | **0.847** | 0.845 |
| TAO | CE | 0.550 | **0.826** | 0.722 |
| TAO | RE | 0.597 | **0.695** | 0.640 |
| TAO | SE | 0.747 | **0.791** | 0.787 |
| TAO | Mean | 0.606 | **0.775** | 0.736 |
| Fundus | DR | 0.706 | **0.972** | 0.963 |

- Spreading the labels over steps beats a single adaptation: +5.3% on TAO and +0.9% on Fundus.
- ITADAF is on par with or slightly above DANN+AL: +1.1% on TAO and +0.7% on Fundus at the final step ([TAO](assets/fig_tao_gap_vs_dann_al_ci.pdf), [Fundus](assets/fig_fundus_gap_vs_dann_al_ci.pdf)).
- Score offsets between phone models persist after adaptation ([CE](assets/fig_device_ce.pdf), [RC](assets/fig_device_rc.pdf)).

## Project structure

```
ITADAF/
├── main.py               # entry point: splits | source | adapt | summarize
├── configs/original.yaml # all settings (paths, hyper-parameters, datasets)
├── scripts/run_all.sh    # full experiment (TAO and Fundus)
├── ifadaf/
│   ├── config.py         # YAML loading, --set overrides, per-task settings
│   ├── engine.py         # metrics, evaluation, source training loop
│   ├── data/             # datasets, image tables, samplers, split files
│   ├── models/           # ImageNet-pretrained ResNets, AdaptNet (DANN)
│   ├── adapt/            # soft-F1 loss, GRL, solvers (mme_f1 | mme | dann | ft | allft), CLUE
│   └── pipelines/        # step 0 (source), steps 1..K (target), candidates in parallel (Ray)
├── split/                # split_*.pkl
└── assets/               # figures
```

## Setup

```bash
git clone https://github.com/UNIST-DA/ITADAF.git
cd ITADAF
conda create -n ITADAF python=3.9.12
conda activate ITADAF
pip install -r requirements.txt
```

Adaptation needs at least one GPU. The candidates of a step are Ray tasks that each reserve one GPU, so they run in parallel.

## Data

Set the paths in `configs/original.yaml` (`paths`, `datasets`).

- **thyroid (TAO):** `image_dir/DSLR/{eye,eyelid}/<pnum>_*_{left,right}.*` and `image_dir/Smartphone/{eye,eyelid}/*_<pnum>_*_{left,right}.*`. The label tables are `1020_CAS_Label.xlsx` (DSLR) and `100_CAS_Label.xlsx` (smartphone). Place the split files `split_1020_random.pkl` and `split_pair_iter_win_<label>.pkl` in `split/` (they are not distributed with the code).
- **fundus:** `Tianchi/<grade 0-4>/*` and `BiDR/{train,test,valid}/{No_DR,DR}/*`. Generate the splits once with `python main.py splits --dataset fundus`.

## Running

```bash
# Step 0: source training (TAO: one model per sign, or --label-idx N for one sign)
python main.py source --dataset thyroid
python main.py source --dataset fundus

# Steps 1-4: ITADAF, and the baselines
python main.py adapt --dataset thyroid --mode iterative                    # ITADAF
python main.py adapt --dataset thyroid --mode non-iterative                # Non-iterative
python main.py adapt --dataset thyroid --mode iterative --da-strat dann    # DANN+AL

# Mean ± std over runs of a result directory
python main.py summarize --dataset thyroid --run-dir <output_dir>/results/<tag>/<timestamp>

# Everything for TAO and Fundus
bash scripts/run_all.sh
```

Any config entry can be overridden with `--set`, for example `--set adapt.lr=1e-5 adapt.num_rounds=5`. Use `--config FILE` to run with another YAML file.

## Outputs

Results go under `paths.output_dir`:

- `results/<tag>/<timestamp>/perf_iterative_<da_strat>_resnet34_<lbl_k|dataset>_run_<r>.json` holds the test-stream metrics of each step.
- `checkpoints/adapt/<tag>/<timestamp>/` holds the best model of each step.

In the output files, `Step1` is the source-only model (Step 0 in the paper) and `Step2`–`Step5` are adaptation steps 1–4. The metrics are, in order: Accuracy, F1, Sensitivity, Specificity, PPV, NPV, Negative F1, Macro F1, Micro F1, Weighted F1. The paper reports Weighted F1.

## Contact

To report a bug or discuss the code, contact **Thien Le** ([thienlb@unist.ac.kr](mailto:thienlb@unist.ac.kr)).

## License

MIT (see `LICENSE`).
