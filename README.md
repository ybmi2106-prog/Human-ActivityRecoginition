# Human Activity Recognition with Neural Networks

**Project team:** Yogesh Balasubramanian and Rakshith Reddy Bellibatlu Chandrashekarreddy

Project 3 | Tasks 1–8 | UCI HAR Using Smartphones

## Overview

Classify six daily activities from 561 engineered accelerometer and gyroscope features. Compare classical baselines and 13 neural network configurations on participant-disjoint data, then evaluate the selected network and LinearSVC on the official test participants.

## Recorded results

| Model | Validation accuracy | Validation macro F1 | Test accuracy | Test macro F1 |
|---|---:|---:|---:|---:|
| Neural network E7 | 0.9659 | 0.9639 | 0.9325 | 0.9321 |
| LinearSVC | 0.9568 | 0.9555 | 0.9508 | 0.9518 |

LinearSVC generalised better on the nine unseen participants. The small validation advantage of the neural network did not transfer to test.

![Recorded test confusion matrix](results/recorded/figures/07-test-confusion.png)

## Repository map

- `notebooks/har_project.ipynb` — clean runnable notebook, all eight tasks.
- `notebooks/recorded_run.ipynb` — archived notebook with saved outputs; includes partially executed revisions.
- `src/har_pipeline.py` — equivalent standalone source code, runnable from the repository root.
- `requirements.txt` — proposed pinned environment; original exact versions are unknown.
- `results/recorded/` — archived metrics, plots, partition IDs, sanity-check evidence and verification log.
- `report/final_report.md` — final report and limitations.
- `tests/verify_submission.py` — lightweight offline verification of notebook, source, metrics and image files.

## Reproduce locally

Python 3.11 or 3.12 recommended. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python tests/verify_submission.py
MPLBACKEND=Agg python src/har_pipeline.py
```

Alternatively, launch `jupyter notebook`, open `notebooks/har_project.ipynb`, and select Restart Kernel and Run All. Run either method, not both, if only one experimental reproduction is needed. Training and Hyperband tuning may take substantial time. The notebook downloads the official dataset automatically (internet required); do not commit downloaded data. For offline execution, extract the official archive into `data/UCI HAR Dataset/` beforehand. See [UCI dataset](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones) and cite Anguita et al. (2013), *A Public Domain Dataset for Human Activity Recognition Using Smartphones*, ESANN.

On Colab, open the clean notebook, install dependencies if needed, restart the runtime, and run all cells. A fresh run saves outputs under `results/`, leaving `results/recorded/` intact. New generated files are ignored by Git to avoid overwriting historical evidence; review them before committing a new run. TensorFlow seeds and deterministic operations are enabled; numerical variation and machine-dependent timings are possible.

## Evaluation protocol

Official training: 7,352 windows from 21 participants. Split by participant using seed 42: 15 fit participants (5,270 windows), 6 validation participants (2,082 windows). Official test: 2,947 windows from nine different participants. Standardization and modelling PCA fit on fit participants only. The official test is described during EDA, but its model predictions are not used to tune the neural network. Final test evaluation uses the selected network and LinearSVC; later tasks analyse those same predictions. Macro F1 is the primary metric. Neural-network selection treats validation macro F1 within 0.003 as tied; smaller models then lower validation loss break ties.

## Reproduction status and known limitations

The committed recorded metrics and figures were extracted from the supplied notebook, not freshly retrained. The saved comparison includes Logistic Regression, while the revised pipeline uses Random Forest. The revised Random Forest result, direct gradient check, calibrated SVC and deployment size/latency have no saved execution evidence. The clean pipeline fixes calibration preprocessing so scaling occurs inside grouped calibration folds, adds assertions and exports evidence. These revisions require a fresh training run to validate. The offline verification checks only the package and recorded artifacts; it is not proof of end-to-end training. No trained weights or raw dataset were supplied. Do not claim that revised results have been reproduced until the clean notebook runs successfully.
