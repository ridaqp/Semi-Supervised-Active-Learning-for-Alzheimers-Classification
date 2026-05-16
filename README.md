# Semi-Supervised and Active Learning for Alzheimer's Disease Diagnosis: Towards Cost-Efficient 3D Subject-Level CNNs

![Python](https://img.shields.io/badge/Python-3.7-blue?logo=python)
![Framework](https://img.shields.io/badge/Framework-PyTorch-orange?logo=pytorch)
[![Paper](https://img.shields.io/badge/IEEE-Published-blue?logo=ieee)](https://ieeexplore.ieee.org/document/10458754)

**Official implementation** of the paper:  
*Reducing Labeling Costs in Alzheimer's Disease Diagnosis: A Study of Semi-Supervised and Active Learning with 3D Medical Imaging*  
→ [Read on IEEE Xplore](https://ieeexplore.ieee.org/document/10458754)

---

## Abstract

Alzheimer's Disease (AD) is the most common cause of dementia and a leading target for early-intervention research. Deep learning models trained on brain MRI scans have shown promise for automated diagnosis — but obtaining expert-annotated medical imaging data is expensive and time-consuming.

This study investigates three label-efficient learning paradigms applied to a **3D subject-level convolutional neural network** for AD classification using ADNI MRI data:

- **Active Learning (AL)** — selectively queries the most informative samples for labeling
- **Semi-Supervised Learning (SSL)** — leverages unlabeled data alongside a small labeled set
- **Semi-Supervised Active Learning (SSAL)** — combines both to maximize efficiency

---

## Dataset

This project uses the **[Alzheimer's Disease Neuroimaging Initiative (ADNI)](https://adni.loni.usc.edu/)** dataset.

> ⚠️ The dataset is **not included** in this repository due to licensing restrictions. Access must be requested directly from ADNI.

### Data Format

Each split is a `.tsv` file with the following columns:

| Column | Description |
|---|---|
| `participant_id` | Unique subject identifier |
| `session_id` | Visit/session identifier |
| `age_bl` | Age at baseline |
| `diagnosis_sc` | Diagnostic label: `CN`, `MCI`, or `AD` |
| `image_path` | Path to the preprocessed 3D MRI scan (`.nii` or `.nii.gz`) |

---

## Environment Setup

Requires **Python 3.7** and **Conda**.

```bash
conda create -n ssal python=3.7
conda activate ssal
pip install -r requirements.txt
```

---

## Running Experiments
 
### Scripts
 
Select the script corresponding to the strategy you want to run:
 
| Script | Strategy |
|---|---|
| `main.py` | Fully supervised baseline |
| `uncertainty.py` | Uncertainty-based Active Learning |
| `representative.py` | Representative Active Learning |
| `pseudolabel.py` | Semi-Supervised Learning (pseudolabeling) |
| `oassal.py` | Sequential SSAL |
| `jssal.py` | Joint SSAL |
 
### Arguments
 
| Argument | Description |
|---|---|
| `--method` | Model architecture. Currently supports `liunet`[1]. Kept as a separate argument to allow future architectures. |
| `--epochs` | Number of training iterations |
| `--batch-size` | Batch size (recommended: `4` for 3D MRI) |
| `--data-split-ratio` | Fraction of the pool used as the initial labeled set (e.g. `0.1` = 10%) |
| `--data-path` | Path to the initial labeled training set `.tsv` |
| `--train-path` | Path to the unlabeled data pool `.tsv` |
| `--val-path` | Path to validation set `.tsv` |
| `--test-path` | Path to test set `.tsv` |
 
### Example Command
 
```bash
python uncertainty.py \
    --method liu \
    --epochs 50 \
    --batch-size 4 \
    --data-split-ratio 0.1 \
    --data-path data/train.tsv \
    --train-path data/pool.tsv \
    --val-path data/val.tsv \
    --test-path data/test.tsv
```

---

## Credits and References
 
This implementation was built upon the following works:
 
- [1] [A Comprehensive Study of Alzheimer's Disease Classification Using Convolutional Neural Networks](https://github.com/Information-Fusion-Lab-Umass/alzheimers-cnn-study)
- [2] [Deep Active Learning with PyTorch](https://github.com/cure-lab/deep-active-learning)
- [3] [DeepAL: Deep Active Learning in Python](https://github.com/ej0cl6/deep-active-learning)
- [4] [Pseudo Labeling to deal with small datasets](https://github.com/anirudhshenoy/pseudo_labeling_small_datasets/blob/master/pseudo_label-DL.ipynb)

---

## Acknowledgements

Data collection and sharing for this project was funded by ADNI (National Institutes of Health Grant U01 AG024904) and DOD ADNI (Department of Defense award number W81XWH-12-2-0012). ADNI is funded by the National Institute on Aging, the National Institute of Biomedical Imaging and Bioengineering, and through generous contributions from many private pharmaceutical companies and non-profit organizations.
