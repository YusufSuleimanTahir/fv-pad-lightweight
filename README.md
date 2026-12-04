# Lightweight finger vein presentation attack detection (reimplementation)

A 488,386-parameter CNN that decides whether a finger vein image comes from a real finger or from a presentation attack (a printed or displayed copy). It is built from Efficient Residual (EffRes) blocks with small symmetric depthwise kernels, and it is tested on two public single-material attack databases and on a multi-material database (glossy photo paper, high-quality paper and an AMOLED phone display).

This repository is a **clean reimplementation by the first author** of:

> Y. S. Tahir, B. A. Rosdi, A. D. Jarno, N. Z. Zamri and N. I. Roslan, "A lightweight CNN for finger vein presentation attack detection: multi-material analysis and limitations of supervised learning," *International Journal of Biometrics*, Inderscience, in press.

It was rebuilt from the paper's architecture table and experimental settings, not copied from the original experiment code, and every number below was produced by this code. The paper's own figures are shown next to them for comparison. Where the two differ, this README says so.

## Results

Error rates follow ISO/IEC 30107-3: **APCER** is the share of attacks accepted as genuine, **BPCER** the share of genuine images rejected as attacks, **ACER** their average. Mean ± standard deviation over 5 seeds (0–4). One RTX 4090 Laptop GPU, PyTorch 2.10.

### Public single-material databases

| Database | Test set per seed | Paper ACER (%) | This code: APCER | BPCER | ACER (%) |
|---|---|---|---|---|---|
| SCUT-SFVD | 720 genuine + 720 attack | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| IDIAP | 88 genuine + 88 attack | 0.00 ± 0.00 | 0.91 ± 1.48 | 0.23 ± 0.51 | 0.57 ± 0.70 |

On IDIAP, two of five seeds are error-free; the other three make 1, 3 and 1 errors out of 176. A 0.00 figure means no errors in a finite test set, not zero error in general.

### FVPAD-USM, multi-material

Each row trains on the attack materials listed and tests on all three. Cells give **APCER (%) per attack material**, then BPCER. Paper value / this code.

| Trained on | Glossy paper | High-quality paper | Phone display | BPCER |
|---|---|---|---|---|
| Glossy | 9.17 / **0.83 ± 1.24** | 87.36 / **3.33 ± 3.38** | 92.22 / **96.11 ± 4.67** | 8.61 / **12.08 ± 11.55** |
| High-quality | 91.53 / **14.86 ± 16.07** | 19.03 / **4.31 ± 4.35** | 95.70 / **96.94 ± 5.02** | 4.58 / **7.08 ± 9.39** |
| Display | 99.03 / **68.47 ± 20.27** | 63.89 / **95.83 ± 3.64** | 38.47 / **5.83 ± 2.67** | 4.03 / **7.92 ± 7.49** |
| Glossy + high-quality | 7.22 / **0.00 ± 0.00** | 24.58 / **0.83 ± 1.86** | 92.78 / **92.92 ± 7.98** | 5.97 / **12.22 ± 7.73** |
| Glossy + display | 4.58 / **5.83 ± 6.39** | 57.22 / **17.36 ± 9.78** | 38.61 / **4.58 ± 4.78** | 12.08 / **18.47 ± 12.13** |
| High-quality + display | 91.53 / **8.06 ± 7.23** | 5.42 / **3.06 ± 3.76** | 36.53 / **5.14 ± 6.83** | 4.30 / **16.67 ± 11.46** |
| All three | 8.19 / **0.69 ± 0.98** | 5.83 / **0.97 ± 1.81** | 47.08 / **21.39 ± 28.66** | 11.39 / **25.28 ± 20.23** |

Paper values (mean of 5 seeds; standard deviations are in the paper) are from its Tables 7–9. All-three model, overall ACER: paper 15.88 ± 4.39, this code 16.48 ± 13.94.

**What agrees with the paper**

- A model never shown display attacks accepts almost all of them (93–97% here, 92–96% in the paper). Paper and screen attacks do not stand in for each other.
- A display-only model accepts most paper attacks.
- SCUT-SFVD and IDIAP are close to error-free, in sharp contrast with the multi-material database.

**What differs**

- **Glossy and high-quality paper transfer to each other here** (APCER 3–15% on the unseen paper type); the paper reports they do not (87–92%).
- **Display attacks are caught when display is in training** (APCER about 5% in the one- and two-material rows); the paper reports 37–39%.
- **The all-three model is unstable across seeds.** Seeds 2–4 accept 0–2% of display attacks; seed 0 accepts 46.5% and seed 1 accepts 58.3%. Seed 1's validation loss was lowest at epoch 4, so early stopping kept a barely trained model (BPCER 61%). This drives the large standard deviations in the last row. The paper's central finding, that roughly half of display attacks pass even with all three materials in training, appears here in two of five seeds rather than consistently.
- BPCER is higher here throughout (7–25% against 4–12%).

The original experiment code for the paper's revised runs was not available, so these differences cannot be traced to one cause. Likely candidates are listed under [Reimplementation notes](#reimplementation-notes): the subject split drawn for each seed, the augmentation details and the checkpoint kept by early stopping.

## Install

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt                     # install the CUDA build of torch for your GPU
```

## Data

No images are included. Request each database from its owners and agree to their terms.

| Database | Owner | Images | Layout expected by `fvpad/data.py` |
|---|---|---|---|
| SCUT-SFVD | South China University of Technology (Qiu et al., 2017) | 3,600 genuine + 3,600 attack | `train/`, `dev/`, `test/`, each with `real/<subject>/` and `spoof/<subject>/`; file names start with the subject number |
| IDIAP (VERA finger vein spoofing) | Idiap Research Institute (Tome et al., 2015) | 440 genuine + 440 attack | cropped ROIs `Fingervein_Cropped/all/bf.<n>.png` and `pa.<n>.png` |
| FVPAD-USM | Universiti Sains Malaysia, with CyberSecurity Malaysia | 720 genuine + 3 × 720 attack (30 subjects, 4 fingers each) | `ROIs/Genuine/<finger>/` and `ROIs/Fake/{Glossy photo paper, High-quality paper, Digital Display}/<finger>/`, fingers numbered 0001–0120 |

FVPAD-USM is introduced in the paper. It is not distributed with this code.

## Train and evaluate

```bash
# one protocol, one seed
python train.py --dataset fvpad --data /data/FVPAD-USM --train-materials glossy,display --seed 0
python train.py --dataset scut  --data /data/SCUT-SFVD --seed 0
python train.py --dataset idiap --data /data/IDIAP     --seed 0

# every protocol, five seeds, then the summary table
FVPAD=/data/FVPAD-USM SCUT=/data/SCUT-SFVD IDIAP=/data/IDIAP bash run_all.sh
```

Each run writes `runs/<protocol>_seed<n>/result.json`: BPCER, APCER (overall and per material), ACER, ROC-AUC, split sizes and the best epoch. Add `--save-weights` to keep the model.

## Reimplementation notes

The model follows the paper's architecture table exactly and has **488,386 parameters**: a 3×3 convolution stem (64 channels) with 2×2 max-pooling, eight EffRes blocks (64 → 128 → 256 channels) with 3×1 and 1×3 depthwise kernels, global average pooling and a 256 → 2 linear layer. Training follows the paper: AdamW (weight decay 1e-4), OneCycleLR (max learning rate 2e-3), up to 50 epochs, early stopping on validation loss with patience 15, batch size 32, cross-entropy, 64×192 input, bona fide images oversampled to match the attack count, and rotation 10°, translation 0.2, zoom 0.2 and shear 0.2 augmentation. Choices the paper leaves open:

1. **Splits.** 60/20/20 train/validation/test by subject, drawn again for each seed (the seed shuffles the subject list). All fingers of a subject, and every attack made from them, stay in one split. The test split always holds all three attack materials; validation holds only the materials used for training.
2. **IDIAP split.** The copy of IDIAP used here carries no client identifiers, so its split keeps each genuine image together with its attack image but is image-disjoint, not subject-disjoint.
3. **SCUT-SFVD split.** The distributed train/dev/test folders are pooled and re-split by subject, giving the paper's test size (720 + 720).
4. **Checkpoint.** The model with the lowest validation loss is restored before testing.
5. **Augmentation.** `RandomAffine(degrees=10, translate=(0.2, 0.2), scale=(0.8, 1.2), shear=11.46)`, reading shear 0.2 as radians.
6. **Decision.** Genuine when the softmax probability of the genuine class is at least 0.5.
7. **Image width.** FVPAD-USM display ROIs are 59 pixels wide and the others 60, so every FVPAD-USM ROI is trimmed to 59 pixels before resizing. Otherwise the width alone would differ between classes.
8. **SCUT-SFVD orientation.** Its ROIs are stored upright and are turned to landscape before resizing.

## Citation

```bibtex
@article{tahir_fvpad_inpress,
  title   = {A lightweight {CNN} for finger vein presentation attack detection: multi-material analysis and limitations of supervised learning},
  author  = {Tahir, Yusuf Suleiman and Rosdi, Bakhtiar Affendi and Jarno, Ahmad Dahari and Zamri, Nor Zarina and Roslan, Nur Iylia},
  journal = {International Journal of Biometrics},
  note    = {In press}
}
```

## Licence

Code: MIT (see `LICENSE`). The databases keep their owners' licences and are not redistributed here. Trained weights are not published.
