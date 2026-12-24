# Dataset Shift in Cepstral Audio Deepfake Detection
### Source-Only Feature Selection, Augmentation and a Critical Re-evaluation

A research implementation and critical re-evaluation of **Multi-cepstral Feature Integration for Audio Deepfake Detection Under Domain Shift** by Daniele Alfano et al.

This project investigates how lightweight audio deepfake detectors perform when tested on datasets different from the ones used for training. It reproduces the original multi-cepstral pipeline, evaluates its cross-dataset generalisation, and introduces a source-only feature-selection approach called **SIS (Stable, Speaker-Invariant Selection)**.

The project also studies audio augmentation, feature stability, speaker-related information, random-subset controls and decision-threshold transfer.

---

## Table of Contents

- [Overview](#overview)
- [Research Objectives](#research-objectives)
- [Datasets](#datasets)
- [Methodology](#methodology)
- [Proposed Method: SIS](#proposed-method-sis)
- [Audio Augmentation](#audio-augmentation)
- [Experimental Setup](#experimental-setup)
- [Results](#results)
- [Visual Results](#visual-results)
- [Key Research Findings](#key-research-findings)
- [Limitations](#limitations)
- [Repository Structure](#repository-structure)
- [Installation](#installation)
- [Running the Experiments](#running-the-experiments)
- [Evaluation Metrics](#evaluation-metrics)
- [Acknowledgements](#acknowledgements)
- [References](#references)
- [Disclaimer](#disclaimer)

---

## Overview

Audio deepfake detection systems can achieve high accuracy on benchmark datasets but may fail when evaluated on audio collected under different conditions.

This problem is known as **dataset shift** or **domain shift**.

For example, a model trained on a controlled dataset such as ASVspoof 2019 may perform poorly when tested on real-world audio from the In-the-Wild dataset.

This research investigates that problem using four cepstral feature families:

- Mel-Frequency Cepstral Coefficients (MFCC)
- Linear-Frequency Cepstral Coefficients (LFCC)
- Constant-Q Cepstral Coefficients (CQCC)
- Gammatone Frequency Cepstral Coefficients (GFCC)

The original pipeline is re-implemented and evaluated under a stricter source-only experimental protocol.

A new feature-selection approach, SIS, is proposed to identify features that are stable under synthetic channel degradations and less dependent on speaker identity.

The study evaluates three public datasets across four zero-shot cross-dataset transfer settings.

### Main contributions

1. Re-implementation and evaluation of the original multi-cepstral detection pipeline.
2. Identification of weaknesses in target-dependent feature selection and oracle-threshold evaluation.
3. Development of SIS, a source-only feature-selection method.
4. Evaluation of augmentation-based training under channel degradation.
5. Comparison against full-feature, augmentation and random-subset baselines.
6. Investigation of decision-threshold reliability under dataset shift.
7. Statistical evaluation using multiple random seeds, bootstrap confidence intervals and Holm-corrected tests.

---

## Research Objectives

The main objectives are:

- Evaluate whether audio deepfake detectors generalise across different datasets.
- Investigate the stability of cepstral features under codec, noise and reverberation changes.
- Reduce dependence on target-domain information during feature selection.
- Study the relationship between speaker identity and feature representations.
- Evaluate whether audio augmentation improves cross-domain robustness.
- Compare selected features against random subsets of equal size.
- Investigate the difference between oracle-threshold performance and practically transferable decision thresholds.

---

## Datasets

Three public datasets were used.

### 1. ASVspoof 2019 LA

**Purpose:** Controlled benchmark and source-domain training/evaluation.

ASVspoof 2019 Logical Access (LA) contains bona fide and spoofed speech samples generated using different spoofing and voice-conversion systems.

Dataset partitions used:

| Partition | Number of utterances |
|---|---:|
| Train | 25,380 |
| Development | 24,844 |
| Evaluation | 71,237 |

Approximately 89.8% of the utterances in the reported protocol are spoofed.

### 2. In-the-Wild (ITW)

**Purpose:** Real-world audio evaluation and cross-dataset transfer.

The In-the-Wild dataset contains real-world audio collected under less controlled recording conditions.

| Property | Value |
|---|---:|
| Total clips | 31,779 |
| Spoofed clips | 37.2% |
| Split | Approximately 60/20/20 |
| Split strategy | Speaker-disjoint |

This dataset is particularly important for studying how models trained on controlled benchmarks behave on real-world audio.

### 3. The Fake-or-Real Dataset (FoR)

**Purpose:** Additional unseen target-domain evaluation.

FoR was used as an unseen target dataset rather than a primary training source.

| Property | Value |
|---|---:|
| Evaluated clips | 6,000 |
| Fake clips | 50.1% |
| Sampling | Stratified by label |

The evaluated sample was drawn from four versions:

- for-original
- for-norm
- for-2sec
- for-rerec

---

## Methodology

The research follows a multi-stage experimental pipeline.

### 1. Audio preprocessing

The audio preprocessing pipeline includes:

- Resampling to 16 kHz.
- DC offset removal.
- Band-pass filtering from 80 Hz to 7,900 Hz.
- RMS normalisation to -20 dB.

### 2. Feature extraction

Four cepstral feature families are extracted:

| Feature family | Coefficients |
|---|---:|
| MFCC | 13 |
| LFCC | 30 |
| CQCC | 30 |
| GFCC | 13 |

First- and second-order derivatives are appended to the static features.

Mean and standard-deviation statistics are calculated to produce a fixed-length representation.

The resulting feature vector contains **516 features per audio utterance**.

### 3. Classification

A two-hidden-layer Multi-Layer Perceptron (MLP) is used.

Architecture:

- Input: 516 features
- Hidden layer 1: 256 units
- Hidden layer 2: 128 units
- Activation: ReLU
- Dropout: 0.2
- Optimiser: AdamW
- Early stopping: Applied
- Feature standardisation: Source-training statistics

Additional classifiers, including KNN, Random Forest and XGBoost, are used for the reproduction and feature-family ablation experiments.

---

## Proposed Method: SIS

### Stable, Speaker-Invariant Selection

SIS is a source-only feature-selection approach designed to identify cepstral features that are:

1. Stable under channel degradation.
2. Less dependent on speaker identity.

Unlike target-dependent feature selection, SIS uses source-domain data to rank features.

### A. Channel stability

Synthetic degraded copies of source audio are generated using:

- μ-law 8 kHz telephony-band processing.
- MP3 compression at 32 kbit/s.
- Opus compression at 12 kbit/s.
- Additive noise at 10 dB SNR.
- Synthetic reverberation with RT60 = 0.5 seconds.
- 4 kHz low-pass filtering.

For each feature, the Wasserstein-1 distance between clean and degraded feature distributions is calculated.

The distances are normalised using the source feature standard deviation.

When attack identities are available, attack-related instability is also considered.

### B. Speaker invariance

On bona fide training speech, the proportion of feature variance explained by speaker identity is estimated.

Features strongly associated with speaker identity receive a lower selection score.

### C. SIS scoring

The final score is:

\[
\operatorname{score}_j =
\exp(-\lambda \widetilde{S}_j)(1-\eta_j^2)
\]

Where:

- \(S_j\) represents feature instability.
- \(\widetilde{S}_j\) is the instability normalised by its median.
- \(\eta_j^2\) represents the proportion of variance explained by speaker identity.
- \(\lambda\) controls the importance of stability.
- The reported default is \(\lambda=1\).

Features with higher SIS scores are preferred.

The selected feature count \(k\) is determined using the worst-case EER across clean source-development audio and degraded source-development domains, without using target labels.

### D. SIS variants

The experiments include:

- SIS
- SIS-static
- SIS-delta
- SIS + augmentation
- SIS-delta + augmentation

A discriminability-based variant is also evaluated as an ablation.

---

## Audio Augmentation

The study investigates whether training with degraded audio improves robustness to channel changes.

The augmentation pipeline uses synthetic channel degradations such as:

- Codec compression.
- Additive noise.
- Reverberation.
- Bandwidth limitation.

The experiments compare:

1. Full features trained on clean audio.
2. Full features trained on clean and degraded audio.
3. SIS trained on clean audio.
4. SIS trained on clean and degraded audio.

The purpose is to separate the contribution of feature selection from the contribution of augmentation.

---

## Experimental Setup

### Cross-dataset evaluation

Four zero-shot transfer settings were evaluated:

| Source dataset | Target dataset |
|---|---|
| ASVspoof 2019 LA | In-the-Wild |
| ASVspoof 2019 LA | Fake-or-Real |
| In-the-Wild | ASVspoof 2019 LA |
| In-the-Wild | Fake-or-Real |

Models are trained using source training data. Source development data and its degraded copies are used for feature selection and threshold selection.

FoR is treated as an unseen target.

### Evaluation protocol

- 10 random seeds for the principal experiments.
- 500 paired bootstrap resamples for the reported confidence intervals.
- Seed-level paired Wilcoxon tests.
- Holm correction across the 16 pre-registered comparisons.
- Random-subset null tests using 100 random subsets per relevant setting and variant.
- Checks for speaker and file overlap between training and test partitions.

### Baselines

The following methods are compared:

- Full 516-dimensional feature set.
- Full features with augmentation training.
- Random feature subsets.
- Original feature-selection method (Alfano-orig).
- Stability-only selection.
- AUC-only selection.
- SIS.
- SIS with augmentation.
- Static-only and derivative-only SIS variants.

The original feature-selection method uses target-domain information and labels for selecting the subset size. It is therefore treated as an oracle-assisted comparison, not as a source-only zero-shot method.

---

## Results

### 1. In-domain reproduction

The stronger classifiers reproduce the original study's in-domain results reasonably closely.

| Dataset | Classifier | Our EER | Original paper EER |
|---|---|---:|---:|
| In-the-Wild | MLP | 2.32% | 1.98% |
| ASVspoof 2019 LA | MLP | 7.73% | 7.62% |

The feature-family ablation also shows that LFCC and CQCC are stronger individual feature families than MFCC and GFCC in the reported In-the-Wild experiment.

### 2. Zero-shot cross-dataset results

**Equal error rate (EER, %). Lower is better.**

| Method | ASV → ITW | ASV → FoR | ITW → ASV | ITW → FoR | Mean |
|---|---:|---:|---:|---:|---:|
| Full (516) | 53.9 | 35.1 | 29.3 | 23.7 | 35.5 |
| Full + augmentation | 35.0 | 35.5 | 28.8 | 29.5 | 32.2 |
| Random-k | 54.5 | 35.1 | 29.3 | 24.7 | 35.9 |
| Alfano-orig* | 31.0 | 34.5 | 34.7 | 22.4 | 30.7 |
| SIS | 26.5 | 49.4 | 33.6 | 23.9 | 33.3 |
| SIS + augmentation | **22.6** | **35.7** | **27.5** | **25.9** | **27.9** |

*Alfano-orig uses target validation information and is not directly comparable with source-only methods.*

**Important observation:** SIS alone is not a universal improvement. Its performance varies considerably across transfer settings.

SIS combined with augmentation achieves the lowest mean EER among the source-only methods.

### 3. Key numerical findings

- SIS reduces EER from 53.9% to 26.5% in the ASVspoof → In-the-Wild setting.
- SIS + augmentation achieves a mean cross-dataset EER of 27.9%.
- Full features + augmentation achieve a mean cross-dataset EER of 32.2%.
- In the channel-degradation robustness experiment, full features + augmentation achieve 13.1% mean EER compared with 21.5% for full features without augmentation.
- The improvement of SIS + augmentation over full-feature augmentation survives Holm correction in only one of the four transfer settings.

### 4. Threshold-transfer findings

An important finding is that a low oracle EER does not necessarily mean that a model is reliable in deployment.

For the saved SIS + augmentation model trained on ASVspoof and tested on In-the-Wild:

| Metric | Result |
|---|---:|
| Oracle EER | 22.69% |
| Source-threshold accuracy | 38.76% |
| Source-threshold balanced accuracy | 49.65% |

A label-free Gaussian Mixture Model (GMM) threshold can improve balanced accuracy in some settings, but it is not consistently beneficial across all transfer directions.

This demonstrates that threshold transfer and calibration deserve as much attention as feature selection.

---

## Visual Results

All research figures and experimental output images are stored in the `Picture/` directory.

### F1. EER vs Feature Count (k)

Shows how the number of selected features affects cross-dataset EER and helps identify an appropriate feature subset size.

![F1 - EER vs k](Picture/F1_eer_vs_k.png)

### F2. Stability vs Discriminability

Examines the relationship between feature stability and discriminability and motivates the design choices used in SIS.

![F2 - Stability vs Discriminability](Picture/F2_stability_vs_discriminability.png)

### F3. Static vs Delta Composition

Compares static and derivative feature contributions in the selected feature subsets.

![F3 - Static vs Delta Composition](Picture/F3_static_vs_delta_composition.png)

### F4. Stability by Coefficient

Visualises the stability of individual cepstral coefficients under the evaluated conditions.

![F4 - Stability by Coefficient](Picture/F4_stability_by_coefficient.png)

### F5. Speaker Information

Examines the relationship between individual features and speaker identity, supporting the speaker-invariance component of SIS.

![F5 - Speaker Information](Picture/F5_speaker_information.png)

### F6. Detection Curves

Compares detector performance using detection-related curves across the evaluated settings.

![F6 - Detection Curves](Picture/F6_det_curves.png)

### F7. Codec Robustness

Evaluates the effect of codec and channel degradations on detection performance.

![F7 - Codec Robustness](Picture/F7_codec_robustness.png)

### F8. Class Prior Check

Investigates the effect of class-prior differences across datasets and their potential influence on threshold-based evaluation.

![F8 - Class Prior Check](Picture/F8_class_prior_check.png)

### F9. Lambda Sensitivity

Studies how the stability weight \(\lambda\) affects SIS performance.

![F9 - Lambda Sensitivity](Picture/F9_lambda_sensitivity.png)

### F10. Threshold Analysis

Compares decision-threshold strategies and illustrates the difference between oracle and practically transferable operating points.

![F10 - Threshold Analysis](Picture/F10_threshold_analysis.png)

### F11. Random Subset Null Test

Compares SIS against random feature subsets of the same size to investigate whether its performance is better than random selection.

![F11 - Random Subset Null](Picture/F11_random_subset_null.png)

### F12. Feature Group Analysis

Examines how individual cepstral feature groups contribute to cross-dataset score inversion and performance changes.

![F12 - Feature Group Analysis](Picture/F12_feature_group_analysis.png)

---

## Key Research Findings

### 1. Dataset shift significantly affects performance

High in-domain performance does not guarantee reliable performance on unseen datasets.

The ASVspoof → In-the-Wild transfer setting demonstrates this clearly.

### 2. Augmentation is an important source of robustness

Training with degraded audio improves robustness to channel changes more consistently than feature selection alone.

### 3. SIS provides setting-specific improvements

SIS substantially improves one challenging transfer setting, but its performance is not consistently better across all four settings.

### 4. Random-subset comparison is important

SIS beats random subsets in only three of eight setting–variant comparisons.

Therefore, the results do not establish that SIS is universally superior to arbitrary feature selection.

### 5. Threshold transfer is a major challenge

Oracle EER can hide poor practical performance when a threshold learned on the source dataset is transferred to an unseen target.

### 6. Feature groups can contribute to score inversion

Static LFCC and CQCC coefficients are associated with the score inversion observed in ASVspoof → In-the-Wild.

This is an observed association, not proof of a causal mechanism.

---

## Limitations

The research has several limitations:

1. Only two datasets are used as primary training sources.
2. Fake-or-Real is used as an unseen target, not as an additional training source.
3. SIS was designed after exploratory results from an earlier subsampled run, so its design is not completely independent of target-domain observations.
4. Synthetic channel degradations cannot perfectly represent all real-world recording conditions.
5. One codec, AMR-NB, was unavailable in the experimental environment.
6. The Fake-or-Real dataset combines versions that may share underlying audio.
7. Only one main classifier family is used for the principal cross-dataset experiments.
8. The statistical improvements of SIS + augmentation are not significant across all four transfer settings.
9. Threshold calibration remains unreliable under some forms of dataset shift.
10. The results should not be interpreted as evidence of deployment readiness.

### Future work

Potential directions include:

- Combining cepstral features with frozen self-supervised speech embeddings.
- Evaluating on non-English and code-mixed speech, including Hindi-English.
- Developing learned feature-stability criteria.
- Improving score calibration under dataset shift.
- Evaluating additional unseen datasets.
- Investigating more robust threshold-adaptation techniques.

---

## Repository Structure

The following is the recommended repository organisation. Adjust filenames to match the actual scripts and output files uploaded to GitHub.

```text
Audio-Deepfake-Detection/
│
├── README.md
│
├── Picture/
│   ├── F1_eer_vs_k.png
│   ├── F2_stability_vs_discriminability.png
│   ├── F3_static_vs_delta_composition.png
│   ├── F4_stability_by_coefficient.png
│   ├── F5_speaker_information.png
│   ├── F6_det_curves.png
│   ├── F7_codec_robustness.png
│   ├── F8_class_prior_check.png
│   ├── F9_lambda_sensitivity.png
│   ├── F10_threshold_analysis.png
│   ├── F11_random_subset_null.png
│   └── F12_feature_group_analysis.png
│
├── configs/
│   └── config.json
│
├── src/
│   ├── preprocessing/
│   ├── features/
│   ├── augmentation/
│   ├── feature_selection/
│   ├── models/
│   └── evaluation/
│
├── scripts/
│
├── results/
│   ├── metrics/
│   ├── predictions/
│   └── tables/
│
├── checkpoints/
│
├── requirements.txt
│
└── LICENSE
```

Dataset files are not included in this repository. Download them from their respective official sources and configure the dataset paths locally.

---

## Installation

### Requirements

The implementation uses Python and the following main libraries:

- NumPy
- Pandas
- SciPy
- Librosa
- Spafe
- PyTorch
- Scikit-learn
- XGBoost
- Matplotlib
- SoundFile
- FFmpeg

Install the dependencies:

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd Audio-Deepfake-Detection

python -m venv venv
```

Activate the environment:

**Windows**

```bash
venv\Scripts\activate
```

**Linux / macOS**

```bash
source venv/bin/activate
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

FFmpeg must also be installed and accessible from the system PATH for audio degradation and codec-based augmentation.

---

## Running the Experiments

The following describes the intended experimental sequence. Replace example script names and arguments with the actual entry points in the uploaded implementation.

### Step 1. Configure datasets

Download the datasets and configure their local paths in the project configuration.

```json
{
  "asvspoof_path": "PATH_TO_ASVSPOOF_2019_LA",
  "in_the_wild_path": "PATH_TO_IN_THE_WILD",
  "fake_or_real_path": "PATH_TO_FAKE_OR_REAL"
}
```

### Step 2. Preprocess audio

Resample, filter and normalise audio according to the experimental protocol.

### Step 3. Extract features

Extract MFCC, LFCC, CQCC and GFCC features and generate the 516-dimensional representation.

### Step 4. Generate degraded audio

Apply the synthetic channel degradations used in the SIS and augmentation experiments.

### Step 5. Calculate SIS scores

Calculate channel instability and speaker-identity information, then rank features.

### Step 6. Train models

Train the baseline, SIS and augmentation-based models.

### Step 7. Evaluate cross-dataset performance

Run the four zero-shot source-to-target transfer settings.

### Step 8. Generate outputs

Save evaluation metrics, prediction files, result tables and figures.

**Reproducibility note:** The exact executable commands should be added after matching them to the actual Python scripts and configuration files in this repository.

---

## Evaluation Metrics

The research uses the following metrics:

| Metric | Purpose |
|---|---|
| Equal Error Rate (EER) | Measures the point where false acceptance and false rejection rates are equal. |
| Accuracy | Measures overall classification correctness. |
| Balanced Accuracy | Accounts for differences in class distribution. |
| ROC / Detection Curves | Evaluate discrimination across decision thresholds. |
| Expected Calibration Error (ECE) | Measures the calibration of predicted confidence. |
| Bootstrap Confidence Intervals | Quantify uncertainty due to target-sample variability. |
| Wilcoxon Signed-Rank Test | Compares paired experimental results across seeds. |

**Important:** Oracle-threshold EER is an evaluation metric, not a directly deployable operating point. Practical threshold performance must also be evaluated using source-development or label-free thresholds.

---

## Acknowledgements

The author would like to express sincere gratitude to Dr. Arun Kumar Dubey, Associate Professor, for his valuable guidance and academic support throughout this research.

The author also acknowledges Dr. A.P.J. Abdul Kalam Technical University, Lucknow, and the Department of Information Technology for their academic environment and support.

Computational resources provided through Kaggle Notebooks, including GPU computing facilities, were used to conduct the experiments.

This research received no external funding.

---

## References

1. Alfano, D., Bisogni, C., Nappi, M., Narducci, F., and Pero, C. *Multi-cepstral Feature Integration for Audio Deepfake Detection Under Domain Shift.*  
   [Add the verified publication DOI or official paper URL.]

2. Müller, N. M., et al. *The In-the-Wild Dataset: A Real-World Dataset for Audio Deepfake Detection.*  
   [Add the verified publication details and dataset URL.]

3. ASVspoof 2019. *Automatic Speaker Verification Spoofing and Countermeasures Challenge.*  
   [Official dataset and challenge resource.]

4. Fake-or-Real (FoR) Dataset.  
   [Add the verified dataset publication and download URL.]

---

## Disclaimer

This repository is intended for academic research and experimentation in audio deepfake detection.

The models are research prototypes and have not been established as reliable tools for security, forensic or legal decisions.

All datasets used in this project are publicly available research datasets. No new voice cloning of real individuals was performed as part of this research.

The results should be interpreted in the context of the experimental protocols, datasets and limitations described above.

---

**Research focus:** Audio Deepfake Detection | Cepstral Feature Engineering | Domain Generalisation | Feature Selection | Audio Augmentation | Threshold Calibration | Cross-Dataset Evaluation
