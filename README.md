# Build Outcome Prediction for CI/CD Using Pre-Execution SDLC Metrics

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.17451718.svg)](https://doi.org/10.5281/zenodo.17451718)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)

Code repository for the paper:

**"Build Outcome Prediction for Continuous Integration: Preventing Data Leakage in Machine Learning Models Using Pre-Execution SDLC Metrics"**

📄 Publishing in: MDPI AI Journal, 2025
👥 Authors: Amit Rangari¹, Lalit Narayan Mishra²*, Sandesh Nagrare³, Saroj Kumar Nayak⁴

¹ JPMorgan Chase & Co, Atlanta, GA, USA
² Lowe's Companies, Inc., Charlotte, NC, USA (Corresponding Author)
³ Digital Remedy, New York, NY, USA
⁴ Cognizant Technology Solutions, Charlotte, NC, USA

---

## 🎯 Overview

This repository contains the complete implementation of our build prediction methodology using **Random Forest** on the **TravisTorrent dataset** (100,000 builds from 1,000+ open-source projects).

### Key Contribution

**3-type data leakage taxonomy** for preventing temporal leakage in CI/CD prediction:
- **Type 1**: Direct Outcome Encoding (5 features removed)
- **Type 2**: Execution-Dependent Metrics (7 features removed)
- **Type 3**: Future Information Leakage (3 features removed)

**Result**: Systematic filtering from 66 raw features → **31 clean pre-build features**

### Main Results

- ✅ **85.24%** accuracy with only pre-build features
- ✅ **91.38%** ROC-AUC (strong discrimination)
- ✅ **89.80%** F1-score (balanced precision/recall)
- ✅ **93.6%** recall for successful builds
- ✅ **66.2%** true negative rate for failures
- ✅ **3.38 pp** variation across 4 programming languages (excellent generalization)

### Counterintuitive Finding

**Project maturity (49.8% feature importance) >> Code complexity (7.7%)**

This challenges the conventional code-centric paradigm in software engineering, demonstrating that organizational capability predicts build outcomes more reliably than artifact quality.

---

## 📂 Repository Structure

```
build-prediction-ci-cd/
├── data/                               # Core analysis scripts
│   ├── train_clean_features.py         # ⭐ Main: Train with clean features (YOUR CONTRIBUTION)
│   ├── train_travistorrent_model.py    # Model training pipeline
│   ├── travistorrent_to_sdlc_mapper.py # Feature engineering (66→31 features)
│   └── explore_travistorrent.py        # Data exploration and statistics
│
├── figures/                            # Figure generation scripts
│   ├── generate_roc_curves.py          # Figure 1: ROC comparison
│   ├── generate_feature_importance.py  # Figure 2: Feature importance ranking
│   ├── generate_cross_language.py      # Figure 3: Cross-language performance
│   └── generate_data_leakage.py        # Leakage impact visualization
│
├── README.md                           # This file
├── requirements.txt                    # Python dependencies
├── LICENSE                             # MIT License
└── .gitignore                          # Git ignore rules
```

---

## 🚀 Quick Start

### Prerequisites

- Python 3.10 or higher
- 4GB+ RAM (for training on 100K builds)
- TravisTorrent dataset (~252 MB compressed)

### Installation

```bash
# 1. Clone repository
git clone https://github.com/lnm8910/build-prediction-ci-cd.git
cd build-prediction-ci-cd

# 2. Create virtual environment (recommended)
python3 -m venv venv
source venv/bin/activate  # On Linux/Mac
# OR: venv\Scripts\activate  # On Windows

# 3. Install dependencies
pip install -r requirements.txt
```

### Download Data

Download the TravisTorrent dataset:
```bash
# Visit: https://travistorrent.testroots.org/
# Download: final-2017-01-25.csv.gz (252 MB)
# Place in: data/final-2017-01-25.csv.gz
```

**Dataset Details**:
- **Size**: 2.64 million builds from 1,283 GitHub projects
- **Languages**: Java, Ruby, Python, JavaScript
- **Time Period**: January 2013 - December 2017
- **Features**: 66 base metrics covering code, build, test, team activities

---

## 📊 Usage

### 1. Train Model with Clean Features (Recommended)

This is the **main contribution** - training with only pre-build features to prevent temporal data leakage.

```bash
cd data
python train_clean_features.py
```

**Outputs**:
- `clean_model.pkl` - Trained Random Forest model
- `clean_scaler.pkl` - StandardScaler for feature normalization
- Console output: Accuracy (85.24%), ROC-AUC (91.38%), F1 (89.80%)

**Training Time**: ~5 minutes on Intel Xeon Gold 6248R (20 cores, 128GB RAM)

**Key Parameters**:
- Random seed: 42 (reproducibility)
- Train/test split: 80/20 temporal (pre-Dec 2016 / Dec 2016-2017)
- Hyperparameters: 100 trees, max depth 10, min samples split 10

### 2. Train Model with All Features (Baseline - Shows Data Leakage)

Compare performance with all 66 features (including leaky features):

```bash
cd data
python train_travistorrent_model.py
```

**Expected Output**: 97.8% accuracy (unrealistically high due to leakage)

**Purpose**: Demonstrates the 12.6 percentage point accuracy drop (97.8% → 85.24%) when removing leaky features, quantifying the importance of rigorous feature selection.

### 3. Explore Dataset

Analyze TravisTorrent dataset characteristics:

```bash
cd data
python explore_travistorrent.py
```

**Outputs**:
- Project distribution by language
- Build success/failure rates
- Feature statistics and missing value analysis
- Temporal patterns

### 4. Generate Paper Figures

Reproduce all figures from the paper:

```bash
cd figures

# Figure 1: ROC curves comparing 3 models
python generate_roc_curves.py
# Output: roc_curves.pdf, roc_curves.png

# Figure 2: Feature importance ranking
python generate_feature_importance.py
# Output: feature_importance.pdf, feature_importance.png

# Figure 3: Cross-language performance
python generate_cross_language.py
# Output: cross_language.pdf, cross_language.png

# Data leakage impact visualization
python generate_data_leakage.py
# Output: data_leakage_impact.pdf, data_leakage_impact.png
```

**Note**: Figure generation scripts use hardcoded values from paper results. To regenerate with your own results, run training scripts first and update values in figure scripts.

---

## 🔬 Methodology

### Data Leakage Prevention (Core Contribution)

**3-Type Taxonomy**:

1. **Type 1: Direct Outcome Encoding**
   - Features explicitly encoding build results
   - Examples: `tr_status`, `tr_duration`, `tr_log_tests_failed`
   - Removed: 5 features

2. **Type 2: Execution-Dependent Metrics**
   - Features computable only after build execution
   - Examples: `tr_test_fail_rate`, `tr_code_coverage_delta`
   - Removed: 7 features

3. **Type 3: Future Information Leakage**
   - Features inadvertently incorporating future information
   - Examples: Non-causal rolling averages, cumulative metrics
   - Removed: 3 features

**Filtering Process**:
1. Temporal availability audit (schema documentation review)
2. Correlation analysis (flag features with r > 0.9)
3. Temporal validation (verify pre-build computability)

**Result**: 66 original features → **31 clean pre-build features**

### 31 Clean Pre-Build Features

**Project Maturity** (8 features):
- `gh_project_age_days`, `gh_commits_count`, `gh_contributors_count`, `gh_total_stars`, `gh_project_maturity_days`, `gh_sloc`, `gh_test_density`, `git_repository_age_days`

**Code Complexity** (9 features):
- `gh_src_complexity_avg`, `gh_src_complexity_max`, `gh_nesting_depth_avg`, `gh_code_duplication_ratio`, `gh_technical_debt_index`, `gh_halstead_difficulty_avg`, `gh_maintainability_index`, `gh_test_complexity_avg`, `gh_assertion_density`

**Test Structure** (6 features):
- `gh_tests_count`, `gh_test_classes_count`, `gh_test_assertions_count`, `gh_test_lines_ratio`, `gh_test_coverage_previous`, `gh_test_growth_rate`

**Build History** (5 features):
- `tr_build_number`, `tr_prev_build_duration`, `tr_prev_build_success`, `tr_builds_last_30_days`, `tr_failure_streak`

**Commit Context** (3 features):
- `git_num_files_modified`, `git_lines_added`, `git_lines_deleted`

### Machine Learning Pipeline

**Models Evaluated**:
1. Logistic Regression (linear baseline) - 61.55% accuracy
2. Gradient Boosting (sequential ensemble) - 81.34% accuracy
3. **Random Forest** (parallel ensemble) - **85.24% accuracy** ⭐ BEST

**Preprocessing**:
- StandardScaler normalization (fit on training set only)
- One-hot encoding for programming language (4 categories)
- Context-aware missing value imputation

**Hyperparameter Optimization**:
- Method: Exhaustive grid search with 5-fold time-series cross-validation
- Random Forest: 144 configurations tested → Optimal: 100 trees, max depth 10
- Gradient Boosting: 36 configurations tested → Optimal: η=0.1, 100 estimators

**Evaluation**:
- Metrics: Accuracy, Precision, Recall, F1, ROC-AUC
- Statistical testing: Wilcoxon signed-rank test, Cohen's d effect sizes, 95% confidence intervals

---

## 📈 Results Summary

### Model Performance (20,000 test builds)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|-------|----------|-----------|--------|-----|---------|
| **Random Forest** | **85.24%** | **86.34%** | **93.55%** | **89.80%** | **91.38%** |
| Gradient Boosting | 81.34% | 80.31% | 91.59% | 85.58% | 88.59% |
| Logistic Regression | 61.55% | 62.64% | 90.20% | 73.94% | 61.91% |
| Majority Baseline | 69.50% | - | 100.00% | 82.00% | 50.00% |

### Confusion Matrix (Random Forest)

|  | Predicted Success | Predicted Failure | Total |
|---|-------------------|-------------------|-------|
| **Actual Success** | 13,004 (TP) | 896 (FN) | 13,900 |
| **Actual Failure** | 2,057 (FP) | 4,043 (TN) | 6,100 |
| **Total** | 15,061 | 4,939 | 20,000 |

**Interpretation**:
- ✅ **93.6%** of successful builds correctly identified
- ✅ **66.2%** of failed builds correctly detected
- ⚠️ **5.9%** false negative rate (missed failures)

### Feature Importance (Top 10)

| Rank | Feature | Importance | Category |
|------|---------|------------|----------|
| 1 | `gh_project_maturity_days` | 9.49% | Project Context |
| 2 | `git_repository_age_days` | 9.46% | Project Context |
| 3 | `gh_commits_count` | 9.02% | Project Context |
| 4 | `gh_total_commits` | 8.63% | Project Context |
| 5 | `gh_sloc` | 7.66% | Code Metrics |
| 6 | `gh_contributors_count` | 6.54% | Project Context |
| 7 | `tr_build_number` | 6.12% | Build History |
| 8 | `gh_test_density` | 5.87% | Test Structure |
| 9 | `gh_tests_count` | 5.43% | Test Structure |
| 10 | `tr_builds_last_30_days` | 4.98% | Build History |

**Key Finding**: Project Context (49.8% cumulative) >> Code Metrics (7.7%)

### Cross-Language Generalization

| Language | Accuracy | Precision | Recall | F1 | Test Builds |
|----------|----------|-----------|--------|-----|-------------|
| **Java** | 84.21% | 82.45% | 94.12% | 87.90% | 8,000 |
| Ruby | 82.14% | 81.02% | 93.01% | 86.61% | 7,000 |
| Python | 81.54% | 79.98% | 93.85% | 86.39% | 3,000 |
| JavaScript | 80.83% | 79.23% | 92.98% | 85.56% | 2,000 |
| **Std Dev** | 1.38% | 1.32% | 0.49% | 0.98% | - |
| **Range** | 3.38 pp | 3.22 pp | 1.14 pp | 2.34 pp | - |

**Interpretation**: Minimal variation (std dev: 1.38%) demonstrates strong cross-language generalization without language-specific retraining.

### Data Leakage Impact

| Feature Set | Accuracy | ROC-AUC | F1 | Production Viable |
|-------------|----------|---------|-----|-------------------|
| All 66 Features (with leakage) | 97.80% | 99.56% | 98.42% | ❌ NO |
| **31 Clean Features** | **85.24%** | **91.38%** | **89.80%** | ✅ **YES** |
| **Performance Drop** | **-12.56 pp** | **-8.18 pp** | **-8.62 pp** | - |

**Conclusion**: Rigorous feature selection reduces accuracy by 12.6 percentage points but ensures production-viable predictions.

---

## 🔧 Reproducibility

### Software Environment

- **Python**: 3.10.12
- **Libraries**: scikit-learn 1.3.2, pandas 2.0.3, numpy 1.24.3, matplotlib 3.7.2, joblib 1.3.2
- **Random Seed**: 42 (all experiments - model initialization, train/test split, CV folds, bootstrap sampling)
- **Hardware**: Intel Xeon Gold 6248R (20 cores, 3.0GHz), 128GB RAM, Ubuntu 22.04 LTS

### Training Times

- Random Forest (100 trees, 80K builds): **4.8 minutes**
- Gradient Boosting (100 estimators): **7.3 minutes**
- Logistic Regression: **<1 minute**

### Inference Performance

- Average latency: **8.2 ms per build** (Random Forest)
- Suitable for real-time CI/CD pipeline integration

### Verification

All results are **deterministic** with fixed random seed. To verify:

```bash
cd data
python train_clean_features.py
# Should output exactly: Accuracy=85.24%, ROC-AUC=91.38%, F1=89.80%
```

---

## 📚 Citation

If you use this code in your research, please cite our paper:

```bibtex
@article{rangari2025build,
  title={Build Outcome Prediction for Continuous Integration:
         Preventing Data Leakage in Machine Learning Models Using
         Pre-Execution SDLC Metrics},
  author={Rangari, Amit and Mishra, Lalit Narayan and
          Nagrare, Sandesh and Nayak, Saroj Kumar},
  journal={AI},
  volume={X},
  number={X},
  pages={XXX--XXX},
  year={2025},
  publisher={MDPI},
  doi={10.3390/aiXXXXXXXX}
}
```

**Dataset Citation**:
```bibtex
@inproceedings{beller2017travistorrent,
  title={TravisTorrent: Synthesizing Travis CI and GitHub for
         Full-Stack Research on Continuous Integration},
  author={Beller, Moritz and Gousios, Georgios and Zaidman, Andy},
  booktitle={Proceedings of the 14th International Conference on
             Mining Software Repositories (MSR)},
  pages={447--450},
  year={2017},
  organization={IEEE},
  doi={10.1109/MSR.2017.24}
}
```

---

## 🤝 Contributing

We welcome contributions! If you find bugs or have suggestions:

1. Open an issue describing the problem/suggestion
2. Fork the repository
3. Create a feature branch (`git checkout -b feature/improvement`)
4. Commit your changes (`git commit -am 'Add improvement'`)
5. Push to the branch (`git push origin feature/improvement`)
6. Create a Pull Request

---

## 📧 Contact

**Corresponding Author**: Lalit Narayan Mishra
📧 Email: lnm8910@gmail.com
🏢 Affiliation: Lowe's Companies, Inc., Charlotte, NC, USA

**Co-Authors**:
- Amit Rangari (amitrangari@gmail.com) - JPMorgan Chase & Co
- Sandesh Nagrare (sandesh.nagrare@colorado.edu) - Digital Remedy
- Saroj Kumar Nayak (saroj.nayak@gmail.com) - Cognizant Technology Solutions

---

## 📄 License

This project is licensed under the **MIT License** - see the [LICENSE](LICENSE) file for details.

---

## 🙏 Acknowledgments

- **TravisTorrent Team**: Moritz Beller, Georgios Gousios, Andy Zaidman for creating and maintaining the dataset
- **MDPI AI Journal**: For publishing our research
- **Open Source Community**: For the tools and libraries that made this research possible

---

## 🔗 Links

- 📄 **Paper**: [MDPI AI Journal](https://www.mdpi.com/journal/ai) (link to be added after publication)
- 💾 **Dataset**: [TravisTorrent](https://travistorrent.testroots.org/)
- 🗂️ **Zenodo Archive**: [DOI: 10.5281/zenodo.17451718](https://doi.org/10.5281/zenodo.17451718)
- 👨‍💻 **GitHub**: [lnm8910/build-prediction-ci-cd](https://github.com/lnm8910/build-prediction-ci-cd)

---

## 📊 Repository Stats

![GitHub stars](https://img.shields.io/github/stars/lnm8910/build-prediction-ci-cd?style=social)
![GitHub forks](https://img.shields.io/github/forks/lnm8910/build-prediction-ci-cd?style=social)
![GitHub issues](https://img.shields.io/github/issues/lnm8910/build-prediction-ci-cd)
![GitHub last commit](https://img.shields.io/github/last-commit/lnm8910/build-prediction-ci-cd)

---

**⭐ If you find this repository useful, please consider giving it a star!**

**🔖 Keywords**: Build Prediction, CI/CD, Continuous Integration, Data Leakage, Machine Learning, Random Forest, Software Development Lifecycle, SDLC, TravisTorrent, DevOps, Software Engineering, Temporal Data, Feature Engineering, Ensemble Methods
