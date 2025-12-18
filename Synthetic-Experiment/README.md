# Synthetic Data Experiment: PVF vs Traditional Method

This repository contains code for running synthetic experiments comparing the Perturbation Validation Framework (PVF) method against traditional model evaluation methods for feature selection.

## Overview

The experiment evaluates how well different feature selection methods work when models are exposed to noisy or perturbed test data. The PVF method evaluates feature pairs on multiple noisy test sets and selects features based on worst-case (25th percentile) performance, while the traditional method evaluates on a single test set.

## Experimental Workflow

### Step 1: Run the Main Experiment

The experiment can be run using three Python scripts that implement the same logic across different hyperparameter configurations:

- **`multiple_features_all.py`**: Runs the complete experiment across all hyperparameters
- **`multiple_features_50.py`**: Runs experiments with `original_size = 50`
- **`multiple_features_100.py`**: Runs experiments with `original_size = 100`

The experiments are divided into smaller scripts (50 and 100) to improve computational efficiency on cluster environments.

#### Hyperparameters Tested

- **Original sample sizes**: 50, 100
- **Noise column standard deviation**: 0.1
- **Class 2 center positions**: 0.1 to 2.9 (step size 0.2)
- **Noise addition standard deviations**: 0.000001, 0.00001, 0.0001, 0.001, 0.01, 0.1
- **Number of datasets per configuration**: 5,000
- **Number of noisy test sets (PVF method)**: 100 per dataset

#### Running on a Cluster

The code is designed for parallel execution on SLURM clusters. Use the `final.sbatch` script:

```bash
sbatch final.sbatch
```

**SBATCH Configuration:**
- Array jobs: 0-89 (90 total tasks)
- Maximum concurrent jobs: 30
- CPUs per task: 11
- Memory: 30GB per task
- Time limit: 90 hours

**Output:** `all_results.csv` (or `all_tests.csv` in the code)

This CSV contains raw test results for all feature pairs evaluated across all hyperparameter combinations, including:
- `method`: "new" (PVF) or "old" (traditional)
- `original_size`: Sample size used
- `noise_col_std`: Standard deviation of noise columns
- `center_2`: Mean position of class 2
- `noise_add_std`: Standard deviation of noise added to test sets
- `dataset`: Dataset index (0-4999)
- `pair`: Feature pair evaluated
- `testset`: Test set index (only for PVF method)
- `score`: Performance score (F1 or accuracy)
- `precision`, `recall`, `test_size`, `n_class2_test`: Additional metrics

### Step 2: Calculate Performance Metrics

After generating the raw results, calculate summary performance metrics using two scripts:

#### 2a. Calculate Information Efficiency (IE)

```bash
sbatch compute.sbatch
```

This runs `compute_ie_parallel_updated.py` which calculates the Information Efficiency metric for each hyperparameter configuration.

**SBATCH Configuration:**
- Array jobs: 0-89
- Maximum concurrent jobs: 30
- CPUs per task: 11
- Memory: 40GB per task
- Time limit: 90 hours

**Output:** `final_results.csv`

#### 2b. Calculate F1 Scores

```bash
sbatch compute_f1.sbatch
```

This runs `compute_f1.py` which calculates F1 scores for each hyperparameter configuration.

**SBATCH Configuration:**
- Same as above

**Output:** `final_f1_results.csv`

### Step 3: Statistical Significance Testing

Perform t-tests to determine if the differences between methods are statistically significant:

#### 3a. T-test for Information Efficiency

```bash
python t-test_ie.py
```

**Input:** `final_results.csv`  
**Output:** `combined_results_distinction.csv`

This adds a column indicating whether the performance difference between PVF and traditional methods is statistically significant.

#### 3b. T-test for F1 Scores

```bash
python t-test_f1.py
```

**Input:** `final_f1_results.csv`  
**Output:** `combined_f1_results_with_distinction.csv`

## File Structure

### Main Scripts
- `multiple_features_all.py` - Complete experiment (all hyperparameters)
- `multiple_features_50.py` - Experiment for sample size 50
- `multiple_features_100.py` - Experiment for sample size 100

### Computation Scripts
- `compute_ie_parallel_updated.py` - Calculate Information Efficiency metrics
- `compute_f1.py` - Calculate F1 score metrics

### Statistical Analysis
- `t-test_ie.py` - Statistical significance testing for IE
- `t-test_f1.py` - Statistical significance testing for F1

### SLURM Batch Scripts
- `final.sbatch` - Run main experiments
- `compute.sbatch` - Run IE calculations
- `compute_f1.sbatch` - Run F1 calculations

### Output Files
- `all_results.csv` / `all_tests.csv` - Raw experimental results
- `final_results_50.csv` - IE results for sample size 50
- `final_results_100.csv` - IE results for sample size 100
- `final_results_combined.csv` - Combined IE results
- `final_f1_results_50.csv` - F1 results for sample size 50
- `final_f1_results_100.csv` - F1 results for sample size 100
- `combined_results_distinction.csv` - IE results with significance testing
- `combined_f1_results_with_distinction.csv` - F1 results with significance testing

## Methods Comparison

### PVF Method ("new")
1. Generate multiple (100) noisy versions of the test set
2. Evaluate each feature pair on all noisy test sets
3. Calculate the 25th percentile (worst-case) performance for each pair
4. Select the feature pair with the highest 25th percentile score

### Traditional Method ("old")
1. Evaluate each feature pair on a single clean test set
2. Select the feature pair with the highest score

## Requirements

The experiments require:
- Python 3.x
- scikit-learn
- pandas
- numpy
- joblib
- imblearn (for SMOTE)
- filelock

## Notes

- All experiments use logistic regression as the base classifier
- Class imbalance is handled using SMOTE (when sufficient samples exist)
- The experiments use an 80/20 class split and 70/30 train/test split
- Feature pairs are generated from 5 total features (2 informative + 3 noise features)
- Results use either F1 score (for easier tasks) or accuracy (for harder tasks) based on class separation
- Parallel processing is implemented at both the dataset level and test set level for efficiency

## Citation

If you use this code, please cite the relevant paper describing the Perturbation Validation Framework (PVF) method.

