---
editor_options: 
  markdown: 
    wrap: 72
---

# Real Dataset Experiments: PVF vs Traditional Method Comparison

This directory contains the complete pipeline for evaluating the
Perturbed Validation Framework (PVF) against traditional validation
method on real-world medical datasets.

## 1. Datasets

-   **Breast Cancer Dataset** (`breast_cancer_processed.csv`, data
    source: <https://archive.ics.uci.edu/dataset/14/breast+cancer>)
-   **Cervical Cancer Dataset** (`cervical_cancer_cleaned.csv`, data
    source:
    <https://archive.ics.uci.edu/dataset/383/cervical+cancer+risk+factors>)

## 2. Experimental Workflow

### Step 1: Run Pipeline Experiments

Run the pipeline scripts to perform experiments across different
perturbation levels (variance/noise levels):

``` bash
# For Breast Cancer dataset
python3 pipeline_breast_cancer.py

# For Cervical Cancer dataset
python3 pipeline_cervical_cancer.py
```

**What these scripts do:**

-   Split each dataset into multiple data pieces using stratified k-fold

-   For each piece:

    -   Select 100 stratified samples

    -   Create 5-fold cross-validation

    -   Generate perturbed validation sets with specified noise levels

    -   Train Decision Tree models using both methods:

        -   **Traditional Method**: Direct validation on perturbed
            validation set

        -   **PVF**: Validation using perturbation-aware framework

        -   Evaluate models on external test sets

        -   Test **10 different perturbation levels** (σ values): -
            `[0.000001, 0.00001, 0.0001, 0.001, 0.01, 0.1, 0.2, 0.3, 0.4, 0.5]`

**Output:**

-   Creates timestamped directories for each variance level:

    -   `breast_cancer_results_{timestamp}/` (10 directories)

    -   `cervical_cancer_cleaned_results_{timestamp}/` (10 directories)

-   Each directory contains:

    -   `final_consolidated_results.csv` which are all model results for
        that variance level

    -   Individual fold result files

**Runtime:** Each pipeline takes several hours depending on your
hardware.

------------------------------------------------------------------------

### Step 2: Compile Variance Results

After all pipeline experiments are complete, compile results from all
variance levels into single files:

``` bash
python3 compile_variance_results.py
```

**What this script does:**

-   Scans for all result directories with timestamps

-   Maps timestamps to variance levels (chronological order)

-   Combines results from all 10 variance levels into one CSV per
    dataset

-   Adds variance column and method labels

-   Computes summary statistics

**Output:**

-   `breast_cancer_variance_results_compiled.csv`

-   `cervical_cancer_variance_results_compiled.csv`

**Note:** This script assumes the result directories are in
chronological order corresponding to the variance levels tested.

------------------------------------------------------------------------

### Step 3: Compare Methods by Piece-Fold

Generate detailed comparison statistics for each piece-fold combination:

``` bash
python3 compare_methods_by_piece_fold.py
```

**What this script does:**

-   Loads compiled variance results

-   For each unique piece-fold-variance combination:

    -   Compares PVF vs traditional method performance across metrics:

        -   F1 Score

        -   IE (Information Efficiency) metrics: γ = 0.1, 0.3, 0.5, 0.7,
            0.9

        -   Determines winner: 0=traditional better, 1=tie, 2=PVF better

        -   Generates summary statistics by:

            -   Overall performance

            -   By metric

            -   By variance level

            -   By data piece

**Output:**

-   `breast_cancer_method_comparison_by_piece_fold.csv`

-   `cervical_cancer_method_comparison_by_piece_fold.csv`

------------------------------------------------------------------------

### Step 4: Create Visualizations

To generate interactive HTML visualizations of the comparison results,
execute the following command:

``` bash
python3 create_comparison_visualization.py
```

**What this script does:**

-   Loads comparison results from Step 3

-   Creates two types of visualizations for each dataset:

    -   1\. **Best Performance Chart**: Shows the optimal σ for each
        metric with stacked bar chart 2.

    -   **Difference Line Chart**: Plots performance difference (PVF -
        Traditional) across all σ levels

**Output files:**

-   `breast_cancer_method_comparison_best_performance.html`

-   `breast_cancer_method_comparison_difference_line.html`

-   `cervical_cancer_method_comparison_best_performance.html`

-   `cervical_cancer_method_comparison_difference_line.html`

------------------------------------------------------------------------

## 3. File Structure

```         
Real/
├── README.md                                          # This file
│
├── Data Files
│   ├── breast_cancer_processed.csv                   # Breast cancer dataset
│   └── cervical_cancer_cleaned.csv                   # Cervical cancer dataset
│
├── Pipeline Scripts
│   ├── pipeline_breast_cancer.py                     # Step 1: Breast cancer experiments
│   └── pipeline_cervical_cancer.py                   # Step 1: Cervical cancer experiments
│
├── Analysis Scripts
│   ├── compile_variance_results.py                   # Step 2: Compile all variance results
│   ├── compare_methods_by_piece_fold.py              # Step 3: Method comparison analysis
│   └── create_comparison_visualization.py            # Step 4: Generate visualizations
│
├── Compiled Results (generated by Step 2)
│   ├── breast_cancer_variance_results_compiled.csv
│   └── cervical_cancer_variance_results_compiled.csv
│
├── Comparison Results (generated by Step 3)
│   ├── breast_cancer_method_comparison_by_piece_fold.csv
│   └── cervical_cancer_method_comparison_by_piece_fold.csv
│
├── Visualizations (generated by Step 4)
│   ├── breast_cancer_method_comparison_best_performance.html
│   ├── breast_cancer_method_comparison_difference_line.html
│   ├── cervical_cancer_method_comparison_best_performance.html
│   └── cervical_cancer_method_comparison_difference_line.html
│
└── Raw Results (generated by Step 1)
    ├── breast_cancer_results_20XX.../ (×10 directories)
    └── cervical_cancer_cleaned_results_20XX.../ (×10 directories)
```

------------------------------------------------------------------------

## 4. Experimental Design

### Data Splitting Strategy

#### Breast Cancer (5 pieces)

-   Each piece: \~100 samples
-   5-fold cross-validation per piece
-   External test set: Union of other 4 pieces

#### Cervical Cancer (6 pieces)

-   Each piece: \~100 samples
-   5-fold cross-validation per piece
-   External test set: Union of other 5 pieces

### Perturbation Approach

**Numerical Features:** Gaussian noise with standard deviation σ -
`x_perturbed = x + N(0, σ)`

**Nominal Features:** Random category switching with probability ξ with
Default ξ = 0.3

**Ordinal Features:** Distance-based perturbation with probability ξ and
decay λ with Default ξ = 0.2, λ = 1.0

### Evaluation Metrics

1.  **F1 Score**: Harmonic mean of precision and recall
2.  **Accuracy**: Overall classification accuracy
3.  **Precision**: Positive predictive value
4.  **Recall**: Sensitivity / True positive rate
5.  **IE (Information Efficiency)**: Custom metric for γ ∈ {0.1, 0.3,
    0.5, 0.7, 0.9}

### Model Selection Methods

**Traditional Method:**

-   Selects top 12 models based on direct validation performance

-   Evaluation: f1_score, IE_10p, IE_30p, IE_50p, IE_70p, IE_90p

**PVF Method:**

-   Selects top 12 models using 25th percentile of perturbed validation
    scores

-   Evaluation: f1_score_25p, IE_10p_25p, IE_30p_25p, IE_50p_25p,
    IE_70p_25p, IE_90p_25p

------------------------------------------------------------------------

## 5. Requirements

``` bash
pip install pandas numpy scikit-learn imbalanced-learn plotly
```

**Key Dependencies:** - `pandas`: Data manipulation - `numpy`: Numerical
operations - `scikit-learn`: Machine learning models and metrics -
`imbalanced-learn`: SMOTE for class balancing - `plotly`: Interactive
visualizations

------------------------------------------------------------------------

## 6. Quick Start

To run the complete pipeline:

``` bash
# Step 1: Run experiments (takes several hours)
python3 pipeline_breast_cancer.py
python3 pipeline_cervical_cancer.py

# Step 2: Compile results
python3 compile_variance_results.py

# Step 3: Compare methods
python3 compare_methods_by_piece_fold.py

# Step 4: Generate visualizations
python3 create_comparison_visualization.py
```

Then open the HTML files in your browser to view the interactive
visualizations.

------------------------------------------------------------------------

## 7. Notes

1.  **Reproducibility**: All scripts use fixed random seeds (typically
    42) for reproducibility.

2.  **Computational Cost**: The pipeline experiments (Step 1) are
    computationally intensive. Consider running them on a powerful
    machine or in parallel if possible.

3.  **Data Requirements**: Ensure the CSV files are properly formatted
    with appropriate column names before running the pipelines.
