from itertools import combinations
import itertools
from joblib import Parallel, delayed
import multiprocessing
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, accuracy_score, precision_score, recall_score
from collections import Counter
from sklearn.model_selection import train_test_split
import time
import random
import os
import sys
import argparse
from filelock import FileLock
from imblearn.over_sampling import SMOTE



def generate_feature_pairs(num_features):
    """
    Generate all possible non-repeated pairs of features.
    
    Args:
        num_features (int): Number of features.
        
    Returns:
        list: A list of tuples representing feature pairs.
    """
    feature_names = [f"x{i}" for i in range(1, num_features + 1)]
    
    feature_pairs = list(combinations(feature_names, 2))
    
    return feature_pairs

def generate_features_with_label(num_features):
    """
    Generate a list of features and the label.
    
    Args:
        num_features (int): Number of features.
        
    Returns:
        list: A list of feature names and the label.
    """
    # Create feature names as x1, x2, ..., xn
    feature_names = [f"x{i}" for i in range(1, num_features + 1)]
    
    # Add the label to the feature list
    feature_names.append("label")
    
    return feature_names

def add_noise_to_features(dataset, features, noise_types, m, p0_stay, k, a, b , continuous_variance, boolean_change_prob, random_state_addnoise):
    """
    Add different types of noise to dataset features to create augmented test data.
    
    Args:
        dataset: Original dataset as a pandas DataFrame
        features: List of feature names to add noise to
        noise_types: List of noise types ('ordinal', 'continuous', or 'boolean') for each feature
        m: Target number of augmented samples to generate
        p0_stay: Probability that an ordinal feature stays unchanged
        k: Decay rate for ordinal noise probability
        a, b: Currently unused parameters
        continuous_variance: Variance for continuous noise
        boolean_change_prob: Probability of changing boolean features
        random_state_addnoise: Random state for reproducibility
    
    Returns:
        pd.DataFrame: Augmented dataset with noisy features
    """
    augmented_data = pd.DataFrame()

    while len(augmented_data) < m:
        new_samples = []

        for _, row in dataset.iterrows():
            new_row = row.copy()

            for feature, noise_type in zip(features, noise_types):

                try:
                    if noise_type == 'ordinal':

                        min_value = dataset[feature].min()
                        max_value = dataset[feature].max()
                        feature_range = max_value - min_value

                        possible_changes = list(range(-feature_range, feature_range + 1))
                        probabilities = []

                        for change in possible_changes:
                            if change == 0:
                                probabilities.append(p0_stay)
                            else:
                                prob = p0_stay * np.e ** (-k*abs(change))
                                probabilities.append(prob)

                        probabilities = np.array(probabilities)
                        probabilities /= probabilities.sum()

                        adjustment = np.random.choice(possible_changes, p=probabilities)
                        if (new_row[feature]+adjustment > max_value):
                          new_row[feature]=max_value
                        elif (new_row[feature]+adjustment < min_value):
                          new_row[feature]=min_value
                        else:
                          new_row[feature] += adjustment

                    elif noise_type == 'continuous':
                        rng = np.random.default_rng(random_state_addnoise)
                        noise_value = rng.normal(loc=0, scale=continuous_variance, size=1)
                        new_row[feature] += noise_value

                    elif noise_type == 'boolean':
                        # if np.random.rand() < boolean_change_prob:
                        #   if new_row[feature] == 1:
                        #     new_row[feature] = 2
                        #   else:
                        #     new_row[feature] = 1
                        continue

                except Exception as e:
                    print(f"Error processing feature '{feature}' with noise type '{noise_type}': {e}")

            new_samples.append(new_row)

            if len(augmented_data) + len(new_samples) >= m:
                break

        augmented_data = pd.concat([augmented_data, pd.DataFrame(new_samples)], ignore_index=True)

    return augmented_data

def generate_multiple_noisy_datasets(dataset, features, noise_types, m, p0_stay, k, a, b, continuous_variance, boolean_change_prob, n_test_datasets):
    """
    Generate multiple noisy versions of a dataset for robust testing.
    
    Args:
        dataset: Original test dataset
        features: List of feature names
        noise_types: Types of noise for each feature
        m: Size of each noisy dataset
        p0_stay: Probability parameter for ordinal noise
        k: Decay rate for ordinal noise
        a, b: Currently unused parameters
        continuous_variance: Variance for continuous noise
        boolean_change_prob: Probability for boolean changes
        n_test_datasets: Number of noisy datasets to generate
    
    Returns:
        list: List of noisy datasets (each as a DataFrame)
    """
    noisy_datasets = []

    for i in range(n_test_datasets):
        noisy_dataset = add_noise_to_features(dataset, features, noise_types, m, p0_stay, k, a, b, continuous_variance, boolean_change_prob,random_state_addnoise = i)
        noisy_datasets.append(noisy_dataset)

    return noisy_datasets

def generate_gaussian_samples(n_class1, n_class2, mean1, mean2, cov1, cov2,random_state_gau):
    """
    Generates Gaussian-distributed samples for two classes.

    Parameters:
        n_class1 (int): Number of samples for class 1.
        n_class2 (int): Number of samples for class 2.
        mean1 (tuple): Mean of the Gaussian distribution for class 1.
        mean2 (tuple): Mean of the Gaussian distribution for class 2.
        cov1 (list of lists): Covariance matrix for class 1.
        cov2 (list of lists): Covariance matrix for class 2.

    Returns:
        numpy.ndarray: Array of shape (n_class1 + n_class2, 3) where the first two columns are the features (x1, x2)
                       and the third column is the class label (0 or 1).
    """
    # Generate class 1
    np.random.seed(random_state_gau)
    class1_samples = np.random.multivariate_normal(mean1, cov1, n_class1)
    class1_labels = np.zeros((n_class1, 1))  # Label for class 1 is 0

    # Generate class 2
    np.random.seed(random_state_gau)
    class2_samples = np.random.multivariate_normal(mean2, cov2, n_class2)
    class2_labels = np.ones((n_class2, 1))  # Label for class 2 is 1

    # Combine samples and labels
    samples_class1 = np.hstack((class1_samples, class1_labels))
    samples_class2 = np.hstack((class2_samples, class2_labels))

    # Concatenate both classes
    all_samples = np.vstack((samples_class1, samples_class2))

    return all_samples

def add_uncorrelated_noise(samples, noise_mean, noise_std, random_state_noisecol, num_noise_features):
    """
    Add multiple uncorrelated noise columns to the samples.
    
    These noise features serve as distractors to test feature selection robustness.
    
    Args:
        samples: Numpy array of samples with features and labels
        noise_mean: Mean of the Gaussian noise distribution
        noise_std: Standard deviation of the Gaussian noise
        random_state_noisecol: Random state for reproducibility
        num_noise_features: Total number of features (including the 2 original features)
    
    Returns:
        numpy.ndarray: Samples with added noise columns inserted before the label column
    """
    current_samples = samples
    for i in range(num_noise_features - 2):
        np.random.seed(random_state_noisecol)
        noise = np.random.normal(noise_mean, noise_std, samples.shape[0])
        noise_column = noise.reshape(-1, 1)
        current_samples = np.hstack((current_samples[:, :-1], noise_column, current_samples[:, -1:]))
    return current_samples

def evaluate_feature_combinations_multi(n_datasets=100, num_features=3, features=None, noise_types=None,
                                       m=100, p0_stay=0.6, k=0.5, a=-1, b=-1,
                                       continuous_variance=0.0025, boolean_change_prob=0,
                                       mean2=(0.3, 0.3), noise_std=0.1, n_class1=80, n_class2=20):
    """
    Evaluate feature combinations using the new method with multiple noisy test sets.
    
    This function generates multiple datasets, trains logistic regression models on different
    feature pairs, evaluates them on multiple noisy test sets, and tracks which feature pairs
    perform best based on their 25th percentile (worst-case) performance.
    
    Args:
        n_datasets: Number of datasets to generate and evaluate
        num_features: Total number of features (including noise features)
        features: List of feature names (auto-generated if None)
        noise_types: Types of noise for each feature (auto-generated if None)
        m: Size of each noisy test dataset
        p0_stay: Probability that ordinal features stay unchanged
        k: Decay rate for ordinal noise
        a, b: Currently unused parameters
        continuous_variance: Variance for continuous noise added to test sets
        boolean_change_prob: Probability of changing boolean features
        mean2: Mean of the second class in the Gaussian distribution
        noise_std: Standard deviation of uncorrelated noise columns
        n_class1: Number of samples in class 1
        n_class2: Number of samples in class 2
    
    Returns:
        tuple: (best_combination_counts, performance_df) where best_combination_counts is a Counter
               of how often each pair was selected as best, and performance_df contains all test results
    """
    
    feature_pairs = generate_feature_pairs(num_features)
    features = [f"x{i}" for i in range(1, num_features + 1)]
    noise_types = ['continuous'] * 2 + ['boolean'] * (num_features - 2)
    best_combination_counts = Counter()
    performance_df = pd.DataFrame(columns=["method", "original_size", "noise_col_std", "center_2", "noise_add_std", "dataset", "pair", "testset", "score"])
    
    for i in range(n_datasets):
        n_class1, n_class2 = n_class1, n_class2
        samples = generate_gaussian_samples(n_class1=n_class1, n_class2=n_class2, mean1=(0, 0), mean2=mean2, cov1=[[1, 0], [0, 1]], cov2=[[1, 0], [0, 1]], random_state_gau=i)
        samples_with_noise = add_uncorrelated_noise(samples, noise_mean=0, noise_std=noise_std, random_state_noisecol=np.random.randint(1000000000), num_noise_features=num_features)
        samples_with_noise_df = pd.DataFrame(samples_with_noise, columns=generate_features_with_label(num_features))
        
        train_data, test_data = train_test_split(samples_with_noise_df, test_size=0.3, random_state=i)
        
        noisy_test_datasets = generate_multiple_noisy_datasets(test_data, features, noise_types, m, p0_stay, k, a, b, continuous_variance, boolean_change_prob, n_test_datasets=100)
        
        worst_performance = {}
        
        for pair in feature_pairs:
            X_train = train_data[list(pair)]
            y_train = train_data['label']
            
            y_train_counts = Counter(y_train)
            minority_class = min(y_train_counts, key=y_train_counts.get)
            n_minority = y_train_counts[minority_class]

            if n_minority == 0:
                continue  # Skip this feature pair, would be accommodated by larger iterations. 
            elif n_minority == 1:
                majority_class = max(y_train_counts, key=y_train_counts.get)
                majority_count = y_train_counts[majority_class]

                n_duplicates = majority_count - 1
                minority_indices = np.where(y_train == minority_class)[0]
                X_minority = X_train.iloc[minority_indices]
                y_minority = y_train.iloc[minority_indices]

                X_dup = pd.concat([X_minority] * n_duplicates, ignore_index=True)
                y_dup = pd.concat([y_minority] * n_duplicates, ignore_index=True)

                X_train_balanced = pd.concat([X_train, X_dup], ignore_index=True)
                y_train_balanced = pd.concat([y_train, y_dup], ignore_index=True)

            elif n_minority >= 2:
                smote_k = min(5, n_minority - 1)
                sm = SMOTE(k_neighbors=smote_k, random_state=42)
                X_train_balanced, y_train_balanced = sm.fit_resample(X_train, y_train)
            else:
                X_train_balanced, y_train_balanced = X_train.copy(), y_train.copy()

            model = LogisticRegression(n_jobs=1)
            model.fit(X_train_balanced, y_train_balanced)
            
            def process_testset(j, noisy_test_data, pair, mean2):
                """
                Evaluate a model on a single noisy test set.
                
                Args:
                    j: Test set index
                    noisy_test_data: DataFrame containing noisy test data
                    pair: Feature pair being evaluated
                    mean2: Mean of class 2 (used to determine which metric to use)
                
                Returns:
                    dict: Dictionary containing test results and metrics
                """
                X_test = noisy_test_data[list(pair)]
                y_test = noisy_test_data['label']
                y_pred = model.predict(X_test)
                test_size = len(y_test)
                n_class2_test = (y_test == 1).sum()
                
                if mean2[0] <= 2.5:
                    score = f1_score(y_test, y_pred, zero_division=0)
                else:
                    score = accuracy_score(y_test, y_pred)
                precision = precision_score(y_test, y_pred, zero_division=0)
                recall = recall_score(y_test, y_pred, zero_division=0)

                return {"method": "new",
                       "original_size": n_class1+n_class2,
                       "noise_col_std": noise_std,
                       "center_2": mean2[0],
                       "noise_add_std": continuous_variance,
                       "dataset": i,
                       "pair": pair,
                       "testset": j,
                       "score": score,
                       "precision": precision,
                       "recall": recall,
                       "test_size": test_size,              
                        "n_class2_test": n_class2_test
                       }
            
            n_cpus = 11
            results = Parallel(n_jobs=n_cpus)(
                delayed(process_testset)(j, noisy_test_data, pair, mean2)
                for j, noisy_test_data in enumerate(noisy_test_datasets)
            )
            
            scores = [result["score"] for result in results]
            performance_df = pd.concat([performance_df, pd.DataFrame(results)], ignore_index=True)
            
            worst_performance[pair] = np.percentile(scores, 25)
        
        max_acc = max(worst_performance.values())
        keys_with_max_acc = [key for key, value in worst_performance.items() if value == max_acc]
        np.random.seed(0)
        selected_combination = random.choice(keys_with_max_acc)
        best_combination_counts[selected_combination] += 1
        
    return best_combination_counts, performance_df

def evaluate_feature_combinations_without_noise_multi(n_datasets=10, noise_std=0.1, mean2=(0.2, 0.2), n_class1=80, n_class2=20, num_features=3):
    """
    Evaluate feature combinations using the old method without noisy test sets.
    
    This is the baseline method that evaluates feature pairs on a single clean test set
    without any added noise, representing traditional model evaluation.
    
    Args:
        n_datasets: Number of datasets to generate and evaluate
        noise_std: Standard deviation of uncorrelated noise columns
        mean2: Mean of the second class in the Gaussian distribution
        n_class1: Number of samples in class 1
        n_class2: Number of samples in class 2
        num_features: Total number of features
    
    Returns:
        tuple: (best_combination_counts, performance_df) where best_combination_counts is a Counter
               of how often each pair was selected as best, and performance_df contains all test results
    """
    
    feature_pairs = generate_feature_pairs(num_features)
    best_combination_counts = Counter()
    performance_df = pd.DataFrame(columns=["method", "original_size", "noise_col_std", "center_2", "noise_add_std", "dataset", "pair", "testset", "score"])
    
    def process_dataset(i, feature_pairs, mean2, noise_std, n_class1, n_class2, num_features):
        """
        Process a single dataset: generate data, train models, and evaluate feature pairs.
        
        Args:
            i: Dataset index (used as random seed)
            feature_pairs: List of feature pairs to evaluate
            mean2: Mean of class 2
            noise_std: Standard deviation of noise columns
            n_class1: Number of samples in class 1
            n_class2: Number of samples in class 2
            num_features: Total number of features
        
        Returns:
            tuple: (selected_combination, pair_results) where selected_combination is the best
                   feature pair and pair_results contains results for all pairs
        """
        samples = generate_gaussian_samples(n_class1=n_class1, n_class2=n_class2, mean1=(0, 0), mean2=mean2, cov1=[[1, 0], [0, 1]], cov2=[[1, 0], [0, 1]], random_state_gau=i)
        samples_with_noise = add_uncorrelated_noise(samples, noise_mean=0, noise_std=noise_std, random_state_noisecol=np.random.randint(1000000000), num_noise_features=num_features)
        samples_with_noise_df = pd.DataFrame(samples_with_noise, columns=generate_features_with_label(num_features))
        
        train_data, test_data = train_test_split(samples_with_noise_df, test_size=0.3, random_state=i)
        test_size = len(test_data)
        n_class2_test = (test_data['label'] == 1).sum()
        pair_results = []
        performance = {}
        
        for pair in feature_pairs:
            X_train = train_data[list(pair)]
            y_train = train_data['label']
            
            y_train_counts = Counter(y_train)
            minority_class = min(y_train_counts, key=y_train_counts.get)
            n_minority = y_train_counts[minority_class]

            if n_minority == 0:
                continue 
            elif n_minority == 1:
                majority_class = max(y_train_counts, key=y_train_counts.get)
                majority_count = y_train_counts[majority_class]

                n_duplicates = majority_count - 1
                minority_indices = np.where(y_train == minority_class)[0]
                X_minority = X_train.iloc[minority_indices]
                y_minority = y_train.iloc[minority_indices]

                X_dup = pd.concat([X_minority] * n_duplicates, ignore_index=True)
                y_dup = pd.concat([y_minority] * n_duplicates, ignore_index=True)

                X_train_balanced = pd.concat([X_train, X_dup], ignore_index=True)
                y_train_balanced = pd.concat([y_train, y_dup], ignore_index=True)

            elif n_minority >= 2:
                smote_k = min(5, n_minority - 1)
                sm = SMOTE(k_neighbors=smote_k, random_state=42)
                X_train_balanced, y_train_balanced = sm.fit_resample(X_train, y_train)
            else:
                X_train_balanced, y_train_balanced = X_train.copy(), y_train.copy()

            model = LogisticRegression(n_jobs=1)  
            model.fit(X_train_balanced, y_train_balanced)
            X_test = test_data[list(pair)]
            y_test = test_data['label']
            y_pred = model.predict(X_test)
            
            if mean2[0] <= 2.5:
                score = f1_score(y_test, y_pred, zero_division=0)
            else:
                score = accuracy_score(y_test, y_pred)
            precision = precision_score(y_test, y_pred, zero_division=0)
            recall = recall_score(y_test, y_pred, zero_division=0)
            performance[pair] = score
            pair_results.append({
                "method": "old",
                "original_size": n_class1+n_class2,
                "noise_col_std": noise_std,
                "center_2": mean2[0],
                "noise_add_std": None,
                "dataset": i,
                "pair": pair,
                "testset": None,
                "score": score,
                "precision": precision,
                "recall": recall,
                "test_size": test_size,
                "n_class2_test": n_class2_test
            })
        
        max_acc = max(performance.values())
        keys_with_max_acc = [key for key, value in performance.items() if value == max_acc]
        np.random.seed(0)
        selected_combination = random.choice(keys_with_max_acc)
        
        return selected_combination, pair_results
    
    # Parallelize the processing of datasets
    n_cpus = 11
    results = Parallel(n_jobs=n_cpus)(
        delayed(process_dataset)(i, feature_pairs, mean2, noise_std, n_class1, n_class2, num_features)
        for i in range(n_datasets)
    )
    
    # Process results
    for selected_combination, pair_results in results:
        best_combination_counts[selected_combination] += 1
        performance_df = pd.concat([performance_df, pd.DataFrame(pair_results)], ignore_index=True)
        
    return best_combination_counts, performance_df

# ---------------------------------------------------------------------------------------------------------------------------------------------------------------------
# ---------------------------------------------------------------------------------------------------------------------------------------------------------------------
# ---------------------------------------------------------------------------------------------------------------------------------------------------------------------

# Start timing the total execution
start_time = time.time()

# Main loop
performance_df_all = []
original_sizes = [100] # delete 200 and 500
noise_col_stds = [0.1] # delete 0.001
centers_2 = np.arange(0.1, 3, 0.2) # Only consider range from 0.1 to 2.9
noise_add_stds = [0.000001, 0.00001, 0.0001, 0.001, 0.01, 0.1]

param_combinations = list(itertools.product(original_sizes, noise_col_stds, centers_2, noise_add_stds))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task_id", type=int, default=None)
    args = parser.parse_args()

    if args.task_id is not None:
        task_id = args.task_id
    else:
        task_id = int(os.environ.get('SLURM_ARRAY_TASK_ID', 0))

    params = param_combinations[task_id]
    original_size, noise_col_std, center_2, noise_add_std = params

    start_time = time.time()

    # Get raw test results for both methods
    _, test_results_new = evaluate_feature_combinations_multi(
    n_datasets=5000,
    num_features=5,
    continuous_variance=noise_add_std,
    mean2=(center_2, center_2),
    noise_std=noise_col_std,
    n_class1=int(4/5 * original_size),
    n_class2=int(1/5 * original_size)
    )

    _, test_results_old = evaluate_feature_combinations_without_noise_multi(
        n_datasets=5000,
        noise_std=noise_col_std,
        mean2=(center_2, center_2),
        n_class1=int(4/5 * original_size),
        n_class2=int(1/5 * original_size),
        num_features=5
    )

    combined_results = pd.concat([test_results_new, test_results_old], ignore_index=True)
    
    combined_results["task_id"] = task_id
    
    # Save to CSV
    output_csv = "all_tests_100.csv"
    with FileLock(output_csv + ".lock"):
        header = not os.path.exists(output_csv)
        combined_results.to_csv(output_csv, mode='a', header=header, index=False)

    end_time = time.time()
    total_elapsed_time = (end_time - start_time) / 60 
    print(f"Task {task_id} completed in {total_elapsed_time:.2f} minutes")