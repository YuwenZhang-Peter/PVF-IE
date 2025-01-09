import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from collections import Counter
from sklearn.model_selection import train_test_split
import time
import random

def add_noise_to_features(dataset, features, noise_types, m, p0_stay, k, a, b , continuous_variance, boolean_change_prob, random_state_addnoise):
    #dataset = dataset.astype({"AN":"int", "AO":"int", "AP":"int"})  # Need to add it back when using PPD data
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

                        # Assign probabilities for each change, decaying in exponential rate
                        for change in possible_changes:
                            if change == 0:
                                probabilities.append(p0_stay)
                            else:
                                prob = p0_stay * np.e ** (-k*abs(change))
                                probabilities.append(prob)

                        # Normalization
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
                        # Generate noise from a truncated Gaussian
                        rng = np.random.default_rng(random_state_addnoise)
                        #noise_value = truncnorm.rvs(a=a, b=b, loc=0, scale=continuous_variance, size=1, random_state=random_state_addnoise)
                        noise_value = rng.normal(loc=0, scale=continuous_variance, size=1)
                        new_row[feature] += noise_value

                    elif noise_type == 'boolean':
                        # Flip the Boolean with a small probability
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
    noisy_datasets = []

    for i in range(n_test_datasets):
        #print(f"Generating noisy dataset {i+1}...")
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
    # Generate samples for class 1
    np.random.seed(random_state_gau)
    class1_samples = np.random.multivariate_normal(mean1, cov1, n_class1)
    class1_labels = np.zeros((n_class1, 1))  # Label for class 1 is 0

    # Generate samples for class 2
    np.random.seed(random_state_gau)
    class2_samples = np.random.multivariate_normal(mean2, cov2, n_class2)
    class2_labels = np.ones((n_class2, 1))  # Label for class 2 is 1

    # Combine samples and labels
    samples_class1 = np.hstack((class1_samples, class1_labels))
    samples_class2 = np.hstack((class2_samples, class2_labels))

    # Concatenate both classes
    all_samples = np.vstack((samples_class1, samples_class2))

    return all_samples

def add_uncorrelated_noise(samples, noise_mean, noise_std,random_state_noisecol):
    """
    Adds an uncorrelated noise column as the third column in the dataset.

    Parameters:
        samples (numpy.ndarray): Original dataset with shape (n_samples, 3), where the first two columns
                                 are the features (x1, x2) and the third column is the class label.
        noise_mean (float): Mean of the noise distribution.
        noise_std (float): Standard deviation of the noise distribution.

    Returns:
        numpy.ndarray: Dataset with noise as the third column and label as the fourth column.
    """
    # Generate uncorrelated noise
    np.random.seed(random_state_noisecol)
    noise = np.random.normal(noise_mean, noise_std, samples.shape[0])

    # Reshape noise to a column and rearrange columns so noise is third and label is fourth
    noise_column = noise.reshape(-1, 1)
    samples_with_noise = np.hstack((samples[:, :-1], noise_column, samples[:, -1].reshape(-1, 1)))

    return samples_with_noise

def evaluate_feature_combinations(n_datasets=100, features=['x1', 'x2', 'x3'], noise_types=['continuous', 'continuous', 'boolean'],
                                m=100, p0_stay=0.6, k=0.5, a = -1, b = -1, continuous_variance=0.0025, boolean_change_prob=0, mean2=(0.3, 0.3),noise_std=0.1,n_class1=80, n_class2=20):
    """
    Evaluate feature combinations across multiple generated datasets and return the best combination counts.

    Parameters:
        n_datasets (int): Number of independent datasets to generate.
        features (list): List of feature columns in the dataset.
        noise_types (list): Types of noise to apply for each feature.
        m (int): Number of samples per noisy dataset.
        p0_stay, k, continuous_variance, boolean_change_prob: Parameters for noise generation.

    Returns:
        Counter: Counts of each feature combination selected as the best across all generated datasets.
    """
    feature_pairs = [('x1', 'x2'), ('x1', 'x3'), ('x2', 'x3')]
    best_combination_counts = Counter()
    performance_df = pd.DataFrame(columns=["method", "original_size", "noise_col_std", "center_2", "noise_add_std", "dataset", "pair", "testset", "accuracy"])

    for i in range(n_datasets):
        #print(f"Evaluating on generated dataset {i+1}")

        # Generate a new dataset with Gaussian samples and noise
        n_class1, n_class2 = n_class1, n_class2
        samples = generate_gaussian_samples(n_class1 = n_class1, n_class2 = n_class2, mean1=(0, 0), mean2=mean2, cov1=[[1, 0], [0, 1]], cov2=[[1, 0], [0, 1]],random_state_gau=i)
        samples_with_noise = add_uncorrelated_noise(samples, noise_mean=0, noise_std=noise_std, random_state_noisecol=i)
        samples_with_noise_df = pd.DataFrame(samples_with_noise, columns=['x1', 'x2', 'x3', 'label'])

        # Split the generated dataset into train and test sets
        train_data, test_data = train_test_split(samples_with_noise_df, test_size=0.3, random_state=i)

        # Generate noisy test datasets from the test set
        noisy_test_datasets = generate_multiple_noisy_datasets(test_data, features, noise_types, m, p0_stay, k, a, b, continuous_variance, boolean_change_prob, n_test_datasets=10)

        # Track mean performance for each feature pair
        # mean_performance = {}
        worst_performance = {}

        for pair in feature_pairs:
            # Extract features based on the selected pair
            X_train = train_data[list(pair)]
            y_train = train_data['label']

            # Train Logistic Regression on the selected features
            model = LogisticRegression()
            model.fit(X_train, y_train)

            # Evaluate model on each noisy test dataset and calculate the mean accuracy -> change to lowest accuracy
            accuracies = []
            for j, noisy_test_data in enumerate(noisy_test_datasets):
                X_test = noisy_test_data[list(pair)]
                y_test = noisy_test_data['label']
                y_pred = model.predict(X_test)
                accuracy = accuracy_score(y_test, y_pred)
                accuracies.append(accuracy)
                performance_df = pd.concat([performance_df, 
                                            pd.DataFrame({"method":["new"],
                                                          "original_size":[n_class1+n_class2], 
                                                          "noise_col_std":[noise_std], 
                                                          "center_2":[mean2[0]], 
                                                          "noise_add_std":[continuous_variance], 
                                                          "dataset":[i], 
                                                          "pair":[pair], 
                                                          "testset":[j], 
                                                          "accuracy":[accuracy]})],
                                        ignore_index=True
                                        )

            # Calculate the mean performance across noisy test datasets
            # mean_performance[pair] = np.mean(accuracies)
            # Calculate the worst performance across noisy test datasets
            worst_performance[pair] = np.min(accuracies)

        # Select the combination with the best mean performance -> change to lowest accuracy
        max_acc = max(worst_performance.values())
        keys_with_max_acc = [key for key, value in worst_performance.items() if value == max_acc]
        np.random.seed(0)
        selected_combination = random.choice(keys_with_max_acc)
        best_combination_counts[selected_combination] += 1

    return best_combination_counts, performance_df

def evaluate_feature_combinations_without_noise(n_datasets=5, noise_std=0.1, mean2 = (0.3, 0.3), n_class1=80, n_class2=20):
    """
    Evaluate feature combinations across multiple independently generated datasets,
    without generating noisy versions, and return the best combination counts.

    Parameters:
        n_datasets (int): Number of independent datasets to generate.

    Returns:
        Counter: Counts of each feature combination selected as the best across all generated datasets.
    """
    feature_pairs = [('x1', 'x2'), ('x1', 'x3'), ('x2', 'x3')]
    best_combination_counts = Counter()
    performance_df = pd.DataFrame(columns=["method", "original_size", "noise_col_std", "center_2", "noise_add_std", "dataset", "pair", "testset", "accuracy"])
    

    for i in range(n_datasets):
        #print(f"Evaluating on generated dataset {i+1}")

        # Generate a new dataset with Gaussian samples and noise
        n_class1, n_class2 = n_class1, n_class2
        samples = generate_gaussian_samples(n_class1 = n_class1, n_class2 = n_class2, mean1=(0, 0), mean2=mean2, cov1=[[1, 0], [0, 1]], cov2=[[1, 0], [0, 1]],random_state_gau=i)
        samples_with_noise = add_uncorrelated_noise(samples, noise_mean=0, noise_std=noise_std, random_state_noisecol=i)
        samples_with_noise_df = pd.DataFrame(samples_with_noise, columns=['x1', 'x2', 'x3', 'label'])
        
        # Split the generated dataset into train and test sets
        train_data, test_data = train_test_split(samples_with_noise_df, test_size=0.3, random_state=i)

        # Track performance for each feature pair in this dataset
        performance = {}

        for pair in feature_pairs:
            # Extract features based on the selected pair
            X_train = train_data[list(pair)]
            y_train = train_data['label']
            X_test = test_data[list(pair)]
            y_test = test_data['label']

            # Train Logistic Regression on the selected features
            model = LogisticRegression()
            model.fit(X_train, y_train)

            # Evaluate model on the test set
            y_pred = model.predict(X_test)
            accuracy = accuracy_score(y_test, y_pred)

            # Store the accuracy for this feature combination
            performance[pair] = accuracy
            performance_df = pd.concat([performance_df, 
                                            pd.DataFrame({"method":["old"],
                                                          "original_size":[n_class1+n_class2], 
                                                          "noise_col_std":[noise_std], 
                                                          "center_2":[mean2[0]], 
                                                          "noise_add_std":[None], 
                                                          "dataset":[i], 
                                                          "pair":[pair], 
                                                          "testset":[None], 
                                                          "accuracy":[accuracy]})],
                                        ignore_index=True
                                        )

        # Select the combination with the best performance for this dataset
        # best_combination = max(performance, key=performance.get)
        # best_combination_counts[best_combination] += 1
        max_acc = max(performance.values())
        keys_with_max_acc = [key for key, value in performance.items() if value == max_acc]
        np.random.seed(0)
        selected_combination = random.choice(keys_with_max_acc)
        best_combination_counts[selected_combination] += 1

    return best_combination_counts, performance_df

# Input parameters
original_sizes = np.array([50, 100, 200, 500])
noise_col_stds = np.array([0.001, 0.1])
centers_2 = np.hstack((np.arange(0.1, 3, 0.2), np.array([3,4,5,6,7])))
noise_add_stds = np.array([0.000001, 0.00001, 0.0001, 0.001, 0.01, 0.1])

# Initialize results list for Excel
results = []

# File to store text results
text_file = "results.txt"
with open(text_file, "w") as file:
    file.write("Experiment Results\n")
    file.write("=" * 50 + "\n\n")

# Start timing the total execution
start_time = time.time()

# Main loop
performance_df_all = []
for original_size in original_sizes:
    for noise_col_std in noise_col_stds:
        for center_2 in centers_2:
            for noise_add_std in noise_add_stds:
                # Time the evaluation for this parameter set
                param_start_time = time.time()

                # Evaluate combinations
                best_combination_counts_counter, performance_df_new = evaluate_feature_combinations(
                    n_datasets=1000,
                    continuous_variance=noise_add_std,
                    mean2=(center_2, center_2),
                    noise_std=noise_col_std,
                    n_class1=int(4/5 * original_size),
                    n_class2=int(1/5 * original_size)
                )
                best_combination_counts = dict(best_combination_counts_counter)

                best_combination_counts_without_noise_counter, performance_df_old = evaluate_feature_combinations_without_noise(
                    n_datasets=1000,
                    noise_std=noise_col_std,
                    mean2=(center_2, center_2),
                    n_class1=int(4/5 * original_size),
                    n_class2=int(1/5 * original_size)
                )
                best_combination_counts_without_noise = dict(best_combination_counts_without_noise_counter)

                x1x2_count = best_combination_counts.get(('x1', 'x2'), 0)
                x1x2_without_noise_count = best_combination_counts_without_noise.get(('x1', 'x2'), 0)
                distinction = x1x2_count - x1x2_without_noise_count

                # End timing for this parameter set
                param_end_time = time.time()
                param_elapsed_time = (param_end_time - param_start_time) / 60  # Convert to minutes

                # Save to performance_df
                performance_df_all.extend([performance_df_new, performance_df_old])

                # Save to Excel results
                results.append({
                    "original_size": original_size,
                    "noise_col_std": noise_col_std,
                    "center_2": center_2,
                    "noise_add_std": noise_add_std,
                    "x1x2_count": x1x2_count,
                    "x1x2_without_noise_count": x1x2_without_noise_count,
                    "distinction": distinction,
                    "time_taken_min": round(param_elapsed_time, 2)
                })

                # Write results to the text file
                with open(text_file, "a") as file:
                    file.write(f"Original Size: {original_size}\n")
                    file.write(f"  Noise Column Std: {noise_col_std}\n")
                    file.write(f"    Center 2: {center_2}\n")
                    file.write(f"      Noise Add Std: {noise_add_std}\n")
                    file.write(f"        x1x2 Count: {x1x2_count}\n")
                    file.write(f"        x1x2 Without Noise Count: {x1x2_without_noise_count}\n")
                    file.write(f"        Distinction: {distinction}\n")
                    file.write(f"        Time Taken: {param_elapsed_time:.2f} minutes\n")
                    file.write("-" * 50 + "\n")

                print(f"Processed original_size={original_size}, noise_col_std={noise_col_std}, center_2={center_2}, noise_add_std={noise_add_std}")

# End timing the total execution
end_time = time.time()
total_elapsed_time = (end_time - start_time) / 60  # Convert to minutes

# Save total execution time in the text file
with open(text_file, "a") as file:
    file.write("\n")
    file.write("=" * 50 + "\n")
    file.write(f"Total Execution Time: {total_elapsed_time:.2f} minutes\n")

# Convert results to a DataFrame and save to Excel
results_df = pd.DataFrame(results)
csv_file = "results.csv"
results_df.to_csv(csv_file, index=False)

print(f"Results have been saved to {text_file} and {csv_file}")

# Save all performance into csv
performance_df_all_df = pd.concat(performance_df_all, ignore_index=True)
performance_df_all_df.to_csv("performance_all_.csv", index=False)
print("All performances have been saved to performance_all_.csv")