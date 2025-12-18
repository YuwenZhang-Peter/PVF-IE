import pandas as pd
import random
from filelock import FileLock

gammas = [0.1, 0.3, 0.5, 0.7, 0.9]
IE_COLS = [f"IE_{int(f*100)}p" for f in gammas]
TRUE_PAIR = ("x1", "x2")  # Adjust as needed

def compute_ie(row):
    """
    Compute Inspection Efficiency (IE) metrics for different gamma values of the test set.
    
    Args:
        row: A pandas Series containing test metrics (n_class2_test, test_size, precision, recall)
    
    Returns:
        pd.Series: IE values for different gamma values in percent (10p, 30p, 50p, 70p, 90p)
    """
    α, β, p, r = row["n_class2_test"], row["test_size"], row["precision"], row["recall"]
    if any(x <= 0 for x in (α, β, p, r)):
        return pd.Series({f"IE_{int(f*100)}p": float('nan') for f in gammas})
    threshold = α * r / p
    out = {}
    for f in gammas:
        n = f * β
        m = min(n, threshold)
        if β - m > 0:
            T_model = m * p + (n - m) * (α - m * p) / (β - m)
        else:
            T_model = m * p
        T_rand = n * (α / β) if n > 0 else float('nan')
        out[f"IE_{int(f*100)}p"] = (T_model / T_rand) if T_rand else float('nan')
    return pd.Series(out)

def tuple_pair(pair_str):
    """
    Convert a pair representation (string or list) to a tuple.
    
    Args:
        pair_str: A string, tuple, or list representing a feature pair
    
    Returns:
        tuple: The feature pair as a tuple
    """
    if isinstance(pair_str, tuple):
        return pair_str
    return eval(pair_str) if isinstance(pair_str, str) else tuple(pair_str)

def count_true_pair_successes(df, method, counts, rng):
    """
    Count how many times the true feature pair was selected as the best across datasets.
    
    Args:
        df: DataFrame containing test results
        method: String indicating the method ("new" or "old")
        counts: Dictionary to accumulate success counts for each IE column
        rng: Random number generator for tie-breaking
    
    Returns:
        dict: Updated counts dictionary
    """
    for dataset, group in df.groupby("dataset"):
        if method == "new":
            p25 = group.groupby("pair")[IE_COLS].quantile(0.25)
        else:
            p25 = group.groupby("pair")[IE_COLS].first()
        for col in IE_COLS:
            max_val = p25[col].max()
            best_pairs = [tuple_pair(p) for p in p25.index if p25.at[p, col] == max_val]
            if not best_pairs:
                continue
            selected_pair = rng.choice(best_pairs)
            if selected_pair == TRUE_PAIR:
                counts[col] += 1
    return counts

def process_task(task_id, input_file, output_file):
    """
    Process a single task by computing IE metrics and counting true pair successes.
    
    This function processes data in chunks to handle large CSV files efficiently,
    computes IE metrics for both new and old methods, and saves summary results.
    
    Args:
        task_id: Integer identifier for the task to process
        input_file: Path to the input CSV file containing test results
        output_file: Path to the output CSV file to save summary results
    """
    lock = FileLock(output_file + ".lock")
    chunk_size = 10**6  # Adjust as needed
    # Only include columns that exist in the CSV
    usecols = [
        "task_id", "method", "dataset", "pair",
        "precision", "recall", "test_size", "n_class2_test",
        "original_size", "noise_col_std", "center_2", "noise_add_std"
    ]
    new_counts = {col: 0 for col in IE_COLS}
    old_counts = {col: 0 for col in IE_COLS}
    rng = random.Random(0)
    hyperparams = None

    for chunk in pd.read_csv(input_file, usecols=usecols, chunksize=chunk_size):
        df = chunk[chunk["task_id"] == task_id].copy()
        if df.empty:
            continue
        df["pair"] = df["pair"].apply(tuple_pair)
        # Compute IE columns for this chunk
        df = pd.concat([df, df.apply(compute_ie, axis=1)], axis=1)
        # Save hyperparameters from the first matching chunk
        if hyperparams is None and not df.empty:
            hyperparams = {col: df[col].iloc[0] for col in ["original_size", "noise_col_std", "center_2", "noise_add_std"]}
        # Count for each method
        new_df = df[df["method"] == "new"]
        old_df = df[df["method"] == "old"]
        new_counts = count_true_pair_successes(new_df, "new", new_counts, rng)
        old_counts = count_true_pair_successes(old_df, "old", old_counts, rng)

    # Prepare output
    summary = {
        "task_id": task_id,
        **{f"true_pair_count_new_{col}": new_counts[col] for col in IE_COLS},
        **{f"true_pair_count_old_{col}": old_counts[col] for col in IE_COLS},
    }
    if hyperparams:
        summary.update(hyperparams)
    cols = (
        ["task_id", "original_size", "noise_col_std", "center_2", "noise_add_std"] +
        sum([[f"true_pair_count_new_{col}", f"true_pair_count_old_{col}"] for col in IE_COLS], [])
    )
    row = pd.DataFrame([summary])[cols]
    with lock:
        header = not pd.io.common.file_exists(output_file)
        row.to_csv(output_file, mode="a", header=header, index=False)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Chunked, memory-safe true pair count for new/old IE")
    parser.add_argument("--task_id", type=int, required=True)
    parser.add_argument("--input_file", type=str, default="all_tests.csv")
    parser.add_argument("--output_file", type=str, default="true_pair_counts.csv")
    args = parser.parse_args()
    process_task(args.task_id, args.input_file, args.output_file)
