import pandas as pd
import random
from filelock import FileLock

TRUE_PAIR = ("x1", "x2")  # Adjust as needed

def tuple_pair(pair_str):
    if isinstance(pair_str, tuple):
        return pair_str
    return eval(pair_str) if isinstance(pair_str, str) else tuple(pair_str)

def count_true_pair_successes(df, method, counts, rng):
    """Count how many times TRUE_PAIR has the best score in each dataset"""
    for dataset, group in df.groupby("dataset"):
        # Compute statistic per pair
        if method == "new":
            pair_stats = group.groupby("pair")["score"].quantile(0.25)
        else:  # For "old" method
            pair_stats = group.groupby("pair")["score"].first()
        
        max_score = pair_stats.max()
        best_pairs = [tuple_pair(p) for p in pair_stats.index if pair_stats[p] == max_score]
        
        if not best_pairs:
            continue
            
        selected_pair = rng.choice(best_pairs)
        if selected_pair == TRUE_PAIR:
            counts += 1  # Increment count for this dataset
            
    return counts

def process_task(task_id, input_file, output_file):
    lock = FileLock(output_file + ".lock")
    chunk_size = 10**6
    usecols = [
        "task_id", "method", "dataset", "pair", "score",
        "original_size", "noise_col_std", "center_2", "noise_add_std"
    ]
    
    new_count = 0
    old_count = 0
    rng = random.Random(0)
    hyperparams = None

    for chunk in pd.read_csv(input_file, usecols=usecols, chunksize=chunk_size):
        df = chunk[chunk["task_id"] == task_id].copy()
        if df.empty:
            continue
            
        df["pair"] = df["pair"].apply(tuple_pair)
        
        # Save hyperparameters from the first matching chunk
        if hyperparams is None and not df.empty:
            hyperparams = {col: df[col].iloc[0] for col in ["original_size", "noise_col_std", "center_2", "noise_add_std"]}
        
        # Process new method
        new_df = df[df["method"] == "new"]
        new_count = count_true_pair_successes(new_df, "new", new_count, rng)
        
        # Process old method
        old_df = df[df["method"] == "old"]
        old_count = count_true_pair_successes(old_df, "old", old_count, rng)

    # Prepare output
    summary = {
        "task_id": task_id,
        "true_pair_count_new": new_count,
        "true_pair_count_old": old_count
    }
    if hyperparams:
        summary.update(hyperparams)
    
    cols = [
        "task_id",
        "original_size", "noise_col_std", "center_2", "noise_add_std",
        "true_pair_count_new", "true_pair_count_old"
    ]
    row = pd.DataFrame([summary])[cols]
    
    with lock:
        header = not pd.io.common.file_exists(output_file)
        row.to_csv(output_file, mode="a", header=header, index=False)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Count true pair successes using score metric")
    parser.add_argument("--task_id", type=int, required=True)
    parser.add_argument("--input_file", type=str, default="all_tests.csv")
    parser.add_argument("--output_file", type=str, default="true_pair_counts_score.csv")
    args = parser.parse_args()
    process_task(args.task_id, args.input_file, args.output_file)
