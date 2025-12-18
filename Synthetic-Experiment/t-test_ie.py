import pandas as pd
from scipy.stats import ttest_rel

# Load and combine
viet_df = pd.read_csv('final_results_50.csv')
yuwen_df = pd.read_csv('final_results_100.csv')
combined_df = pd.concat([viet_df, yuwen_df], ignore_index=True)

# Identify IE metrics
ie_metrics = [col.replace('true_pair_count_new_', '') for col in combined_df.columns if col.startswith('true_pair_count_new_')]

# Calculate distinction for each row and IE metric
for metric in ie_metrics:
    new_col = f'true_pair_count_new_{metric}'
    old_col = f'true_pair_count_old_{metric}'
    combined_df[f'distinction_{metric}'] = combined_df[new_col] - combined_df[old_col]

# For each IE metric, run a paired t-test across all rows
results = []
for metric in ie_metrics:
    new_col = f'true_pair_count_new_{metric}'
    old_col = f'true_pair_count_old_{metric}'
    distinction_col = f'distinction_{metric}'
    # Paired t-test (since each row is a matched pair)
    t_stat, p_val = ttest_rel(combined_df[new_col], combined_df[old_col])
    # For each row, keep distinction if significant, else "NS"
    if p_val < 0.05:
        combined_df[f'distinction_{metric}_sig'] = combined_df[distinction_col]
    else:
        combined_df[f'distinction_{metric}_sig'] = 'NS'
    results.append({'IE_metric': metric, 't_stat': t_stat, 'p_value': p_val})

# Save the DataFrame with distinction columns
combined_df.to_csv('combined_results_with_row_distinction.csv', index=False)
