import pandas as pd
from scipy.stats import ttest_rel

# Load the two CSV files
df_50 = pd.read_csv('final_f1_results_50.csv')
df_100 = pd.read_csv('final_f1_results_100.csv')

# Combine them
combined_df = pd.concat([df_50, df_100], ignore_index=True)

# Calculate the difference for each row
combined_df['distinction'] = combined_df['true_pair_count_new'] - combined_df['true_pair_count_old']

# Paired t-test across all rows
t_stat, p_val = ttest_rel(combined_df['true_pair_count_new'], combined_df['true_pair_count_old'])

# Mark significance for each row
if p_val < 0.05:
    combined_df['distinction_sig'] = combined_df['distinction']
else:
    combined_df['distinction_sig'] = 'NS'

# Save the DataFrame with distinction columns
combined_df.to_csv('combined_f1_results_with_distinction.csv', index=False)
