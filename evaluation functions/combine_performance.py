import os
import pandas as pd

# Path to the directory containing your CSV files
file_path = "/home/yzhang/Data+X/"

# List all files in the directory
all_files = os.listdir(file_path)

# Filter files that match the pattern "performance_all_*.csv"
csv_files = [file for file in all_files if file.startswith("performance_all_") and file.endswith(".csv")]

# Create an empty list to store DataFrames
dataframes = []

# Loop through each CSV file
for file in csv_files:
    print(f"Processing file: {file}")
    full_path = os.path.join(file_path, file)  # Construct full file path
    df = pd.read_csv(full_path)  # Read the current CSV file
    dataframes.append(df)        # Append the DataFrame to the list

# Combine all DataFrames into one
combined_df = pd.concat(dataframes)

# Save the combined DataFrame to a new CSV file
output_path = "path/to/your/output/combined_performance.csv"
combined_df.to_csv(output_path, index=False)

print(f"Combined CSV saved to {output_path}")
