#!/usr/bin/env python3
"""
Script to compile all consolidated results from different variance experiments
into one final CSV file for analysis.
"""

import pandas as pd
import os
import re
import json
from pathlib import Path
from datetime import datetime

# Define the variance values in order (earliest timestamp = first variance)
VARIANCE_VALUES = [0.000001, 0.00001, 0.0001, 0.001, 0.01, 0.1, 0.2, 0.3, 0.4, 0.5]

# Define the datasets and their piece counts
DATASET_CONFIG = {
    'breast_cancer': {
        'pieces_per_variance': 5,
        'folder_pattern': 'breast_cancer_results_'
    },
    'heart_disease': {
        'pieces_per_variance': 2,
        'folder_pattern': 'heart_disease_results_'
    },
    'cervical_cancer': {
        'pieces_per_variance': 8,
        'folder_pattern': 'cervical_cancer_cleaned_results_'
    }
}

def extract_timestamp_from_directory(dirname):
    """Extract timestamp from directory name"""
    # Pattern: {dataset}_results_{timestamp}
    match = re.search(r'_results_(\d{8}_\d{6})$', dirname)
    if match:
        return match.group(1)
    return None

def get_variance_from_timestamp(timestamp):
    """Get variance value based on timestamp order"""
    # Convert timestamp to datetime for sorting
    try:
        dt = datetime.strptime(timestamp, '%Y%m%d_%H%M%S')
        return dt
    except ValueError:
        return None

def compile_dataset_results(dataset_name, dataset_config):
    """Compile results for a specific dataset"""
    
    print(f"\n{'='*60}")
    print(f"Processing {dataset_name.upper()} dataset")
    print(f"{'='*60}")
    
    # Get the Parallelizing directory
    current_dir = Path('.')
    parallelizing_dir = current_dir / "Parallelizing"
    
    if not parallelizing_dir.exists():
        print(f"Error: Parallelizing directory not found at {parallelizing_dir}")
        return []
    
    print(f"Looking for results in: {parallelizing_dir}")
    
    # Find all directories for this dataset
    dataset_dirs = []
    folder_pattern = dataset_config['folder_pattern']
    
    for item in parallelizing_dir.iterdir():
        if item.is_dir() and folder_pattern in item.name:
            timestamp = extract_timestamp_from_directory(item.name)
            if timestamp:
                dt = get_variance_from_timestamp(timestamp)
                if dt:
                    dataset_dirs.append((item, timestamp, dt))
    
    # Sort by timestamp (earliest first)
    dataset_dirs.sort(key=lambda x: x[2])
    
    print(f"Found {len(dataset_dirs)} {dataset_name} experiment directories:")
    for dir_path, timestamp, dt in dataset_dirs:
        print(f"  {timestamp}: {dir_path.name}")
    
    # Map timestamps to variances
    timestamp_to_variance = {}
    for i, (dir_path, timestamp, dt) in enumerate(dataset_dirs):
        if i < len(VARIANCE_VALUES):
            variance = VARIANCE_VALUES[i]
            timestamp_to_variance[timestamp] = variance
            print(f"  {timestamp} -> variance {variance}")
        else:
            print(f"  Warning: {timestamp} exceeds variance list length, skipping...")
    
    # Compile results for this dataset
    all_results = []
    
    for dir_path, timestamp, dt in dataset_dirs:
        if timestamp not in timestamp_to_variance:
            continue
            
        variance = timestamp_to_variance[timestamp]
        consolidated_file = dir_path / "consolidated_final_test_results.csv"
        overall_summary_file = dir_path / "overall_summary.json"
        
        if not consolidated_file.exists():
            print(f"Warning: {consolidated_file} not found, skipping...")
            continue
        
        # Load the consolidated results
        try:
            df = pd.read_csv(consolidated_file)
            
            # Add metadata columns
            df['variance'] = variance
            df['dataset'] = dataset_name
            df['timestamp'] = timestamp
            df['pieces_per_variance'] = dataset_config['pieces_per_variance']
            
            # Add experiment metadata if available
            if overall_summary_file.exists():
                with open(overall_summary_file, 'r') as f:
                    summary = json.load(f)
                df['experiment_name'] = summary.get('experiment', f'{dataset_name}_variance_{variance}')
            else:
                df['experiment_name'] = f'{dataset_name}_variance_{variance}'
            
            all_results.append(df)
            print(f"Loaded {len(df)} results from {dataset_name} variance {variance} (timestamp: {timestamp})")
            
        except Exception as e:
            print(f"Error loading {consolidated_file}: {e}")
            continue
    
    return all_results

def compile_all_dataset_results():
    """Compile results from all datasets into separate files"""
    
    print(f"Compiling results from all datasets...")
    print(f"Variance values: {VARIANCE_VALUES}")
    print(f"Dataset configurations: {DATASET_CONFIG}")
    
    all_datasets_results = {}
    total_results = 0
    
    # Process each dataset separately
    for dataset_name, dataset_config in DATASET_CONFIG.items():
        dataset_results = compile_dataset_results(dataset_name, dataset_config)
        
        if dataset_results:
            # Combine results for this dataset
            dataset_df = pd.concat(dataset_results, ignore_index=True)
            
            # Sort by variance, then by piece, fold, method, evaluation_type
            dataset_df = dataset_df.sort_values(['variance', 'piece', 'fold', 'method', 'evaluation_type'])
            
            # Save individual dataset results
            output_file = f"{dataset_name}_variance_results_compiled.csv"
            dataset_df.to_csv(output_file, index=False)
            
            all_datasets_results[dataset_name] = dataset_df
            total_results += len(dataset_df)
            
            print(f"\n{dataset_name.upper()} dataset compiled:")
            print(f"  Results: {len(dataset_df)}")
            print(f"  Variances: {sorted(dataset_df['variance'].unique())}")
            print(f"  Output file: {output_file}")
        else:
            print(f"\nNo results found for {dataset_name} dataset")
    
    if not all_datasets_results:
        print("No results found for any dataset!")
        return None
    
    print(f"\n{'='*80}")
    print(f"COMPILATION COMPLETE!")
    print(f"{'='*80}")
    print(f"Total results across all datasets: {total_results}")
    print(f"Datasets processed: {list(all_datasets_results.keys())}")
    
    # Print summary statistics for each dataset
    print(f"\nSummary by dataset and variance:")
    for dataset_name, dataset_df in all_datasets_results.items():
        print(f"\n{dataset_name.upper()}: {len(dataset_df)} results")
        for variance in sorted(dataset_df['variance'].unique()):
            var_df = dataset_df[dataset_df['variance'] == variance]
            print(f"  Variance {variance}: {len(var_df)} results")
            print(f"    Methods: {var_df['method'].value_counts().to_dict()}")
            print(f"    Evaluation types: {var_df['evaluation_type'].value_counts().to_dict()}")
    
    # Print performance comparison for each dataset
    print(f"\nPerformance comparison by dataset:")
    for dataset_name, dataset_df in all_datasets_results.items():
        print(f"\n{dataset_name.upper()} dataset:")
        for method in dataset_df['method'].unique():
            print(f"\n  {method.upper()} method:")
            for variance in sorted(dataset_df['variance'].unique()):
                var_df = dataset_df[(dataset_df['variance'] == variance) & 
                                   (dataset_df['method'] == method)]
                if not var_df.empty:
                    avg_f1 = var_df['f1_score'].mean()
                    avg_accuracy = var_df['accuracy'].mean()
                    print(f"    Variance {variance}: F1={avg_f1:.4f}, Accuracy={avg_accuracy:.4f}")
    
    return all_datasets_results

def create_summary_statistics(df):
    """Create summary statistics for the compiled results"""
    
    print(f"\n{'='*80}")
    print(f"DETAILED SUMMARY STATISTICS")
    print(f"{'='*80}")
    
    # Overall statistics
    print(f"Total models tested: {len(df)}")
    print(f"Datasets: {df['dataset'].value_counts().to_dict()}")
    print(f"Variances tested: {sorted(df['variance'].unique())}")
    print(f"Methods: {df['method'].value_counts().to_dict()}")
    print(f"Evaluation types: {df['evaluation_type'].value_counts().to_dict()}")
    
    # Performance by dataset, variance, and method
    print(f"\nPerformance by dataset, variance, and method:")
    for dataset in df['dataset'].unique():
        print(f"\n{dataset.upper()} dataset:")
        dataset_df = df[df['dataset'] == dataset]
        
        for variance in sorted(dataset_df['variance'].unique()):
            print(f"\n  Variance {variance}:")
            var_df = dataset_df[dataset_df['variance'] == variance]
            
            for method in var_df['method'].unique():
                method_df = var_df[var_df['method'] == method]
                print(f"    {method.upper()}:")
                print(f"      Count: {len(method_df)}")
                print(f"      Avg F1: {method_df['f1_score'].mean():.4f}")
                print(f"      Avg Accuracy: {method_df['accuracy'].mean():.4f}")
                print(f"      Avg Precision: {method_df['precision'].mean():.4f}")
                print(f"      Avg Recall: {method_df['recall'].mean():.4f}")
                
                # IE metrics
                ie_columns = [col for col in method_df.columns if col.startswith('IE_')]
                for ie_col in sorted(ie_columns):
                    print(f"      Avg {ie_col}: {method_df[ie_col].mean():.4f}")
    
    # Feature usage analysis
    print(f"\nFeature usage analysis:")
    for dataset in df['dataset'].unique():
        print(f"\n{dataset.upper()} dataset:")
        dataset_df = df[df['dataset'] == dataset]
        
        for variance in sorted(dataset_df['variance'].unique()):
            print(f"\n  Variance {variance}:")
            var_df = dataset_df[dataset_df['variance'] == variance]
            
            for method in var_df['method'].unique():
                method_df = var_df[var_df['method'] == method]
                print(f"    {method.upper()}:")
                print(f"      Avg features used: {method_df['n_features_used'].mean():.2f}")
                print(f"      Feature count distribution: {method_df['n_features_used'].value_counts().sort_index().to_dict()}")

if __name__ == "__main__":
    # Compile all results
    all_datasets_results = compile_all_dataset_results()
    
    if all_datasets_results is not None:
        # Create detailed summary statistics for each dataset
        for dataset_name, dataset_df in all_datasets_results.items():
            print(f"\n{'='*80}")
            print(f"Creating detailed summary for {dataset_name.upper()} dataset")
            print(f"{'='*80}")
            create_summary_statistics(dataset_df)
        
        print(f"\n{'='*80}")
        print(f"All results have been compiled into separate files:")
        for dataset_name in all_datasets_results.keys():
            print(f"  - {dataset_name}_variance_results_compiled.csv")
        print(f"Use these files for further analysis and visualization.")
        print(f"{'='*80}")

