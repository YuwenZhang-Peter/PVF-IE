#!/usr/bin/env python3
"""
Script to compare new vs old method performance for each piece-fold combination
across different metrics and variance levels.
"""

import pandas as pd
import numpy as np

def load_data(dataset_name):
    """Load the compiled variance results for a specific dataset"""
    filename = f'{dataset_name}_variance_results_compiled.csv'
    df = pd.read_csv(filename)
    print(f"Loaded {len(df)} results from {df['variance'].nunique()} variance levels for {dataset_name}")
    return df

def extract_metric_from_evaluation_type(evaluation_type):
    """Extract the base metric from evaluation type"""
    # Remove the _25p suffix if present
    if evaluation_type.endswith('_25p'):
        return evaluation_type[:-4]
    return evaluation_type

def compare_methods_by_piece_fold(df):
    """Compare new vs old method performance for each piece-fold combination"""
    
    # Define the metrics to compare (excluding accuracy, precision, recall)
    metrics = ['f1_score', 'IE_10p', 'IE_30p', 'IE_50p', 'IE_70p', 'IE_90p']
    
    # Initialize results list
    comparison_results = []
    #
    # Get unique combinations of piece, fold, variance
    unique_combinations = df[['piece', 'fold', 'variance']].drop_duplicates()
    
    print(f"Processing {len(unique_combinations)} piece-fold-variance combinations...")
    
    for _, row in unique_combinations.iterrows():
        piece = row['piece']
        fold = row['fold']
        variance = row['variance']
        
        # Filter data for this specific piece-fold-variance combination
        subset = df[(df['piece'] == piece) & 
                   (df['fold'] == fold) & 
                   (df['variance'] == variance)]
        
        # For each metric, compare new vs old method
        for metric in metrics:
            # Get new method results for this metric
            new_results = subset[subset['method'] == 'new'][metric]
            old_results = subset[subset['method'] == 'old'][metric]
            
            if len(new_results) > 0 and len(old_results) > 0:
                # Calculate the best performance for each method
                new_best = new_results.max()
                old_best = old_results.max()
                
                # Determine comparison result:
                # 0 = old method is better
                # 1 = both methods are the same (tie)
                # 2 = new method is better
                if new_best > old_best:
                    comparison_result = 2  # new is better
                elif new_best < old_best:
                    comparison_result = 0  # old is better
                else:
                    comparison_result = 1  # tie
                
                # Add to results
                comparison_results.append({
                    'piece': piece,
                    'fold': fold,
                    'metric': metric,
                    'variance': variance,
                    'comparison_result': comparison_result,
                    'new_best': new_best,
                    'old_best': old_best,
                    'difference': new_best - old_best
                })
    
    # Convert to DataFrame
    results_df = pd.DataFrame(comparison_results)
    
    return results_df

def create_summary_statistics(results_df):
    """Create summary statistics for the comparison results"""
    
    print("\n" + "="*80)
    print("METHOD COMPARISON SUMMARY")
    print("="*80)
    
    # Overall summary
    total_comparisons = len(results_df)
    new_better_count = len(results_df[results_df['comparison_result'] == 2])
    old_better_count = len(results_df[results_df['comparison_result'] == 0])
    tie_count = len(results_df[results_df['comparison_result'] == 1])
    
    new_better_percentage = (new_better_count / total_comparisons) * 100
    old_better_percentage = (old_better_count / total_comparisons) * 100
    tie_percentage = (tie_count / total_comparisons) * 100
    
    print(f"Total comparisons: {total_comparisons}")
    print(f"New method better (2): {new_better_count} ({new_better_percentage:.2f}%)")
    print(f"Old method better (0): {old_better_count} ({old_better_percentage:.2f}%)")
    print(f"Tie (1): {tie_count} ({tie_percentage:.2f}%)")
    
    # Summary by metric
    print(f"\nSummary by metric:")
    for metric in results_df['metric'].unique():
        metric_data = results_df[results_df['metric'] == metric]
        metric_total = len(metric_data)
        metric_new_better = len(metric_data[metric_data['comparison_result'] == 2])
        metric_old_better = len(metric_data[metric_data['comparison_result'] == 0])
        metric_tie = len(metric_data[metric_data['comparison_result'] == 1])
        
        print(f"  {metric}:")
        print(f"    New better (2): {metric_new_better}/{metric_total} ({metric_new_better/metric_total*100:.2f}%)")
        print(f"    Old better (0): {metric_old_better}/{metric_total} ({metric_old_better/metric_total*100:.2f}%)")
        print(f"    Tie (1): {metric_tie}/{metric_total} ({metric_tie/metric_total*100:.2f}%)")
    
    # Summary by variance
    print(f"\nSummary by variance:")
    for variance in sorted(results_df['variance'].unique()):
        var_data = results_df[results_df['variance'] == variance]
        var_total = len(var_data)
        var_new_better = len(var_data[var_data['comparison_result'] == 2])
        var_old_better = len(var_data[var_data['comparison_result'] == 0])
        var_tie = len(var_data[var_data['comparison_result'] == 1])
        
        print(f"  Variance {variance}:")
        print(f"    New better (2): {var_new_better}/{var_total} ({var_new_better/var_total*100:.2f}%)")
        print(f"    Old better (0): {var_old_better}/{var_total} ({var_old_better/var_total*100:.2f}%)")
        print(f"    Tie (1): {var_tie}/{var_total} ({var_tie/var_total*100:.2f}%)")
    
    # Summary by piece
    print(f"\nSummary by piece:")
    for piece in sorted(results_df['piece'].unique()):
        piece_data = results_df[results_df['piece'] == piece]
        piece_total = len(piece_data)
        piece_new_better = len(piece_data[piece_data['comparison_result'] == 2])
        piece_old_better = len(piece_data[piece_data['comparison_result'] == 0])
        piece_tie = len(piece_data[piece_data['comparison_result'] == 1])
        
        print(f"  Piece {piece}:")
        print(f"    New better (2): {piece_new_better}/{piece_total} ({piece_new_better/piece_total*100:.2f}%)")
        print(f"    Old better (0): {piece_old_better}/{piece_total} ({piece_old_better/piece_total*100:.2f}%)")
        print(f"    Tie (1): {piece_tie}/{piece_total} ({piece_tie/piece_total*100:.2f}%)")
    
    # Average performance difference
    print(f"\nAverage performance difference (new - old):")
    for metric in results_df['metric'].unique():
        metric_data = results_df[results_df['metric'] == metric]
        avg_diff = metric_data['difference'].mean()
        print(f"  {metric}: {avg_diff:.6f}")

def create_detailed_analysis(results_df):
    """Create detailed analysis of the comparison results"""
    
    print("\n" + "="*80)
    print("DETAILED ANALYSIS")
    print("="*80)
    
    # Find cases where new method is significantly better
    significant_improvements = results_df[results_df['difference'] > 0.01]  # 1% improvement threshold
    print(f"\nCases with >1% improvement for new method: {len(significant_improvements)}")
    
    if len(significant_improvements) > 0:
        print("Top 10 largest improvements:")
        top_improvements = significant_improvements.nlargest(10, 'difference')
        for _, row in top_improvements.iterrows():
            print(f"  Piece {row['piece']}, Fold {row['fold']}, {row['metric']}, "
                  f"Variance {row['variance']}: +{row['difference']:.4f}")
    
    # Find cases where old method is significantly better
    significant_degradations = results_df[results_df['difference'] < -0.01]  # 1% degradation threshold
    print(f"\nCases with >1% degradation for new method: {len(significant_degradations)}")
    
    if len(significant_degradations) > 0:
        print("Top 10 largest degradations:")
        top_degradations = significant_degradations.nsmallest(10, 'difference')
        for _, row in top_degradations.iterrows():
            print(f"  Piece {row['piece']}, Fold {row['fold']}, {row['metric']}, "
                  f"Variance {row['variance']}: {row['difference']:.4f}")
    
    # Count ties
    ties = results_df[results_df['comparison_result'] == 1]
    print(f"\nTotal ties (same performance): {len(ties)}")
    if len(ties) > 0:
        print("Tie distribution by metric:")
        for metric in ties['metric'].unique():
            metric_ties = len(ties[ties['metric'] == metric])
            print(f"  {metric}: {metric_ties} ties")
    
    # Consistency analysis
    print(f"\nConsistency analysis:")
    for metric in results_df['metric'].unique():
        metric_data = results_df[results_df['metric'] == metric]
        
        # Calculate consistency across pieces and folds
        consistency_by_variance = metric_data.groupby('variance')['comparison_result'].apply(
            lambda x: len(x[x == 2]) / len(x)  # percentage of new method wins
        )
        
        print(f"\n  {metric} new method win rate by variance:")
        for variance, consistency in consistency_by_variance.items():
            print(f"    Variance {variance}: {consistency:.2%}")

def process_dataset(dataset_name):
    """Process a single dataset"""
    print(f"\n{'='*80}")
    print(f"PROCESSING {dataset_name.upper().replace('_', ' ')}")
    print(f"{'='*80}\n")
    
    print("Loading compiled variance results...")
    df = load_data(dataset_name)
    
    print("Comparing new vs old method performance...")
    results_df = compare_methods_by_piece_fold(df)
    
    # Save the comparison results
    output_file = f"{dataset_name}_method_comparison_by_piece_fold.csv"
    results_df.to_csv(output_file, index=False)
    print(f"\nComparison results saved to: {output_file}")
    
    # Create summary statistics
    create_summary_statistics(results_df)
    
    # Create detailed analysis
    create_detailed_analysis(results_df)
    
    print(f"\n{'='*80}")
    print(f"{dataset_name.upper().replace('_', ' ')} COMPARISON COMPLETE!")
    print(f"{'='*80}")
    print(f"Output file: {output_file}")
    print(f"Total comparisons: {len(results_df)}")
    print(f"Columns: piece, fold, metric, variance, comparison_result, new_best, old_best, difference")
    print(f"Comparison result: 0=old better, 1=tie, 2=new better")
    print(f"{'='*80}")

def main():
    """Main function"""
    
    # List of datasets to process
    datasets = ['breast_cancer', 'cervical_cancer']
    
    print("="*80)
    print("METHOD COMPARISON SCRIPT")
    print("="*80)
    print(f"Will process {len(datasets)} datasets: {', '.join(datasets)}")
    print("="*80)
    
    # Process each dataset
    for dataset in datasets:
        try:
            process_dataset(dataset)
        except FileNotFoundError:
            print(f"\n⚠️  Warning: Could not find data file for {dataset}")
            print(f"    Expected file: {dataset}_variance_results_compiled.csv")
            print(f"    Skipping this dataset...\n")
            continue
        except Exception as e:
            print(f"\n❌ Error processing {dataset}: {str(e)}")
            print(f"    Skipping this dataset...\n")
            continue
    
    print(f"\n{'='*80}")
    print("ALL DATASETS PROCESSED!")
    print(f"{'='*80}")

if __name__ == "__main__":
    main()
