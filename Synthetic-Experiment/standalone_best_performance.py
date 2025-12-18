import pandas as pd
import plotly.graph_objects as go
import plotly.express as px

# Load data
df_ie = pd.read_csv('combined_results_distinction.csv')
df_f1 = pd.read_csv('combined_f1_results_with_distinction.csv')

# Define center_2 ranges (with small epsilon to handle floating point precision)
epsilon = 1e-10
center_2_ranges = [
    (0.1, 0.9 + epsilon, "μ ∈ [0.1, 0.9]"),
    (1.1, 1.9 + epsilon, "μ ∈ [1.1, 1.9]"), 
    (2.1, 2.9 + epsilon, "μ ∈ [2.1, 2.9]")
]

# Define original sizes
original_sizes = [50, 100]

# Define IE metrics and their corresponding gamma values
ie_metrics = ['IE_10p', 'IE_30p', 'IE_50p', 'IE_70p', 'IE_90p']
gamma_values = [0.1, 0.3, 0.5, 0.7, 0.9]

def find_aggregated_performance_ie(df, original_size, center_2_min, center_2_max):
    """Find aggregated performance for each IE metric within center_2 range"""
    # Filter data
    filtered_df = df[
        (df['original_size'] == original_size) &
        (df['center_2'] >= center_2_min) &
        (df['center_2'] <= center_2_max)
    ].copy()
    
    aggregated_performances = {}
    
    for metric in ie_metrics:
        sig_col = f'distinction_{metric}_sig'
        # Only consider significant results (not 'NS')
        metric_df = filtered_df[filtered_df[sig_col] != 'NS'].copy()
        
        if not metric_df.empty:
            # Convert to numeric
            metric_df[sig_col] = pd.to_numeric(metric_df[sig_col], errors='coerce')
            
            # Group by noise_add_std and calculate mean distinction
            grouped = metric_df.groupby('noise_add_std')[sig_col].agg(['mean', 'count']).reset_index()
            
            # Find the noise_add_std with highest average distinction
            best_noise_idx = grouped['mean'].idxmax()
            best_noise_row = grouped.loc[best_noise_idx]
            
            aggregated_performances[metric] = {
                'distinction': best_noise_row['mean'],
                'noise_add_std': best_noise_row['noise_add_std'],
                'count': best_noise_row['count']
            }
        else:
            aggregated_performances[metric] = {
                'distinction': 0,
                'noise_add_std': None,
                'count': 0
            }
    
    return aggregated_performances

def find_aggregated_performance_f1(df, original_size, center_2_min, center_2_max):
    """Find aggregated performance for F1 score within center_2 range"""
    # Filter data
    filtered_df = df[
        (df['original_size'] == original_size) &
        (df['center_2'] >= center_2_min) &
        (df['center_2'] <= center_2_max)
    ].copy()
    
    if not filtered_df.empty:
        # Group by noise_add_std and calculate mean distinction
        grouped = filtered_df.groupby('noise_add_std')['distinction'].agg(['mean', 'count']).reset_index()
        
        # Find the noise_add_std with highest average distinction
        best_noise_idx = grouped['mean'].idxmax()
        best_noise_row = grouped.loc[best_noise_idx]
        
        return {
            'distinction': best_noise_row['mean'],
            'noise_add_std': best_noise_row['noise_add_std'],
            'count': best_noise_row['count']
        }
    else:
        return {
            'distinction': 0,
            'noise_add_std': None,
            'count': 0
        }

def create_chart(original_size, range_index):
    """Create a chart for the specified parameters"""
    # Get the selected center_2 range
    center_2_min, center_2_max, range_label = center_2_ranges[range_index]
    
    # Find aggregated performances
    ie_results = find_aggregated_performance_ie(df_ie, original_size, center_2_min, center_2_max)
    f1_result = find_aggregated_performance_f1(df_f1, original_size, center_2_min, center_2_max)
    
    # Prepare data for plotting
    x_labels = [f"γ = {gamma}" for gamma in gamma_values] + ["F1/Accuracy"]
    distinctions = []
    bar_texts = []
    
    # Add IE metrics
    for i, metric in enumerate(ie_metrics):
        distinctions.append(ie_results[metric]['distinction'])
        noise_std = ie_results[metric]['noise_add_std']
        if noise_std is not None:
            bar_texts.append(f"σ = {noise_std:g}")
        else:
            bar_texts.append("No data")
    
    # Add F1 score
    distinctions.append(f1_result['distinction'])
    noise_std = f1_result['noise_add_std']
    if noise_std is not None:
        bar_texts.append(f"σ = {noise_std:g}")
    else:
        bar_texts.append("No data")
    
    # Create colors (red for positive, blue for negative)
    colors = ['#FF6060' if v > 0 else '#57B3FF' for v in distinctions]
    
    # Create the bar chart
    fig = go.Figure(data=[
        go.Bar(
            x=x_labels,
            y=distinctions,
            marker_color=colors,
            text=[f"{dist:.1f}<br>{text}" for dist, text in zip(distinctions, bar_texts)],
            textposition='inside',
            textfont=dict(color='white', size=30),
            hovertemplate='<b>%{x}</b><br>' +
                         'Mean Difference: %{y:.2f}<br>' +
                         'Noise Std: %{customdata}<br>' +
                         '<extra></extra>',
            customdata=bar_texts
        )
    ])
    
    # Update layout
    fig.update_layout(
        title={
            'text': f"Best Performance by Metric<br>n = {original_size}, {range_label}",
            'font': {'size': 48, 'color': '#2E2E2E'},
            'x': 0.5
        },
        xaxis=dict(
            title={
                'text': "Metrics (γ is Intervention Capacity)",
                'font': {'size': 40, 'color': '#2E2E2E'}
            },
            tickfont={'size': 30, 'color': '#2E2E2E'},
            showgrid=True,
            gridcolor='lightgray',
            gridwidth=1
        ),
        yaxis=dict(
            title={
                'text': "Mean d<sub>h</sub> across all h",
                'font': {'size': 40, 'color': '#2E2E2E'}
            },
            tickfont={'size': 30, 'color': '#2E2E2E'},
            showgrid=True,
            gridcolor='lightgray',
            gridwidth=1
        ),
        template="plotly_white",
        height=1000,
        showlegend=False,
        plot_bgcolor='white',
        paper_bgcolor='white',
        margin=dict(l=80, r=80, t=160, b=10)
    )
    
    # Add horizontal line at y=0
    fig.add_hline(y=0, line_dash="dash", line_color="gray", line_width=3)
    
    return fig

def calculate_pvf_performance_percentage():
    """Calculate percentage of configurations where PVF outperforms traditional method"""
    percentages = {}
    
    # Calculate for IE metrics
    for i, metric in enumerate(ie_metrics):
        distinction_col = f'distinction_{metric}'
        # Count positive distinctions (PVF outperforms)
        positive_count = (df_ie[distinction_col] > 0).sum()
        total_count = df_ie[distinction_col].notna().sum()
        percentage = (positive_count / total_count * 100) if total_count > 0 else 0
        percentages[gamma_values[i]] = percentage
    
    # Calculate for F1/Accuracy
    positive_count_f1 = (df_f1['distinction'] > 0).sum()
    total_count_f1 = df_f1['distinction'].notna().sum()
    percentage_f1 = (positive_count_f1 / total_count_f1 * 100) if total_count_f1 > 0 else 0
    percentages['F1/Accuracy'] = percentage_f1
    
    return percentages

def create_pvf_performance_chart():
    """Create chart showing percentage of configurations where PVF outperforms"""
    percentages = calculate_pvf_performance_percentage()
    
    # Prepare data for plotting
    x_labels = [f"γ = {gamma}" for gamma in gamma_values] + ["F1/Accuracy"]
    y_values = [percentages[gamma] for gamma in gamma_values] + [percentages['F1/Accuracy']]
    
    # Create distinct colors for each bar (matching the image: blue, orange, green, red, purple, dark green)
    colors = ['#E74C3C', '#2ECC71', '#3498DB', '#F39C12', '#9B59B6', '#E67E22']
    
    # Create the bar chart
    fig = go.Figure(data=[
        go.Bar(
            x=x_labels,
            y=y_values,
            marker_color=colors,
            width= 0.5,
            text=[f"{val:.1f}%" for val in y_values],
            textposition='outside',
            textfont=dict(color='black', size=32),
            hovertemplate='<b>%{x}</b><br>' +
                         '% Positive Difference: %{y:.1f}%<br>' +
                         '<extra></extra>',
        )
    ])
    
    # Update layout
    fig.update_layout(
        title={
            'text': "Percentage of Configurations <br> where PVF Outperforms the Traditional Method",
            'font': {'size': 48, 'color': '#2E2E2E'},
            'x': 0.5
        },
        xaxis=dict(
            title={
                'text': "Metric (γ is Intervention Capacity)",
                'font': {'size': 40, 'color': '#2E2E2E'}
            },
            tickfont={'size': 30, 'color': '#2E2E2E'},
            showgrid=True,
            gridcolor='lightgray',
            gridwidth=1
        ),
        yaxis=dict(
            title={
                'text': "% Positive Difference",
                'font': {'size': 40, 'color': '#2E2E2E'}
            },
            tickfont={'size': 30, 'color': '#2E2E2E'},
            showgrid=True,
            gridcolor='lightgray',
            gridwidth=1,
            range=[0, 100]
        ),
        template="plotly_white",
        height=800,
        showlegend=False,
        plot_bgcolor='white',
        paper_bgcolor='white',
        margin=dict(l=80, r=80, t=160, b=80)
    )
    
    return fig

def main():
    """Interactive command-line interface"""
    print("Best Performance Chart Generator")
    print("=" * 40)
    
    # Display options
    print("\nChart Types:")
    print("  0: PVF Performance Percentage Chart")
    print("  1: Best Performance by Metric Chart")
    
    print("\nOriginal Sizes:")
    for i, size in enumerate(original_sizes):
        print(f"  {i}: {size}")
    
    print("\nCenter_2 Ranges:")
    for i, (_, _, label) in enumerate(center_2_ranges):
        print(f"  {i}: {label}")
    
    while True:
        try:
            print("\n" + "=" * 40)
            chart_choice = int(input("Select chart type (0-1): "))
            
            if chart_choice == 0:
                # Create PVF performance percentage chart
                fig = create_pvf_performance_chart()
                fig.show()
            elif chart_choice == 1:
                size_choice = int(input("Select original size (0-1): "))
                if size_choice not in range(len(original_sizes)):
                    print("Invalid choice. Please try again.")
                    continue
                    
                range_choice = int(input("Select center_2 range (0-2): "))
                if range_choice not in range(len(center_2_ranges)):
                    print("Invalid choice. Please try again.")
                    continue
                
                # Create and show chart
                original_size = original_sizes[size_choice]
                fig = create_chart(original_size, range_choice)
                fig.show()
            else:
                print("Invalid choice. Please try again.")
                continue
            
            # Ask if user wants to continue
            continue_choice = input("\nGenerate another chart? (y/n): ").lower()
            if continue_choice != 'y':
                break
                
        except ValueError:
            print("Please enter a valid number.")
        except KeyboardInterrupt:
            print("\nExiting...")
            break

if __name__ == '__main__':
    main()
