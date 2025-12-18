import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Load data
df = pd.read_csv('combined_results_distinction.csv')
df_score = pd.read_csv('combined_f1_results_with_distinction.csv')

# Map IE metrics to f values
f_map = {
    'IE_10p': 0.1,
    'IE_30p': 0.3,
    'IE_50p': 0.5,
    'IE_70p': 0.7,
    'IE_90p': 0.9
}
ie_metrics = list(f_map.keys())
f_labels = [f"γ = {f_map[ie]:.1f}" for ie in sorted(ie_metrics, key=lambda x: f_map[x])]

# Define center_2 ranges (with small epsilon to handle floating point precision)
epsilon = 1e-10
center_2_ranges = [
    (0.1, 0.9 + epsilon, "μ ∈ [0.1, 0.9]"),
    (1.1, 1.9 + epsilon, "μ ∈ [1.1, 1.9]"), 
    (2.1, 2.9 + epsilon, "μ ∈ [2.1, 2.9]")
]

original_sizes = [50, 100]

def create_line_chart(original_size, center_2_min, center_2_max, range_label):
    """Create a line chart for the specified parameters"""
    # Filter data for the specified range
    df_filtered = df[
        (df['original_size'] == original_size) &
        (df['center_2'] >= center_2_min) &
        (df['center_2'] <= center_2_max)
    ].copy()
    
    df_score_filtered = df_score[
        (df_score['original_size'] == original_size) &
        (df_score['center_2'] >= center_2_min) &
        (df_score['center_2'] <= center_2_max)
    ].copy()
    
    # Get unique noise levels and sort them
    noise_levels = sorted(df_filtered['noise_add_std'].unique())
    noise_labels = [str(nl) for nl in noise_levels]
    
    # Create the figure
    fig = go.Figure()
    
    # Define colors for each line (better contrast)
    colors = ['#E74C3C', '#2ECC71', '#3498DB', '#F39C12', '#9B59B6', '#E67E22']
    
    # Add lines for IE metrics
    for i, ie_metric in enumerate(sorted(ie_metrics, key=lambda x: f_map[x])):
        sig_col = f'distinction_{ie_metric}_sig'
        df_filtered[sig_col] = pd.to_numeric(df_filtered[sig_col], errors='coerce')
        
        # Group by noise_add_std and calculate mean distinction
        grouped = df_filtered.groupby('noise_add_std')[sig_col].mean()
        y_values = [grouped.get(nl, np.nan) for nl in noise_levels]
        
        # Add line trace
        fig.add_trace(go.Scatter(
            x=noise_labels,
            y=y_values,
            mode='lines+markers',
            name=f_labels[i],
            line=dict(color=colors[i], width=5),
            marker=dict(size=8, color=colors[i]),
            hovertemplate=f'<b>{f_labels[i]}</b><br>' +
                         'Noise Std: %{x}<br>' +
                         'Mean Difference: %{y:.2f}<br>' +
                         '<extra></extra>'
        ))
    
    # Add F1 score line
    score_grouped = df_score_filtered.groupby('noise_add_std')['distinction'].mean()
    f1_values = [score_grouped.get(nl, np.nan) for nl in noise_levels]
    
    fig.add_trace(go.Scatter(
        x=noise_labels,
        y=f1_values,
        mode='lines+markers',
        name='F1/Accuracy',
        line=dict(color=colors[5], width=5),
        marker=dict(size=8, color=colors[5]),
        hovertemplate='<b>F1/Accuracy</b><br>' +
                     'Noise Std: %{x}<br>' +
                     'Mean Difference: %{y:.2f}<br>' +
                     '<extra></extra>'
    ))
    
    # Update layout
    fig.update_layout(
        title={
            'text': f"The Mean Difference across Different Perturbation Levels σ<br>n = {original_size}, {range_label}",
            'font': {'size': 48, 'color': '#2E2E2E'},
            'x': 0.5
        },
        xaxis=dict(
            title={
                'text': "Pertubation level σ",
                'font': {'size': 40, 'color': '#2E2E2E'}
            },
            tickfont={'size': 40, 'color': '#2E2E2E'},
            categoryorder='array',
            categoryarray=noise_labels,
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
            gridwidth=1,
        ),
        template="plotly_white",
        height=800,
        plot_bgcolor='white',
        paper_bgcolor='white',
        margin=dict(l=0, r=0, t=130, b=0),
        legend=dict(
            orientation="v",
            yanchor="top",
            y=1,
            xanchor="left",
            x=1.02,
            font=dict(size=36),
            bgcolor="rgba(255,255,255,0.8)",
            bordercolor="black",
            borderwidth=1
        )
    )
    
    # Add horizontal line at y=0 with annotation
    fig.add_hline(y=0, line_dash="dash", line_color="gray", line_width=4, 
                  annotation_text="Equal Performance", 
                  annotation_position="top right",
                  annotation_font_size=24,
                  annotation_font_color="gray")
    
    return fig

def main():
    """nactive command-line interface for line charts"""
    print("Line Chart Generator - Mean Difference vs Noise Added Standard Deviation")
    print("=" * 70)
    
    # Display options
    print("\nOriginal Sizes:")
    for i, size in enumerate(original_sizes):
        print(f"  {i}: {size}")
    
    print("\nCenter_2 Ranges:")
    for i, (_, _, label) in enumerate(center_2_ranges):
        print(f"  {i}: {label}")
    
    print("\nPerformance Metrics:")
    print("  γ = 0.1 (IE_10p) - Bright Red")
    print("  γ = 0.3 (IE_30p) - Bright Green") 
    print("  γ = 0.5 (IE_50p) - Bright Blue")
    print("  γ = 0.7 (IE_70p) - Orange")
    print("  γ = 0.9 (IE_90p) - Purple")
    print("  F1/Accuracy - Dark Orange")
    
    while True:
        try:
            print("\n" + "=" * 70)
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
            center_2_min, center_2_max, range_label = center_2_ranges[range_choice]
            fig = create_line_chart(original_size, center_2_min, center_2_max, range_label)
            
            # Show the chart
            fig.show()
            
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
