#!/usr/bin/env python3
"""
Script to create an interactive bar chart visualization for method comparison results.
"""

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.express as px
from plotly.offline import plot
import numpy as np

def load_data(dataset_name):
    """Load the comparison results data for a specific dataset"""
    filename = f'{dataset_name}_method_comparison_by_piece_fold.csv'
    df = pd.read_csv(filename)
    print(f"Loaded {len(df)} comparison results for {dataset_name}")
    return df

def format_variance_label(variance):
    """Format variance values with scientific notation for small values"""
    if variance < 0.001:
        return f"{variance:.0e}"
    else:
        return str(variance)

def format_metric_label(metric):
    """Format metric labels for display, converting IE metrics to gamma format"""
    if metric == 'f1_score':
        return 'F1 score'
    elif metric.startswith('IE_'):
        # Extract the percentage value and convert to gamma
        # IE_10p -> γ = 0.1, IE_30p -> γ = 0.3, etc.
        percentage = metric.replace('IE_', '').replace('p', '')
        gamma_value = float(percentage) / 100
        return f'γ = {gamma_value}'
    else:
        return metric

def create_best_performance_chart(df, dataset_name):
    """Create a bar chart showing the best performance for each metric"""
    
    # Get unique metrics for dropdown - only F1 score and IE metrics
    all_metrics = sorted(df['metric'].unique())
    metrics = [m for m in all_metrics if m == 'f1_score' or m.startswith('IE_')]
    
    # Create the figure
    fig = go.Figure()
    
    # Define colors for the three categories
    colors = {
        0: '#57B3FF',  # Blue for old method better
        1: "#C2C2C2",  # Gray for tie
        2: '#FF6060'   # Red for new method better
    }
    
    # Calculate best performance for each metric
    best_performances = []
    metric_labels = []
    
    for metric in metrics:
        # Filter data for this metric
        metric_data = df[df['metric'] == metric]
        
        # Find the variance level with highest percentage of "new method better" (comparison_result == 2)
        best_variance = None
        best_pvf_percentage = 0
        
        for variance in sorted(metric_data['variance'].unique()):
            var_data = metric_data[metric_data['variance'] == variance]
            total = len(var_data)
            
            if total > 0:
                pvf_count = len(var_data[var_data['comparison_result'] == 2])
                pvf_percentage = (pvf_count / total) * 100
                
                if pvf_percentage > best_pvf_percentage:
                    best_pvf_percentage = pvf_percentage
                    best_variance = variance
        
        # Calculate percentages for the best variance level
        if best_variance is not None:
            best_var_data = metric_data[metric_data['variance'] == best_variance]
            total = len(best_var_data)
            
            old_count = len(best_var_data[best_var_data['comparison_result'] == 0])
            tie_count = len(best_var_data[best_var_data['comparison_result'] == 1])
            new_count = len(best_var_data[best_var_data['comparison_result'] == 2])
            
            old_pct = (old_count / total) * 100
            tie_pct = (tie_count / total) * 100
            new_pct = (new_count / total) * 100
            
            best_performances.append({
                'metric': metric,
                'variance': best_variance,
                'old_pct': old_pct,
                'tie_pct': tie_pct,
                'new_pct': new_pct,
                'variance_label': format_variance_label(best_variance)
            })
            # Create combined label with metric and optimal noise_std
            metric_name = format_metric_label(metric)
            noise_std_label = format_variance_label(best_variance)
            combined_label = f"{metric_name}<br>σ = {noise_std_label}"
            metric_labels.append(combined_label)
    
    # Create stacked bar chart
    old_pcts = [p['old_pct'] for p in best_performances]
    tie_pcts = [p['tie_pct'] for p in best_performances]
    new_pcts = [p['new_pct'] for p in best_performances]
    variance_labels = [p['variance_label'] for p in best_performances]
    
    # Format dataset name for title
    dataset_title = dataset_name.replace('_', ' ').title()
    
    # Add traces
    fig.add_trace(
        go.Bar(
            name='Traditional Better',
            x=metric_labels,
            y=old_pcts,
            marker_color=colors[0],
            text=[f'{val:.1f}%' if val > 0 else '' for val in old_pcts],
            textposition='inside',
            textfont=dict(size=18, color='white')
        )
    )
    
    fig.add_trace(
        go.Bar(
            name='Tie',
            x=metric_labels,
            y=tie_pcts,
            marker_color=colors[1],
            text=[f'{val:.1f}%' if val > 0 else '' for val in tie_pcts],
            textposition='inside',
            textfont=dict(size=18, color='black')
        )
    )
    
    fig.add_trace(
        go.Bar(
            name='PVF Better',
            x=metric_labels,
            y=new_pcts,
            marker_color=colors[2],
            text=[f'{val:.1f}%' if val > 0 else '' for val in new_pcts],
            textposition='inside',
            textfont=dict(size=18, color='white')
        )
    )
    
    # Note: noise_std values are now included in the x-axis labels
    
    # Update layout
    fig.update_layout(
        title=f"Best Performance by Evaluation Metric <br> on {dataset_title} Dataset",
        title_font=dict(size=26),
        title_x=0.5,  # Center the title horizontally
        xaxis_title="Evaluation Metric with Optimal σ",
        yaxis_title="Percentage (%)",
        barmode='stack',
        height=600,
        width=1000,
        bargap=0.2,
        bargroupgap=0.1,
        margin=dict(t=180, b=0, l=50, r=50),  # Increase top margin to prevent title overlap
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            font=dict(size=20)
        ),
        # Add tick font sizes to main layout
        xaxis=dict(tickfont=dict(size=20)),
        yaxis=dict(tickfont=dict(size=20))
    )
    
    # Update axes
    fig.update_xaxes(
        title_text="Evaluation Metric with Optimal σ",
        type='category',
        tickfont=dict(size=20, color='black'),
        title_font=dict(size=24)
    )
    
    fig.update_yaxes(
        title_text="Percentage (%)",
        range=[0, 100],
        tickfont=dict(size=20, color='black'),
        title_font=dict(size=24)
    )
    
    return fig

def create_difference_line_chart(df, dataset_name):
    """Create a line chart showing the difference between PVF Better and Traditional Better percentages"""
    
    # Get unique metrics for the lines - only F1 score and IE metrics
    all_metrics = sorted(df['metric'].unique())
    metrics = [m for m in all_metrics if m == 'f1_score' or m.startswith('IE_')]
    
    # Get unique variance levels and format them
    variance_levels = sorted(df['variance'].unique())
    variance_labels = [format_variance_label(v) for v in variance_levels]
    
    # Create the figure
    fig = go.Figure()
    
    # Define specific colors for each metric
    metric_colors = {
        'IE_10p': '#E74C3C',    # Bright Red for γ = 0.1
        'IE_30p': '#2ECC71',    # Bright Green for γ = 0.3
        'IE_50p': '#1F77B4',    # Dark Blue for γ = 0.5
        'IE_70p': '#FF7F0E',    # Bright Orange for γ = 0.7
        'IE_90p': '#9467BD',    # Light Purple for γ = 0.9
        'f1_score': '#E91E63'   # Pink for F1 Score
    }
    
    # Define line styles to differentiate overlapping lines
    line_styles = ['solid', 'dash', 'dot', 'dashdot', 'longdash', 'longdashdot']
    
    # Calculate differences for each metric
    all_differences = {}  # Store all differences to detect identical lines
    
    for i, metric in enumerate(metrics):
        # Filter data for this metric
        metric_data = df[df['metric'] == metric]
        
        differences = []
        
        for variance in variance_levels:
            var_data = metric_data[metric_data['variance'] == variance]
            total = len(var_data)
            
            if total > 0:
                old_count = len(var_data[var_data['comparison_result'] == 0])  # Traditional better
                new_count = len(var_data[var_data['comparison_result'] == 2])  # PVF better
                
                old_pct = (old_count / total) * 100
                new_pct = (new_count / total) * 100
                
                # Calculate difference: PVF Better - Traditional Better
                difference = new_pct - old_pct
                differences.append(difference)
            else:
                differences.append(0)
        
        all_differences[metric] = differences
    
    # Detect identical lines and assign line thickness hierarchy
    line_groups = {}
    for metric, diffs in all_differences.items():
        diff_tuple = tuple(diffs)
        if diff_tuple not in line_groups:
            line_groups[diff_tuple] = []
        line_groups[diff_tuple].append(metric)
    
    # Assign line thickness and drawing order based on specific hierarchy
    line_thickness = {}
    drawing_order = {}  # Lower numbers draw first (behind), higher numbers draw last (on top)
    
    # Define specific thickness and order for each metric
    # Order: γ = 0.1, γ = 0.3, γ = 0.5, γ = 0.7, γ = 0.9, F1 Score
    metric_specs = {
        'IE_10p': {'thickness': 3, 'order': 0},  # γ = 0.1, behind
        'IE_30p': {'thickness': 3, 'order': 1},  # γ = 0.3, above 0.1
        'IE_50p': {'thickness': 8, 'order': 2},  # γ = 0.5, thickest, above 0.3
        'IE_70p': {'thickness': 6, 'order': 3},  # γ = 0.7, second thickest, above 0.5
        'IE_90p': {'thickness': 4, 'order': 4},  # γ = 0.9, third thickest, above 0.7
        'f1_score': {'thickness': 3, 'order': 5}  # F1 Score, on top
    }
    
    for metric in metrics:
        if metric in metric_specs:
            line_thickness[metric] = metric_specs[metric]['thickness']
            drawing_order[metric] = metric_specs[metric]['order']
        else:
            line_thickness[metric] = 3
            drawing_order[metric] = 6
    
    # Sort metrics by drawing order (draw behind-to-front)
    sorted_metrics = sorted(metrics, key=lambda x: drawing_order[x])
    
    # Format dataset name for title
    dataset_title = dataset_name.replace('_', ' ').title()
    
    # Now create the traces with proper line thickness and order
    for i, metric in enumerate(sorted_metrics):
        differences = all_differences[metric]
        
        # Add line trace for this metric
        fig.add_trace(
            go.Scatter(
                x=variance_labels,
                y=differences,
                mode='lines+markers',
                name=format_metric_label(metric),
                showlegend=True,  # Explicitly show in legend
                line=dict(
                    color=metric_colors[metric], 
                    width=line_thickness[metric],  # Use dynamic thickness
                    dash=line_styles[i % len(line_styles)]
                ),
                marker=dict(size=8, opacity=0.8),
                opacity=0.9,  # Slight transparency to help with overlapping
                hovertemplate='<b>%{fullData.name}</b><br>' +
                            'Noise Std: %{x}<br>' +
                            'Difference: %{y:.1f}%<br>' +
                            '<extra></extra>'
            )
        )
    
    # Add horizontal line at y=0 for reference
    fig.add_hline(
        y=0,
        line_dash="dash",
        line_color="gray",
        opacity=0.5,
        annotation_text="Equal Performance",
        annotation_position="top right",
        annotation_font_size=18,
        annotation_font_color="grey"
    )
    
    # Update layout
    fig.update_layout(
        title=f"Performance Difference between PVF and the Traditional Method <br> on the {dataset_title} Dataset",
        title_font=dict(size=30),  # Adjust title font size
        title_x=0.5,
        margin=dict(t=180, b=0, l=50, r=50),
        xaxis_title="Perturbation level σ",
        yaxis_title="Difference (%)",
        height=600,
        width=1200,
        plot_bgcolor='white',  # Set background to white
        paper_bgcolor='white',  # Set paper background to white
        legend=dict(
            orientation="v",
            yanchor="top",
            y=1,
            xanchor="left",
            x=1.02,
            font=dict(size=24),  # Adjust legend font size here
            itemsizing="constant",
            itemwidth=30
        ),
        hovermode='x unified',
        # Add tick font sizes to main layout
        xaxis=dict(tickfont=dict(size=16)),
        yaxis=dict(tickfont=dict(size=16))
    )
    
    # Update axes
    fig.update_xaxes(
        title_text="Perturbation level σ",
        type='category',  # Use categorical to avoid scaling
        tickfont=dict(size=20, color='black'),  # Adjust x-axis tick font size here
        title_font=dict(size=24),  # Adjust x-axis title font size here
        showgrid=True,
        gridcolor='lightgray',
        gridwidth=1
    )
    
    fig.update_yaxes(
        title_text="Difference (%)",
        tickfont=dict(size=20, color='black'),  # Adjust y-axis tick font size here
        title_font=dict(size=24),  # Adjust y-axis title font size here
        showgrid=True,
        gridcolor='lightgray',
        gridwidth=1
    )
    
    return fig

def create_latex_vertical_chart(df, dataset_name):
    """Create a LaTeX-optimized vertical chart for two-column paper layout"""
    
    # Get unique metrics for dropdown - only F1 score and IE metrics
    all_metrics = sorted(df['metric'].unique())
    metrics = [m for m in all_metrics if m == 'f1_score' or m.startswith('IE_')]
    
    # Format dataset name for title
    dataset_title = dataset_name.replace('_', ' ').title()
    
    # Create the figure
    fig = go.Figure()
    
    # Define colors for the three categories
    colors = {
        0: '#57B3FF',  # Blue for old method better
        1: "#C2C2C2",  # Gray for tie
        2: '#FF6060'   # Red for new method better
    }
    
    # Create traces for each metric (initially hidden except the first one)
    for i, metric in enumerate(metrics):
        # Filter data for this metric
        metric_data = df[df['metric'] == metric]
        
        # Calculate percentages for each variance level
        variance_levels = sorted(metric_data['variance'].unique())
        
        # Format variance labels for display
        variance_labels = [format_variance_label(v) for v in variance_levels]
        
        old_better_pct = []
        tie_pct = []
        new_better_pct = []
        
        for variance in variance_levels:
            var_data = metric_data[metric_data['variance'] == variance]
            total = len(var_data)
            
            if total > 0:  # Ensure we have data
                old_count = len(var_data[var_data['comparison_result'] == 0])
                tie_count = len(var_data[var_data['comparison_result'] == 1])
                new_count = len(var_data[var_data['comparison_result'] == 2])
                
                old_better_pct.append((old_count / total) * 100)
                tie_pct.append((tie_count / total) * 100)
                new_better_pct.append((new_count / total) * 100)
            else:
                old_better_pct.append(0)
                tie_pct.append(0)
                new_better_pct.append(0)
        
        # Create horizontal stacked bar chart for this metric (vertical bars)
        fig.add_trace(
            go.Bar(
                name=f'{metric} - Old Better',
                y=variance_labels,  # Use y-axis for variance levels
                x=old_better_pct,   # Use x-axis for percentages
                orientation='h',    # Horizontal bars
                marker_color=colors[0],
                hovertemplate='<b>%{y}</b><br>' +
                            'Old Better: %{x:.1f}%<br>' +
                            '<extra></extra>',
                visible=(i == 0),  # Only first metric visible initially
                showlegend=(i == 0),
                text=[f'{val:.0f}%' if val > 5 else '' for val in old_better_pct],
                textposition='inside',
                textfont=dict(size=18, color='white')
            )
        )
        
        fig.add_trace(
            go.Bar(
                name=f'Tie',
                y=variance_labels,
                x=tie_pct,
                orientation='h',
                marker_color=colors[1],
                hovertemplate='<b>%{y}</b><br>' +
                            'Tie: %{x:.1f}%<br>' +
                            '<extra></extra>',
                visible=(i == 0),
                showlegend=(i == 0),
                text=[f'{val:.0f}%' if val > 5 else '' for val in tie_pct],
                textposition='inside',
                textfont=dict(size=18, color='black')
            )
        )
        
        fig.add_trace(
            go.Bar(
                name=f'PVF Better',
                y=variance_labels,
                x=new_better_pct,
                orientation='h',
                marker_color=colors[2],
                hovertemplate='<b>%{y}</b><br>' +
                            'PVF Better: %{x:.1f}%<br>' +
                            '<extra></extra>',
                visible=(i == 0),
                showlegend=(i == 0),
                text=[f'{val:.0f}%' if val > 5 else '' for val in new_better_pct],
                textposition='inside',
                textfont=dict(size=18, color='white')
            )
        )
    
    # Create dropdown buttons
    dropdown_buttons = []
    for i, metric in enumerate(metrics):
        # Calculate visibility for this metric (3 traces per metric)
        visibility = [False] * (len(metrics) * 3)
        start_idx = i * 3
        visibility[start_idx:start_idx + 3] = [True, True, True]
        
        dropdown_buttons.append(
            dict(
                label=metric,
                method="update",
                args=[{"visible": visibility},
                      {"title": f"{dataset_title} - Method Comparison by σ - {format_metric_label(metric)}",
                       "showlegend": True}]
            )
        )
    
    # Update layout for LaTeX optimization with vertical bars
    fig.update_layout(
        title=f"{dataset_title} - Method Comparison by σ - f1_score",
        xaxis_title="Percentage (%)",
        yaxis_title="σ",
        barmode='stack',
        height=400,  # Taller for vertical bars
        width=600,   # Narrower width for two-column layout
        bargap=0.1,
        bargroupgap=0.05,
        margin=dict(l=80, r=50, t=80, b=50),  # More left margin for y-axis labels
        updatemenus=[
            dict(
                buttons=dropdown_buttons,
                direction="down",
                showactive=True,
                x=0,
                xanchor="left",
                y=1.45,
                yanchor="top",
                bgcolor="lightgray",
                bordercolor="black",
                borderwidth=1
            )
        ],
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            font=dict(size=20)
        ),
        font=dict(size=10),
        # Add tick font sizes to main layout
        xaxis=dict(tickfont=dict(size=20)),
        yaxis=dict(tickfont=dict(size=20))
    )
    
    # Update axes for vertical layout
    fig.update_xaxes(
        title_text="Percentage (%)",
        range=[0, 100],
        tickfont=dict(size=20, color='black'),
        title_font=dict(size=24)
    )
    
    fig.update_yaxes(
        title_text="σ",
        tickfont=dict(size=20, color='black'),
        title_font=dict(size=24)
    )
    
    return fig

def create_stacked_bar_chart(df, dataset_name):
    """Create an interactive stacked bar chart with dropdown filter"""
    
    # Get unique metrics for dropdown - only F1 score and IE metrics
    all_metrics = sorted(df['metric'].unique())
    metrics = [m for m in all_metrics if m == 'f1_score' or m.startswith('IE_')]
    
    # Format dataset name for title
    dataset_title = dataset_name.replace('_', ' ').title()
    
    # Create the figure
    fig = go.Figure()
    
    # Define colors for the three categories
    colors = {
        0: '#57B3FF',  # Blue for old method better
        1: "#C2C2C2",  # Gray for tie
        2: '#FF6060'   # Red for new method better
    }
    
    # Create traces for each metric (initially hidden except the first one)
    for i, metric in enumerate(metrics):
        # Filter data for this metric
        metric_data = df[df['metric'] == metric]
        
        # Calculate percentages for each variance level
        variance_levels = sorted(metric_data['variance'].unique())
        
        # Format variance labels for display
        variance_labels = [format_variance_label(v) for v in variance_levels]
        
        old_better_pct = []
        tie_pct = []
        new_better_pct = []
        
        for variance in variance_levels:
            var_data = metric_data[metric_data['variance'] == variance]
            total = len(var_data)
            
            if total > 0:  # Ensure we have data
                old_count = len(var_data[var_data['comparison_result'] == 0])
                tie_count = len(var_data[var_data['comparison_result'] == 1])
                new_count = len(var_data[var_data['comparison_result'] == 2])
                
                old_better_pct.append((old_count / total) * 100)
                tie_pct.append((tie_count / total) * 100)
                new_better_pct.append((new_count / total) * 100)
            else:
                old_better_pct.append(0)
                tie_pct.append(0)
                new_better_pct.append(0)
        
        # Create stacked bar chart for this metric
        fig.add_trace(
            go.Bar(
                name='Traditional Better',
                x=variance_labels,
                y=old_better_pct,
                marker_color=colors[0],
                hovertemplate='<b>%{x}</b><br>' +
                            'Old Better: %{y:.1f}%<br>' +
                            '<extra></extra>',
                visible=True,  # Only first metric visible initially
                showlegend=True,  # Show legend only for first metric
                text=[f'{val:.1f}%' if val > 0 else '' for val in old_better_pct],
                textposition='inside',
                textfont=dict(size=18, color='white')
            )
        )
        
        fig.add_trace(
            go.Bar(
                name='Tie',
                x=variance_labels,
                y=tie_pct,
                marker_color=colors[1],
                hovertemplate='<b>%{x}</b><br>' +
                            'Tie: %{y:.1f}%<br>' +
                            '<extra></extra>',
                visible=True,
                showlegend=True,  # Show legend only for first metric
                text=[f'{val:.1f}%' if val > 0 else '' for val in tie_pct],
                textposition='inside',
                textfont=dict(size=18, color='black')
            )
        )
        
        fig.add_trace(
            go.Bar(
                name='PVF Better',
                x=variance_labels,
                y=new_better_pct,
                marker_color=colors[2],
                hovertemplate='<b>%{x}</b><br>' +
                            'New Better: %{y:.1f}%<br>' +
                            '<extra></extra>',
                visible=True,
                showlegend=True,  # Show legend only for first metric
                text=[f'{val:.1f}%' if val > 0 else '' for val in new_better_pct],
                textposition='inside',
                textfont=dict(size=18, color='white')
            )
        )
    
    # Create dropdown buttons
    dropdown_buttons = []
    for i, metric in enumerate(metrics):
        # Calculate visibility for this metric (3 traces per metric)
        visibility = [False] * (len(metrics) * 3)
        start_idx = i * 3
        visibility[start_idx:start_idx + 3] = [True, True, True]
        
        dropdown_buttons.append(
            dict(
                label=metric,
                method="update",
                args=[{"visible": visibility},
                      {"title": f"{dataset_title} - Method Comparison by σ - {format_metric_label(metric)}",
                       "showlegend": True}]
            )
        )
    
    # Update layout
    fig.update_layout(
        title=f"{dataset_title} - Method Comparison by σ - f1_score",
        xaxis_title="σ",
        yaxis_title="Percentage (%)",
        barmode='stack',
        height=500,
        width=1400,
        bargap=0.2,  # Add gap between bars
        bargroupgap=0.1,  # Add gap between bar groups
        updatemenus=[
            dict(
                buttons=dropdown_buttons,
                direction="down",
                showactive=True,
                x=0,
                xanchor="left",
                y=1.45,
                yanchor="top",
                bgcolor="lightgray",
                bordercolor="black",
                borderwidth=1
            )
        ],
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            font=dict(size=20)
        ),
        # Add tick font sizes to main layout
        xaxis=dict(tickfont=dict(size=20)),
        yaxis=dict(tickfont=dict(size=20))
    )
    
    # Update axes
    fig.update_xaxes(
        title_text="σ",
        type='category',  # Use categorical axis to treat variance as labels
        tickfont=dict(size=20, color='black'),
        title_font=dict(size=24)
    )
    
    fig.update_yaxes(
        title_text="Percentage (%)",
        range=[0, 100],
        tickfont=dict(size=20, color='black'),
        title_font=dict(size=24)
    )
    
    return fig

def create_alternative_visualization(df, dataset_name):
    """Create an alternative visualization with subplots for each metric"""
    
    # Get unique metrics for dropdown - only F1 score and IE metrics
    all_metrics = sorted(df['metric'].unique())
    metrics = [m for m in all_metrics if m == 'f1_score' or m.startswith('IE_')]
    
    # Format dataset name for title
    dataset_title = dataset_name.replace('_', ' ').title()
    
    # Create subplots - 6 metrics: f1_score + 5 IE metrics
    fig = make_subplots(
        rows=2, cols=3,
        subplot_titles=metrics,
        specs=[[{"secondary_y": False}, {"secondary_y": False}, {"secondary_y": False}],
               [{"secondary_y": False}, {"secondary_y": False}, {"secondary_y": False}]]
    )
    
    colors = {
        0: '#57B3FF',  # Blue for old method better
        1: "#C2C2C2",  # Teal for tie
        2: '#FF6060'   # Red for new method better
    }
    
    # Add traces for each metric
    for i, metric in enumerate(metrics):
        row = (i // 3) + 1
        col = (i % 3) + 1
        
        metric_data = df[df['metric'] == metric]
        variance_levels = sorted(metric_data['variance'].unique())
        
        # Format variance labels for display
        variance_labels = [format_variance_label(v) for v in variance_levels]
        
        old_better_pct = []
        tie_pct = []
        new_better_pct = []
        
        for variance in variance_levels:
            var_data = metric_data[metric_data['variance'] == variance]
            total = len(var_data)
            
            if total > 0:  # Ensure we have data
                old_count = len(var_data[var_data['comparison_result'] == 0])
                tie_count = len(var_data[var_data['comparison_result'] == 1])
                new_count = len(var_data[var_data['comparison_result'] == 2])
                
                old_better_pct.append((old_count / total) * 100)
                tie_pct.append((tie_count / total) * 100)
                new_better_pct.append((new_count / total) * 100)
            else:
                old_better_pct.append(0)
                tie_pct.append(0)
                new_better_pct.append(0)
        
        # Add traces for this subplot
        fig.add_trace(
            go.Bar(
                name='Old Better',
                x=variance_levels,
                y=old_better_pct,
                marker_color=colors[0],
                showlegend=(i == 0),
                hovertemplate='<b>%{x}</b><br>Old Better: %{y:.1f}%<extra></extra>',
                text=[f'{val:.1f}%' if val > 0 else '' for val in old_better_pct],
                textposition='inside',
                textfont=dict(size=18, color='white')
            ),
            row=row, col=col
        )
        
        fig.add_trace(
            go.Bar(
                name='Tie',
                x=variance_levels,
                y=tie_pct,
                marker_color=colors[1],
                showlegend=(i == 0),
                hovertemplate='<b>%{x}</b><br>Tie: %{y:.1f}%<extra></extra>',
                text=[f'{val:.1f}%' if val > 0 else '' for val in tie_pct],
                textposition='inside',
                textfont=dict(size=18, color='black')
            ),
            row=row, col=col
        )
        
        fig.add_trace(
            go.Bar(
                name='New Better',
                x=variance_levels,
                y=new_better_pct,
                marker_color=colors[2],
                showlegend=(i == 0),
                hovertemplate='<b>%{x}</b><br>New Better: %{y:.1f}%<extra></extra>',
                text=[f'{val:.1f}%' if val > 0 else '' for val in new_better_pct],
                textposition='inside',
                textfont=dict(size=18, color='white')
            ),
            row=row, col=col
        )
    
    # Update layout
    fig.update_layout(
        title=f"{dataset_title} - Method Comparison by σ and Metric",
        height=600,
        width=1600,
        barmode='stack',
        bargap=0.2,  # Add gap between bars
        bargroupgap=0.1,  # Add gap between bar groups
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1
        )
    )
    
    # Update all subplot axes
    for i in range(1, 3):
        for j in range(1, 4):
            fig.update_xaxes(
                type='category',  # Use categorical axis to treat variance as labels
                tickfont=dict(size=20, color='black'),
                title_font=dict(size=24),
                row=i, col=j
            )
            fig.update_yaxes(
                range=[0, 100],
                title_text="Percentage (%)" if j == 1 else "",
                tickfont=dict(size=20, color='black'),
                title_font=dict(size=24),
                row=i, col=j
            )
    
    return fig

def save_visualizations(fig_best, fig_line, dataset_name):
    """Save the visualizations as HTML files"""
    
    # Save best performance chart
    fig_best.write_html(f"{dataset_name}_method_comparison_best_performance.html")
    print(f"Best performance chart saved as: {dataset_name}_method_comparison_best_performance.html")
    
    # Save difference line chart
    fig_line.write_html(f"{dataset_name}_method_comparison_difference_line.html")
    print(f"Difference line chart saved as: {dataset_name}_method_comparison_difference_line.html")
    
    # Try to save as static images (optional)
    try:
        fig_best.write_image(f"{dataset_name}_method_comparison_best_performance.png", width=1000, height=600)
        fig_line.write_image(f"{dataset_name}_method_comparison_difference_line.png", width=1200, height=600)
        print(f"Static images saved with {dataset_name} prefix")
    except Exception as e:
        print("Note: Static images not saved (kaleido package not installed)")
        print("HTML files are fully functional and can be opened in any web browser")

def process_dataset(dataset_name):
    """Process a single dataset and create all visualizations"""
    print(f"\n{'='*80}")
    print(f"PROCESSING {dataset_name.upper().replace('_', ' ')}")
    print(f"{'='*80}\n")
    
    print(f"Loading comparison data for {dataset_name}...")
    df = load_data(dataset_name)
    
    print(f"Total comparisons loaded: {len(df)}")
    print("Creating visualizations...")
    
    # Create best performance chart
    fig_best = create_best_performance_chart(df, dataset_name)
    
    # Create difference line chart
    fig_line = create_difference_line_chart(df, dataset_name)
    
    # Save visualizations
    save_visualizations(fig_best, fig_line, dataset_name)
    
    print(f"\n{'='*80}")
    print(f"{dataset_name.upper().replace('_', ' ')} VISUALIZATION COMPLETE!")
    print(f"{'='*80}")
    print(f"Files generated for {dataset_name}:")
    print(f"1. {dataset_name}_method_comparison_best_performance.html - Best performance by metric")
    print(f"2. {dataset_name}_method_comparison_difference_line.html - Line chart showing performance differences")
    print(f"{'='*80}")

def main():
    """Main function"""
    
    # List of datasets to process
    datasets = ['breast_cancer', 'cervical_cancer']
    
    print("="*80)
    print("METHOD COMPARISON VISUALIZATION SCRIPT")
    print("="*80)
    print(f"Will process {len(datasets)} datasets: {', '.join(datasets)}")
    print("="*80)
    
    # Process each dataset
    for dataset in datasets:
        try:
            process_dataset(dataset)
        except FileNotFoundError:
            print(f"\n⚠️  Warning: Could not find comparison data file for {dataset}")
            print(f"    Expected file: {dataset}_method_comparison_by_piece_fold.csv")
            print(f"    Skipping this dataset...\n")
            continue
        except Exception as e:
            print(f"\n❌ Error processing {dataset}: {str(e)}")
            print(f"    Skipping this dataset...\n")
            continue
    
    print(f"\n{'='*80}")
    print("ALL DATASETS PROCESSED!")
    print(f"{'='*80}")
    print("Open the HTML files in a web browser to view the interactive visualizations.")
    print("\nGenerated files for each dataset:")
    print("  - {dataset}_method_comparison_best_performance.html")
    print("  - {dataset}_method_comparison_difference_line.html")

if __name__ == "__main__":
    main()
