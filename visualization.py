import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from dash import Dash, dcc, html, Input, Output

dataframes = []
percentages = []
for i in range(1, 33):
    df = pd.read_csv(f'evaluation/results{i}.csv')
    df['set'] = i
    dataframes.append(df)
    
    positive_count = (df['distinction'] > 0).sum()
    total_count = len(df)
    percentage = (positive_count / total_count) * 100
    percentages.append(percentage)

combined_df = pd.concat(dataframes, ignore_index=True)

app = Dash(__name__)

app.layout = html.Div([
    html.H1("Feature Selection Method Comparison", style={'textAlign': 'center'}),
    html.H3("Select the set # of hyperparameter you want to see", style={'textAlign': 'center'}),
    html.Div([
        dcc.Slider(
            id='hyperparameter-set',
            min=1,
            max=32,
            step=1,
            value=1,
            marks={i: str(i) for i in range(1, 33, 5)},
            tooltip={"placement": "bottom", "always_visible": True},
        )
    ], style={'width': '50%', 'margin': 'auto'}),
    html.Div([
        dcc.Graph(id='comparison-plot'),
        dcc.Graph(id='percentage-plot')
    ], style={'width': '80%', 'margin': 'auto'})
], style={'display': 'flex', 'flexDirection': 'column', 'alignItems': 'center'})

@app.callback(
    [Output('comparison-plot', 'figure'),
     Output('percentage-plot', 'figure')],
    Input('hyperparameter-set', 'value')
)
def update_graphs(selected_set):
    df = combined_df[combined_df['set'] == selected_set]
    df['x_axis'] = "(" + round(df['center_2'], 2).astype(str) + ', ' + df['noise_add_std'].astype(str) + ")"
    
    fig1 = go.Figure()

    fig1.add_trace(go.Scatter(
        x=df['x_axis'], y=df['x1x2_count'],
        mode='lines+markers', name='New Method', line=dict(color='red')
    ))

    fig1.add_trace(go.Scatter(
        x=df['x_axis'], y=df['x1x2_without_noise_count'],
        mode='lines+markers', name='Old Method', line=dict(color='blue')
    ))

    fig1.add_trace(go.Bar(
        x=df['x_axis'], y=df['distinction'],
        name='Distinction',
        marker_color=['red' if d >= 0 else 'blue' for d in df['distinction']],
        opacity=0.8
    ))

    fig1.update_layout(
        title="Comparison of Methods",
        xaxis_title="(center_2, noise_add_std)",
        yaxis_title="X1 - X2 Combination Count",
        barmode='overlay',
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )

    colors = ['red' if i+1 == selected_set else 'rgba(255, 0, 0, 0.1)' for i in range(32)]
    
    fig2 = go.Figure(go.Bar(
        x=list(range(1, 33)),
        y=percentages,
        marker_color=colors
    ))

    fig2.update_layout(
        title="Percentage of Positive Distinctions",
        xaxis_title="Hyperparamter Set #",
        yaxis_title="Percentage",
        yaxis=dict(range=[0, 100])
    )

    fig2.add_shape(
        type="line",
        x0=0.5,
        y0=50,
        x1=32.5,
        y1=50,
        line=dict(color="white", width=2, dash="dash"),
    )

    fig2.add_annotation(
        x=selected_set,
        y=percentages[selected_set-1],
        text=f"{percentages[selected_set-1]:.2f}%",
        
        showarrow=True,
        arrowhead=2,
        arrowsize=1,
        arrowwidth=2,
        arrowcolor="black",
        ax=0,
        ay=-40,
        borderpad=4,
        bgcolor="black",
        opacity=1,
        font=dict(
            family="Arial",
            size=12,
            color="white"
        )
    )

    return fig1, fig2

if __name__ == '__main__':
    app.run_server(debug=True)