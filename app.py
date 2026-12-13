import os
from pathlib import Path

import pandas as pd
import plotly.express as px
from dash import Dash, dcc, html
from dash.dependencies import Input, Output

DATA_PATH = Path(__file__).resolve().with_name("dashboard_data.csv")
if not DATA_PATH.exists():
    raise FileNotFoundError(
        "dashboard_data.csv was not found. Keep it in the same folder as app.py."
    )

df = pd.read_csv(DATA_PATH)
required_columns = {"Time", "Amount", "Class"}
if not required_columns.issubset(df.columns):
    missing_columns = sorted(required_columns - set(df.columns))
    raise ValueError(f"Dataset is missing required columns: {missing_columns}")

for column in required_columns:
    df[column] = pd.to_numeric(df[column], errors="coerce")
df = df.dropna(subset=list(required_columns)).copy()
df = df.loc[pd.Series(pd.np.isfinite(df[list(required_columns)]).all(axis=1), index=df.index)] if False else df
if df.empty:
    raise ValueError("Dataset has no rows with valid Time, Amount, and Class values.")
if not df["Class"].isin([0, 1]).all():
    raise ValueError("Class values must be 0 (legitimate) or 1 (fraudulent).")

df["Class"] = df["Class"].astype(int)
df["Transaction type"] = df["Class"].map(
    {0: "Legitimate", 1: "Fraudulent"}
)

TOTAL = len(df)
FRAUD = int((df["Class"] == 1).sum())
LEGITIMATE = int((df["Class"] == 0).sum())
FRAUD_RATE = (FRAUD / TOTAL * 100) if TOTAL else 0

df["Time interval"] = pd.cut(df["Time"], bins=4, include_lowest=True)
time_summary = (
    df.groupby("Time interval", observed=True)
      .agg(transactions=("Class", "size"), fraud_cases=("Class", "sum"))
      .reset_index()
)
time_summary["fraud_rate"] = (
    time_summary["fraud_cases"] / time_summary["transactions"] * 100
)
time_summary["interval_label"] = [
    f"{interval.left:.6f} to {interval.right:.6f}"
    for interval in time_summary["Time interval"]
]

app = Dash(__name__)
app.title = "Group 18 | Card Fraud Analysis"
server = app.server

COLORS = {
    "background": "#0b1220",
    "panel": "#121d30",
    "text": "#edf4ff",
    "muted": "#9fb0c8",
    "blue": "#4ea1ff",
    "cyan": "#36d6c4",
    "red": "#ff6b78",
    "grid": "#26364d",
}

def card(label, value, note):
    return html.Div(
        [
            html.Div(label, className="kpi-label"),
            html.Div(value, className="kpi-value"),
            html.Div(note, className="kpi-note"),
        ],
        className="kpi-card",
    )

def chart_card(title, graph):
    return html.Div(
        [html.H3(title), dcc.Graph(figure=graph, config={"displayModeBar": False})],
        className="chart-card",
    )

app.layout = html.Div(
    className="page",
    children=[
        html.Div(
            [
                html.Div("SEN 381  |  DATA SCIENCE PROJECTS", className="eyebrow"),
                html.H1("Detecting Fraudulent Card Transactions"),
                html.P(
                    "Group 18 interactive exploratory data analysis dashboard",
                    className="subtitle",
                ),
                html.Div(
                    "EXPLORATORY ANALYSIS  •  CLEANED DATASET",
                    className="status-pill",
                ),
            ],
            className="hero",
        ),
        html.Div(
            [
                card("TOTAL TRANSACTIONS", f"{TOTAL:,}", "After duplicate removal"),
                card("FRAUDULENT", f"{FRAUD:,}", f"{FRAUD_RATE:.4f}% of all records"),
                card("LEGITIMATE", f"{LEGITIMATE:,}", f"{(100-FRAUD_RATE):.4f}% of all records"),
                card("FRAUD RATIO", f"1 : {round(TOTAL / FRAUD):,}" if FRAUD else "N/A",
                    "Approximately one fraud per this many transactions"),
            ],
            className="kpi-grid",
        ),
        html.Div(
            [
                html.Div(
                    [
                        html.Label("Amount chart class filter"),
                        dcc.Dropdown(
                            id="class-filter",
                            options=[
                                {"label": "All transactions", "value": "all"},
                                {"label": "Legitimate only", "value": "0"},
                                {"label": "Fraudulent only", "value": "1"},
                            ],
                            value="all",
                            clearable=False,
                            className="dropdown",
                        ),
                    ],
                    className="filter-box",
                ),
                html.P(
                    "Note: Time and Amount are standardized features in this exported CSV. "
                    "Their axes are shown in standardized units, not clock time or currency.",
                    className="notice",
                ),
            ],
            className="controls",
        ),
        html.Div(
            id="charts",
            className="chart-grid",
            children=[
                html.Div(
                    [
                        html.H3("Legitimate vs. fraudulent transactions"),
                        dcc.Graph(id="class-chart", config={"displayModeBar": False}),
                    ],
                    className="chart-card",
                ),
                html.Div(
                    [
                        html.H3("Transaction amount distribution"),
                        dcc.Graph(id="amount-chart", config={"displayModeBar": False}),
                    ],
                    className="chart-card",
                ),
                html.Div(
                    [
                        html.H3("Fraud cases across standardized time intervals"),
                        dcc.Graph(id="time-count-chart", config={"displayModeBar": False}),
                    ],
                    className="chart-card",
                ),
                html.Div(
                    [
                        html.H3("Fraud rate across standardized time intervals"),
                        dcc.Graph(id="time-rate-chart", config={"displayModeBar": False}),
                    ],
                    className="chart-card",
                ),
            ],
        ),
        html.Div(
            [
                html.H3("How to interpret this dashboard"),
                html.Ul(
                    [
                        html.Li("Class 0 represents legitimate transactions; Class 1 represents fraudulent transactions."),
                        html.Li("The dataset is highly imbalanced, so the fraud percentage is more informative than accuracy alone."),
                        html.Li("The Amount feature is standardized; do not interpret its values as monetary amounts."),
                        html.Li("The Time feature is standardized; intervals do not represent morning, afternoon, or night."),
                        html.Li("These are descriptive findings. No machine-learning model has been trained or evaluated in this dashboard."),
                    ]
                ),
            ],
            className="notes-card",
        ),
        html.Footer("GROUP 18  |  VERITAS UNIVERSITY, ABUJA  |  SEN 381", className="footer"),
    ],
)

def apply_theme(fig):
    fig.update_layout(
        paper_bgcolor=COLORS["panel"],
        plot_bgcolor=COLORS["panel"],
        font_color=COLORS["text"],
        margin=dict(l=35, r=25, t=25, b=45),
        legend=dict(orientation="h", y=-0.2),
    )
    fig.update_xaxes(gridcolor=COLORS["grid"], zerolinecolor=COLORS["grid"])
    fig.update_yaxes(gridcolor=COLORS["grid"], zerolinecolor=COLORS["grid"])
    return fig

@app.callback(
    Output("class-chart", "figure"),
    Output("amount-chart", "figure"),
    Output("time-count-chart", "figure"),
    Output("time-rate-chart", "figure"),
    Input("class-filter", "value"),
)
def update_charts(selected_class):
    filtered = df if selected_class == "all" else df[df["Class"] == int(selected_class)]

    class_counts = df["Transaction type"].value_counts().reindex(
        ["Legitimate", "Fraudulent"], fill_value=0
    )
    class_fig = px.pie(
        names=class_counts.index,
        values=class_counts.values,
        hole=0.62,
        color=class_counts.index,
        color_discrete_map={"Legitimate": COLORS["blue"], "Fraudulent": COLORS["red"]},
    )
    class_fig.update_traces(textinfo="percent+label")
    apply_theme(class_fig)

    # Display the filtered dataset in the amount histogram.
    amount_fig = px.histogram(
        filtered,
        x="Amount",
        nbins=50,
    )
    amount_fig.update_layout(
        xaxis_title="Standardized Transaction Amount",
        yaxis_title="Number of Transactions",
    )
    amount_fig.update_traces(marker_color=COLORS["blue"])
    apply_theme(amount_fig)


    count_fig = px.bar(
        time_summary,
        x="interval_label",
        y="fraud_cases",
        labels={"interval_label": "Standardized Time interval", "fraud_cases": "Fraud cases"},
    )
    count_fig.update_traces(marker_color=COLORS["cyan"])
    apply_theme(count_fig)

    rate_fig = px.bar(
        time_summary,
        x="interval_label",
        y="fraud_rate",
        labels={"interval_label": "Standardized Time interval", "fraud_rate": "Fraud rate (%)"},
    )
    rate_fig.update_traces(marker_color=COLORS["blue"], hovertemplate="%{x}<br>Fraud rate: %{y:.4f}%<extra></extra>")
    apply_theme(rate_fig)

    return class_fig, amount_fig, count_fig, rate_fig

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8050))
    app.run(host="0.0.0.0", port=port, debug=False)
