import os
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from dash import Dash, dcc, html
from dash.dependencies import Input, Output

DATA_PATH = Path(__file__).resolve().with_name("dashboard_data.csv")
if not DATA_PATH.exists():
    raise FileNotFoundError("dashboard_data.csv must be in the same folder as app.py.")

df = pd.read_csv(DATA_PATH)
required_columns = {"Time", "Amount", "Class"}

if not required_columns.issubset(df.columns):
    raise ValueError(f"Missing columns: {required_columns - set(df.columns)}")

df[list(required_columns)] = df[list(required_columns)].apply(
    pd.to_numeric, errors="coerce"
)
df = df.replace([np.inf, -np.inf], np.nan).dropna(
    subset=list(required_columns)
).copy()

if df.empty:
    raise ValueError("No valid transaction records found.")

if not df["Class"].isin([0, 1]).all():
    raise ValueError("Class values must be 0 or 1.")

df["Class"] = df["Class"].astype(int)
df["Transaction type"] = df["Class"].map(
    {0: "Legitimate", 1: "Fraudulent"}
)


TOTAL = len(df)
FRAUD = int((df["Class"] == 1).sum())
LEGITIMATE = int((df["Class"] == 0).sum())
FRAUD_RATE = FRAUD / TOTAL * 100

df["Time interval"] = pd.cut(df["Time"], bins=10, include_lowest=True)

time_summary = (
    df.groupby("Time interval", observed=True)
    .agg(
        transactions=("Class", "size"),
        fraud_cases=("Class", "sum")
    )
    .reset_index()
)

time_summary["fraud_rate"] = (
    time_summary["fraud_cases"] / time_summary["transactions"] * 100
)
time_summary["interval_label"] = time_summary["Time interval"].apply(
    lambda x: f"{x.left:.3f} to {x.right:.3f}"
)

app = Dash(__name__)
app.title = "Group 18 | Detecting Fraudulent Card Transactions"
server = app.server

def card(label, value, note):
    return html.Div([
        html.Div(label, className="kpi-label"),
        html.Div(value, className="kpi-value"),
        html.Div(note, className="kpi-note"),
    ], className="kpi-card")

def chart_card(title, chart_id):
    return html.Div([
        html.H3(title),
        dcc.Graph(id=chart_id, config={"displayModeBar": False}),
    ], className="chart-card")


app.layout = html.Div(className="page", children=[
    html.Div([
        html.Div("SEN 381  |  DATA SCIENCE PROJECTS", className="eyebrow"),
        html.H1("Detecting Fraudulent Card Transactions"),
        html.P(
            "Group 18 interactive exploratory data analysis dashboard",
            className="subtitle"
        ),
        html.Div(
            "EXPLORATORY ANALYSIS  •  CLEANED DATASET",
            className="status-pill"
        ),
    ], className="hero"),

    html.Div([
        card("TOTAL TRANSACTIONS", f"{TOTAL:,}", "After duplicate removal"),
        card("FRAUDULENT", f"{FRAUD:,}", f"{FRAUD_RATE:.4f}% of all records"),
        card("LEGITIMATE", f"{LEGITIMATE:,}", f"{100-FRAUD_RATE:.4f}% of all records"),
        card(
            "FRAUD RATIO",
            f"1 : {round(TOTAL / FRAUD):,}" if FRAUD else "N/A",
            "Approximately one fraud per this many transactions"
        ),
    ], className="kpi-grid"),

    html.Div([
        html.Div([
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
        ], className="filter-box"),

        html.P(
            "Note: Time and Amount are standardized features in this "
            "exported CSV. Their axes are shown in standardized units, "
            "not clock time or currency.",
            className="notice"
        ),
    ], className="controls"),

    html.Div(id="charts", className="chart-grid", children=[
        chart_card("Legitimate vs. fraudulent transactions", "class-chart"),
        chart_card("Distribution of Transaction Amounts", "amount-chart"),
        chart_card("Transaction Amounts by Class", "amount-box-chart"),
        chart_card("Fraudulent Transactions Over Time", "fraud-time-chart"),
        chart_card("All Transactions Over Time", "all-time-chart"),
        chart_card("Fraud Rate Across Time Intervals", "time-rate-chart"),
    ]),

    html.Div([
        html.H3("How to interpret this dashboard"),
        html.Ul([
            html.Li("Class 0 represents legitimate transactions; Class 1 represents fraudulent transactions."),
            html.Li("The dataset is highly imbalanced, so the fraud percentage is more informative than accuracy alone."),
            html.Li("The Amount feature is standardized; do not interpret its values as monetary amounts."),
            html.Li("The Time feature is standardized; intervals do not represent morning, afternoon, or night."),
            html.Li("These are descriptive findings. No machine-learning model has been trained or evaluated in this dashboard."),
        ]),
    ], className="notes-card"),

    html.Footer(
        "GROUP 18  |  VERITAS UNIVERSITY, ABUJA  |  SEN 381",
        className="footer"
    ),
])

def notebook_style_amount_figure(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    fig = go.Figure(go.Histogram(
        x=values, nbinsx=50, name="Transactions", opacity=0.7
    ))

    if len(values) > 1 and np.std(values) > 0:
        sample = values
        if len(sample) > 5000:
            sample = sample[np.linspace(0, len(sample)-1, 5000).astype(int)]

        bandwidth = 1.06 * np.std(sample) * len(sample) ** (-1/5)

        if bandwidth > 0:
            x = np.linspace(values.min(), values.max(), 300)
            differences = (x[:, None] - sample[None, :]) / bandwidth
            density = np.exp(-0.5 * differences**2).sum(axis=1)
            density /= len(sample) * bandwidth * np.sqrt(2 * np.pi)

            y = density * len(values) * (values.max() - values.min()) / 50

            fig.add_trace(go.Scatter(
                x=x, y=y, mode="lines", name="KDE"
            ))

    fig.update_layout(
        xaxis_title="Standardized Transaction Amount",
        yaxis_title="Number of Transactions",
        bargap=0.05
    )
    return fig

def build_amount_boxplot(data):
    fig = px.box(
        data,
        x="Transaction type",
        y="Amount",
        color="Transaction type",
        category_orders={"Transaction type": ["Legitimate", "Fraudulent"]},
        labels={
            "Transaction type": "Transaction Class",
            "Amount": "Standardized Transaction Amount"
        }
    )
    fig.update_layout(showlegend=False)
    return fig


def build_time_histogram(data, y_title):
    fig = px.histogram(
        data,
        x="Time",
        nbins=50,
        labels={"Time": "Standardized Time", "count": y_title}
    )
    fig.update_layout(
        xaxis_title="Standardized Time",
        yaxis_title=y_title
    )
    return fig

def build_fraud_rate_chart():
    fig = px.bar(
        time_summary,
        x="interval_label",
        y="fraud_rate",
        labels={
            "interval_label": "Standardized Time Interval",
            "fraud_rate": "Fraud Rate (%)"
        }
    )
    fig.update_traces(
        hovertemplate="%{x}<br>Fraud rate: %{y:.4f}%<extra></extra>"
    )
    fig.update_layout(xaxis_tickangle=-35)
    return fig

@app.callback(
    Output("class-chart", "figure"),
    Output("amount-chart", "figure"),
    Output("amount-box-chart", "figure"),
    Output("fraud-time-chart", "figure"),
    Output("all-time-chart", "figure"),
    Output("time-rate-chart", "figure"),
    Input("class-filter", "value")
)
def update_charts(selected_class):

    filtered = (
        df if selected_class == "all"
        else df[df["Class"] == int(selected_class)]
    )

    class_counts = df["Transaction type"].value_counts().reindex(
        ["Legitimate", "Fraudulent"], fill_value=0
    )

    class_fig = px.pie(
        names=class_counts.index,
        values=class_counts.values,
        hole=0.62,
        color=class_counts.index
    )
    class_fig.update_traces(textinfo="percent+label")

    amount_fig = notebook_style_amount_figure(filtered["Amount"])
    box_fig = build_amount_boxplot(filtered)
    fraud_time_fig = build_time_histogram(
        df[df["Class"] == 1],
        "Number of Fraudulent Transactions"
    )
    all_time_fig = build_time_histogram(
        df,
        "Number of Transactions"
    )
    rate_fig = build_fraud_rate_chart()

    return (
        class_fig,
        amount_fig,
        box_fig,
        fraud_time_fig,
        all_time_fig,
        rate_fig
    )

if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 8050)),
        debug=False
    )
