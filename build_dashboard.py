"""
build_dashboard.py
Generates customer_churn_dashboard.html — a single self-contained interactive
Plotly dashboard from the 4 Tableau CSV exports.

Usage:
    python build_dashboard.py
"""

from pathlib import Path
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ── Load data ─────────────────────────────────────────────────────────────────

BASE = Path(__file__).parent

df_metrics  = pd.read_csv(BASE / "tableau_model_metrics.csv")
df_cm       = pd.read_csv(BASE / "tableau_confusion_matrix.csv")
df_fi       = pd.read_csv(BASE / "tableau_feature_importance.csv")
df_seg      = pd.read_csv(BASE / "tableau_churn_segments.csv")

# ── Palette & style ───────────────────────────────────────────────────────────

BRAND   = "#2563EB"        # primary blue
ACCENT  = "#10B981"        # emerald green
WARN    = "#F59E0B"        # amber
DANGER  = "#EF4444"        # red
MUTED   = "#6B7280"        # gray
BG      = "#F8FAFC"        # page background
CARD_BG = "#FFFFFF"

MODEL_COLORS = {
    "Random Forest":       BRAND,
    "Logistic Regression": ACCENT,
    "Gradient Boosting":   WARN,
}

RISK_COLORS = {
    "High Risk":   DANGER,
    "Medium Risk": WARN,
    "Low Risk":    ACCENT,
}

FONT_FAMILY = "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif"

BASE_LAYOUT = dict(
    font_family=FONT_FAMILY,
    paper_bgcolor=CARD_BG,
    plot_bgcolor=CARD_BG,
)

# ── Section 1 — Metric cards (accuracy, F1, ROC-AUC per model) ───────────────

def build_metric_cards():
    """
    3×3 grid of indicator cards: one row per model, one column per metric.
    Best model (Random Forest) row is highlighted.
    """
    best = df_metrics.loc[df_metrics["f1_score"].idxmax(), "model"]
    metrics_order = ["accuracy", "f1_score", "roc_auc"]
    labels        = ["Accuracy (%)", "F1 Score", "ROC-AUC"]

    fig = make_subplots(
        rows=3, cols=3,
        specs=[[{"type": "indicator"}] * 3] * 3,
        subplot_titles=[
            f"{m}  —  {lab}"
            for m in df_metrics["model"]
            for lab in labels
        ],
        vertical_spacing=0.12,
        horizontal_spacing=0.06,
    )

    for r_idx, row in df_metrics.iterrows():
        model_name = row["model"]
        color      = MODEL_COLORS[model_name]
        is_best    = model_name == best

        for c_idx, (metric, label) in enumerate(zip(metrics_order, labels)):
            value     = float(row[metric])
            fmt_value = f"{value:.2f}" if metric == "accuracy" else f"{value:.4f}"

            fig.add_trace(
                go.Indicator(
                    mode="number",
                    value=value,
                    number=dict(
                        valueformat=".2f" if metric == "accuracy" else ".4f",
                        font=dict(
                            size=36,
                            color=color,
                            family=FONT_FAMILY,
                        ),
                        suffix="%" if metric == "accuracy" else "",
                    ),
                    domain=dict(x=[0, 1], y=[0, 1]),
                ),
                row=r_idx + 1,
                col=c_idx + 1,
            )

    # Subtle border on best-model row via annotation band
    fig.add_shape(
        type="rect",
        xref="paper", yref="paper",
        x0=0.0, x1=1.0,
        y0=0.62, y1=1.0,
        fillcolor="rgba(37,99,235,0.06)",
        line=dict(color=BRAND, width=1.5, dash="dot"),
        layer="below",
    )

    fig.add_annotation(
        text="<b>Best Model</b>",
        xref="paper", yref="paper",
        x=1.0, y=1.02,
        showarrow=False,
        font=dict(size=11, color=BRAND),
        xanchor="right",
    )

    # Shared layout
    for ann in fig.layout.annotations:
        ann.font.update(size=11, color=MUTED, family=FONT_FAMILY)

    fig.update_layout(
        **BASE_LAYOUT,
        height=360,
        margin=dict(l=10, r=10, t=60, b=10),
        showlegend=False,
    )

    return fig


# ── Section 2 — Confusion matrix heatmap ─────────────────────────────────────

def build_confusion_matrix():
    order   = ["No Churn", "Churn"]
    pivot   = df_cm.pivot(index="actual_label", columns="predicted_label", values="count")
    pivot   = pivot.reindex(index=order, columns=order)
    z       = pivot.values
    labels  = [[str(v) for v in row] for row in z]

    # Annotate each cell with count + percentage of row total
    row_totals = z.sum(axis=1, keepdims=True)
    pct = z / row_totals * 100
    text = [
        [f"<b>{z[i][j]:,}</b><br>{pct[i][j]:.1f}%" for j in range(2)]
        for i in range(2)
    ]

    fig = go.Figure(go.Heatmap(
        z=z,
        x=[f"Predicted: {c}" for c in order],
        y=[f"Actual: {c}" for c in order],
        text=text,
        texttemplate="%{text}",
        colorscale=[
            [0.0,  "#EFF6FF"],
            [0.5,  "#93C5FD"],
            [1.0,  "#1D4ED8"],
        ],
        showscale=True,
        colorbar=dict(
            title="Count",
            thickness=14,
            len=0.8,
        ),
        hoverongaps=False,
        hovertemplate=(
            "Actual: %{y}<br>"
            "Predicted: %{x}<br>"
            "Count: %{z:,}<extra></extra>"
        ),
    ))

    fig.update_layout(
        **BASE_LAYOUT,
        title=dict(
            text="Confusion Matrix — Random Forest (Best Model)",
            font=dict(size=14, color="#1E293B"),
            x=0.5, xanchor="center",
        ),
        height=340,
        xaxis=dict(side="bottom"),
        yaxis=dict(autorange="reversed"),
    )

    return fig


# ── Section 3 — Feature importance horizontal bar ────────────────────────────

def build_feature_importance():
    top10 = df_fi[df_fi["rank"] <= 10].sort_values("importance")
    colors = [
        BRAND if i == len(top10) - 1   # #1 feature gets brand color
        else f"rgba(37,99,235,{0.35 + 0.065 * i})"
        for i in range(len(top10))
    ]

    fig = go.Figure(go.Bar(
        x=top10["importance"],
        y=top10["feature"].str.replace("_", " ").str.title(),
        orientation="h",
        marker=dict(
            color=colors,
            line=dict(width=0),
        ),
        text=top10["importance"].apply(lambda v: f"{v:.4f}"),
        textposition="outside",
        hovertemplate=(
            "<b>%{y}</b><br>"
            "Importance: %{x:.4f}<extra></extra>"
        ),
        cliponaxis=False,
    ))

    fig.update_layout(
        **BASE_LAYOUT,
        title=dict(
            text="Top 10 Feature Importances — Random Forest",
            font=dict(size=14, color="#1E293B"),
            x=0.5, xanchor="center",
        ),
        height=380,
        xaxis=dict(
            title="Importance Score",
            showgrid=True,
            gridcolor="#F1F5F9",
            zeroline=False,
        ),
        yaxis=dict(
            tickfont=dict(size=12),
            showgrid=False,
        ),
        margin=dict(l=20, r=80, t=50, b=40),
    )

    return fig


# ── Section 4a — Churn distribution pie ──────────────────────────────────────

def build_churn_pie():
    counts = df_seg["churn_label"].value_counts().reset_index()
    counts.columns = ["label", "count"]
    order  = ["No Churn", "Churned"]
    counts = counts.set_index("label").reindex(order).reset_index()

    fig = go.Figure(go.Pie(
        labels=counts["label"],
        values=counts["count"],
        hole=0.52,
        marker=dict(
            colors=[ACCENT, DANGER],
            line=dict(color=CARD_BG, width=3),
        ),
        textinfo="label+percent",
        textfont=dict(size=13, family=FONT_FAMILY),
        hovertemplate="<b>%{label}</b><br>Count: %{value:,}<br>%{percent}<extra></extra>",
        pull=[0, 0.06],
    ))

    total = counts["count"].sum()
    churn_n = counts.loc[counts["label"] == "Churned", "count"].iloc[0]
    fig.add_annotation(
        text=f"<b>{churn_n}</b><br><span style='font-size:11px'>Churned</span>",
        x=0.5, y=0.5,
        showarrow=False,
        font=dict(size=18, color=DANGER, family=FONT_FAMILY),
    )

    fig.update_layout(
        **BASE_LAYOUT,
        title=dict(
            text="Churn Distribution",
            font=dict(size=14, color="#1E293B"),
            x=0.5, xanchor="center",
        ),
        height=340,
        legend=dict(
            orientation="h",
            yanchor="bottom", y=-0.08,
            xanchor="center", x=0.5,
        ),
        margin=dict(l=10, r=10, t=50, b=30),
    )

    return fig


# ── Section 4b — Risk segments bar ───────────────────────────────────────────

def build_risk_segments():
    order  = ["High Risk", "Medium Risk", "Low Risk"]
    counts = df_seg["risk_segment"].value_counts().reindex(order).reset_index()
    counts.columns = ["segment", "count"]

    fig = go.Figure(go.Bar(
        x=counts["segment"],
        y=counts["count"],
        marker=dict(
            color=[RISK_COLORS[s] for s in counts["segment"]],
            line=dict(width=0),
        ),
        text=counts["count"],
        textposition="outside",
        hovertemplate="<b>%{x}</b><br>Customers: %{y:,}<extra></extra>",
        cliponaxis=False,
    ))

    fig.update_layout(
        **BASE_LAYOUT,
        title=dict(
            text="Customer Risk Segments",
            font=dict(size=14, color="#1E293B"),
            x=0.5, xanchor="center",
        ),
        height=340,
        xaxis=dict(showgrid=False),
        yaxis=dict(
            title="Customer Count",
            showgrid=True,
            gridcolor="#F1F5F9",
            zeroline=False,
        ),
        margin=dict(l=20, r=20, t=50, b=40),
    )

    return fig


# ── Section 5 — Scatter: engagement vs churn probability ─────────────────────

def build_scatter():
    color_map = {"No Churn": ACCENT, "Churned": DANGER}

    traces = []
    for label, grp in df_seg.groupby("churn_label"):
        traces.append(go.Scatter(
            x=grp["engagement_score"],
            y=grp["churn_probability"],
            mode="markers",
            name=label,
            marker=dict(
                color=color_map[label],
                size=6,
                opacity=0.55,
                line=dict(width=0),
            ),
            hovertemplate=(
                f"<b>{label}</b><br>"
                "Engagement: %{x:.2f}<br>"
                "Churn Prob: %{y:.3f}<extra></extra>"
            ),
        ))

    # Add horizontal threshold line at 0.5
    fig = go.Figure(traces)
    fig.add_hline(
        y=0.5,
        line=dict(color=MUTED, dash="dash", width=1.2),
        annotation_text="Decision threshold (0.5)",
        annotation_position="top right",
        annotation_font=dict(size=10, color=MUTED),
    )

    fig.update_layout(
        **BASE_LAYOUT,
        title=dict(
            text="Engagement Score vs Churn Probability",
            font=dict(size=14, color="#1E293B"),
            x=0.5, xanchor="center",
        ),
        height=360,
        xaxis=dict(
            title="Engagement Score",
            showgrid=True,
            gridcolor="#F1F5F9",
            zeroline=False,
        ),
        yaxis=dict(
            title="Churn Probability",
            showgrid=True,
            gridcolor="#F1F5F9",
            zeroline=False,
            range=[-0.05, 1.05],
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom", y=-0.18,
            xanchor="center", x=0.5,
        ),
        margin=dict(l=20, r=20, t=50, b=60),
    )

    return fig


# ── HTML assembly ─────────────────────────────────────────────────────────────

def fig_to_div(fig, div_id):
    """Convert a figure to an HTML div string (no full page, no CDN script tag)."""
    return fig.to_html(
        full_html=False,
        include_plotlyjs=False,
        div_id=div_id,
        config={"displayModeBar": True, "responsive": True},
    )


def build_summary_stats():
    """Return a dict of KPIs shown in the hero banner."""
    best_row  = df_metrics.loc[df_metrics["f1_score"].idxmax()]
    total     = len(df_seg)
    churned   = int(df_seg["actual_churn"].sum())
    high_risk = int((df_seg["risk_segment"] == "High Risk").sum())
    return {
        "best_model":  best_row["model"],
        "accuracy":    f"{best_row['accuracy']:.2f}%",
        "f1_score":    f"{best_row['f1_score']:.4f}",
        "roc_auc":     f"{best_row['roc_auc']:.4f}",
        "total":       f"{total:,}",
        "churn_rate":  f"{churned/total*100:.1f}%",
        "high_risk":   f"{high_risk:,}",
    }


def build_html():
    """Assemble all figures into a single self-contained HTML file."""
    figs = {
        "metric-cards":    build_metric_cards(),
        "confusion-matrix":build_confusion_matrix(),
        "feature-importance": build_feature_importance(),
        "churn-pie":       build_churn_pie(),
        "risk-segments":   build_risk_segments(),
        "scatter":         build_scatter(),
    }

    # Get Plotly CDN script (single bundle, include once)
    plotly_js_url = "https://cdn.plot.ly/plotly-2.34.0.min.js"

    divs = {k: fig_to_div(v, k) for k, v in figs.items()}
    stats = build_summary_stats()

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1.0"/>
  <title>Customer Churn ML Dashboard</title>
  <script src="{plotly_js_url}"></script>
  <style>
    *, *::before, *::after {{ box-sizing: border-box; margin: 0; padding: 0; }}

    :root {{
      --brand:   #2563EB;
      --accent:  #10B981;
      --warn:    #F59E0B;
      --danger:  #EF4444;
      --muted:   #6B7280;
      --bg:      #F1F5F9;
      --card:    #FFFFFF;
      --border:  #E2E8F0;
      --text-hd: #0F172A;
      --text-bd: #334155;
      --radius:  12px;
      --shadow:  0 1px 3px rgba(0,0,0,.08), 0 4px 16px rgba(0,0,0,.06);
    }}

    body {{
      font-family: Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
      background: var(--bg);
      color: var(--text-bd);
      min-height: 100vh;
    }}

    /* ── Header ─────────────────────────────────────────────────── */
    .header {{
      background: linear-gradient(135deg, #1E40AF 0%, #2563EB 60%, #3B82F6 100%);
      color: #fff;
      padding: 32px 40px 28px;
    }}
    .header h1 {{
      font-size: 1.75rem;
      font-weight: 700;
      letter-spacing: -0.02em;
      margin-bottom: 4px;
    }}
    .header p {{
      font-size: 0.9rem;
      opacity: 0.8;
    }}

    /* ── Hero KPI strip ──────────────────────────────────────────── */
    .kpi-strip {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(140px, 1fr));
      gap: 16px;
      padding: 28px 40px;
      background: var(--card);
      border-bottom: 1px solid var(--border);
    }}
    .kpi {{
      text-align: center;
    }}
    .kpi-value {{
      font-size: 1.65rem;
      font-weight: 700;
      color: var(--brand);
      line-height: 1.1;
    }}
    .kpi-label {{
      font-size: 0.73rem;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      color: var(--muted);
      margin-top: 4px;
    }}
    .kpi-sep {{
      width: 1px;
      background: var(--border);
      align-self: stretch;
    }}
    .kpi-value.danger {{ color: var(--danger); }}
    .kpi-value.warn   {{ color: var(--warn);   }}
    .kpi-value.accent {{ color: var(--accent); }}

    /* ── Main layout ─────────────────────────────────────────────── */
    .main {{
      max-width: 1440px;
      margin: 0 auto;
      padding: 32px 40px 48px;
      display: flex;
      flex-direction: column;
      gap: 32px;
    }}

    /* ── Section wrapper ─────────────────────────────────────────── */
    .section-label {{
      display: flex;
      align-items: center;
      gap: 10px;
      margin-bottom: 16px;
    }}
    .section-label .pill {{
      background: var(--brand);
      color: #fff;
      font-size: 0.68rem;
      font-weight: 700;
      letter-spacing: 0.08em;
      text-transform: uppercase;
      padding: 3px 10px;
      border-radius: 999px;
    }}
    .section-label h2 {{
      font-size: 1.05rem;
      font-weight: 600;
      color: var(--text-hd);
    }}
    .section-label p {{
      font-size: 0.82rem;
      color: var(--muted);
      margin-left: auto;
    }}

    /* ── Card ────────────────────────────────────────────────────── */
    .card {{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      box-shadow: var(--shadow);
      overflow: hidden;
    }}

    /* ── Grid layouts ────────────────────────────────────────────── */
    .grid-2 {{
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 20px;
    }}
    .grid-3 {{
      display: grid;
      grid-template-columns: 1fr 1fr 1fr;
      gap: 20px;
    }}

    /* Section 1: metric card grid */
    .metric-grid {{
      display: grid;
      grid-template-columns: repeat(3, 1fr);
      gap: 1px;
      background: var(--border);
      border-radius: var(--radius);
      overflow: hidden;
    }}
    .metric-cell {{
      background: var(--card);
      padding: 20px 16px 16px;
      text-align: center;
      position: relative;
    }}
    .metric-cell.best {{ background: #EFF6FF; }}
    .metric-cell .model-tag {{
      position: absolute;
      top: 8px; left: 12px;
      font-size: 0.68rem;
      font-weight: 600;
      color: var(--muted);
      letter-spacing: 0.04em;
    }}
    .metric-cell .best-badge {{
      position: absolute;
      top: 8px; right: 10px;
      background: var(--brand);
      color: #fff;
      font-size: 0.62rem;
      font-weight: 700;
      letter-spacing: 0.06em;
      padding: 2px 7px;
      border-radius: 999px;
    }}
    .metric-cell .metric-val {{
      font-size: 2rem;
      font-weight: 700;
      color: var(--brand);
      margin-top: 18px;
      line-height: 1;
    }}
    .metric-cell .metric-val.lr   {{ color: var(--accent); }}
    .metric-cell .metric-val.gb   {{ color: var(--warn);   }}
    .metric-cell .metric-label {{
      font-size: 0.75rem;
      color: var(--muted);
      margin-top: 6px;
      text-transform: uppercase;
      letter-spacing: 0.05em;
    }}
    /* Column headers above metric grid */
    .metric-header {{
      display: grid;
      grid-template-columns: repeat(3,1fr);
      margin-bottom: 1px;
    }}
    .metric-header span {{
      text-align: center;
      font-size: 0.75rem;
      font-weight: 600;
      color: var(--text-hd);
      padding: 8px 0;
      background: #F8FAFC;
      border: 1px solid var(--border);
    }}

    /* ── Chart padding ───────────────────────────────────────────── */
    .chart-wrap {{ padding: 4px 8px 4px; }}

    /* ── Footer ──────────────────────────────────────────────────── */
    footer {{
      text-align: center;
      padding: 20px;
      font-size: 0.78rem;
      color: var(--muted);
      border-top: 1px solid var(--border);
    }}

    @media (max-width: 900px) {{
      .grid-2, .grid-3 {{ grid-template-columns: 1fr; }}
      .kpi-strip       {{ padding: 20px; }}
      .main            {{ padding: 20px; }}
      .header          {{ padding: 20px; }}
    }}
  </style>
</head>
<body>

<!-- ── Header ──────────────────────────────────────────────────────────── -->
<header class="header">
  <h1>Customer Churn ML Dashboard</h1>
  <p>E-commerce churn prediction &nbsp;·&nbsp; Random Forest best model
     &nbsp;·&nbsp; 6,000 customers &nbsp;·&nbsp; 14 features</p>
</header>

<!-- ── KPI strip ────────────────────────────────────────────────────────── -->
<div class="kpi-strip">
  <div class="kpi">
    <div class="kpi-value">{stats['best_model']}</div>
    <div class="kpi-label">Best Model</div>
  </div>
  <div class="kpi-sep"></div>
  <div class="kpi">
    <div class="kpi-value accent">{stats['accuracy']}</div>
    <div class="kpi-label">Accuracy</div>
  </div>
  <div class="kpi-sep"></div>
  <div class="kpi">
    <div class="kpi-value">{stats['f1_score']}</div>
    <div class="kpi-label">F1 Score</div>
  </div>
  <div class="kpi-sep"></div>
  <div class="kpi">
    <div class="kpi-value">{stats['roc_auc']}</div>
    <div class="kpi-label">ROC-AUC</div>
  </div>
  <div class="kpi-sep"></div>
  <div class="kpi">
    <div class="kpi-value">{stats['total']}</div>
    <div class="kpi-label">Test Customers</div>
  </div>
  <div class="kpi-sep"></div>
  <div class="kpi">
    <div class="kpi-value danger">{stats['churn_rate']}</div>
    <div class="kpi-label">Churn Rate</div>
  </div>
  <div class="kpi-sep"></div>
  <div class="kpi">
    <div class="kpi-value warn">{stats['high_risk']}</div>
    <div class="kpi-label">High Risk Customers</div>
  </div>
</div>

<!-- ── Main ─────────────────────────────────────────────────────────────── -->
<main class="main">

  <!-- Section 1: Model Performance -->
  <section>
    <div class="section-label">
      <span class="pill">01</span>
      <h2>Model Performance</h2>
      <p>Accuracy · F1 Score · ROC-AUC across all three trained models</p>
    </div>

    <!-- Static metric cards (faster, no Plotly overhead) -->
    <div class="card" style="padding: 20px 24px 24px;">
      <div class="metric-header">
        <span>Accuracy (%)</span>
        <span>F1 Score</span>
        <span>ROC-AUC</span>
      </div>
      <div class="metric-grid">
"""

    # Build metric cells from data
    model_css = {
        "Logistic Regression": "lr",
        "Random Forest":       "",    # default = brand blue
        "Gradient Boosting":   "gb",
    }
    best_model = df_metrics.loc[df_metrics["f1_score"].idxmax(), "model"]

    for _, row in df_metrics.iterrows():
        m    = row["model"]
        css  = model_css[m]
        best = "best" if m == best_model else ""
        badge = '<span class="best-badge">BEST</span>' if m == best_model else ""
        for metric, fmt in [("accuracy", "{:.2f}"), ("f1_score", "{:.4f}"), ("roc_auc", "{:.4f}")]:
            val = float(row[metric])
            html += f"""
        <div class="metric-cell {best}">
          <span class="model-tag">{m}</span>
          {badge}
          <div class="metric-val {css}">{fmt.format(val)}</div>
          <div class="metric-label">{metric.replace('_',' ').title()}</div>
        </div>"""

    html += """
      </div>
    </div>

    <!-- Interactive indicator chart (detail view) -->
    <div class="card" style="margin-top: 16px;">
      <div class="chart-wrap">"""
    html += divs["metric-cards"]
    html += """
      </div>
    </div>
  </section>

  <!-- Section 2: Confusion Matrix -->
  <section>
    <div class="section-label">
      <span class="pill">02</span>
      <h2>Confusion Matrix</h2>
      <p>Predicted vs actual labels on the 1,200-customer test set</p>
    </div>
    <div class="grid-2">
      <div class="card">
        <div class="chart-wrap">"""
    html += divs["confusion-matrix"]
    html += """
        </div>
      </div>
      <div class="card" style="padding: 28px 32px; display:flex; flex-direction:column; justify-content:center; gap:20px;">
        <h3 style="font-size:.95rem; font-weight:600; color:#0F172A; margin-bottom:4px;">Reading the matrix</h3>"""

    # Generate confusion matrix interpretation from actual data
    cm_pivot = df_cm.pivot(index="actual_label", columns="predicted_label", values="count")
    tn = int(cm_pivot.loc["No Churn", "No Churn"])
    fp = int(cm_pivot.loc["No Churn", "Churn"])
    fn = int(cm_pivot.loc["Churn",    "No Churn"])
    tp = int(cm_pivot.loc["Churn",    "Churn"])
    precision = tp / (tp + fp) * 100 if (tp + fp) > 0 else 0
    recall    = tp / (tp + fn) * 100 if (tp + fn) > 0 else 0

    html += f"""
        <div style="display:grid; grid-template-columns:1fr 1fr; gap:16px;">
          <div style="background:#F0FDF4; border:1px solid #86EFAC; border-radius:8px; padding:16px; text-align:center;">
            <div style="font-size:1.8rem; font-weight:700; color:#15803D;">{tn:,}</div>
            <div style="font-size:.75rem; color:#166534; margin-top:4px; font-weight:600;">TRUE NEGATIVES</div>
            <div style="font-size:.72rem; color:#4B5563; margin-top:4px;">Correctly identified<br>loyal customers</div>
          </div>
          <div style="background:#FEF2F2; border:1px solid #FCA5A5; border-radius:8px; padding:16px; text-align:center;">
            <div style="font-size:1.8rem; font-weight:700; color:#B91C1C;">{fp:,}</div>
            <div style="font-size:.75rem; color:#991B1B; margin-top:4px; font-weight:600;">FALSE POSITIVES</div>
            <div style="font-size:.72rem; color:#4B5563; margin-top:4px;">Flagged as churn,<br>but stayed</div>
          </div>
          <div style="background:#FFFBEB; border:1px solid #FCD34D; border-radius:8px; padding:16px; text-align:center;">
            <div style="font-size:1.8rem; font-weight:700; color:#B45309;">{fn:,}</div>
            <div style="font-size:.75rem; color:#92400E; margin-top:4px; font-weight:600;">FALSE NEGATIVES</div>
            <div style="font-size:.72rem; color:#4B5563; margin-top:4px;">Missed churners —<br>highest business cost</div>
          </div>
          <div style="background:#EFF6FF; border:1px solid #93C5FD; border-radius:8px; padding:16px; text-align:center;">
            <div style="font-size:1.8rem; font-weight:700; color:#1D4ED8;">{tp:,}</div>
            <div style="font-size:.75rem; color:#1E40AF; margin-top:4px; font-weight:600;">TRUE POSITIVES</div>
            <div style="font-size:.72rem; color:#4B5563; margin-top:4px;">Correctly caught<br>churners</div>
          </div>
        </div>
        <div style="display:grid; grid-template-columns:1fr 1fr; gap:12px; margin-top:4px;">
          <div style="text-align:center;">
            <div style="font-size:1.3rem; font-weight:700; color:#2563EB;">{precision:.1f}%</div>
            <div style="font-size:.73rem; text-transform:uppercase; letter-spacing:.05em; color:#6B7280;">Precision</div>
          </div>
          <div style="text-align:center;">
            <div style="font-size:1.3rem; font-weight:700; color:#10B981;">{recall:.1f}%</div>
            <div style="font-size:.73rem; text-transform:uppercase; letter-spacing:.05em; color:#6B7280;">Recall</div>
          </div>
        </div>
      </div>
    </div>
  </section>

  <!-- Section 3: Feature Importance -->
  <section>
    <div class="section-label">
      <span class="pill">03</span>
      <h2>Feature Importance</h2>
      <p>Top 10 predictors of customer churn — Random Forest Gini importance</p>
    </div>
    <div class="card">
      <div class="chart-wrap">"""
    html += divs["feature-importance"]
    html += """
      </div>
    </div>
  </section>

  <!-- Section 4: Churn Distribution + Risk Segments -->
  <section>
    <div class="section-label">
      <span class="pill">04</span>
      <h2>Churn Distribution &amp; Risk Segments</h2>
      <p>Predicted churn split and customer risk tiers from test set</p>
    </div>
    <div class="grid-2">
      <div class="card">
        <div class="chart-wrap">"""
    html += divs["churn-pie"]
    html += """
        </div>
      </div>
      <div class="card">
        <div class="chart-wrap">"""
    html += divs["risk-segments"]
    html += """
        </div>
      </div>
    </div>
  </section>

  <!-- Section 5: Business Insights scatter -->
  <section>
    <div class="section-label">
      <span class="pill">05</span>
      <h2>Business Insights</h2>
      <p>Engagement score vs churn probability — each dot is one test customer</p>
    </div>
    <div class="card">
      <div class="chart-wrap">"""
    html += divs["scatter"]
    html += f"""
      </div>
    </div>
  </section>

</main>

<footer>
  Customer Churn ML Pipeline &nbsp;·&nbsp; Random Forest · {stats['accuracy']} accuracy
  · {stats['f1_score']} F1 · {stats['roc_auc']} ROC-AUC &nbsp;·&nbsp;
  Generated by <strong>Plotly {pd.__version__[0]}</strong>
</footer>

</body>
</html>"""

    return html


# ── Write output ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import plotly
    print("Building customer_churn_dashboard.html ...")
    html = build_html()
    out  = BASE / "customer_churn_dashboard.html"
    out.write_text(html, encoding="utf-8")
    size_kb = out.stat().st_size / 1024
    print(f"  Written: {out.name}  ({size_kb:,.0f} KB)")
    print()
    print("  Sections:")
    print("    01  Model Performance  — metric cards + indicator chart")
    print("    02  Confusion Matrix   — heatmap + cell breakdown panel")
    print("    03  Feature Importance — top-10 horizontal bar")
    print("    04  Churn Distribution — donut pie + risk segments bar")
    print("    05  Business Insights  — engagement vs churn scatter")
    print()
    print("  Open customer_churn_dashboard.html in any browser.")
