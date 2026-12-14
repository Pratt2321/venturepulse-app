import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from utils.model_loader import (
    load_cluster_data,
    load_data,
    load_model_bundle,
    load_model_metrics,
    predict_valuation,
)

# --- Page Config ---
st.set_page_config(
    page_title="VenturePulse | Global Startup Valuation Intelligence",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Custom Dark Aesthetic CSS ---
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    
    .main-header {
        background: linear-gradient(135deg, #0F172A 0%, #1E1B4B 50%, #0F172A 100%);
        padding: 24px 32px;
        border-radius: 14px;
        border: 1px solid rgba(255, 255, 255, 0.08);
        margin-bottom: 20px;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.4);
    }
    
    .badge-pill {
        display: inline-block;
        padding: 4px 12px;
        font-size: 11px;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.8px;
        border-radius: 20px;
        background: rgba(0, 242, 254, 0.15);
        color: #00F2FE;
        border: 1px solid rgba(0, 242, 254, 0.4);
        margin-bottom: 10px;
    }
    
    .hero-title {
        font-size: 2.2rem;
        font-weight: 800;
        background: linear-gradient(90deg, #FFFFFF, #CBD5E1);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0;
        padding-bottom: 6px;
    }
    
    .hero-subtitle {
        color: #94A3B8;
        font-size: 1.0rem;
        margin: 0;
    }

    .centicorn-spotlight {
        background: linear-gradient(90deg, rgba(30, 41, 59, 0.7) 0%, rgba(15, 23, 42, 0.9) 100%);
        border: 1px solid rgba(0, 242, 254, 0.25);
        border-radius: 10px;
        padding: 12px 18px;
        margin-bottom: 20px;
        display: flex;
        align-items: center;
        gap: 16px;
        flex-wrap: wrap;
    }

    .spotlight-badge {
        font-weight: 800;
        font-size: 0.8rem;
        text-transform: uppercase;
        letter-spacing: 0.6px;
        color: #00F2FE;
        background: rgba(0, 242, 254, 0.1);
        padding: 3px 10px;
        border-radius: 6px;
        border: 1px solid rgba(0, 242, 254, 0.3);
    }

    .spotlight-item {
        font-size: 0.88rem;
        color: #E2E8F0;
    }
    
    .stat-card {
        background: #1E293B;
        border: 1px solid rgba(255, 255, 255, 0.08);
        padding: 18px;
        border-radius: 12px;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.15);
        transition: transform 0.2s ease, border-color 0.2s ease;
    }
    
    .stat-card:hover {
        border-color: rgba(0, 242, 254, 0.5);
        transform: translateY(-2px);
    }
    
    .stat-label {
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.6px;
        color: #94A3B8;
        font-weight: 600;
        margin-bottom: 4px;
    }
    
    .stat-value {
        font-size: 1.6rem;
        font-weight: 800;
        color: #F8FAFC;
    }
    
    .stat-subtext {
        font-size: 0.75rem;
        color: #38BDF8;
        margin-top: 4px;
    }
    
    .comp-card {
        background: #0F172A;
        border: 1px solid #334155;
        border-radius: 10px;
        padding: 14px;
        margin-bottom: 12px;
    }
    
    .comp-title {
        font-size: 1.05rem;
        font-weight: 700;
        color: #38BDF8;
    }
    
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    
    .stTabs [data-baseweb="tab"] {
        padding: 10px 20px;
        border-radius: 8px;
        background-color: #1E293B;
        color: #94A3B8;
        font-weight: 600;
        border: 1px solid transparent;
    }
    
    .stTabs [aria-selected="true"] {
        background-color: #0284C7 !important;
        color: #FFFFFF !important;
        border: 1px solid #38BDF8 !important;
    }
</style>
""", unsafe_allow_html=True)

# --- Load Data, Metrics & Model Bundle ---
try:
    df = load_data()
    bundle = load_model_bundle()
    metrics = load_model_metrics()
    clusters_df = load_cluster_data()
except Exception as e:
    st.error(f"Error loading system files: {e}. Please ensure data/download_and_clean.py and models/train_model.py have executed.")
    st.stop()

# Attach hub_category to clusters_df cleanly when row-aligned with df
if "hub_category" not in clusters_df.columns:
    if len(clusters_df) == len(df) and (clusters_df["Company"].values == df["Company"].values).all():
        clusters_df["hub_category"] = df["hub_category"].values
    else:
        hub_lookup = df.drop_duplicates(subset=["Company", "clean_industry", "valuation_b"])[["Company", "clean_industry", "valuation_b", "hub_category"]]
        clusters_df = clusters_df.merge(hub_lookup, on=["Company", "clean_industry", "valuation_b"], how="left")
        clusters_df["hub_category"] = clusters_df["hub_category"].fillna("Undisclosed")

# --- Top Banner Header ---
st.markdown(f"""
<div class="main-header">
    <h1 class="hero-title">VenturePulse: Startup Valuation & Market Intelligence</h1>
    <p class="hero-subtitle">
        Empirical valuation benchmarking and startup archetype discovery across {len(df):,} global unicorns using log-scale ML regression and TF-IDF/PCA clustering.
    </p>
</div>
""", unsafe_allow_html=True)

# --- High Level KPIs (Dynamically computed from processed dataset) ---
k1, k2, k3, k4, k5 = st.columns(5)
total_market_cap = float(df["valuation_b"].sum())
median_val_b = float(df["valuation_b"].median())
top_two = df.sort_values("valuation_b", ascending=False).head(2)
top_names = " & ".join(top_two["Company"].tolist())
top_vals = " & ".join([f"${v:,.0f}B" for v in top_two["valuation_b"].tolist()])

bay_mask = df["hub_category"] == "SF Bay Area"
bay_count = int(bay_mask.sum())
bay_val_b = float(df.loc[bay_mask, "valuation_b"].sum())
bay_val_pct = (bay_val_b / total_market_cap * 100.0) if total_market_cap > 0 else 0.0
sf_city_count = int((df["city"] == "San Francisco").sum())
pa_city_count = int((df["city"] == "Palo Alto").sum())

sector_counts = df["clean_industry"].value_counts()
top_sector = str(sector_counts.index[0])
top_sector_count = int(sector_counts.iloc[0])
top_sector_pct = (top_sector_count / len(df) * 100.0) if len(df) > 0 else 0.0

with k1:
    st.markdown(f"""
    <div class="stat-card">
        <div class="stat-label">Total Ecosystem Value</div>
        <div class="stat-value">${total_market_cap/1000.0:.2f} Trillion</div>
        <div class="stat-subtext">Across {len(df):,} deduplicated unicorns</div>
    </div>
    """, unsafe_allow_html=True)
with k2:
    st.markdown(f"""
    <div class="stat-card">
        <div class="stat-label">Median Valuation</div>
        <div class="stat-value">${median_val_b:.2f} Billion</div>
        <div class="stat-subtext">Baseline entry to unicorn club</div>
    </div>
    """, unsafe_allow_html=True)
with k3:
    st.markdown(f"""
    <div class="stat-card">
        <div class="stat-label">Top Centicorns</div>
        <div class="stat-value">{top_names}</div>
        <div class="stat-subtext">{top_vals} Mega-Leaders</div>
    </div>
    """, unsafe_allow_html=True)
with k4:
    st.markdown(f"""
    <div class="stat-card">
        <div class="stat-label">Leading Tech Hub</div>
        <div class="stat-value">SF Bay Area</div>
        <div class="stat-subtext">{bay_count:,} unicorns · {bay_val_pct:.1f}% of total value</div>
    </div>
    """, unsafe_allow_html=True)
with k5:
    st.markdown(f"""
    <div class="stat-card">
        <div class="stat-label">Largest Sector</div>
        <div class="stat-value">{top_sector}</div>
        <div class="stat-subtext">{top_sector_count:,} unicorns ({top_sector_pct:.1f}% of cohort)</div>
    </div>
    """, unsafe_allow_html=True)

st.write("")

# --- Sidebar Controls ---
st.sidebar.image("https://img.icons8.com/fluency/96/unicorn.png", width=64)
st.sidebar.title("VenturePulse Filters")
st.sidebar.markdown(f"Exploring **{len(df):,}** deduplicated unicorns worldwide.")

selected_industry = st.sidebar.selectbox(
    "Filter by Industry Sector:",
    ["All Sectors"] + sorted(df["clean_industry"].unique().tolist())
)

selected_hub = st.sidebar.selectbox(
    "Filter by Tech Hub:",
    ["All Hubs"] + sorted(df["hub_category"].unique().tolist())
)

min_val = st.sidebar.slider(
    "Minimum Valuation ($B):",
    min_value=1.0,
    max_value=float(df["valuation_b"].max()),
    value=1.0,
    step=5.0
)

# Apply global filters for visualizations
filtered_df = df.copy()
if selected_industry != "All Sectors":
    filtered_df = filtered_df[filtered_df["clean_industry"] == selected_industry]
if selected_hub != "All Hubs":
    filtered_df = filtered_df[filtered_df["hub_category"] == selected_hub]
filtered_df = filtered_df[filtered_df["valuation_b"] >= min_val]

# --- Main Tabs ---
tab1, tab2, tab3 = st.tabs([
    "Global Unicorn Map",
    "The VC Valuation Simulator",
    "Model Diagnostics & Startup Archetypes"
])

# =====================================================================
# TAB 1: Global Map & Macro Landscape
# =====================================================================
with tab1:
    st.subheader("Global Headquarters of the World's Billion-Dollar Startups")
    st.markdown(f"Displaying **{len(filtered_df):,}** active unicorns worldwide. Bubble sizes are log-scaled to compress massive trillion-dollar outliers like Anthropic (\\$965B) and OpenAI (\\$840B) so early-stage unicorns remain clearly readable across every hub.")

    # High-contrast, colorblind-friendly color spectrum specified for dark-mode map
    # Fills: 68% alpha opacity for dense multi-layered cluster visibility
    # 1. Unified 6-Industry Categorical Palette (Map + "Total Valuation by Sector ($B)" chart)
    # Linked visual legend without neon glare
    INDUSTRY_DISPLAY_MAP = {
        "Consumer & Retail": "Consumer & Retail",
        "Healthcare & Life Sciences": "Hardware & Life Sciences",
        "Hardware & Life Sciences": "Hardware & Life Sciences",
        "Financial Services": "Financial Services",
        "Media & Entertainment": "Media & Entertainment",
        "Enterprise Tech": "Enterprise Tech & AI",
        "Enterprise Tech & AI": "Enterprise Tech & AI",
        "Industrials": "Other",
        "Other": "Other",
    }

    INDUSTRY_HEX_COLORS = {
        "Enterprise Tech & AI": "#00E676",      # Electric Emerald
        "Financial Services": "#00D1C4",        # Bright Cyan
        "Consumer & Retail": "#FF5A5F",          # Coral Pink
        "Media & Entertainment": "#AF7AC5",      # Vibrant Purple
        "Hardware & Life Sciences": "#FFB400",   # Gold/Amber
        "Other": "#64748B",                      # Muted Slate Grey
    }

    # Sort so smallest circles are rendered first and massive titans render on top
    map_data = filtered_df.sort_values(by="valuation_b", ascending=True).copy()
    map_data["Industry"] = map_data["clean_industry"].map(INDUSTRY_DISPLAY_MAP).fillna(map_data["clean_industry"])

    fig_map = px.scatter_geo(
        map_data,
        lat="latitude",
        lon="longitude",
        hover_name="Company",
        size="map_bubble_size",
        color="Industry",
        hover_data={
            "valuation_b": ":$.1fB",
            "Industry": True,
            "city": True,
            "country": True,
            "year_joined": True,
            "select_investors": True,
            "map_bubble_size": False,
            "latitude": False,
            "longitude": False
        },
        labels={
            "Industry": "Industry",
            "valuation_b": "Valuation",
            "city": "City",
            "country": "Country",
            "year_joined": "Year Joined",
            "select_investors": "Lead Investors"
        },
        category_orders={
            "Industry": [
                "Enterprise Tech & AI",
                "Financial Services",
                "Consumer & Retail",
                "Media & Entertainment",
                "Hardware & Life Sciences",
                "Other"
            ]
        },
        size_max=46,
        projection="natural earth",
        template="plotly_dark",
        color_discrete_map=INDUSTRY_HEX_COLORS
    )
    # 2. Map Marker Polish: ~0.80 opacity with thin white border
    fig_map.update_traces(
        marker=dict(
            opacity=0.80,
            line=dict(width=1, color="rgba(255,255,255,0.8)")
        )
    )
    fig_map.update_geos(
        showcoastlines=True, coastlinecolor="#334155",
        showland=True, landcolor="#0F172A",
        showocean=True, oceancolor="#090D16",
        showcountries=True, countrycolor="#1E293B"
    )
    # Reduce space between the map and industry key
    fig_map.update_layout(
        margin={"r": 0, "t": 10, "l": 0, "b": 0},
        height=500,
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.02,
            xanchor="center",
            x=0.5,
            title_text="Industry:",
            itemsizing="constant",
            font=dict(color="#E2E8F0", size=12)
        )
    )
    st.plotly_chart(fig_map, use_container_width=True)

    c_left, c_right = st.columns(2)
    with c_left:
        st.write("##### Total Valuation by Sector ($B)")
        st.caption("Consolidated market capitalization aggregated by sector.")
        sector_agg = filtered_df.groupby("clean_industry")["valuation_b"].sum().reset_index()
        sector_agg["Industry"] = sector_agg["clean_industry"].map(INDUSTRY_DISPLAY_MAP).fillna(sector_agg["clean_industry"])
        sector_agg = sector_agg.sort_values(by="valuation_b", ascending=True)
        fig_sec = px.bar(
            sector_agg,
            x="valuation_b",
            y="Industry",
            orientation="h",
            labels={"valuation_b": "Total Market Cap ($B)", "Industry": ""},
            template="plotly_dark",
            color="Industry",
            color_discrete_map=INDUSTRY_HEX_COLORS
        )
        # 3. Flip Sort Order: categoryorder="total ascending" on y-axis so Enterprise Tech & AI is at the top
        fig_sec.update_yaxes(categoryorder="total ascending")
        fig_sec.update_layout(height=380, margin=dict(l=0, r=0, t=10, b=0), showlegend=False)
        st.plotly_chart(fig_sec, use_container_width=True)

    with c_right:
        st.write("##### Top 10 Global Cities by Unicorn Count")
        st.caption(f"City-level counts: San Francisco ({sf_city_count:,}) and Palo Alto ({pa_city_count:,}) anchor the {bay_count:,} Bay Area unicorns.")
        city_counts = filtered_df["city"].value_counts().head(10).reset_index()
        city_counts.columns = ["City", "Count"]
        city_counts = city_counts.sort_values(by="Count", ascending=True).copy()
        
        # 4. Focal-highlight categorical scheme:
        # San Francisco & Palo Alto in Electric Sky Blue (#38BDF8), remaining 8 in Steel Slate (#475569)
        city_colors = [
            "#38BDF8" if c in ["San Francisco", "Palo Alto"] else "#475569"
            for c in city_counts["City"]
        ]
        fig_city = px.bar(
            city_counts,
            x="Count",
            y="City",
            orientation="h",
            labels={"Count": "Active Unicorns", "City": ""},
            template="plotly_dark"
        )
        fig_city.update_traces(marker_color=city_colors)
        fig_city.update_yaxes(categoryorder="total ascending")
        fig_city.update_layout(height=380, margin=dict(l=0, r=0, t=10, b=0), showlegend=False)
        st.plotly_chart(fig_city, use_container_width=True)

# =====================================================================
# TAB 2: The VC Valuation Simulator
# =====================================================================
with tab2:
    st.subheader("Interactive Valuation & Cap Table Simulator")
    st.markdown(f"""
    Select public startup metadata below to compute a **baseline cohort benchmark** using our trained **{bundle["model_name"]}** (5-Fold OOF CV $R^2$ = **{bundle["cv_r2"]*100:.1f}%**).
    """)

    sim_col1, sim_col2 = st.columns([1, 1.3], gap="large")

    with sim_col1:
        st.markdown("#### 1. Configure Startup Profile")
        
        sim_ind = st.selectbox(
            "Primary Industry Sector:",
            sorted(df["clean_industry"].unique().tolist()),
            index=sorted(df["clean_industry"].unique().tolist()).index("Enterprise Tech") if "Enterprise Tech" in df["clean_industry"].unique() else 0
        )

        sim_hub = st.selectbox(
            "Headquarters Hub Category:",
            sorted(df["hub_category"].unique().tolist()),
            index=sorted(df["hub_category"].unique().tolist()).index("SF Bay Area") if "SF Bay Area" in df["hub_category"].unique() else 0
        )

        sim_tenure = st.slider(
            "Company Operating Horizon / Maturity (Years):",
            min_value=0.5,
            max_value=15.0,
            value=3.0,
            step=0.5
        )

        sim_investors = st.slider("Institutional Investors Count:", min_value=0, max_value=15, value=4)

        st.markdown("##### Tier-1 VC Backing On Cap Table:")
        b_c1, b_c2 = st.columns(2)
        with b_c1:
            has_seq = st.checkbox("Sequoia Capital", value=True)
            has_a16 = st.checkbox("Andreessen Horowitz (a16z)", value=False)
            has_goog = st.checkbox("Google / GV / CapitalG", value=False)
            has_khos = st.checkbox("Khosla Ventures", value=True)
        with b_c2:
            has_thriv = st.checkbox("Thrive Capital", value=False)
            has_soft = st.checkbox("SoftBank Vision Fund", value=False)
            has_acc = st.checkbox("Accel", value=False)
            has_tig = st.checkbox("Tiger Global", value=False)

    with sim_col2:
        st.markdown("#### 2. Valuation Inference")

        pred_res = predict_valuation(
            tenure_years=sim_tenure,
            investors_count=sim_investors,
            industry=sim_ind,
            hub_category=sim_hub,
            has_sequoia=int(has_seq),
            has_a16z=int(has_a16),
            has_google=int(has_goog),
            has_khosla=int(has_khos),
            has_thrive=int(has_thriv),
            has_softbank=int(has_soft),
            has_accel=int(has_acc),
            has_tiger=int(has_tig)
        )

        pred_val_b = pred_res["pred_valuation_b"]
        ci_lower_b = pred_res["ci_lower_b"]
        ci_upper_b = pred_res["ci_upper_b"]
        std_log_err = pred_res["std_log_error"]

        st.markdown(f"""
        <div style="background: linear-gradient(135deg, #1E293B, #0F172A); padding: 22px; border-radius: 12px; border: 1px solid #38BDF8; box-shadow: 0 4px 20px rgba(56, 189, 248, 0.2);">
            <div style="color: #38BDF8; font-weight: 600; text-transform: uppercase; font-size: 0.85rem; letter-spacing: 0.5px;">Baseline Cohort Benchmark</div>
            <div style="font-size: 2.8rem; font-weight: 800; color: #FFFFFF; margin: 4px 0;">
                ${pred_val_b:.2f} Billion
            </div>
            <div style="color: #94A3B8; font-size: 0.9rem;">
                80% Out-of-Fold Interval: <strong style="color: #F8FAFC;">${ci_lower_b:.2f}B – ${ci_upper_b:.2f}B</strong>
            </div>
            <div style="color: #7DD3FC; font-size: 0.82rem; margin-top: 8px;">
                Model CV R²: <strong>{bundle["cv_r2"]*100:.1f}%</strong> ({bundle["model_name"]}) · True OOF Residual SD (log): <strong>{std_log_err:.4f}</strong>
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.warning(
            f"**Uncertainty Caution:** Public metadata (hub, sector, investors, tenure) explains only "
            f"**~{bundle['cv_r2']*100:.1f}%** of log-valuation variance across {len(df):,} unicorns. "
            f"The 80% interval (±1.28 × {std_log_err:.4f} log units) is intentionally wide because private revenue, ARR, and growth rates are unobserved."
        )

        # Dynamic Lead VC Narrative
        selected_vcs = []
        if has_seq: selected_vcs.append("Sequoia Capital")
        if has_a16: selected_vcs.append("a16z")
        if has_goog: selected_vcs.append("Google / GV")
        if has_khos: selected_vcs.append("Khosla Ventures")
        if has_thriv: selected_vcs.append("Thrive Capital")
        if has_soft: selected_vcs.append("SoftBank")
        if has_acc: selected_vcs.append("Accel")
        if has_tig: selected_vcs.append("Tiger Global")

        if len(selected_vcs) == 0:
            lead_vc_str = "independent institutional investors"
        elif len(selected_vcs) == 1:
            lead_vc_str = selected_vcs[0]
        elif len(selected_vcs) == 2:
            lead_vc_str = f"{selected_vcs[0]} and {selected_vcs[1]}"
        else:
            lead_vc_str = f"{selected_vcs[0]}, {selected_vcs[1]}, and peers"

        cohort_pct = int((df["valuation_b"] < pred_val_b).mean() * 100)

        # Dynamic nearest comp via normalized multi-factor distance (valuation + age + hub)
        comp_subset = df[df["clean_industry"] == sim_ind].copy()
        val_dist = np.abs(np.log(comp_subset["valuation_b"]) - np.log(max(pred_val_b, 0.01)))
        tenure_std = df["tenure_years"].std() or 1.0
        tenure_dist = np.abs(comp_subset["tenure_years"] - sim_tenure) / tenure_std
        hub_dist = (comp_subset["hub_category"] != sim_hub).astype(float) * 0.5
        comp_subset["distance"] = (val_dist * 2.0) + tenure_dist + hub_dist

        nearest_row = comp_subset.sort_values(by="distance").iloc[0]
        nearest_comp_name = nearest_row["Company"]
        nearest_comp_val = nearest_row["valuation_b"]

        # UI Story Card Container
        st.markdown(f"""
        <div style="background-color: #1E293B; border-left: 4px solid #38BDF8; padding: 18px 22px; border-radius: 8px; margin-top: 10px; box-shadow: 0 4px 15px rgba(0, 0, 0, 0.25);">
            <div style="font-size: 0.85rem; text-transform: uppercase; letter-spacing: 0.05em; color: #38BDF8; font-weight: 700; margin-bottom: 8px;">
                Nearest Rival & Cohort Trajectory
            </div>
            <div style="color: #F1F5F9; font-size: 1.05rem; line-height: 1.6;">
                At <strong>{sim_tenure:.1f} years old</strong> with backing from <strong>{lead_vc_str}</strong>, your <strong>{sim_ind}</strong> profile aligns near <strong>{nearest_comp_name}</strong> (${nearest_comp_val:.1f}B) on public cohort attributes, pacing ahead of <span style="color: #38BDF8; font-weight: 700;">{cohort_pct}%</span> of the {len(df):,}-unicorn cohort.
            </div>
        </div>
        """, unsafe_allow_html=True)


# =====================================================================
# TAB 3: Model Diagnostics & Startup Archetypes
# =====================================================================
with tab3:
    st.subheader("5-Fold Cross-Validation Model Comparison")
    st.markdown(f"""
    Out-of-fold cross-validation across **{len(df):,}** deduplicated unicorns, contrasting raw-dollar OLS against log-scale linear and tree-ensemble models (`target = log(1 + Valuation_$M)`).
    """)

    ols_cmp = metrics["ols_raw_vs_log"]
    model_rows = [
        {
            "Model": "OLS on Raw Valuation ($M)",
            "Target Scale": "Raw ($M)",
            "CV R² (Log)": "N/A (raw)",
            "CV R² (Dollar)": f"{ols_cmp['raw_ols']['dollar_r2']:.4f}",
            "RMSE ($M)": f"${ols_cmp['raw_ols']['dollar_rmse_m']:,.2f}M",
            "OOF Residual SD (Log)": "N/A",
            "Notes": f"{ols_cmp['raw_ols']['negative_predictions']} negative predictions",
        }
    ]
    for row in metrics["cv_comparison"]:
        is_best = row["model"] == metrics["best_model"]["model_name"]
        model_rows.append({
            "Model": f"{row['model']} (Selected)" if is_best else row["model"],
            "Target Scale": "log(1 + $M)",
            "CV R² (Log)": f"{row['cv_r2_log']:.4f}",
            "CV R² (Dollar)": f"{row['cv_r2_dollar']:.4f}",
            "RMSE ($M)": f"${row['cv_rmse_m']:,.2f}M",
            "OOF Residual SD (Log)": f"{row['std_log_error']:.4f}",
            "Notes": f"Log RMSE: {row['cv_rmse_log']:.4f}",
        })
    st.dataframe(pd.DataFrame(model_rows), use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("Ridge Feature Elasticity & Valuation Drivers")
    st.markdown(f"""
    Linear elasticity estimates from tuned **Ridge Regression** ($\alpha = {metrics['best_model']['best_ridge_alpha']:,.0f}$) showing percentage change in expected valuation per attribute, holding other variables constant.
    """)

    coef_df = bundle["coefficients"].copy()
    coef_df = coef_df[~coef_df["feature"].isin(["has_tier1_investor", "is_ai", "is_ai_frontier"])].copy()

    FEATURE_DISPLAY_MAP = {
        "has_sequoia": "Backer: Sequoia Capital",
        "has_google": "Backer: Google / GV",
        "has_softbank": "Backer: SoftBank",
        "has_a16z": "Backer: a16z",
        "has_accel": "Backer: Accel",
        "has_thrive": "Backer: Thrive Capital",
        "has_khosla": "Backer: Khosla Ventures",
        "has_tiger": "Backer: Tiger Global",
        "tenure_years": "Tenure (Years)",
        "investors_count": "Investor Count"
    }
    for k, v in FEATURE_DISPLAY_MAP.items():
        coef_df["feature"] = coef_df["feature"].replace(k, v)

    coef_df["Display Name"] = (
        coef_df["feature"]
        .str.replace("clean_industry_", "Sector: ")
        .str.replace("hub_category_", "Hub: ")
    )

    coef_df["pct_premium"] = (np.exp(coef_df["coefficient"]) - 1.0) * 100.0
    coef_df = coef_df.sort_values(by="pct_premium", ascending=True)

    min_pct = float(min(-10.0, np.floor(coef_df["pct_premium"].min() / 5.0) * 5.0))
    max_pct = float(max(20.0, np.ceil(coef_df["pct_premium"].max() / 5.0) * 5.0))
    tick_vals = list(range(int(min_pct), int(max_pct) + 1, 5))

    custom_gradient = [
        [0.0, "#F43F5E"],
        [0.35, "#64748B"],
        [0.65, "#10B981"],
        [0.85, "#06B6D4"],
        [1.0, "#38BDF8"]
    ]

    fig_coef = go.Figure(go.Bar(
        x=coef_df["pct_premium"],
        y=coef_df["Display Name"],
        orientation="h",
        marker=dict(
            color=coef_df["pct_premium"],
            colorscale=custom_gradient,
            cmin=min_pct,
            cmax=max_pct,
            showscale=False,
            line=dict(color="rgba(255, 255, 255, 0.2)", width=1)
        ),
        hovertemplate="<b>%{y}</b><br>Valuation Premium: %{x:+.1f}%<extra></extra>"
    ))

    fig_coef.add_vline(x=0, line_dash="dash", line_color="#94A3B8", line_width=1.5)

    fig_coef.update_layout(
        height=560,
        margin=dict(l=0, r=20, t=10, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        template="plotly_dark",
        xaxis=dict(
            title="Valuation Premium (% Change in Valuation, ceteris paribus)",
            tickvals=tick_vals,
            ticktext=[f"{v:+d}%" if v != 0 else "0%" for v in tick_vals],
            gridcolor="rgba(255, 255, 255, 0.08)"
        ),
        yaxis=dict(
            gridcolor="rgba(255, 255, 255, 0.05)"
        )
    )
    st.plotly_chart(fig_coef, use_container_width=True)

    st.divider()
    clust = metrics["clustering"]
    st.subheader(f"Startup Archetypes (TF-IDF + PCA + K-Means, K={clust['optimal_k']}, Silhouette = {clust['best_silhouette']:.4f})")
    st.markdown(f"""
    Unsupervised discovery over `{clust['tfidf_source']}` ({clust['tfidf_vocab_size']} TF-IDF tokens) reduced to 2D PCA (`{clust['pca_total_explained_variance']*100:.1f}%` variance explained) and clustered via K-Means.
    """)

    fig_pca = px.scatter(
        clusters_df,
        x="pca_1",
        y="pca_2",
        color="cluster_archetype",
        hover_name="Company",
        hover_data={
            "clean_industry": True,
            "valuation_b": ":$.2fB",
            "hub_category": True,
            "select_investors": True,
            "pca_1": False,
            "pca_2": False,
            "cluster_archetype": False,
        },
        labels={
            "pca_1": f"PCA Component 1 ({clust['pca_explained_variance_ratio'][0]*100:.1f}% var)",
            "pca_2": f"PCA Component 2 ({clust['pca_explained_variance_ratio'][1]*100:.1f}% var)",
            "clean_industry": "Industry",
            "valuation_b": "Valuation",
            "hub_category": "Hub",
            "select_investors": "Top Investors",
            "cluster_archetype": "Startup Archetype",
        },
        template="plotly_dark",
        color_discrete_sequence=px.colors.qualitative.Set2,
    )
    fig_pca.update_traces(marker=dict(size=7, opacity=0.78, line=dict(width=0.5, color="rgba(255,255,255,0.35)")))
    fig_pca.update_layout(
        height=480,
        margin=dict(l=0, r=10, t=10, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(title_text="Archetype", font=dict(size=11)),
        xaxis=dict(gridcolor="rgba(255, 255, 255, 0.08)"),
        yaxis=dict(gridcolor="rgba(255, 255, 255, 0.08)"),
    )
    st.plotly_chart(fig_pca, use_container_width=True)

    c_sum_col, c_cv_col = st.columns([1.3, 1.0], gap="large")
    with c_sum_col:
        st.write("##### Cluster Archetype Summary")
        cluster_tbl = pd.DataFrame(clust["cluster_summary"]).sort_values("cluster_id").rename(columns={
            "archetype_label": "Archetype",
            "count": "Unicorns",
            "median_valuation_b": "Median ($B)",
            "dominant_industry": "Top Industry",
            "top_investor": "Top Investor",
        })[["Archetype", "Unicorns", "Median ($B)", "Top Industry", "Top Investor"]]
        st.dataframe(cluster_tbl, use_container_width=True, hide_index=True)

    with c_cv_col:
        st.write("##### Leakage-Free Cluster CV Impact")
        cv_imp_tbl = pd.DataFrame(clust["cv_impact"]).rename(columns={
            "model": "Model",
            "cv_r2_without_clusters": "Base CV R²",
            "cv_r2_with_clusters": "+Cluster CV R²",
            "delta_cv_r2": "Delta R²",
        })
        st.dataframe(cv_imp_tbl, use_container_width=True, hide_index=True)
        st.info(
            "Adding TF-IDF/PCA/K-Means cluster features inside each CV fold slightly improved linear **Ridge** (+0.0019), "
            "while slightly hurting tree ensembles (Random Forest -0.0071, HistGradientBoosting -0.0246) that already partition sector and investor features directly."
        )

    with st.expander("Methodology & Academic Defense Notes (Click to expand)"):
        st.markdown(f"""
        1. **Power-Law Dynamics & Log-Scale Modeling:**
           Raw OLS on dollar valuations yields Dollar $R^2 = {ols_cmp['raw_ols']['dollar_r2']:.4f}$ and produces **{ols_cmp['raw_ols']['negative_predictions']} impossible negative predictions**. Modeling $\\log(1 + \\text{{Valuation}}_{{\\$M}})$ eliminates negative predictions and improves Log CV $R^2$ to **{metrics['best_model']['cv_r2_log']:.4f}** ({metrics['best_model']['model_name']}).
        2. **Data Hygiene & Unbiased Labeling:**
           Exact duplicate rows were removed (`1,447 -> {len(df):,}`), missing geographies/investors are explicitly labeled `"Undisclosed"`, and leaky company-name keyword matching was removed (this CB Insights export groups AI companies under `Enterprise Tech`).
        3. **Honest Prediction Uncertainty:**
           Public cap-table and hub metadata explains ~{metrics['best_model']['cv_r2_log']*100:.1f}% of log-valuation variance, yielding an out-of-fold residual standard deviation of **{metrics['best_model']['std_log_error']:.4f}** log units because private revenue and growth metrics are unobserved.
        """)
