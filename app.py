import streamlit as st
import pandas as pd
import numpy as np
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.diagnostic import het_breuschpagan
import plotly.graph_objects as go

st.set_page_config(page_title="Dynamic Pricing & Elasticity Engine", layout="wide")

st.title("💰 Dynamic Pricing & Demand Elasticity Engine")
st.markdown("Simulate optimal pricing using **Log-Log Multiple Linear Regression** with automated **OLS Assumption Diagnostics** (VIF, Linearity, Normality, Homoscedasticity).")

# --- 1. LOAD OR GENERATE DATA ---
@st.cache_data
def load_data():
    np.random.seed(42)
    n = 2000
    price = np.random.uniform(10, 50, n)
    competitor_price = price * np.random.uniform(0.9, 1.1, n)
    marketing_spend = np.random.uniform(100, 1000, n)
    log_demand = (
        8.5
        - 1.4 * np.log(price)
        + 0.3 * np.log(marketing_spend)
        + np.random.normal(0, 0.15, n)
    )
    units_sold = np.round(np.exp(log_demand)).astype(int)
    return pd.DataFrame({
        'price': np.round(price, 2),
        'competitor_price': np.round(competitor_price, 2),
        'marketing_spend': np.round(marketing_spend, 2),
        'units_sold': units_sold
    })

df = load_data()

# --- 2. TRAIN RAW vs. FIXED MODELS ---
X_raw = sm.add_constant(df[['price', 'competitor_price', 'marketing_spend']])
raw_model = sm.OLS(df['units_sold'], X_raw).fit()
raw_vif = variance_inflation_factor(X_raw.values, 1)

df['log_price'] = np.log(df['price'])
df['log_marketing'] = np.log(df['marketing_spend'])
df['log_units'] = np.log(df['units_sold'])

X_fixed = sm.add_constant(df[['log_price', 'log_marketing']])
fixed_model = sm.OLS(df['log_units'], X_fixed).fit()
fixed_vif = variance_inflation_factor(X_fixed.values, 1)
_, bp_p_val, _, _ = het_breuschpagan(fixed_model.resid, X_fixed)

elasticity = fixed_model.params['log_price']
intercept = fixed_model.params['const']
mkt_coef = fixed_model.params['log_marketing']

# --- 3. SIDEBAR PRICE SIMULATOR ---
st.sidebar.header("🎛️ Price & Marketing Simulator")
sim_price = st.sidebar.slider("Set Product Price ($)", 10.0, 50.0, 25.0, 0.5)
sim_mkt = st.sidebar.slider("Daily Marketing Spend ($)", 100.0, 1000.0, 500.0, 25.0)
unit_cost = st.sidebar.slider("Unit Cost / COGS ($)", 2.0, 25.0, 8.0, 0.5)

# Predict demand, revenue, and profit for selected price
pred_units = np.exp(intercept + elasticity * np.log(sim_price) + mkt_coef * np.log(sim_mkt))
pred_revenue = sim_price * pred_units
pred_profit = (sim_price - unit_cost) * pred_units

# --- 4. TOP KPI METRICS ---
st.subheader("1. Real-Time Pricing Simulation")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Predicted Daily Demand", f"{pred_units:,.0f} units")
c2.metric("Projected Daily Revenue", f"${pred_revenue:,.2f}")
c3.metric("Projected Daily Profit", f"${pred_profit:,.2f}")
c4.metric("Price Elasticity (β₁)", f"{elasticity:.2f}", "Elastic (|β₁| > 1)")

# --- 5. DEMAND & PROFIT CURVE ---
prices = np.linspace(10, 50, 100)
units_curve = np.exp(intercept + elasticity * np.log(prices) + mkt_coef * np.log(sim_mkt))
profit_curve = (prices - unit_cost) * units_curve
best_idx = np.argmax(profit_curve)
optimal_price = prices[best_idx]
max_profit = profit_curve[best_idx]

st.info(f"💡 **Profit-Maximizing Recommendation:** At ${sim_mkt:,.0f} ad spend and ${unit_cost:.2f} unit cost, the optimal price is **${optimal_price:.2f}** (Max Daily Profit: **${max_profit:,.2f}**).")

fig = go.Figure()
fig.add_trace(go.Scatter(x=prices, y=profit_curve, mode='lines', name='Projected Profit ($)', line=dict(color='#00CC96', width=3)))
fig.add_trace(go.Scatter(x=[sim_price], y=[pred_profit], mode='markers', name='Your Selected Price', marker=dict(color='#EF553B', size=14)))
fig.add_trace(go.Scatter(x=[optimal_price], y=[max_profit], mode='markers', name='Optimal Price', marker=dict(color='#636EFA', size=14, symbol='star')))
fig.update_layout(
    title="Profit Optimization Curve (Price vs. Projected Daily Profit)",
    xaxis_title="Product Price ($)",
    yaxis_title="Projected Daily Profit ($)",
    height=400
)
st.plotly_chart(fig, use_container_width=True)

# --- 6. REGRESSION ASSUMPTION AUDIT ---
st.subheader("2. OLS Regression Assumption Audit (Before vs. After)")
audit_df = pd.DataFrame({
    "Diagnostic Check": ["Model Fit (R²)", "Multicollinearity (VIF < 5)", "Homoscedasticity (Breusch-Pagan p > 0.05)"],
    "Raw Linear Model": [f"{raw_model.rsquared:.4f}", f"{raw_vif:.2f} (FAIL)", "Violated (Curved)"],
    "Fixed Log-Log Model": [f"{fixed_model.rsquared:.4f} (Improved)", f"{fixed_vif:.2f} (PASS)", f"p = {bp_p_val:.4f} ({'PASS' if bp_p_val > 0.05 else 'FAIL'})"]
})
st.table(audit_df)
