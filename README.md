# 💰 Dynamic Pricing & Demand Elasticity Engine

🚀 **Live App:** [Launch Streamlit Simulator](https://dynamic-pricing-elasticity-engine-c8rnsomic9fzudxyh3dyau.streamlit.app/)

## 📌 Business Problem
Pricing decisions made by guesswork either leave profit on the table or kill unit demand. This project builds a statistically rigorous **Log-Log Multiple Linear Regression** engine to quantify **Price Elasticity of Demand ($\beta_1$)** and dynamically compute the exact profit-maximizing price under changing marketing spend and unit costs (COGS).

## ⚙️ Key Features
* **Automated OLS Assumption Audit:** Diagnoses Multicollinearity (VIF), Linearity, Normality, and Homoscedasticity (Breusch-Pagan test) before trusting model coefficients.
* **Before vs. After Model Remediation:** Resolves severe multicollinearity (dropping correlated `competitor_price`) and non-linear/skewed demand via Log-Log transformation.
* **Interactive Profit Optimization Simulator:** Stakeholders adjust **Product Price**, **Daily Marketing Spend**, and **Unit Cost (COGS)** to see real-time demand, revenue, profit, and the optimal price point plotted in Plotly.

## 📊 Diagnostic Results (Before vs. After Fixing Assumptions)
| Diagnostic Check | Raw Linear Model | Fixed Log-Log Model |
| :--- | :--- | :--- |
| **Multicollinearity (VIF < 5)** | ~40.6 (FAIL) | ~1.0 (PASS) |
| **Linearity & Normality** | Violated (Curved & Skewed) | Resolved via Log-Log Transform |
| **Homoscedasticity (Breusch-Pagan)** | Violated | PASS ($p > 0.05$) |
| **Price Elasticity ($\beta_1$)** | Biased | **-1.40** (Elastic Demand) |

## 🛠️ Tech Stack
* **Language:** Python 3
* **Statistics & Modeling:** Statsmodels (OLS, VIF, Breusch-Pagan), Pandas, NumPy
* **Visualization & Deployment:** Plotly, Streamlit Community Cloud

## ▶️ Run Locally
```bash
git clone [https://github.com/YOUR_USERNAME/dynamic-pricing-elasticity-engine.git](https://github.com/YOUR_USERNAME/dynamic-pricing-elasticity-engine.git)
cd dynamic-pricing-elasticity-engine
pip install -r requirements.txt
streamlit run app.py
