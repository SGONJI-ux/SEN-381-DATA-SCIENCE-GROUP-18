# SEN-381-DATA-SCIENCE-GROUP-18
Group 18 – Detecting Fraudulent Card Transactions

1.Project Overview
This project focuses on exploring credit card transaction data to identify patterns associated with fraudulent transactions. It uses data analysis and visualization techniques to examine the differences between legitimate and fraudulent transactions.

2.Project Objectives
- Examine the distribution of legitimate and fraudulent transactions.
- Investigate differences in transaction amounts.
- Explore transaction patterns across elapsed-time intervals.
- Develop an interactive dashboard to present the findings.

3. Dataset
The project uses the Credit Card Fraud Detection dataset from Kaggle.

The cleaned dataset contains:
- 283,726 transactions
- 31 columns
- 283,253 legitimate transactions
- 473 fraudulent transactions
- No missing values or remaining duplicate records

4.Tools and Technologies
- Python
- Pandas
- NumPy
- Plotly
- Dash
- HTML/CSS
- GitHub
- Render

5.Project Methodology
1. Dataset acquisition.
2. Data inspection and cleaning.
3. Exploratory Data Analysis (EDA).
4. Data visualization.
5. Interactive dashboard development.

6.Key Findings
- Fraudulent transactions represent approximately 0.1667% of the cleaned dataset.
- The dataset has a significant class imbalance.
- Fraudulent and legitimate transactions show differences in transaction amount distributions.
- Fraud rates vary across elapsed-time intervals.

7.Dashboard
The project includes an interactive dashboard developed with Python Dash to visualize transaction distributions, transaction amounts, and elapsed-time patterns.

**Live Dashboard: https://sen-381-data-science-group-18-1.onrender.com/

8. Project Files
- `app.py` – Dashboard application source code.
- `dashboard_data.csv` – Cleaned dataset used by the dashboard.
- `assets/` – Dashboard styling files.
- `requirements.txt` – Python dependencies.
- `render.yaml` – Render deployment configuration.
- `SEN 381 group 18.pptx` – Project presentation.

9. Project Status
The current implementation focuses on data cleaning, exploratory data analysis, and dashboard visualization. Predictive model development and evaluation are not yet included in this version.

10.Group Information
**Course:** SEN 381 – Data Science  
**Group:** 18  
**Project Title:** Detecting Fraudulent Card Transactions
