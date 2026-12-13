GROUP 18 DASHBOARD

Files:
- app.py: Plotly Dash application
- dashboard_data.csv: compact data with Time, Amount and Class only
- requirements.txt: Python dependencies

Run locally in VS Code terminal:
1. python -m venv .venv
2. .venv\Scripts\activate   (Windows PowerShell)
3. pip install -r requirements.txt
4. python app.py
5. Open http://127.0.0.1:8050

Render settings:
Build command: pip install -r requirements.txt
Start command: gunicorn app:server

Important: Time and Amount are standardized features. The dashboard labels them as standardized units; it does not treat them as clock time or currency. This is an exploratory dashboard, not a trained fraud prediction model.
