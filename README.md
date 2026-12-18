# Airline Passenger Satisfaction — End-to-End ML & React Web App

An end-to-end machine learning project predicting airline passenger satisfaction (`Satisfied` vs. `Neutral or Dissatisfied`) on 129,880 passenger records, paired with a FastAPI inference server and a local React (Vite) interactive web application.

## Project Structure

```text
airline-satisfaction-project/
├── data/
│   └── airline_passenger_satisfaction.csv   # Raw Kaggle dataset (129,880 rows x 24 cols)
├── notebooks/
│   └── ml_pipeline.py                       # Complete 11-step ML pipeline (# %% notebook cells)
├── eda_charts/                              # Saved EDA, model comparison, ROC & feature importance PNGs
├── models/                                  # Persisted best_model, scaler, encoders, feature_columns, metadata
├── backend/
│   ├── main.py                              # FastAPI server (GET /health, POST /predict)
│   └── requirements.txt                     # Backend runtime dependencies
├── frontend/
│   ├── package.json                         # React + Vite frontend
│   └── src/App.jsx                          # Interactive prediction form & results UI
├── requirements.txt                         # Full Python dependencies with pinned versions
└── README.md
```

## Setup & Installation

### 1. Python Environment (ML Pipeline & Backend)

From `airline-satisfaction-project/`:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

*(If running the pipeline directly, execute: `python notebooks/ml_pipeline.py`)*

### 2. Run the FastAPI Backend

From `airline-satisfaction-project/backend/`:

```powershell
uvicorn main:app --reload --port 8000
```

- Health check: `GET http://localhost:8000/health` → `{"status": "ok", "model": "XGBoost"}`
- Prediction endpoint: `POST http://localhost:8000/predict`

### 3. Run the React Frontend

From `airline-satisfaction-project/frontend/`:

```powershell
npm install && npm run dev
```

*(Note: If Windows PowerShell restricts `npm.ps1`, run `npm.cmd install && npm.cmd run dev` or use Command Prompt.)*

Open the Vite dev server URL shown in the terminal (default: `http://localhost:5173`).

---

## Model Comparison Results (80/20 Stratified Split, 25,976 Test Rows)

| Model | Train Accuracy | Test Accuracy | Train–Test Gap | Precision | Recall | F1-Score | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **XGBoost (Winner)** | **0.9726** | **0.9650** | **+0.0076** | **0.9738** | **0.9448** | **0.9591** | **0.9955** |
| Random Forest | 0.9715 | 0.9593 | +0.0122 | 0.9655 | 0.9400 | 0.9526 | 0.9934 |
| Decision Tree | 0.9549 | 0.9515 | +0.0035 | 0.9620 | 0.9249 | 0.9431 | 0.9890 |
| Logistic Regression | 0.8736 | 0.8773 | -0.0037 | 0.8717 | 0.8415 | 0.8563 | 0.9295 |

- **Winner:** **XGBoost** achieved the highest test accuracy (**96.50%**), F1-score (**0.9591**), and ROC-AUC (**0.9955**).
- **Generalization Check:** With regularized tree depths and leaf constraints, all models exhibit tiny train–test accuracy gaps (maximum gap `0.0122`), confirming no overfitting or underfitting.

---

## Top Satisfaction Drivers (Step 11)

| Rank | Feature | XGBoost Importance | Random Forest Importance |
| ---: | --- | ---: | ---: |
| 1 | Online Boarding | 0.2589 | 0.1777 |
| 2 | Class (Business) | 0.1649 | 0.0965 |
| 3 | In-flight Wifi Service | 0.1306 | 0.1598 |
| 4 | Type of Travel | 0.1097 | 0.0951 |
| 5 | Customer Type | 0.0616 | 0.0373 |
| 6 | In-flight Entertainment | 0.0536 | 0.0598 |

### Key Takeaways

Online boarding is the single strongest driver of passenger satisfaction across both XGBoost (`0.259`) and Random Forest (`0.178`), showing that a frictionless digital pre-flight experience heavily shapes overall sentiment. Cabin class (`Class_Business`) and trip purpose (`Type of Travel`) rank right behind it, reflecting substantially higher satisfaction among Business-class and business travelers compared to Economy or personal travelers. In-flight connectivity (`In-flight Wifi Service`) is the top on-board service factor, and notably includes `0` ("Not Applicable") cases that non-linear tree models separate cleanly from low `1–2` ratings. Passenger loyalty (`Customer Type`: returning vs. first-time) and cabin comfort amenities—especially `In-flight Entertainment`, `Seat Comfort`, and `Cleanliness`—provide strong secondary lift. Operational factors such as `Check-in Service` and `Ease of Online Booking` further reinforce satisfaction when digital touchpoints and airport handling work smoothly together.
