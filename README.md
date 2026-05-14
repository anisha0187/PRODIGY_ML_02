# 🛒 Customer Segmentation
> **AI-Powered Mall Customer Clustering · Prodigy InfoTech ML Internship — Task 2**

![Python](https://img.shields.io/badge/Python-3.12+-3776AB?style=flat-square&logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-3.0.3-000000?style=flat-square&logo=flask&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.4.2-F7931E?style=flat-square&logo=scikit-learn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-2.2.2-150458?style=flat-square&logo=pandas&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-22c55e?style=flat-square)
![Status](https://img.shields.io/badge/Status-Active-brightgreen?style=flat-square)

Cluster mall customers into **5 meaningful behavioral groups** using K-Means — served through a sleek, glassmorphic Flask web app. Upload a CSV, get instant segmentation results.

---

## Contents

| # | Section |
|---|---------|
| 1 | [Overview](#overview) |
| 2 | [Tech Stack](#tech-stack) |
| 3 | [Project Structure](#project-structure) |
| 4 | [Dataset](#dataset) |
| 5 | [ML Pipeline](#ml-pipeline) |
| 6 | [Evaluation Metrics](#evaluation-metrics) |
| 7 | [Flask App](#flask-app) |
| 8 | [Getting Started](#getting-started) |

---

## Overview

**Customer Segmentation** is a complete, end-to-end ML project that applies **K-Means Clustering** to group mall customers by income and spending behavior. A Flask web application sits on top of the trained model, letting users upload customer data and see predictions rendered in a live dashboard — no code required.

### End-to-End Flow

```
CSV Upload  ──►  Flask API  ──►  Preprocessing  ──►  K-Means Model  ──►  Segment Labels  ──►  Dashboard
```

**Step-by-step:**
1. User uploads a CSV containing customer income and spending data
2. The Flask backend applies the same `StandardScaler` used at training time
3. K-Means assigns each customer to one of **5 behavioral segments**
4. A results dashboard displays cluster statistics and individual assignments

---

## Tech Stack

| Technology | Version | Role |
|---|---|---|
| **Python** | 3.12+ | Core language |
| **Flask** | 3.0.3 | Web framework & REST API |
| **Scikit-learn** | 1.4.2 | K-Means clustering & StandardScaler |
| **Pandas** | 2.2.2 | Data loading & manipulation |
| **Joblib** | 1.4.2 | Model serialization (`.pkl`) |
| **Matplotlib / Seaborn** | Latest | EDA visualizations |
| **HTML5 / CSS3** | — | Glassmorphic frontend |
| **Jinja2** | — | Server-side templating |

---

## Project Structure

```
Task2 - Customer Segmentation/
│
├── 📂 app/                          # Flask Web Application
│   ├── app.py                       # Routes, model loading, prediction logic
│   ├── 📂 templates/
│   │   ├── index.html               # CSV upload form
│   │   └── results.html             # Segmentation results dashboard
│   ├── 📂 static/                   # CSS & frontend assets
│   ├── 📂 saved_models/             # Model copies used at runtime
│   └── 📂 uploads/                  # Temporary CSV upload storage
│
├── 📂 models/                       # ML Training Pipeline
│   ├── train_model.py               # Full training script
│   ├── 📂 saved_models/
│   │   ├── kmeans_model.pkl         # Serialized K-Means model
│   │   └── scaler.pkl               # Fitted StandardScaler
│   └── 📂 outputs/                  # Generated plots & reports
│       ├── elbow_method.png
│       ├── customer_clusters.png
│       ├── correlation_heatmap.png
│       ├── cluster_summary.csv
│       └── metrics_report.txt
│
├── 📂 data/
│   └── Mall_Customers.csv           # Raw dataset — 200 records
│
├── 📂 notebooks/                    # Jupyter notebooks for EDA
├── requirements.txt
└── README.md
```

---

## Dataset

Source: **[Mall Customers Dataset](https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python)** — a widely-used benchmark for unsupervised learning.

**Quick Stats**

| Property | Value |
|---|---|
| Records | 200 customers |
| Total Features | 5 columns |
| Learning Type | Unsupervised (no target label) |

**Feature Breakdown**

| Column | Dtype | Notes |
|---|---|---|
| `CustomerID` | `int64` | Unique ID — dropped before training |
| `Gender` | `object` | Encoded: `Male → 0`, `Female → 1` |
| `Age` | `int64` | Customer age in years |
| `Annual Income (k$)` | `int64` | Income in thousands of USD |
| `Spending Score (1-100)` | `int64` | Mall-assigned spending behavior score |

> **Training features used:** `Annual Income (k$)` and `Spending Score (1-100)` — these two produce the most visually distinct and meaningful cluster separation.

---

## ML Pipeline

### Step 1 — Data Preprocessing
- Removed duplicate entries and null values
- Dropped `CustomerID` (non-informative identifier)
- Encoded `Gender`: `Male → 0`, `Female → 1`

### Step 2 — Feature Scaling

```python
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
```

The fitted scaler is saved to `saved_models/scaler.pkl` to guarantee consistent scaling at inference time.

### Step 3 — Finding the Optimal k (Elbow Method)

```python
wcss = []
for i in range(1, 11):
    kmeans = KMeans(n_clusters=i, random_state=42, n_init=10)
    kmeans.fit(X_scaled)
    wcss.append(kmeans.inertia_)
```

The WCSS elbow curve clearly bends at **k = 5**, confirming five as the ideal cluster count.

### Step 4 — Model Training

```python
model = KMeans(n_clusters=5, random_state=42, n_init=10)
clusters = model.fit_predict(X_scaled)
```

### Step 5 — Identified Customer Segments

| Cluster | Segment Name | Behavioral Profile |
|---|---|---|
| 0 | **Standard Customers** | Average income · Average spending |
| 1 | **Premium Customers** | High income · High spending |
| 2 | **Impulsive Spenders** | Low income · High spending |
| 3 | **Conservative High Earners** | High income · Low spending |
| 4 | **Budget Customers** | Low income · Low spending |

---

## Evaluation Metrics

Three standard unsupervised clustering metrics were used to assess model quality:

| Metric | Score | What It Means |
|---|---|---|
| **Silhouette Score** | `0.5547` | Well-separated clusters *(higher = better, max 1.0)* |
| **Davies-Bouldin Score** | `0.5722` | Compact, tight clusters *(lower = better, min 0.0)* |
| **Calinski-Harabasz Score** | `248.65` | Dense, well-defined structure *(higher = better)* |

> A Silhouette Score of **0.55** validates that the 5-cluster solution yields meaningfully distinct, non-overlapping customer segments.

---

## Flask App

### Routes

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Renders the CSV upload form |
| `POST` | `/predict` | Processes data, runs predictions, returns dashboard |

### Prediction Logic (`POST /predict`)

1. Validates that the uploaded file is a valid `.csv`
2. Checks for required columns: `Annual Income (k$)`, `Spending Score (1-100)`
3. Applies the pre-fitted `StandardScaler`
4. Runs `kmeans_model.predict()` on the scaled data
5. Maps numeric cluster IDs → human-readable segment labels
6. Passes results and statistics to `results.html` for rendering

### Expected CSV Format

```csv
Annual Income (k$),Spending Score (1-100)
60,45
80,90
30,15
```

---

## Getting Started

### Prerequisites
- Python **3.10+**
- `pip`

### 1. Clone & Install

```bash
# Clone the repository
git clone https://github.com/Sathwik656/PRODIGY_ML_02.git
cd PRODIGY_ML_02

# Create and activate a virtual environment
python -m venv venv
.\venv\Scripts\activate        # Windows
source venv/bin/activate       # macOS / Linux

# Install all dependencies
pip install -r requirements.txt
```

### 2. Train the Model *(skip if `.pkl` files already exist)*

```bash
cd models
python train_model.py
cd ..
```

This produces `kmeans_model.pkl`, `scaler.pkl`, all EDA plots, and the metrics report inside `models/outputs/`.

### 3. Launch the App

```bash
cd app
python app.py
```

The browser opens automatically at **`http://127.0.0.1:5000/`** 🚀

### 4. Make a Prediction

1. Prepare a CSV with columns `Annual Income (k$)` and `Spending Score (1-100)`
2. Upload it on the homepage
3. Explore the segmentation dashboard — cluster labels, statistics, and individual assignments

---

<div align="center">

[![GitHub](https://img.shields.io/badge/GitHub-Follow-black?style=flat-square&logo=github)](https://github.com/anisha1087)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-0A66C2?style=flat-square&logo=linkedin)](https://linkedin.com/in/anisha1087)

*Found this useful? Drop a ⭐ on GitHub — it goes a long way!*

</div>
