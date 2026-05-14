<div align="center">

# Customer Segmentation · K-Means Clustering

**Prodigy InfoTech ML Internship — Task 02**

<br/>

[![Python](https://img.shields.io/badge/Python-3.12+-blue?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![Flask](https://img.shields.io/badge/Flask-3.0.3-white?style=for-the-badge&logo=flask&logoColor=black)](https://flask.palletsprojects.com)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.4.2-orange?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org)
[![Pandas](https://img.shields.io/badge/Pandas-2.2.2-130654?style=for-the-badge&logo=pandas&logoColor=white)](https://pandas.pydata.org)
[![MIT License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)](LICENSE)

<br/>

> Group 200 mall customers into **5 behavioral segments** using K-Means Clustering,  
> all wrapped in a glassmorphic Flask web app — upload a CSV, get results instantly.

</div>

<br/>

---

## 📌 What This Project Does

This is a complete, production-style machine learning project tackling **unsupervised customer segmentation**. It takes raw mall customer data (income + spending behavior), clusters it using **K-Means**, and surfaces the results through an interactive web dashboard — no data science expertise required from the end user.

**The full journey in one line:**

```
Raw CSV  →  Preprocessing  →  StandardScaler  →  K-Means (k=5)  →  Segment Labels  →  Web Dashboard
```

<br/>

---

## 🗂️ Repository Layout

```
Task2 - Customer Segmentation/
│
├── app/
│   ├── app.py                       ← Flask routes + prediction logic
│   ├── templates/
│   │   ├── index.html               ← Upload form
│   │   └── results.html             ← Results dashboard
│   ├── static/                      ← CSS & frontend assets
│   ├── saved_models/                ← Runtime model copies
│   └── uploads/                     ← Temporary uploaded CSVs
│
├── models/
│   ├── train_model.py               ← End-to-end training script
│   ├── saved_models/
│   │   ├── kmeans_model.pkl         ← Serialized K-Means
│   │   └── scaler.pkl               ← Fitted StandardScaler
│   └── outputs/
│       ├── elbow_method.png
│       ├── customer_clusters.png
│       ├── correlation_heatmap.png
│       ├── cluster_summary.csv
│       └── metrics_report.txt
│
├── data/
│   └── Mall_Customers.csv           ← 200-record benchmark dataset
│
├── notebooks/                       ← EDA notebooks
├── requirements.txt
└── README.md
```

<br/>

---

## 🛠️ Tech Stack

| Layer | Tool | Purpose |
|---|---|---|
| Language | Python 3.12+ | Core runtime |
| Web Framework | Flask 3.0.3 | API + HTML rendering |
| ML | Scikit-learn 1.4.2 | KMeans + StandardScaler |
| Data | Pandas 2.2.2 | Ingestion & manipulation |
| Serialization | Joblib 1.4.2 | `.pkl` model persistence |
| Visualization | Matplotlib / Seaborn | EDA plots |
| Frontend | HTML5 / CSS3 + Jinja2 | Glassmorphic UI + templating |

<br/>

---

## 📊 Dataset

**Source:** [Mall Customers Dataset — Kaggle](https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python)

A popular benchmark for unsupervised learning with 200 records and 5 columns:

| Column | Type | Detail |
|---|---|---|
| `CustomerID` | `int64` | Identifier — **dropped** before training |
| `Gender` | `object` | Encoded → `Male = 0`, `Female = 1` |
| `Age` | `int64` | Age in years |
| `Annual Income (k$)` | `int64` | Annual income (thousands USD) |
| `Spending Score (1–100)` | `int64` | Mall-assigned behavior score |

> **Features used for training:** `Annual Income (k$)` × `Spending Score (1-100)`  
> These two axes produce the clearest, most interpretable cluster separation.

<br/>

---

## ⚙️ ML Pipeline — Step by Step

### ① Preprocessing
- Removed nulls and duplicate rows
- Dropped non-informative `CustomerID`
- Label-encoded `Gender` (`Male → 0`, `Female → 1`)

### ② Feature Scaling

```python
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
# Scaler saved to saved_models/scaler.pkl for consistent inference
```

### ③ Elbow Method — Finding Optimal k

```python
wcss = []
for k in range(1, 11):
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(X_scaled)
    wcss.append(km.inertia_)
```

The WCSS curve elbows sharply at **k = 5**, confirming five as the ideal number of segments.

### ④ Training the Model

```python
model = KMeans(n_clusters=5, random_state=42, n_init=10)
clusters = model.fit_predict(X_scaled)
```

### ⑤ The 5 Customer Segments

| Cluster | Label | Behavior Summary |
|---|---|---|
| 0 | Standard Customers | Mid income · Mid spending |
| 1 | Premium Customers | High income · High spending |
| 2 | Impulsive Spenders | Low income · High spending |
| 3 | Conservative High Earners | High income · Low spending |
| 4 | Budget Customers | Low income · Low spending |

<br/>

---

## 📈 Model Evaluation

All three standard unsupervised metrics confirm a healthy clustering solution:

| Metric | Score | Interpretation |
|---|---|---|
| Silhouette Score | **0.5547** | Clusters are well-separated *(max = 1.0)* |
| Davies-Bouldin Score | **0.5722** | Clusters are compact & distinct *(min = 0.0)* |
| Calinski-Harabasz Score | **248.65** | Dense, well-defined structure *(higher = better)* |

A Silhouette of **0.55** validates that the 5-cluster solution produces genuinely distinct, non-overlapping behavioral groups — not an artifact of the algorithm.

<br/>

---

## 🌐 Flask Web Application

### API Surface

| Method | Route | Action |
|---|---|---|
| `GET` | `/` | Serves the CSV upload form |
| `POST` | `/predict` | Runs segmentation, returns results dashboard |

### How `/predict` Works

```
1.  Validate file extension → must be .csv
2.  Check for required columns: "Annual Income (k$)", "Spending Score (1-100)"
3.  Load pre-fitted scaler from scaler.pkl → transform input
4.  Run kmeans_model.predict() on scaled data
5.  Map numeric cluster IDs → human-readable segment names
6.  Render results.html with cluster stats + row-level assignments
```

### Minimum CSV Format

```csv
Annual Income (k$),Spending Score (1-100)
60,45
80,90
30,15
```

<br/>

---

## 🚀 Getting Started

### Prerequisites

- Python **3.10 or higher**
- `pip` package manager

<br/>

### Step 1 — Clone & Set Up the Environment

```bash
git clone https://github.com/Sathwik656/PRODIGY_ML_02.git
cd PRODIGY_ML_02

python -m venv venv
.\venv\Scripts\activate       # Windows
source venv/bin/activate      # macOS / Linux

pip install -r requirements.txt
```

### Step 2 — Train the Model *(skip if `.pkl` files already exist)*

```bash
cd models
python train_model.py
cd ..
```

Outputs written to `models/outputs/`:
- `kmeans_model.pkl` + `scaler.pkl`
- EDA plots: `elbow_method.png`, `customer_clusters.png`, `correlation_heatmap.png`
- `cluster_summary.csv` + `metrics_report.txt`

### Step 3 — Run the Web App

```bash
cd app
python app.py
```

App starts at **`http://127.0.0.1:5000`** — the browser opens automatically.

### Step 4 — Make a Prediction

1. Prepare a CSV with `Annual Income (k$)` and `Spending Score (1-100)` columns
2. Upload it through the homepage form
3. Review the live dashboard — cluster assignments, segment labels, and per-cluster statistics

<br/>

---

<div align="center">

[![GitHub](https://img.shields.io/badge/GitHub-@anisha1087-181717?style=for-the-badge&logo=github)](https://github.com/anisha0187)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-0A66C2?style=for-the-badge&logo=linkedin)](https://linkedin.com/in/anisha0187)

<br/>

*If this project helped you, a ⭐ on GitHub is always appreciated!*

</div>
