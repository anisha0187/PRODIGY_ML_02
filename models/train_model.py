# =========================================================
# CUSTOMER SEGMENTATION USING K-MEANS CLUSTERING
# =========================================================
#
# Project Structure Used:
#
# Task2-Customer-Segmentation/
#
# ├── app/
# ├── data/
# │   └── Mall_Customers.csv
# │
# ├── models/
# │   ├── outputs/
# │   │   ├── age_distribution.png
# │   │   ├── customer_clusters.png
# │   │   └── ...
# │   │
# │   └── saved_models/
# │       ├── kmeans_model.pkl
# │       └── scaler.pkl
# │
# ├── notebooks/
# ├── train_model.py
# ├── requirements.txt
# └── venv/
#
# =========================================================
#
# Workflow:
# 1. Load Dataset
# 2. Clean Dataset
# 3. Encode Features
# 4. Perform EDA
# 5. Select Features
# 6. Scale Features
# 7. Find Optimal Clusters
# 8. Train KMeans Model
# 9. Evaluate Model
# 10. Visualize Clusters
# 11. Save Models & Outputs
#
# =========================================================


# =========================================================
# IMPORT LIBRARIES
# =========================================================

import os
import warnings
import joblib

import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score
)

warnings.filterwarnings("ignore")


# =========================================================
# CREATE REQUIRED DIRECTORIES
# =========================================================

os.makedirs("models/outputs", exist_ok=True)

os.makedirs("models/saved_models", exist_ok=True)


# =========================================================
# FILE PATHS
# =========================================================

# Dataset
DATA_PATH = "../data/Mall_Customers.csv"

# Saved Models
MODEL_PATH = "saved_models/kmeans_model.pkl"

SCALER_PATH = "saved_models/scaler.pkl"

# Output Files
PROCESSED_DATA_PATH = (
    "outputs/processed_customers.csv"
)

METRICS_REPORT_PATH = (
    "outputs/metrics_report.txt"
)

CLUSTER_SUMMARY_PATH = (
    "outputs/cluster_summary.csv"
)


# =========================================================
# LOAD DATASET
# =========================================================

print("\n[INFO] Loading Dataset...\n")

df = pd.read_csv(DATA_PATH)

print("[INFO] Dataset Loaded Successfully")

print("\nDataset Shape:")

print(df.shape)

print("\nFirst 5 Rows:\n")

print(df.head())


# =========================================================
# DATA CLEANING
# =========================================================

print("\n[INFO] Performing Data Cleaning...\n")

# Remove duplicates
df.drop_duplicates(inplace=True)

# Remove null values
df.dropna(inplace=True)

# Remove CustomerID column
if "CustomerID" in df.columns:
    df.drop("CustomerID", axis=1, inplace=True)

print("[INFO] Data Cleaning Completed")


# =========================================================
# ENCODE CATEGORICAL FEATURES
# =========================================================

print("\n[INFO] Encoding Features...\n")

df["Gender"] = df["Gender"].map({
    "Male": 0,
    "Female": 1
})

print("[INFO] Feature Encoding Completed")


# =========================================================
# EXPLORATORY DATA ANALYSIS
# =========================================================

print("\n[INFO] Performing Exploratory Data Analysis...\n")


# ---------------------------------------------------------
# Gender Distribution
# ---------------------------------------------------------

plt.figure(figsize=(6, 5))

sns.countplot(
    x="Gender",
    data=df
)

plt.title("Gender Distribution")

plt.tight_layout()

plt.savefig(
    "models/outputs/gender_distribution.png"
)

plt.close()


# ---------------------------------------------------------
# Age Distribution
# ---------------------------------------------------------

plt.figure(figsize=(8, 5))

sns.histplot(
    df["Age"],
    bins=20,
    kde=True
)

plt.title("Age Distribution")

plt.tight_layout()

plt.savefig(
    "models/outputs/age_distribution.png"
)

plt.close()


# ---------------------------------------------------------
# Income Distribution
# ---------------------------------------------------------

plt.figure(figsize=(8, 5))

sns.histplot(
    df["Annual Income (k$)"],
    bins=20,
    kde=True
)

plt.title("Annual Income Distribution")

plt.tight_layout()

plt.savefig(
    "models/outputs/income_distribution.png"
)

plt.close()


# ---------------------------------------------------------
# Spending Score Distribution
# ---------------------------------------------------------

plt.figure(figsize=(8, 5))

sns.histplot(
    df["Spending Score (1-100)"],
    bins=20,
    kde=True
)

plt.title("Spending Score Distribution")

plt.tight_layout()

plt.savefig(
    "models/outputs/spending_distribution.png"
)

plt.close()


# ---------------------------------------------------------
# Correlation Heatmap
# ---------------------------------------------------------

plt.figure(figsize=(8, 6))

sns.heatmap(
    df.corr(),
    annot=True,
    cmap="coolwarm"
)

plt.title("Correlation Heatmap")

plt.tight_layout()

plt.savefig(
    "models/outputs/correlation_heatmap.png"
)

plt.close()

print("[INFO] EDA Completed")


# =========================================================
# FEATURE SELECTION
# =========================================================

print("\n[INFO] Selecting Features...\n")

X = df[[
    "Annual Income (k$)",
    "Spending Score (1-100)"
]]

print("[INFO] Selected Features:")

print(X.columns.tolist())


# =========================================================
# FEATURE SCALING
# =========================================================

print("\n[INFO] Scaling Features...\n")

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

# Save scaler
joblib.dump(
    scaler,
    SCALER_PATH
)

print("[INFO] Feature Scaling Completed")

print(f"[INFO] Scaler Saved -> {SCALER_PATH}")


# =========================================================
# ELBOW METHOD
# =========================================================

print("\n[INFO] Finding Optimal Number of Clusters...\n")

wcss = []

for i in range(1, 11):

    kmeans = KMeans(
        n_clusters=i,
        random_state=42,
        n_init=10
    )

    kmeans.fit(X_scaled)

    wcss.append(kmeans.inertia_)

# Plot Elbow Curve

plt.figure(figsize=(8, 5))

plt.plot(
    range(1, 11),
    wcss,
    marker="o"
)

plt.title("Elbow Method")

plt.xlabel("Number of Clusters")

plt.ylabel("WCSS")

plt.grid(True)

plt.tight_layout()

plt.savefig(
    "models/outputs/elbow_method.png"
)

plt.close()

print("[INFO] Elbow Method Completed")

print(
    "[INFO] Elbow Plot Saved -> "
    "models/outputs/elbow_method.png"
)


# =========================================================
# MODEL TRAINING
# =========================================================

print("\n[INFO] Training KMeans Model...\n")

# Optimal clusters = 5
model = KMeans(
    n_clusters=5,
    random_state=42,
    n_init=10
)

clusters = model.fit_predict(X_scaled)

print("[INFO] Model Training Completed")


# =========================================================
# SAVE MODEL
# =========================================================

joblib.dump(
    model,
    MODEL_PATH
)

print(f"[INFO] Model Saved -> {MODEL_PATH}")


# =========================================================
# ADD CLUSTERS TO DATAFRAME
# =========================================================

df["Cluster"] = clusters


# =========================================================
# MODEL EVALUATION
# =========================================================

print("\n[INFO] Evaluating Model...\n")

silhouette = silhouette_score(
    X_scaled,
    clusters
)

davies_bouldin = davies_bouldin_score(
    X_scaled,
    clusters
)

calinski_harabasz = calinski_harabasz_score(
    X_scaled,
    clusters
)

print("\n===== Evaluation Metrics =====\n")

print(f"Silhouette Score: {silhouette:.4f}")

print(f"Davies-Bouldin Score: {davies_bouldin:.4f}")

print(
    f"Calinski-Harabasz Score: "
    f"{calinski_harabasz:.4f}"
)


# =========================================================
# SAVE METRICS REPORT
# =========================================================

with open(METRICS_REPORT_PATH, "w") as file:

    file.write(
        "===== Clustering Evaluation Metrics =====\n\n"
    )

    file.write(
        f"Silhouette Score: "
        f"{silhouette:.4f}\n"
    )

    file.write(
        f"Davies-Bouldin Score: "
        f"{davies_bouldin:.4f}\n"
    )

    file.write(
        f"Calinski-Harabasz Score: "
        f"{calinski_harabasz:.4f}\n"
    )

print(
    f"\n[INFO] Metrics Report Saved -> "
    f"{METRICS_REPORT_PATH}"
)


# =========================================================
# CLUSTER VISUALIZATION
# =========================================================

print("\n[INFO] Generating Cluster Visualization...\n")

plt.figure(figsize=(10, 7))

sns.scatterplot(
    x=df["Annual Income (k$)"],
    y=df["Spending Score (1-100)"],
    hue=df["Cluster"],
    palette="Set1",
    s=100
)

plt.title("Customer Segments")

plt.tight_layout()

plt.savefig(
    "models/outputs/customer_clusters.png"
)

plt.close()

print(
    "[INFO] Cluster Visualization Saved -> "
    "models/outputs/customer_clusters.png"
)


# =========================================================
# SAVE PROCESSED DATASET
# =========================================================

df.to_csv(
    PROCESSED_DATA_PATH,
    index=False
)

print(
    f"\n[INFO] Processed Dataset Saved -> "
    f"{PROCESSED_DATA_PATH}"
)


# =========================================================
# CLUSTER ANALYSIS
# =========================================================

print("\n===== Cluster Analysis =====\n")

cluster_summary = df.groupby("Cluster").mean()

print(cluster_summary)


# =========================================================
# SAVE CLUSTER SUMMARY
# =========================================================

cluster_summary.to_csv(
    CLUSTER_SUMMARY_PATH
)

print(
    "\n[INFO] Cluster Summary Saved -> "
    f"{CLUSTER_SUMMARY_PATH}"
)


# =========================================================
# PROJECT COMPLETION
# =========================================================

print("\n========================================")
print(" CUSTOMER SEGMENTATION PROJECT COMPLETE ")
print("========================================\n")

print("Generated Outputs:\n")

print("1. Trained Model")
print(f"   -> {MODEL_PATH}")

print("\n2. Scaler")
print(f"   -> {SCALER_PATH}")

print("\n3. Processed Dataset")
print(f"   -> {PROCESSED_DATA_PATH}")

print("\n4. Evaluation Report")
print(f"   -> {METRICS_REPORT_PATH}")

print("\n5. Cluster Summary")
print(f"   -> {CLUSTER_SUMMARY_PATH}")

print("\n6. Visualizations")
print("   -> models/outputs/")

print("\n[INFO] All Tasks Completed Successfully\n")