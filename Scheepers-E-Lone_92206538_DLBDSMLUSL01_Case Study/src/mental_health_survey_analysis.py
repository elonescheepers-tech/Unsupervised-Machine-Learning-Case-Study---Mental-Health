#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@author: E-Loné Scheepers
DLBDSMLUSL01 – Machine Learning Unsupervised Learning and Feature Engineering
Task 1: Mental Health in Technology-related Jobs
mental_health_survey_analysis.py

"""

"""
Employee Mental Health Survey Analysis
------------------------------------------------------------------------------
The script performs an end-to-end unsupervised learning analysis on a mental
 health survey dataset. The workflow includes:
     1. Data Loading and Cleaning
     2. Handling missing values
     3. Exploratory visualisation
     4. Encoding categorical variables
     5. Feature scalig
     6. Dimensionality reduction using PCA
     7. Cluster analysis using k-means
     8. Cluster interpretation via heatmaps
     
"""

# Import Required Libraries

import os
import numpy
import pandas
import matplotlib.pyplot as plot
import seaborn

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from pathlib import Path


# Configuration

BASE_DIRECTORY = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIRECTORY / "data" / "mental_health_survey.csv"
FIGURES_PATH = BASE_DIRECTORY / "figures"
RANDOM_STATE = 42

# Create directory for figures if it does not exist
os.makedirs(FIGURES_PATH, exist_ok = True)

# -----------------------------------------------------------------------------

# Load Dataset

data_frame = pandas.read_csv(DATA_PATH)
data_frame = data_frame.rename(columns = {"What is your gender?" : "Gender", 
                                          "What is your age?" : "Age",
                                          "Have you ever sought treatment for a mental health issue from a mental health professional?" : "Treatment",
                                          "Does your employer provide mental health benefits as part of healthcare coverage?": "benefits", 
                                          "Would you feel comfortable discussing a mental health disorder with your direct supervisor(s)?": "supervisor"})


# -----------------------------------------------------------------------------

# Drop Non-Informative Columns

drop_columns = ["Timestamp", "state", "comments"]
data_frame = data_frame.drop(columns = [c for c in drop_columns 
                                        if c in data_frame.columns])

# -----------------------------------------------------------------------------

# Standardise Gender Column

data_frame["Gender"] = (data_frame["Gender"].astype(str).str.strip().str.lower())
data_frame["Gender"] = data_frame["Gender"].replace({"maile" : "male", 
                                                     "m" : "male", 
                                                     "female" : "female", 
                                                     "f" : "female"})
data_frame.loc[~data_frame["Gender"].isin(["male", "female"]), "Gender"] = "other"

# -----------------------------------------------------------------------------

# Handle Missing Values

# Drop rows with more than 50% missing values
data_frame = data_frame.dropna(thresh = int(0.5 * data_frame.shape[1]))

# Impute categorical columns
for column in data_frame.select_dtypes(include = numpy.number).columns:
    data_frame[column] = data_frame[column].fillna(data_frame[column].median())
    
# -----------------------------------------------------------------------------

# Figure 1: Distrubution of Key Mental Health Indicators

# Expected columns and readable lables
figure_1_columns = {"treatment" : "Mental Health Treatment", 
                    "benefits" : "Employer-Provided Mental Health Benefits", 
                    "supervisor" : "Comfort Discussing Mental Health with Supervisor"}

# Keep only columns that exist om the dataset
available_columns = {column : label
                     for column, label in figure_1_columns.items()
                     if column in data_frame.columns}

# Generate figure 1 if at least one column exists
if available_columns:
    figure, axes = plot.subplots(1, 
                                 len(available_columns), 
                                 figsize = (5 * len(available_columns),4))
    
    # Ensure axis is iterable
    if len(available_columns) == 1:
        axes = [axes]
        
    for axes, (column, title) in zip(axes, available_columns.items()):
        seaborn.countplot(data = data_frame, x = column, 
                          order = data_frame[column].value_counts().index, 
                          ax = axes)
        
        axes.set_title(title)
        axes.set_xlabel("")
        axes.set_ylabel("Number of Respondents")
        axes.tick_params (axis = "x", rotation = 30)
        
    figure.suptitle("Distribution of Mental Health Treatment, Employer Benefits,\n" 
                    "and Comfort Discussing Mental Health with Supervisors", 
                    fontsize = 14)
    
    plot.tight_layout(rect = [0, 0, 1, 0.92])
    plot.savefig(os.path.join(FIGURES_PATH, 
                              "figure_1_mental_health_distributions.png"), 
                 dpi = 300)
    
    plot.show()
    plot.close()
else:
    print("Figure 1 not generated: required columns not found. ")
    
# -----------------------------------------------------------------------------

# One-Hot Encoding

# Convert categorical variables into numerical form
data_frame_encoded = pandas.get_dummies (data_frame, drop_first = True)

# -----------------------------------------------------------------------------

# Feature Scaling

# Stanrdardise features (mean = 0, std = 1)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(data_frame_encoded) 

# -----------------------------------------------------------------------------

# Principal Component Analysis (PCA)

# Fit PCA using all components to inspect explained variance
pca = PCA()
X_pca = pca.fit_transform(X_scaled)

# -----------------------------------------------------------------------------

# Figure 2: Explained Variance

plot.figure(figsize = (8, 5))
plot.plot(numpy.cumsum(pca.explained_variance_ratio_), 
          marker = "o", 
          linewidth = 2)
plot.xlabel("Number of Components")
plot.ylabel("Cumulative Explained Variance")
plot.title("Cumulative Explained Variance of PCA")
plot.grid(alpha = 0.3)
plot.savefig(os.path.join(FIGURES_PATH, "figure_2_explained_variace.png"), 
             dpi = 300)
plot.show()
plot.close()

# Reduce to two components for visualisation and clustering
X_pca_2d = X_pca[:, :2]

# -----------------------------------------------------------------------------

# Figure 3: PCA Projection

plot.figure(figsize = (8, 6))
plot.scatter(X_pca_2d[:, 0], X_pca_2d[:, 1], alpha = 0.6, edgecolors = "k")
plot.xlabel("Principal Component 1")
plot.ylabel("Principal Component 2")
plot.title("PCA Projection of Survey Respondents")
plot.savefig(os.path.join(FIGURES_PATH, "figure_3_pca_projection.png"), 
             dpi = 300)
plot.show()
plot.close()

# -----------------------------------------------------------------------------

# Silhouette Analysis
scores = []
k_range = range (2, 7)

for k in k_range:
    kmeans_tmp = KMeans(n_clusters = k, random_state = RANDOM_STATE, 
                        n_init = 10)
    labels = kmeans_tmp.fit_predict(X_pca_2d)
    scores.append(silhouette_score(X_pca_2d, labels))

# Plot silhoutte scores
plot.figure(figsize = (6, 4))
plot.plot(k_range, scores, marker = "o")
plot.xlabel("Number of Clusters (k)")
plot.ylabel("Silhouette Score")
plot.title("Silhouette Analysis for k-Means")
plot.grid(alpha = 0.3)
plot.savefig(os.path.join(FIGURES_PATH, "figure_silhouette_scores.png"))
plot.show()
plot.close()

# -----------------------------------------------------------------------------

# Figure 4: Clustered PCA

optimal_k = 4

kmeans = KMeans(n_clusters = optimal_k, random_state = RANDOM_STATE, n_init = 10)

clusters = kmeans.fit_predict(X_pca_2d)

plot.figure(figsize = (8, 6))
seaborn.scatterplot(x = X_pca_2d[:, 0], y = X_pca_2d[:, 1], hue = clusters, palette = "tab20", s = 60) 

plot.xlabel("Principal Component 1")
plot.ylabel("Principal Component 2")
plot.title("Employee Mental Health Clusters")
plot.legend(title = "Cluster")
plot.savefig(os.path.join(FIGURES_PATH, "figure_4_clusters.png"), dpi = 300)

plot.show()
plot.close() 

# -----------------------------------------------------------------------------

# Cluster Profiling

# Add cluster labels to encoded dataset
data_frame_encoded["Cluster"] = clusters

# Compute mean feature values per clsuter
cluster_means = data_frame_encoded.groupby("Cluster").mean()

# -----------------------------------------------------------------------------

 

    

    

