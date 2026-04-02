#!/usr/bin/env python3
"""
Quick script to check cluster analysis details
Run from project root: python check_cluster_details.py
"""
import json
import numpy as np
from sklearn.cluster import KMeans

print("📊 CLUSTER ANALYSIS DETAILS")
print("=" * 70)

# Load data
with open('data/processed/level12_embeddings.json', 'r') as f:
    embeddings = json.load(f)

with open('data/raw/west_java_s2_features.json', 'r') as f:
    features = json.load(f)

with open('data/processed/feature_mapping.json', 'r') as f:
    mapping = json.load(f)

# Clustering
cells = list(embeddings.keys())
vectors = np.array([embeddings[c] for c in cells])
kmeans = KMeans(n_clusters=8, random_state=42)
labels = kmeans.fit_predict(vectors)
cell_to_cluster = {cells[i]: labels[i] for i in range(len(cells))}

# Profile computation
categories = ['shopping_center', 'banks', 'hospital', 'restaurant', 
              'school', 'transportation', 'commercial_industrial']
indices = {k: mapping[k] for k in categories if k in mapping}

cluster_data = {i: [] for i in range(8)}
for cell, label in cell_to_cluster.items():
    if cell in features:
        cluster_data[label].append(features[cell])

# Print profiles
for cluster_id in range(8):
    if not cluster_data[cluster_id]:
        continue
    
    arr = np.array(cluster_data[cluster_id])
    means = np.mean(arr, axis=0)
    
    print(f"\nCluster {cluster_id} ({len(arr)} cells):")
    print("-" * 70)
    for cat, idx in indices.items():
        print(f"  {cat:25s}: {means[idx]:8.2f} avg per cell")

print("\n" + "=" * 70)
print("✓ Data source: src/analysis/compute_profiles.py")
print("✓ Feature mapping: data/processed/feature_mapping.json")
print("✓ Raw features: data/raw/west_java_s2_features.json")
