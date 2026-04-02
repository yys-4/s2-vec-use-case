import json
import numpy as np
from sklearn.cluster import KMeans
import os

# Determine project root
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(script_dir))

# Load data with correct paths
embeddings_path = os.path.join(project_root, 'data/processed/level12_embeddings.json')
features_path = os.path.join(project_root, 'data/raw/west_java_s2_features.json')
mapping_path = os.path.join(project_root, 'data/processed/feature_mapping.json')

with open(embeddings_path, 'r') as f:
    embeddings_data = json.load(f)

cells = list(embeddings_data.keys())
vectors = np.array([embeddings_data[cell] for cell in cells])

k = 8
kmeans = KMeans(n_clusters=k, random_state=42)
labels = kmeans.fit_predict(vectors)
cell_to_cluster = {cells[i]: labels[i] for i in range(len(cells))}

with open(features_path, 'r') as f:
    features_data = json.load(f)

with open(mapping_path, 'r') as f:
    mapping = json.load(f)

key_categories = ['shopping_center', 'banks', 'hospital', 'restaurant', 'school', 'transportation', 'commercial_industrial', 'residential']
key_indices = {k: mapping[k] for k in key_categories if k in mapping}

cluster_features = {i: [] for i in range(k)}
for cell, label in cell_to_cluster.items():
    if cell in features_data:
        cluster_features[label].append(features_data[cell])

print("Cluster Profiles:\\n")
for i in range(k):
    if len(cluster_features[i]) == 0:
        continue
    arr = np.array(cluster_features[i])
    means = np.mean(arr, axis=0)
    print(f"Cluster {i} (Size: {len(arr)} cells):")
    for cat, idx in key_indices.items():
        print(f"  - {cat}: {means[idx]:.2f}")
    print()

print("Overall Means:")
overall = np.array(list(features_data.values()))
means = np.mean(overall, axis=0)
for cat, idx in key_indices.items():
    print(f"  - {cat}: {means[idx]:.2f}")
