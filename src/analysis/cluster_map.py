import json
import numpy as np
import folium
import s2sphere
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

with open('level12_embeddings.json', 'r') as f:
    embeddings_data = json.load(f)

cells = list(embeddings_data.keys())
vectors = np.array([embeddings_data[cell] for cell in cells])

k = 8
kmeans = KMeans(n_clusters=k, random_state=42)
labels = kmeans.fit_predict(vectors)

colors = list(mcolors.TABLEAU_COLORS.values())
if k > len(colors):
    colors = plt.cm.get_cmap('tab20', k).colors
    colors = [mcolors.to_hex(c) for c in colors]

cell_latlngs = []
for cell_id_str in cells:
    cell_id = s2sphere.CellId.from_token(cell_id_str)
    latlng = s2sphere.LatLng.from_point(cell_id.to_point())
    cell_latlngs.append((latlng.lat().degrees, latlng.lng().degrees))

m = folium.Map(location=[-6.9, 107.6], zoom_start=8)

for i, (lat, lng) in enumerate(cell_latlngs):
    cluster_idx = labels[i]
    color = colors[cluster_idx % len(colors)]
    folium.CircleMarker(
        location=[lat, lng],
        radius=3,
        color=color,
        fill=True,
        fill_opacity=0.7,
        popup=f"Cell: {cells[i]}, Cluster: {cluster_idx}"
    ).add_to(m)

m.save('west_java_clusters.html')
print("Map saved to west_java_clusters.html")

bandung_latlng = s2sphere.LatLng.from_degrees(-6.9147, 107.6098)
bandung_cell = s2sphere.CellId.from_lat_lng(bandung_latlng).parent(12)

bekasi_latlng = s2sphere.LatLng.from_degrees(-6.2349, 106.9896)
bekasi_cell = s2sphere.CellId.from_lat_lng(bekasi_latlng).parent(12)

bandung_token = bandung_cell.to_token()
bekasi_token = bekasi_cell.to_token()

if bandung_token in cells:
    bandung_cluster = labels[cells.index(bandung_token)]
    print(f"CBD Bandung (Cell {bandung_token}) belongs to cluster {bandung_cluster}")
else:
    print(f"CBD Bandung (Cell {bandung_token}) not found in the dataset")

if bekasi_token in cells:
    bekasi_cluster = labels[cells.index(bekasi_token)]
    print(f"CBD Bekasi (Cell {bekasi_token}) belongs to cluster {bekasi_cluster}")
else:
    print(f"CBD Bekasi (Cell {bekasi_token}) not found in the dataset")
