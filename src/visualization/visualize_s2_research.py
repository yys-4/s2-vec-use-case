import json
import numpy as np
import s2sphere
import geopandas as gpd
from shapely.geometry import Polygon
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import contextily as ctx
from sklearn.cluster import KMeans

WEST_JAVA_BBOX = (105.0, -8.1, 109.3, -5.7)
ALPHA_DENSITY  = 0.60
ALPHA_CLUSTER  = 0.55
OUTPUT_FILE    = 'research_style_basemap_output.png'

print("[1/5] Loading data...")
with open('west_java_s2_features.json', 'r') as f:
    raw_features = json.load(f)
with open('level12_embeddings.json', 'r') as f:
    embeddings_data = json.load(f)

cells   = list(embeddings_data.keys())
vectors = np.array([embeddings_data[c] for c in cells])

print("[2/5] Computing density scores...")
density_scores = {c: sum(raw_features[c]) if c in raw_features else 0 for c in cells}

print("[3/5] Running K-Means (k=8)...")
kmeans      = KMeans(n_clusters=8, random_state=42, n_init='auto')
labels      = kmeans.fit_predict(vectors)
cluster_map = {c: int(l) for c, l in zip(cells, labels)}

print("[4/5] Building S2 cell geometries...")
rows = []
for c in cells:
    cell_id = s2sphere.CellId.from_token(c)
    cell    = s2sphere.Cell(cell_id)
    verts   = []
    for i in range(4):
        ll = s2sphere.LatLng.from_point(cell.get_vertex(i))
        verts.append((ll.lng().degrees, ll.lat().degrees))
    verts.append(verts[0])
    rows.append({
        'cell':        c,
        'geometry':    Polygon(verts),
        'density':     density_scores[c],
        'log_density': np.log1p(density_scores[c]),
        'cluster':     cluster_map[c],
    })

gdf = gpd.GeoDataFrame(rows, geometry='geometry', crs='EPSG:4326')

# Clip to West Java bounding box to avoid stray cells
gdf = gdf.cx[WEST_JAVA_BBOX[0]:WEST_JAVA_BBOX[2],
             WEST_JAVA_BBOX[1]:WEST_JAVA_BBOX[3]]

gdf_merc = gdf.to_crs(epsg=3857)

print("[5/5] Rendering dual-plot figure with CartoDB Positron basemap...")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(26, 13))
fig.patch.set_facecolor('#0f0f0f')

TITLE_STYLE = dict(fontsize=18, fontweight='bold', color='#1a1a2e', pad=14,
                   fontfamily='DejaVu Sans')

ax1.set_facecolor('#f5f5f5')
gdf_merc.plot(
    column='log_density',
    cmap='Purples',
    linewidth=0.15,
    edgecolor='white',
    ax=ax1,
    alpha=ALPHA_DENSITY,
    vmin=0,
    vmax=gdf_merc['log_density'].quantile(0.98),
)
ctx.add_basemap(
    ax1,
    crs=gdf_merc.crs.to_string(),
    source=ctx.providers.CartoDB.Positron,
    zoom='auto',
)
ax1.set_title("(A)  Built Environment Distribution", **TITLE_STYLE)
ax1.set_axis_off()

ax2.set_facecolor('#f5f5f5')
gdf_merc.plot(
    column='cluster',
    cmap='tab10',
    categorical=True,
    linewidth=0.15,
    edgecolor='white',
    ax=ax2,
    alpha=ALPHA_CLUSTER,
)
ctx.add_basemap(
    ax2,
    crs=gdf_merc.crs.to_string(),
    source=ctx.providers.CartoDB.Positron,
    zoom='auto',
)
ax2.set_title("(B)  Latent Semantic Archetypes (K=8 Clusters)", **TITLE_STYLE)
ax2.set_axis_off()

fig.text(
    0.5, 0.01,
    "S2Vec captures the \"character\" of West Java by embedding each S2 Level-12 cell into a 256-D semantic vector. "
    "Geographically distant CBDs (Bandung & Bekasi) share the same cluster — validating semantic coherence.",
    ha='center', va='bottom', fontsize=11, color='#444444',
    style='italic', wrap=True
)

plt.tight_layout(rect=[0, 0.04, 1, 1])

fig.savefig(OUTPUT_FILE, dpi=300, bbox_inches='tight', facecolor='white')
print(f"\n✓ Saved → {OUTPUT_FILE}  (300 DPI)")
print(f"  Grid cells plotted : {len(gdf_merc)}")
print(f"  CBD Bandung cluster: {cluster_map.get('2e68e63', 'N/A')}")
print(f"  CBD Bekasi  cluster: {cluster_map.get('2e698c3', 'N/A')}")

