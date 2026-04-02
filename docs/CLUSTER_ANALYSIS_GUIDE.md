# Cluster Analysis - Quick Reference

## 📍 Lokasi File

**File Utama**: `src/analysis/compute_profiles.py`

File ini menghitung semua angka cluster analysis seperti:
- 11.98 shopping centers per cell (Cluster 0 / CBD)
- 26.61 schools per cell
- 101.14 restaurants per cell
- dll.

## 🚀 Cara Menjalankan

```bash
# Option 1: Run langsung dari project root
cd /Users/muhammadayyas/Documents/s2-vec
source venv/bin/activate
python src/analysis/compute_profiles.py

# Option 2: Gunakan helper script
python check_cluster_details.py
```

## 📊 Output Yang Dihasilkan

```
Cluster 0 (152 cells):              # CBD / Commercial Core
  - shopping_center: 11.98
  - banks: 8.07
  - hospital: 25.57
  - restaurant: 101.14              # Paling tinggi!
  - school: 26.61
  - transportation: 6.70
  - commercial_industrial: 1.47

Cluster 7 (273 cells):              # Urban Residential
  - shopping_center: 2.08
  - banks: 0.66
  - hospital: 4.36
  - restaurant: 16.77
  - school: 8.24
  - transportation: 1.30

Cluster 1 (3908 cells):             # Rural (64% of area!)
  - shopping_center: 0.10
  - banks: 0.01
  - hospital: 0.16
  - restaurant: 0.45
  - school: 0.55
```

## 🔄 Data Flow

```
1. data/raw/west_java_s2_features.json
   ↓ (116-D POI vectors per cell)
   
2. src/models/mae.py  
   ↓ (Train MAE, extract 256-D embeddings)
   
3. data/processed/level12_embeddings.json
   ↓ (Load embeddings)
   
4. src/analysis/compute_profiles.py ⭐ UTAMA!
   ↓ (K-Means clustering, compute averages)
   
5. Console Output
```

## 📁 Dependencies

- `data/processed/level12_embeddings.json` - 256-D embeddings dari MAE
- `data/raw/west_java_s2_features.json` - Original POI counts (116-D)
- `data/processed/feature_mapping.json` - Index mapping

## 💡 Cara Kerja

1. **Load embeddings** (line 15): 256-D vectors dari MAE
2. **K-Means clustering** (line 22-24): Group cells into 8 clusters
3. **Load original features** (line 26): 116-D POI counts
4. **Group by cluster** (line 35-37): Collect all cells in same cluster
5. **Compute averages** (line 43-45): Calculate mean for each feature
6. **Print results** (line 40-46): Display cluster profiles

## 🔍 Key Insights

**Angka 11.98 shopping centers** artinya:
> "Dalam Cluster 0 (CBD), rata-rata setiap S2 cell (~1.27 km²) memiliki 11.98 shopping centers"

Ini menunjukkan CBD areas sangat dense dengan commercial establishments!

## 📝 Contoh: Cek Feature Cell Tertentu

```python
import json

# Load data
with open('data/raw/west_java_s2_features.json') as f:
    features = json.load(f)
with open('data/processed/feature_mapping.json') as f:
    mapping = json.load(f)

# Check CBD Bandung (cell: 2e68e63)
cell_id = '2e68e63'
if cell_id in features:
    vec = features[cell_id]
    print(f'Cell {cell_id} (CBD Bandung):')
    for name, idx in mapping.items():
        if vec[idx] > 0:
            print(f'  {name}: {vec[idx]}')
```

## 🗺️ Related Files

- `src/analysis/cluster_map.py` - Interactive HTML map visualization
- `src/visualization/visualize_s2_research.py` - Publication-quality figures
- `check_cluster_details.py` - Helper script (project root)

## ⚙️ Technical Details

**Clustering Algorithm**: K-Means (k=8, random_state=42)
**Feature Categories**: shopping_center, banks, hospital, restaurant, school, transportation, commercial_industrial
**Aggregation Method**: Mean (average) across all cells in cluster
**Total Cells**: 6,126 S2 Level-12 cells across West Java
