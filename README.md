# S2-Vec: Geospatial Embeddings for West Java

Self-supervised geospatial embedding system using Masked Autoencoders (MAE) on S2 geometry to learn semantic spatial representations for urban analysis and property valuation.

## 🎯 Overview

This project implements S2-Vec, inspired by Google Research's approach to learning geospatial embeddings. By treating geography as structured image data through S2 cells, we train a Vision Transformer to capture urban characteristics beyond raw coordinates.

**Key Achievement**: Geographically distant CBDs (Bandung & Bekasi, 100+ km apart) cluster together due to identical urban signatures, validating semantic learning.

## 📊 Results

- **6,126 S2 Level-12 cells** across West Java
- **256-dimensional embeddings** capturing urban patterns
- **8 distinct urban archetypes** identified through clustering
- Cluster 0 (CBD): 101 restaurants, 26 schools, 25 hospitals per cell
- Cluster 1 (Rural): 0.45 restaurants, 0.55 schools per cell (64% of area)

## 🏗️ Project Structure

```
s2-vec/
├── src/                    # Source code
│   ├── data_processing/    # Feature extraction & rasterization
│   ├── models/             # MAE implementation
│   ├── analysis/           # Clustering & profiling
│   └── visualization/      # Research-quality maps
├── scripts/                # Utility scripts
├── data/                   # Raw, processed, and output data
├── outputs/                # Visualizations and models
├── docs/                   # Documentation and papers
└── tests/                  # Unit tests
```

## 🚀 Quick Start

### Installation

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### Pipeline

```bash
# 1. Extract POI features from Overture Maps
python src/data_processing/extract_features.py

# 2. Rasterize S2 cells into 16x16 grids
python src/data_processing/rasterize.py

# 3. Train MAE model
python src/models/mae.py

# 4. Analyze clusters
python src/analysis/compute_profiles.py
python src/analysis/cluster_map.py

# 5. Generate visualizations
python src/visualization/visualize_s2_research.py
```

## 📁 Data Files

- `data/raw/west_java_s2_features.json` - 116-D POI feature vectors per S2 cell
- `data/processed/level12_embeddings.json` - 256-D learned embeddings
- `data/processed/rasterized_s2_images.npz` - Normalized 16×16 grids
- `outputs/visualizations/` - Maps and cluster visualizations

## 🧪 Experiments

Generate synthetic property price dataset and evaluate:

```bash
python scripts/generate_mock_dataset.py
python scripts/property_price_prediction.py
```

## 📚 Documentation

- [Technical Case Study](docs/technical_case_study.md)
- [LinkedIn Post](docs/linkedin_post.md)
- [Original Paper](docs/paper.pdf)

## 🔬 Technical Details

**Architecture**: 6-layer Vision Transformer  
**Masking Ratio**: 75%  
**Embedding Dimension**: 256  
**Grid Size**: 16×16 patches  
**S2 Level**: 12 (~1.27 km² per cell)  

## 📖 Citation

Inspired by:
```
Li, J., Huang, S., Liu, Y., et al. (2024). 
"Self-Supervised Geospatial Embeddings for the Built Environment." 
ACM SIGSPATIAL Conference.
```

## 📄 License

MIT License - See LICENSE file for details

## 🤝 Contributing

Contributions welcome! Please open an issue or submit a pull request.

## 📧 Contact

Muhammad Ayyas - [LinkedIn](https://linkedin.com/in/your-profile)

---

**Built with**: PyTorch • S2Geometry • DuckDB • GeoPandas • scikit-learn
