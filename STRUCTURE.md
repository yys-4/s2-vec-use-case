# S2-Vec Project Structure

## Directory Layout

```
s2-vec/
│
├── README.md                          # Project overview and quick start
├── requirements.txt                   # Python dependencies
├── .gitignore                        # Git ignore rules
│
├── docs/                             # 📚 Documentation
│   ├── technical_case_study.md       # Detailed technical write-up
│   ├── linkedin_post.md              # Social media content
│   └── paper.pdf                     # Original S2-Vec research paper
│
├── src/                              # 💻 Source Code
│   ├── __init__.py
│   │
│   ├── data_processing/              # Data pipeline
│   │   ├── __init__.py
│   │   ├── extract_features.py       # Extract POI features from Overture Maps
│   │   └── rasterize.py              # Convert S2 cells to 16x16 grids
│   │
│   ├── models/                       # ML models
│   │   ├── __init__.py
│   │   └── mae.py                    # Masked Autoencoder implementation
│   │
│   ├── analysis/                     # Analysis tools
│   │   ├── __init__.py
│   │   ├── compute_profiles.py       # Cluster profiling
│   │   └── cluster_map.py            # Interactive cluster visualization
│   │
│   └── visualization/                # Visualization tools
│       ├── __init__.py
│       └── visualize_s2_research.py  # Research-quality maps
│
├── scripts/                          # 🛠️ Utility Scripts
│   ├── generate_mock_dataset.py      # Synthetic property price data
│   └── property_price_prediction.py  # Downstream evaluation
│
├── data/                             # 📊 Data Files
│   ├── raw/
│   │   └── west_java_s2_features.json        # 116-D POI features (2.1 MB)
│   │
│   ├── processed/
│   │   ├── rasterized_s2_images.npz          # Normalized grids (265 KB)
│   │   ├── level12_embeddings.json           # 256-D embeddings (31 MB)
│   │   └── feature_mapping.json              # Feature index mapping (2.6 KB)
│   │
│   └── outputs/
│       └── west_java_property_prices.csv     # Synthetic dataset (532 KB)
│
├── outputs/                          # 📈 Generated Outputs
│   ├── visualizations/
│   │   ├── research_style_basemap_output.png # Final publication map (5.9 MB)
│   │   ├── research_style_output.png         # Alternative visualization (1.9 MB)
│   │   └── west_java_clusters.html           # Interactive cluster map (6.2 MB)
│   │
│   └── models/
│       └── (trained model checkpoints)
│
├── tests/                            # 🧪 Tests
│   ├── __init__.py
│   └── test_s2.py                    # S2 geometry tests
│
└── venv/                             # 🐍 Virtual Environment (gitignored)
```

## File Descriptions

### Source Code (`src/`)

#### Data Processing
- **extract_features.py**: Queries Overture Maps via DuckDB to extract POI counts per S2 cell
- **rasterize.py**: Groups Level-12 cells into Level-8 parent grids, normalizes features

#### Models
- **mae.py**: Complete MAE implementation with Vision Transformer encoder/decoder

#### Analysis
- **compute_profiles.py**: K-Means clustering and statistical profiling
- **cluster_map.py**: Generates interactive Folium map with cluster assignments

#### Visualization
- **visualize_s2_research.py**: Creates publication-quality dual-panel figures

### Scripts (`scripts/`)
- **generate_mock_dataset.py**: Synthetic property pricing with spatial+POI signals
- **property_price_prediction.py**: MLP training for baseline vs S2-Vec comparison

### Data Files

#### Raw Data
- POI feature vectors extracted from OpenStreetMap/Overture Maps
- 116 dimensions covering restaurants, schools, hospitals, transportation, etc.

#### Processed Data
- Normalized 16×16 grids ready for MAE training
- Final 256-dimensional embeddings after MAE encoder
- Feature index mapping for interpretability

#### Outputs
- Synthetic property prices for evaluation
- Geographic coordinates and POI scores

### Outputs (`outputs/`)

#### Visualizations
- High-resolution research figures (300 DPI)
- Interactive HTML maps for exploration
- Both density and cluster visualizations

#### Models
- Trained MAE checkpoints
- Embeddings for downstream tasks

## Usage Patterns

### Pipeline Execution
1. Run `extract_features.py` → `raw/`
2. Run `rasterize.py` → `processed/`
3. Run `mae.py` → `processed/` embeddings
4. Run analysis scripts → `outputs/`

### Development
- All modules are importable: `from src.models.mae import MaskedAutoencoderViT`
- Tests use pytest: `pytest tests/`
- Virtual environment isolates dependencies

### Data Management
- Large files (>1MB) are gitignored by default
- Raw data can be regenerated from Overture Maps
- Processed data should be cached for reproducibility

## Notes

- Total project size: ~60 MB (embeddings are largest)
- Python 3.9+ required
- GPU recommended for MAE training (CPU works but slower)
- DuckDB queries require internet connection for Overture Maps
