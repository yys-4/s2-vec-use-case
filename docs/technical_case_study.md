# Technical Case Study: S2Vec – Solving Spatial Extrapolation in West Java Property Markets

> [!NOTE]
> **Project Overview**
> Predicting property values is heavily reliant on "location, location, location." Standard baseline models utilizing raw GPS coordinates often fail to account for spatial context (e.g., a luxury subdivision suddenly abutting an industrial zone). S2Vec addresses this by building self-supervised context embeddings over the spatial graph to solve spatial extrapolation problems.

## 1. Introduction & The Spatial Extrapolation Problem
In real estate data science, modeling location purely by exact `(latitude, longitude)` points forces machine learning models to continuously memorize isolated pockets of pricing behavior. When models evaluate areas without training labels, raw distance measurements lead to massive inaccuracies due to "spatial cliffs" (e.g., crossing a river or a major highway can drastically change demographics and prices despite being physical neighbors).

To solve this for the West Java property market, we designed **S2Vec**: a spatial representation pipeline that turns raw POI infrastructure into continuous, semantically aware 256-dimensional embeddings.

## 2. Methodology & Pipeline

1. **Geospatial Feature Extraction:** We segmented West Java into S2 Level 12 spatial cells. Using OpenStreetMap / Overture Maps data, we aggregated a 116-dimensional vector for each cell capturing counts of Points of Interest (POIs) such as `banks`, `hospitals`, `restaurants`, and `schools`.
2. **Rasterization:** Instead of treating S2 cells as unstructured sets, we grouped patches into 16x16 grids (akin to Level 8 macro-regions), transforming raw geography into structured grids ready for computer vision models.
3. **Masked Autoencoder (MAE) Pre-training:** We trained a 6-layer Vision Transformer (ViT) with a 75% random masking strategy. By forcing the network to predict the 116 POI categories of masked geographic areas using only their unmasked neighbors, the MAE inherently learned deep semantic relationships (e.g., clusters with malls usually also feature banks and dense roads).
4. **Embedding Generation:** The trained MAE encoder produced a robust 256-dimensional semantic vector for all 6,126 S2 Level 12 cells in West Java.

## 3. Cluster Profiling: Uncovering Semantic Context
To evaluate whether our MAE successfully learned geographic context, we applied K-Means clustering ($k=8$) to the extracted 256-D S2Vec embeddings. Instead of clustering purely by spatial proximity, distinct typologies emerged. 

Below are select **Cluster Profiles** showcasing the average POI counts per cell:

> [!IMPORTANT]  
> **Cell Context Validated**  
> We confirmed that **CBD Bandung** and **CBD Bekasi** (geographically $>100km$ apart) were mathematically mapped to the *exact same cluster (Cluster 0)* due to their identical urban signatures.

### Cluster 0: High-Density Commercial Core (CBDs)
*The economic engines of West Java, representing major city centers like Central Bandung and Bekasi.*
- **Size:** 152 cells
- **Restaurants:** 101.1
- **Schools:** 26.6
- **Hospitals / Clinics:** 25.6
- **Shopping Centers:** 12.0
- **Banks:** 8.1
- **Transportation Nodes:** 6.7

### Cluster 7: Established High-Density Urban Residential
*Dense residential neighborhoods bordering major thoroughfares, acting as support hubs for the commercial cores.*
- **Size:** 273 cells
- **Restaurants:** 16.8
- **Schools:** 8.2
- **Hospitals / Clinics:** 4.4
- **Shopping Centers:** 2.1
- **Banks:** 0.66

### Cluster 3: Suburban Residential & Emerging Typologies
*Standard suburban sprawl typifying newer development rings and satellite cities.*
- **Size:** 167 cells
- **Restaurants:** 14.9
- **Schools:** 6.7
- **Hospitals / Clinics:** 3.9
- **Shopping Centers:** 2.1

### Cluster 1: Rural & Agricultural Hinterlands
*Undeveloped or agricultural terrain comprising the vast majority of West Java's physical size.*
- **Size:** 3,908 cells (Nearly 64% of area)
- **Restaurants:** 0.45
- **Schools:** 0.55
- **Hospitals / Clinics:** 0.16
- **Shopping Centers & Banks:** ~0.0

## 4. Downstream Evaluation: Predicting Property Prices
With embeddings representing rich spatial context (capturing both proximity and topological density), we trained a massive Multi-Layer Perceptron (MLP) on a locally generated, multi-center property pricing dataset with deliberately heavy noise ($\sigma_{log} = 0.4$).

* **Baseline (Raw GPS Only):** The model struggled with spatial cliffs, plateauing at an $R^2$ of **0.4971** and a Mean Absolute Error (MAE) of **~300.5 Million IDR**.
* **S2Vec Embeddings (256-D):** The spatial context allowed the MLP to extrapolate seamlessly across unobserved regions linking similar POI structures, pushing $R^2$ to **0.7709** and dropping the MAE to **~200.9 Million IDR**.

## 5. Conclusion
By treating geography not merely as points on a map but as a structured graph of human infrastructure, **S2Vec** demonstrates that utilizing Self-Supervised Vision Transformers on S2 geometries successfully solves the spatial extrapolation problem. This empowers PropTech platforms to algorithmically appraise real estate more reliably across entirely untested geographic sectors based on systemic urban similarity.
