import json
import random
import pandas as pd
import numpy as np
import s2sphere

# West Java property pricing centers
CENTERS = [
    (-6.9147, 107.6098),  # Bandung
    (-6.2383, 106.9756),  # Bekasi
    (-6.5971, 106.7932)   # Bogor
]

# SHPR Q4 2025 Property Index
SHPR_KECIL = 1.1383
SHPR_MENENGAH = 1.1357
SHPR_BESAR = 1.0807

def get_distance(lat1, lon1, lat2, lon2):
    """Calculate equirectangular distance approximation in km."""
    lat1_rad, lon1_rad = np.radians(lat1), np.radians(lon1)
    lat2_rad, lon2_rad = np.radians(lat2), np.radians(lon2)
    R = 6371
    x = (lon2_rad - lon1_rad) * np.cos(0.5 * (lat1_rad + lat2_rad))
    y = lat2_rad - lat1_rad
    return R * np.sqrt(x*x + y*y)

def main():
    print("Loading valid S2 cells from embeddings...")
    with open('level12_embeddings.json', 'r') as f:
        embeddings = json.load(f)
    
    s2_tokens = list(embeddings.keys())
    print(f"Loaded {len(s2_tokens)} S2 cell tokens.")

    with open('west_java_s2_features.json', 'r') as f:
        features_dict = json.load(f)

    data = []
    
    for token in s2_tokens:
        cell_id = s2sphere.CellId.from_token(token)
        lat_lng = cell_id.to_lat_lng()
        lat = lat_lng.lat().degrees
        lon = lat_lng.lng().degrees
        
        dist_km = min(get_distance(lat, lon, c_lat, c_lon) for c_lat, c_lon in CENTERS)
        
        poi_score = 0
        if token in features_dict:
            features = features_dict[token]
            if isinstance(features, list) and len(features) > 0:
                poi_score = np.sum(features)
        
        rand_val = random.random()
        if rand_val < 0.5:
            ptype = 'kecil'
            base_price = 300000000 * SHPR_KECIL
        elif rand_val < 0.85:
            ptype = 'menengah'
            base_price = 700000000 * SHPR_MENENGAH
        else:
            ptype = 'besar'
            base_price = 1500000000 * SHPR_BESAR

        dist_penalty_factor = 0.5 ** (dist_km / 15.0)
        poi_bonus = poi_score * 5000000
        
        core_price = (base_price * dist_penalty_factor) + poi_bonus
        noise = np.random.lognormal(mean=0.0, sigma=0.4)
        final_price = core_price * noise
        final_price = max(100000000, final_price)  
        
        data.append({
            's2_token': token,
            'latitude': lat,
            'longitude': lon,
            'property_type': ptype,
            'price_idr': final_price,
            'distance_to_center_km': dist_km,
            'poi_score': poi_score
        })
        
    df = pd.DataFrame(data)
    df.to_csv('west_java_property_prices.csv', index=False)
    print("Generated mock dataset: west_java_property_prices.csv")
    print(df.head())

if __name__ == '__main__':
    main()
