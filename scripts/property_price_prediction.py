import sys
import json
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.preprocessing import StandardScaler

def get_distance(lat1, lon1, lat2, lon2):
    """Calculate equirectangular distance approximation in km."""
    lat1_rad, lon1_rad = np.radians(lat1), np.radians(lon1)
    lat2_rad, lon2_rad = np.radians(lat2), np.radians(lon2)
    R = 6371
    x = (lon2_rad - lon1_rad) * np.cos(0.5 * (lat1_rad + lat2_rad))
    y = lat2_rad - lat1_rad
    return R * np.sqrt(x*x + y*y)

def main():
    print("Loading data...")
    try:
        df = pd.read_csv('west_java_property_prices.csv')
    except Exception as e:
        print("Dataset not found. Please run generate_mock_dataset.py first.", e)
        sys.exit(1)
        
    print(f"Loaded {len(df)} properties.")
    
    with open('level12_embeddings.json', 'r') as f:
        embeddings = json.load(f)
        
    TRAIN_ZONES = [(-6.9147, 107.6098), (-6.5971, 106.7932)]
    TEST_ZONES = [(-6.7320, 108.5523), (-6.9275, 106.9256)]
    
    train_mask = []
    test_mask = []
    for _, row in df.iterrows():
        lat, lon = row['latitude'], row['longitude']
        min_train_dist = min(get_distance(lat, lon, c_lat, c_lon) for c_lat, c_lon in TRAIN_ZONES)
        min_test_dist = min(get_distance(lat, lon, c_lat, c_lon) for c_lat, c_lon in TEST_ZONES)
        if min_train_dist <= 40:
            train_mask.append(True)
            test_mask.append(False)
        elif min_test_dist <= 40:
            train_mask.append(False)
            test_mask.append(True)
        else:
            train_mask.append(False)
            test_mask.append(False)
            
    df_train = df[train_mask].copy()
    df_test = df[test_mask].copy()
    print(f"Spatial Split: {len(df_train)} Train (Bandung/Bogor), {len(df_test)} Test (Cirebon/Sukabumi)")
    
    def prep_data(data_df):
        X_base = data_df[['latitude', 'longitude']].values
        y_vals = data_df['price_idr'].values
        X_emb = np.array([embeddings[t] for t in data_df['s2_token']])
        return X_base, X_emb, y_vals
        
    X_train_base, X_train_emb, y_train = prep_data(df_train)
    X_test_base, X_test_emb, y_test = prep_data(df_test)
    
    # Scale inputs/outputs
    scaler_y = StandardScaler()
    y_train_sc = scaler_y.fit_transform(y_train.reshape(-1, 1)).ravel()
    y_test_sc = scaler_y.transform(y_test.reshape(-1, 1)).ravel()
    
    scaler_base = StandardScaler()
    X_train_base_sc = scaler_base.fit_transform(X_train_base)
    X_test_base_sc = scaler_base.transform(X_test_base)
    
    scaler_emb = StandardScaler()
    X_train_emb_sc = scaler_emb.fit_transform(X_train_emb)
    X_test_emb_sc = scaler_emb.transform(X_test_emb)
    
    print("\n--- Training Baseline Model (Coordinates only) ---")
    base_mlp = MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=500, random_state=42, early_stopping=True)
    base_mlp.fit(X_train_base_sc, y_train_sc)
    
    base_preds_sc = base_mlp.predict(X_test_base_sc)
    base_preds = scaler_y.inverse_transform(base_preds_sc.reshape(-1, 1)).ravel()
    
    base_r2 = r2_score(y_test, base_preds)
    base_mae = mean_absolute_error(y_test, base_preds)
    print(f"Baseline R^2: {base_r2:.4f}")
    print(f"Baseline MAE: {base_mae:,.2f} IDR")
    
    # S2Vec Model: MLP on Embeddings
    print("\n--- Training S2Vec Model (256-d Embeddings) ---")
    emb_mlp = MLPRegressor(hidden_layer_sizes=(128, 64), max_iter=500, random_state=42, early_stopping=True)
    emb_mlp.fit(X_train_emb_sc, y_train_sc)
    
    emb_preds_sc = emb_mlp.predict(X_test_emb_sc)
    emb_preds = scaler_y.inverse_transform(emb_preds_sc.reshape(-1, 1)).ravel()
    
    emb_r2 = r2_score(y_test, emb_preds)
    emb_mae = mean_absolute_error(y_test, emb_preds)
    print(f"S2Vec R^2: {emb_r2:.4f}")
    print(f"S2Vec MAE: {emb_mae:,.2f} IDR")
    
    r2_improvement = (emb_r2 - base_r2)
    print(f"\nImprovement: +{r2_improvement:.4f} R^2 score for S2Vec")

if __name__ == '__main__':
    main()
