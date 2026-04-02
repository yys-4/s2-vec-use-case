import duckdb
import s2sphere
import json
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# West Java Bounding Box
BBOX_XMIN = 106.3629
BBOX_YMIN = -7.8206
BBOX_XMAX = 108.8358
BBOX_YMAX = -5.9229

# S2 Level
S2_LEVEL = 12
FEATURE_DIM = 116

def get_s2_cell_id(lat, lng, level):
    p = s2sphere.LatLng.from_degrees(lat, lng)
    cell = s2sphere.CellId.from_lat_lng(p)
    return cell.parent(level).to_token()

def main():
    logger.info("Connecting to DuckDB...")
    con = duckdb.connect()
    con.execute("INSTALL spatial; INSTALL httpfs; LOAD spatial; LOAD httpfs;")
    con.execute("SET s3_region = 'us-west-2';")
    
    logger.info("Fetching latest Overture release...")
    con.execute("SET VARIABLE latest = (SELECT latest FROM 'https://stac.overturemaps.org/catalog.json');")

    logger.info("Querying Places (POIs)...")
    places_query = f"""
    SELECT 
        categories.primary as category, 
        ST_X(geometry) as lon, 
        ST_Y(geometry) as lat
    FROM read_parquet('s3://overturemaps-us-west-2/release/' || getvariable('latest') || '/theme=places/type=place/*', filename=true, hive_partitioning=1)
    WHERE bbox.xmin <= {BBOX_XMAX}
      AND bbox.xmax >= {BBOX_XMIN}
      AND bbox.ymin <= {BBOX_YMAX}
      AND bbox.ymax >= {BBOX_YMIN}
    """
    
    try:
        places_df = con.query(places_query).to_df()
        logger.info(f"Retrieved {len(places_df)} places.")
    except Exception as e:
        logger.error(f"Error querying places: {e}")
        places_df = None

    logger.info("Querying Transportation (Roads)...")
    roads_query = f"""
    SELECT 
        subtype as road_type, 
        ST_X(ST_Centroid(geometry)) as lon,
        ST_Y(ST_Centroid(geometry)) as lat
    FROM read_parquet('s3://overturemaps-us-west-2/release/' || getvariable('latest') || '/theme=transportation/type=segment/*', filename=true, hive_partitioning=1)
    WHERE bbox.xmin <= {BBOX_XMAX}
      AND bbox.xmax >= {BBOX_XMIN}
      AND bbox.ymin <= {BBOX_YMAX}
      AND bbox.ymax >= {BBOX_YMIN}
    """
    
    try:
        roads_df = con.query(roads_query).to_df()
        logger.info(f"Retrieved {len(roads_df)} roads.")
    except Exception as e:
        logger.error(f"Error querying roads: {e}")
        roads_df = None

    cell_features = {}
    feature_mapping = {}
    next_idx = 0
    
    def get_feature_idx(feat_name):
        nonlocal next_idx
        if feat_name not in feature_mapping:
            if next_idx < FEATURE_DIM:
                feature_mapping[feat_name] = next_idx
                next_idx += 1
            else:
                return -1
        return feature_mapping[feat_name]

    if places_df is not None:
        for _, row in places_df.iterrows():
            cat = row['category']
            if not cat:
                cat = 'unknown_poi'
            lat, lon = row['lat'], row['lon']
            try:
                cell_id = get_s2_cell_id(lat, lon, S2_LEVEL)
                idx = get_feature_idx(cat)
                if idx >= 0:
                    if cell_id not in cell_features:
                        cell_features[cell_id] = [0] * FEATURE_DIM
                    cell_features[cell_id][idx] += 1
            except:
                pass

    if roads_df is not None:
        for _, row in roads_df.iterrows():
            rtype = row['road_type']
            if not rtype:
                rtype = 'unknown_road'
            lat, lon = row['lat'], row['lon']
            try:
                cell_id = get_s2_cell_id(lat, lon, S2_LEVEL)
                idx = get_feature_idx(f"road_{rtype}")
                if idx >= 0:
                    if cell_id not in cell_features:
                        cell_features[cell_id] = [0] * FEATURE_DIM
                    cell_features[cell_id][idx] += 1
            except:
                pass
                
    for cell_id in cell_features:
        assert len(cell_features[cell_id]) == FEATURE_DIM

    output_path = "west_java_s2_features.json"
    with open(output_path, "w") as f:
        json.dump(cell_features, f)
        
    logger.info(f"Saved features for {len(cell_features)} S2 cells to {output_path}")
    
    with open("feature_mapping.json", "w") as f:
        json.dump(feature_mapping, f)

if __name__ == "__main__":
    main()
