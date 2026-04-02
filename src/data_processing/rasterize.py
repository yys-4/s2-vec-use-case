import numpy as np
import s2sphere
import json
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def main():
    input_file = 'west_java_s2_features.json'
    logger.info(f"Loading data from {input_file}...")
    with open(input_file, 'r') as f:
        data = json.load(f)
        
    tokens = list(data.keys())
    if not tokens:
        logger.error("No data found.")
        return
        
    num_features = len(data[tokens[0]])
    logger.info(f"Total level 12 cells: {len(tokens)}. Feature dimension: {num_features}")
    
    logger.info("Computing global normalization statistics...")
    feature_matrix = np.array(list(data.values()), dtype=np.float32)
    means = np.mean(feature_matrix, axis=0)
    variances = np.var(feature_matrix, axis=0)
    std_devs = np.sqrt(variances + 1e-8)
    
    normalized_matrix = (feature_matrix - means) / std_devs
    norm_dict = { token: normalized_matrix[idx] for idx, token in enumerate(tokens) }
    
    logger.info("Grouping level 12 cells into level 8 grids (16x16)...")
    images_dict = {}
    
    for token, feature_vec in norm_dict.items():
        cell_id = s2sphere.CellId.from_token(token)
        parent_8 = cell_id.parent(8).to_token()
        
        if parent_8 not in images_dict:
            images_dict[parent_8] = np.zeros((16, 16, num_features), dtype=np.float32)
            
        face, i, j, _ = cell_id.to_face_ij_orientation()
        i_12 = i >> 18
        j_12 = j >> 18
        
        x_local = i_12 % 16
        y_local = 15 - (j_12 % 16)
        images_dict[parent_8][y_local, x_local] = feature_vec
        
    num_images = len(images_dict)
    logger.info(f"Generated {num_images} Level 8 images.")
    
    output_file = 'rasterized_s2_images.npz'
    logger.info(f"Saving dataset to {output_file}...")
    tokens_8 = list(images_dict.keys())
    images = np.array(list(images_dict.values()), dtype=np.float32)
    
    np.savez_compressed(
        output_file, 
        images=images, 
        cell_ids=tokens_8, 
        means=means, 
        variances=variances
    )
    logger.info(f"Successfully saved {images.shape} dataset to {output_file}.")

if __name__ == '__main__':
    main()
