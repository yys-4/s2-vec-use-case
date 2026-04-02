import s2sphere
import json
import numpy as np

def main():
    with open('west_java_s2_features.json', 'r') as f:
        data = json.load(f)
    print(f"Loaded {len(data)} Level 12 cells.")
    
    # We want to group by Level 8 cell
    level_8_groups = {}
    for token in list(data.keys())[:100]:
        cell_id = s2sphere.CellId.from_token(token)
        parent_8 = cell_id.parent(8).to_token()
        if parent_8 not in level_8_groups:
            level_8_groups[parent_8] = []
        
        face, i, j, _ = cell_id.to_face_ij_orientation()
        i_12 = i >> 18
        j_12 = j >> 18
        x = i_12 % 16
        y = 15 - (j_12 % 16)
        level_8_groups[parent_8].append((token, x, y))
        
    for k, v in list(level_8_groups.items())[:2]:
        print(k, v)

if __name__ == '__main__':
    main()
