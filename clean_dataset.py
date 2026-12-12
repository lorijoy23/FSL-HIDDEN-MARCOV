import os
import numpy as np

dataset_dir = "dataset_enhanced"
removed_count = 0
kept_count = 0

for root, dirs, files in os.walk(dataset_dir):
    for file in files:
        if file.endswith(".npy"):
            path = os.path.join(root, file)
            try:
                data = np.load(path)
                # Burahin kapag HINDI 129-D ang feature dimension
                if data.ndim == 2 and data.shape[1] != 129:
                    os.remove(path)
                    removed_count += 1
                else:
                    kept_count += 1
            except Exception as e:
                print(f"Error reading {path}: {e}")

print(f" Done! seccesfully removed {removed_count} the 63-D files. only {kept_count} 129-D files left in the dataset .")