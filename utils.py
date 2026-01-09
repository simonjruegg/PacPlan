### utils.py
# used to load level file from text into numpy array

import numpy as np

def load_level(file_path):
    mapping = {'W': 2, '.': 1, 'P': 4, 'G': 3, ' ': 0}
    with open(file_path,'r') as f:
        lines = f.read().splitlines()
    grid = np.array([[mapping[ch] for ch in line] for line in lines], dtype=int)  # <-- add dtype=int
    return grid
