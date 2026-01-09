### config.py
# Configuration file for PacPlan
# Select level, hyperparameters, rewards, and other settings here.


# ------------------------------
# # Grid / level settings
# ------------------------------
LEVEL_FILE = 'levels/level7.txt'  # choose 7x7, 9x9, or 11x9

LEVELS_LIST = [
    'levels/level1.txt',  
    'levels/level2.txt',
    'levels/level3.txt',
    'levels/level4.txt',
    'levels/level5.txt',
    'levels/level6.txt',
    'levels/level7.txt'
]


# ------------------------------
# Directories
# ------------------------------
QTABLE_DIR = "qtable_levels"     # folder containing Q-table pickles
LEVELS_DIR = "levels"            # folder containing level text files  

# ------------------------------
# Q-Learning Hyperparameters
# ------------------------------
ALPHA = 0.5          # Learning rate
GAMMA = 0.95          # Discount factor
EPSILON = .9       # Initial exploration probability
MIN_EPSILON = 0.1   # Minimum exploration probability
EPSILON_DECAY = 0.995  # Decay rate per episode

# ------------------------------
# Training Parameters
# ------------------------------
N_EPISODES = 10000     # Total episodes for training
MAX_STEPS = 200       # Maximum steps per episode

# ------------------------------
# Rewards
# ------------------------------
REWARD_PELLET = 1     # Reward for eating a pellet
REWARD_GHOST = -5     # Penalty for colliding with a ghost
REWARD_STEP = -0.1    # Penalty per step to encourage efficiency
REWARD_ALL_PELLETS = 10  # Bonus for eating all pellets
REWARD_TIMEOUT = -10  # Penalty for exceeding max steps

# ------------------------------
# Visualization / Rendering
# ------------------------------
VISUAL_DELAY = 200    # Delay per step in ms (Pygame rendering)
VISUAL_DELAY_SPEEDUP = 1  # Speedup factor for faster visualization
PRINT_INTERVAL = 50  # Print training progress every N episodes
SMOOTING_WINDOW_SIZE = N_EPISODES//100  # Window size for smoothing learning curves

# ------------------------------
# Ghost settings
# ------------------------------
GHOST_MODE = 'none'  # options: 'none', 'stationary', 'fixed', 'random', 'greedy'
GHOST_COLOR = (255, 0, 0)  # Red color for gho
N_GHOSTS = 1

