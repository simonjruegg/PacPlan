### visualizer.py
# This script visualizes the greedy evaluation of a trained Tabular Q-Learning agent


import os
import pygame
import pickle
from env.pacman_env import PacManEnv
from agents.tabular_agent import TabularAgent
from config import *

# initialize Pygame
pygame.init()
# ------------------------------
# Derive Q-table file path from LEVEL_NAME
# ------------------------------¨
LEVEL_NAME = LEVEL_FILE.split('/')[-1]  # get filename from Config file
qtable_file = os.path.join(QTABLE_DIR, f"{LEVEL_NAME.replace('.txt','')}.pkl")
level_file = os.path.join(LEVELS_DIR, LEVEL_NAME)

if not os.path.exists(level_file):
    raise FileNotFoundError(f"Level file not found: {level_file}")
if not os.path.exists(qtable_file):
    raise FileNotFoundError(f"Q-table file not found: {qtable_file}")

# ------------------------------
# Load environment and agent
# ------------------------------
env = PacManEnv(level_file)
agent = TabularAgent(n_actions=env.n_actions, alpha=ALPHA, gamma=GAMMA, epsilon=0)  # greedy
with open(qtable_file, 'rb') as f:
    agent.Q = pickle.load(f)

print(f"Loaded Q-table for {LEVEL_NAME} with {len(agent.Q)} states")

# ------------------------------
# Reset environment and render first frame
# ------------------------------
state = env.reset()
env.render_pygame()         # draw initial state
pygame.display.flip()       # force update
pygame.time.delay(500)      # small delay so window actually opens

done = False
total_reward = 0
steps = 0

print("\nStarting evaluation... Close the window to exit.")

# ------------------------------
# Main evaluation loop
# ------------------------------
while not done:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            done = True

    # Choose greedy action
    action = agent.choose_action(tuple(state), explore=False)
    state, reward, done_step = env.step(action)
    total_reward += reward
    steps += 1

    # If the environment signals done, exit loop
    if done_step:
        done = True

    # Render current frame
    env.render_pygame()
    pygame.display.flip()       # force Pygame to update the window
    pygame.time.delay(VISUAL_DELAY)  # adjust speed

print(f"\nEvaluation complete! Total reward: {total_reward}, Steps taken: {steps}")

# ------------------------------
# Quit Pygame
# ------------------------------
pygame.quit()
