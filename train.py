### train.py
# This script trains the Agent
# It saves the Q-table and graphs of the learning curves and evaluation results

import numpy as np
import pygame
import pickle
import matplotlib.pyplot as plt
from env.pacman_env import PacManEnv
from agents.tabular_agent import TabularAgent
from config import *

# ------------------------------
# Optional visualization
# ------------------------------
VISUALIZE = False  # set True to see Pygame rendering
GREEDY_INTERVAL = 50  # evaluate greedy policy every N episodes

print(f"\n=== Training on level: {LEVEL_FILE} ===")

# ------------------------------
# Initialize environment and agent
# ------------------------------
env = PacManEnv(LEVEL_FILE)
agent = TabularAgent(n_actions=env.n_actions, alpha=ALPHA, gamma=GAMMA, epsilon=EPSILON)

episode_rewards = []
greedy_rewards = []

# ------------------------------
# Training loop
# ------------------------------
for episode in range(N_EPISODES):
    state = env.reset()
    done = False
    total_reward = 0

    while not done:
        # Visualize
        if VISUALIZE:
            env.render_pygame()
            pygame.time.delay(VISUAL_DELAY_SPEEDUP)

        # Choose action
        action = agent.choose_action(tuple(state))  # tuple for dictionary

        # Take step
        next_state, reward, done = env.step(action)

        # Update Q-table
        agent.update(tuple(state), action, reward, tuple(next_state))

        state = next_state
        total_reward += reward

        # Handle Pygame quit
        if VISUALIZE:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    done = True
                    pygame.quit()
                    exit()

    episode_rewards.append(total_reward)

    # ------------------------------
    # Greedy evaluation every GREEDY_INTERVAL episodes
    # ------------------------------
    if episode % GREEDY_INTERVAL == 0:
        state_eval = env.reset()
        done_eval = False
        total_reward_eval = 0
        while not done_eval:
            action_eval = agent.choose_action(tuple(state_eval), explore=False)
            state_eval, reward_eval, done_eval = env.step(action_eval)
            total_reward_eval += reward_eval
        greedy_rewards.append(total_reward_eval)
    else:
        greedy_rewards.append(np.nan)  # placeholder for alignment

    # Print progress
    if episode % PRINT_INTERVAL == 0:
        print(f"Episode {episode}, reward: {total_reward}, epsilon: {agent.epsilon:.2f}")

    # Decay epsilon
    agent.epsilon = max(MIN_EPSILON, agent.epsilon * EPSILON_DECAY)

# ------------------------------
# Save Q-table
# ------------------------------
qtable_file = f"qtable_{LEVEL_FILE.replace('.txt','')}.pkl"
with open(qtable_file, 'wb') as f:
    pickle.dump(agent.Q, f)
print(f"Q-table saved to {qtable_file}")

# ------------------------------
# Plot learning curves (raw)
# ------------------------------
plt.figure()
plt.plot(episode_rewards, label="Exploration")
plt.plot(greedy_rewards, label="Greedy eval", color='orange', linestyle='--')
plt.xlabel("Episode")
plt.ylabel("Total Reward")
plt.title(f"Learning Curve - {LEVEL_FILE}")
plt.legend()
plt.savefig(f"learning_curve_{LEVEL_FILE.replace('.txt','')}.png")
plt.close()
print("Raw learning curve saved.")

# ------------------------------
# Plot smoothed learning curves
# ------------------------------
window_size = SMOOTING_WINDOW_SIZE
smoothed_rewards = np.convolve(episode_rewards, np.ones(window_size)/window_size, mode='valid')

# Smooth greedy rewards, interpolate NaNs
greedy_smoothed = np.copy(greedy_rewards)
nan_indices = np.isnan(greedy_smoothed)
greedy_smoothed[nan_indices] = np.interp(
    np.flatnonzero(nan_indices),
    np.flatnonzero(~nan_indices),
    greedy_smoothed[~nan_indices]
)
greedy_smoothed = np.convolve(greedy_smoothed, np.ones(window_size)/window_size, mode='valid')

plt.figure()
plt.plot(smoothed_rewards, label=f"Smoothed Exploration (window={window_size})", color='blue', linestyle='--', alpha=0.7)
plt.plot(greedy_smoothed, label="Smoothed Greedy eval", color='green', linestyle='-')
plt.xlabel("Episode")
plt.ylabel("Total Reward")
plt.title(f"Smoothed Learning Curve - {LEVEL_FILE}")
plt.legend()
plt.savefig(f"learning_curve_smoothed_{LEVEL_FILE.replace('.txt','')}.png")
plt.close()
print("Smoothed learning curve saved.")

print("\n=== Training completed for this level! ===")
