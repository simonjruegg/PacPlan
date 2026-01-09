### play_manually.py

# This script allows a human player to control Pac-Man manually using Arrow keys
# To change the level, or adjust the amount of steps, modify config.py


import pygame
from env.pacman_env import PacManEnv
from config import *

# Map keys to actions
KEY_ACTIONS = {
    pygame.K_UP: 0,
    pygame.K_DOWN: 1,
    pygame.K_LEFT: 2,
    pygame.K_RIGHT: 3
}

# Initialize environment
env = PacManEnv(LEVEL_FILE)
state = env.reset()
done = False

clock = pygame.time.Clock()  # Control FPS

while not done:
    env.render_pygame()  # Draw the current state

    action = None
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            done = True
        elif event.type == pygame.KEYDOWN:
            if event.key in KEY_ACTIONS:
                action = KEY_ACTIONS[event.key]

    if action is not None:
        state, reward, done = env.step(action)
        print(f"Reward: {reward}")

    clock.tick(10)  # 10 FPS

pygame.quit()
