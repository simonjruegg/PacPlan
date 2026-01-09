### pacman_env.py
# Environment for Pac-Man game

import numpy as np
import pygame
import time
from utils import load_level  # we’ll write this next
from config import *
import random




class PacManEnv:
    def __init__(self, level_file):
        # Load level grid
        self.grid = load_level(level_file)
        self.grid_size = self.grid.shape
        self.actions = ['UP', 'DOWN', 'LEFT', 'RIGHT']
        self.n_actions = len(self.actions)
        self.reset()
        self.ghosts = []  # No ghosts for now
        self.chase_range = 5  # ghosts start chasing if player is within 5 tiles
        self.ghost_prev_moves = [(0, 0) for _ in self.ghosts]  # initialize previous moves

    def reset(self):
        # Pac-Man start position
        pac_pos = np.argwhere(self.grid == 4)
        if len(pac_pos) == 0:
            raise ValueError("Level has no Pac-Man start (P)")
        self.pac_pos = pac_pos[0].tolist()

        # Pellets
        self.pellets = (self.grid == 1).astype(int)
        self.steps = 0

        # Ghost positions
        ghost_pos = np.argwhere(self.grid == 3)
        self.ghosts = [pos.tolist() for pos in ghost_pos]

        # Initialize previous moves **after ghosts are created**
        self.ghost_prev_moves = [(0, 0) for _ in self.ghosts]
        return self._get_state()

    def _get_state(self):
        """
        Returns a tuple:
        (pac_row, pac_col, pellet_0, pellet_1, ..., ghost0_row, ghost0_col, ghost1_row, ghost1_col, ...)
        Pellet vector includes all non-wall cells in row-major order.
        Ghost positions are included in fixed order.
        """
        # Precompute pellet positions if not already
        if not hasattr(self, 'pellet_positions'):
            self.pellet_positions = [(i,j) for i in range(self.grid_size[0])
                                            for j in range(self.grid_size[1])
                                            if self.grid[i,j] != 2]  # skip walls

        # Flatten pellets into a vector
        pellet_vector = [self.pellets[i,j] for (i,j) in self.pellet_positions]

        # Flatten ghost positions into a vector
        ghosts_vector = [coord for ghost in self.ghosts for coord in ghost]  # row-major order

        # Combine Pac-Man position + pellets + ghosts
        return (self.pac_pos[0], self.pac_pos[1], *pellet_vector, *ghosts_vector)

    def step(self, action):
        # ------------------------------
        # Store previous positions
        # ------------------------------
        prev_pac = tuple(self.pac_pos)
        prev_ghosts = self.ghosts.copy()

        # ------------------------------
        # Move Pac-Man
        # ------------------------------
        x, y = self.pac_pos
        if action == 0 and self.grid[x-1, y] != 2:  # UP
            x -= 1
        elif action == 1 and self.grid[x+1, y] != 2:  # DOWN
            x += 1
        elif action == 2 and self.grid[x, y-1] != 2:  # LEFT
            y -= 1
        elif action == 3 and self.grid[x, y+1] != 2:  # RIGHT
            y += 1

        self.pac_pos = [x, y]
        
        # ------------------------------
        # Rewards
        # ------------------------------
        done = False
        reward = 0
        # step penalty
        reward += REWARD_STEP
        # check for pellet
        if self.pellets[x, y] == 1:
            reward += REWARD_PELLET
            self.pellets[x, y] = 0
        self.steps += 1
    
        # collision detection with ghosts
        self.move_ghosts()
        # 1. Pac-Man lands on ghost
        if tuple(self.pac_pos) in self.ghosts:
            reward += REWARD_GHOST
            done = True
        # 2. Ghost moves into Pac-Man's previous square (crossing collision)
        elif prev_pac in self.ghosts and tuple(self.pac_pos) in prev_ghosts:
            reward += REWARD_GHOST
            done = True
        # Check for all pellets eaten
        if np.sum(self.pellets) == 0:
            reward += REWARD_ALL_PELLETS
            done = True
        # Check for timeout
        if self.steps >= MAX_STEPS:
            reward += REWARD_TIMEOUT
            done = True

        return self._get_state(), reward, done
       
    def move_ghosts(self):
        """
        Move each ghost randomly or chase the player if in range,
        avoiding direct 180° turns unless no other option exists.
        """
        new_positions = []
        new_directions = []

        px, py = self.pac_pos  # player's position

        for i, (gx, gy) in enumerate(self.ghosts):
            neighbors = []
            directions = []

            # Possible moves: left, right, up, down
            for dx, dy in [(-1,0),(1,0),(0,-1),(0,1)]:
                nx, ny = gx + dx, gy + dy
                if 0 <= nx < self.grid_size[0] and 0 <= ny < self.grid_size[1]:
                    if self.grid[nx, ny] != 2:  # not a wall
                        neighbors.append((nx, ny))
                        directions.append((dx, dy))

            if hasattr(self, "ghost_prev_moves"):
                prev_dx, prev_dy = self.ghost_prev_moves[i]
                # Filter out reverse move
                filtered_neighbors = []
                filtered_directions = []
                for (n, d) in zip(neighbors, directions):
                    if d != (-prev_dx, -prev_dy):
                        filtered_neighbors.append(n)
                        filtered_directions.append(d)

                # Use filtered list if not empty, else allow reverse
                if filtered_neighbors:
                    neighbors, directions = filtered_neighbors, filtered_directions

            # If player is in chase range, pick neighbor that reduces distance
            if neighbors and abs(gx - px) + abs(gy - py) <= self.chase_range:
                # Calculate Manhattan distance to player for each neighbor
                distances = [abs(nx - px) + abs(ny - py) for (nx, ny) in neighbors]
                min_dist = min(distances)
                # Pick all moves that reduce distance
                best_moves = [idx for idx, d in enumerate(distances) if d == min_dist]
                # Randomly pick among best moves
                idx = np.random.choice(best_moves)
                # add a small random chance to not chase
                if random.randint(0, 3) < 1:  # 25% chance to not chase
                    idx = np.random.randint(len(neighbors))
            elif neighbors:
                # Random movement if not chasing
                idx = np.random.randint(len(neighbors))
            else:
                # Stay in place if blocked
                idx = None

            if idx is not None:
                new_positions.append(neighbors[idx])
                new_directions.append(directions[idx])
            else:
                new_positions.append((gx, gy))
                new_directions.append((0, 0))

        self.ghosts = new_positions
        self.ghost_prev_moves = new_directions

    def render_text(self):
        # Text-based visualization
        grid_disp = np.full(self.grid_size, ' ')
        # Walls
        grid_disp[self.grid==2] = 'W'
        # Pellets
        grid_disp[self.pellets==1] = '.'
        # Pac-Man
        grid_disp[self.pac_pos[0], self.pac_pos[1]] = 'P'
        print('\n'.join([' '.join(row) for row in grid_disp]))
        print()

    def render_pygame(self):
        # Colors for Pygame
        PAC_COLOR = (255, 255, 0)
        PELLET_COLOR = (255, 255, 255)
        WALL_COLOR = (100, 100, 100)
        GHOST_COLOR = (255, 0, 0)
        BG_COLOR = (0, 0, 0)
        TIMER_COLOR = (255, 255, 255)  # white

        CELL_SIZE = 40

        # Initialize Pygame if not already
        if not hasattr(self, 'screen'):
            pygame.init()
            width = self.grid_size[1] * CELL_SIZE
            height = self.grid_size[0] * CELL_SIZE + 40  # extra space for timer
            self.screen = pygame.display.set_mode((width, height))
            pygame.display.set_caption("Pac-Man RL")
            self.font = pygame.font.SysFont(None, 30)  # font for timer

        # Fill background
        self.screen.fill(BG_COLOR)

        # Draw grid
        for i in range(self.grid_size[0]):
            for j in range(self.grid_size[1]):
                rect = pygame.Rect(j*CELL_SIZE, i*CELL_SIZE, CELL_SIZE, CELL_SIZE)

                # Wall
                if self.grid[i,j] == 2:
                    pygame.draw.rect(self.screen, WALL_COLOR, rect)
                # Pellet
                elif self.pellets[i,j] == 1:
                    pygame.draw.circle(self.screen, PELLET_COLOR, rect.center, 5)

        # Draw Pac-Man
        pac_rect = pygame.Rect(self.pac_pos[1]*CELL_SIZE, self.pac_pos[0]*CELL_SIZE, CELL_SIZE, CELL_SIZE)
        pygame.draw.circle(self.screen, PAC_COLOR, pac_rect.center, CELL_SIZE//2 - 2)

        # Draw ghosts
        for gx, gy in self.ghosts:
            ghost_rect = pygame.Rect(gy*CELL_SIZE, gx*CELL_SIZE, CELL_SIZE, CELL_SIZE)
            pygame.draw.circle(self.screen, GHOST_COLOR, ghost_rect.center, CELL_SIZE//2 - 2)

        # ------------------------------
        # Draw timer
        # ------------------------------
        timer_value = max(0, MAX_STEPS - self.steps)  # countdown
        timer_text = self.font.render(f"Steps left: {timer_value}", True, TIMER_COLOR)
        self.screen.blit(timer_text, (5, self.grid_size[0]*CELL_SIZE + 5))

        # Update display
        pygame.display.flip()
