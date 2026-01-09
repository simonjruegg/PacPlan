# PacPlan – Tabular Reinforcement Learning for Pacman

This project implements a **tabular reinforcement learning agent (Q-learning)** to solve Pacman levels.
The agent is trained on grid-based Pacman environments and can be evaluated or played manually using Pygame.

---

## 📁 Project Structure


 * [agents](./agents) 
   * [tabular_agent.py](./agents/tabular_agent.py)
 * [env](./env)
   * [pacman_env.py](./env/pacman_env.py)
 * [learning_curve_levels](./learning_curve_levels)
 * [learning_curve_smoothed_levels](./learning_curve_smoothed_levels)
 * [levels](./levels)
 * [qtable_levels](./qtable_levels)
 * [config.py](./config.py)
 * [play_manually.py](./play_manually.py)
 * [train.py](./train.py)
 * [utils.py](./utils.py)
 * [visualizer.py](./visualizer.py)
 * [requirements.txt](./requirements.txt)
 * [README.md](./README.md)


---

## ⚙️ Installation

1. Create a virtual environment (optional but recommended)
2. Install dependencies:

```bash
pip install -r requirements.txt
```

## 🎮 Levels

Levels are stored as .txt files in the levels/ folder. The first couple levels contain no ghosts

W = Wall, . = Pellet, P = PacMan, G = Ghost

It is possible to create your own level as a .txt file
Dont forget to add it to LEVEL_FILE in config.py

This allows easy experimentation with new layouts.

## 🧠 Training the Agent

To train the agent on a single level, edit LEVEL_FILE in config.py (as well as the desired parameters) and run:
```bash
python train.py
```

This will:
- Train a Q-learning agent
- Save the Q-table to qtable_levels/
- Save learning curves to learning_curve_levels/
- Save smoothed curves to learning_curve_smoothed_levels/

Training behavior is controlled via config.py:

- Learning rate (ALPHA)
- Discount factor (GAMMA)
- Exploration (EPSILON, decay, minimum)
- Rewards
- Number of episodes
- Visualization speed

## 📈 Learning Curves

Two types of learning curves are saved automatically:
- Raw reward curves (learning_curve_levels/)
- Smoothed curves using a moving average (learning_curve_smoothed_levels/)

These help visualize convergence and stability during training.

## 👀 Evaluating a Trained Agent

To visualize a trained agent (no exploration) with Pygame:
```bash
python visualizer.py
```

Select a saved Q-table, The corresponding level is loaded automatically

The agent acts greedily (epsilon = 0)

Pygame visualization shows the agent’s behavior

## 🕹 Manual Play

To manually play a level (for testing or debugging):
```bash
python play_manually.py
```

This allows you to verify level design, compare human vs agent behavior, debug environment dynamics.

Level selection is done in Config.py


## 🔧 Configuration

All training and visualization parameters are centralized in:

config.py

This includes:
- Level selection
- RL hyperparameters
- Episode count
- Visualization speed

a function to load levels from txt files is stored in utils.py 

## 📦 Saved Results

Q-tables: qtable_levels/*.pkl

Plots: learning_curve_levels/, learning_curve_smoothed_levels/

Each file is named after its corresponding level.

## 🧪 Notes

The agent uses tabular Q-learning, not function approximation.

Each level is trained independently.

The environment supports visualization via Pygame.

The project is designed for clarity and experimentation rather than maximum performance.

## 🧠 Dependencies

See requirements.txt for full dependency list.