### tabular_agent.py
# Tabular Q-Learning Agent

import numpy as np

class TabularAgent:
    def __init__(self, n_actions=4, alpha=0.1, gamma=0.9, epsilon=0.9):
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.n_actions = n_actions
        self.Q = {}  # dictionary: state_tuple -> np.array(n_actions)

    def get_q(self, state, action):
        if state not in self.Q:
            self.Q[state] = np.zeros(self.n_actions)
        return self.Q[state][action]

    def set_q(self, state, action, value):
        if state not in self.Q:
            self.Q[state] = np.zeros(self.n_actions)
        self.Q[state][action] = value

    def choose_action(self, state, explore=True):
        # Epsilon-greedy
        if explore and np.random.rand() < self.epsilon:
            return np.random.randint(self.n_actions)
        if state not in self.Q:
            self.Q[state] = np.zeros(self.n_actions)
        return int(np.argmax(self.Q[state]))

    def update(self, state, action, reward, next_state):
        old_value = self.get_q(state, action)
        next_max = np.max(self.Q[next_state]) if next_state in self.Q else 0
        new_value = old_value + self.alpha * (reward + self.gamma*next_max - old_value)
        self.set_q(state, action, new_value)
