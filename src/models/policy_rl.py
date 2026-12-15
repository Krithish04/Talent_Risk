"""
Q-Learning HR Intervention Policy Optimizer (MCA524-5 Unit 1)
Demonstrates tabular Reinforcement Learning (Q-Learning) over discrete
workforce states and HR intervention actions.
"""

from typing import Any, Dict, List
import numpy as np

STATES = [
    "Urgent Retention & Key Talent",
    "Invest & Fast-Track",
    "Monitor & Engage",
    "Core Performer / Low Priority",
]

ACTIONS = [
    "Stay Interview & Compensation Review",
    "Leadership Development & Fast-Track",
    "Workload & Manager Engagement Review",
    "Standard Development & Recognition",
]

# Domain-grounded reward matrix R[state, action] representing expected retention/engagement utility
REWARD_MATRIX = np.array([
    [10.0,  5.0,  4.0, -5.0],  # Urgent Retention & Key Talent
    [ 3.0, 10.0,  1.0,  2.0],  # Invest & Fast-Track
    [ 4.0,  1.0,  9.0, -2.0],  # Monitor & Engage
    [ 0.0,  2.0,  1.0,  8.0],  # Core Performer / Low Priority
], dtype=float)


class QLearningPolicyAgent:
    """Tabular Q-Learning agent learning optimal HR intervention policies."""

    def __init__(self, alpha: float = 0.2, gamma: float = 0.85, episodes: int = 400, seed: int = 42):
        self.alpha = alpha
        self.gamma = gamma
        self.episodes = episodes
        self.rng = np.random.default_rng(seed)
        self.q_table = np.zeros((len(STATES), len(ACTIONS)), dtype=float)
        self._train()

    def _train(self) -> None:
        n_states, n_actions = self.q_table.shape
        epsilon = 0.25
        for _ in range(self.episodes):
            state = int(self.rng.integers(0, n_states))
            for _ in range(4):
                if self.rng.random() < epsilon:
                    action = int(self.rng.integers(0, n_actions))
                else:
                    action = int(np.argmax(self.q_table[state]))
                reward = REWARD_MATRIX[state, action]
                next_state = int(self.rng.integers(0, n_states))
                td_target = reward + self.gamma * float(np.max(self.q_table[next_state]))
                self.q_table[state, action] += self.alpha * (td_target - self.q_table[state, action])
                state = next_state

    def get_policy_summary(self) -> List[Dict[str, Any]]:
        """Return learned Q-values and optimal policy action per workforce state."""
        summary: List[Dict[str, Any]] = []
        for idx, state_name in enumerate(STATES):
            best_action_idx = int(np.argmax(self.q_table[idx]))
            summary.append({
                "state": state_name,
                "optimal_action": ACTIONS[best_action_idx],
                "q_values": {ACTIONS[a]: round(float(self.q_table[idx, a]), 2) for a in range(len(ACTIONS))},
            })
        return summary
