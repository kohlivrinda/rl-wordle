# agents/random_agent.py

import numpy as np

class RandomAgent:
    """
    Random baseline agent that guesses words uniformly at random.
    Useful for establishing performance floor.
    """
    
    def __init__(self, vocab_size: int, seed: int = None):
        self.vocab_size = vocab_size
        self.rng = np.random.default_rng(seed)
    
    def select_action(self, observation):
        return self.rng.integers(0, self.vocab_size)
    
    def reset(self):
        pass