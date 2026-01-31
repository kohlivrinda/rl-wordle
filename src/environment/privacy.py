import numpy as np
from src.utils.constants import Tile, EPSILON_INFINITY
import math


class LDPMechanism:
    def __init__(self, epsilon: float, seed: int | None = None):
        if not(epsilon > 0 or epsilon == EPSILON_INFINITY):
            raise ValueError(f"Epsilon must be positive, got {epsilon}")
        self._epsilon = epsilon
        self._rng = np.random.default_rng(seed)
        self._all_tiles = [Tile.CORRECT, Tile.ABSENT, Tile.PRESENT]
        self._p_truthful = self._compute_probability()


    def _compute_probability(self) -> float:
        "ldp: p(ε) = exp(ε/k) / (exp(ε/k) + (k-1))"
        if self._epsilon == EPSILON_INFINITY:
            return 1.0
        k = len(self._all_tiles)
        numerator = math.exp(self._epsilon / k)
        denominator = numerator + (k -1)

        return numerator / denominator
    
    def get_truthful_probability(self) -> float:
        """
        probability that string is truthful

        """
        return self._p_truthful
    
    def get_epsilon(self) -> float:
        return self._epsilon
    
    def apply(self, true_feedback: list[Tile], rng: np.random.Generator | None = None) -> list[Tile]:
        """
        apply ldp to feeedback
        """
        active_rng = rng if rng is not None else self._rng

        if self._epsilon == EPSILON_INFINITY:
            return true_feedback.copy()
        
        noisy_feedback = []
        for i in true_feedback:
            noisy_tile = self._privatize_tile(i, active_rng)
            noisy_feedback.append(noisy_tile)

        return noisy_feedback
    
    def _privatize_tile(self, true_tile: Tile, rng: np.random.Generator) -> Tile:
        """
        apply ldp to a single tile
        """
        u = rng.random()
        if u < self._p_truthful:
            return true_tile
        other_tiles = [ t for t in self._all_tiles if t!= true_tile]
        return rng.choice(other_tiles)
    
