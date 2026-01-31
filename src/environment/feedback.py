from src.utils.constants import Tile
from collections import Counter

def generate_feedback(target, guess) -> list[Tile]:
    target, guess = list(target), list(guess)
    res = [Tile.ABSENT] * len(target)
    target_counts = Counter()
    for i in range(len(target)):
      if target[i] == guess[i]:
          res[i] = Tile.CORRECT
      else:
        target_counts[target[i]] += 1

    for i in range(len(guess)):
      if target_counts[guess[i]] > 0 and res[i] == Tile.ABSENT:
        res[i] = Tile.PRESENT
        target_counts[guess[i]] -= 1
    return res