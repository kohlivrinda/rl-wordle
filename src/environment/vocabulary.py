
import numpy as np
from src.utils.constants import WORD_LENGTH, ALPHABET
import os
import logging
import random

logger = logging.getLogger(name="wordle-logger")

class Vocabulary:
    """
    vocabulary class
    """

    def __init__(self, file_path:str, seed: int, size: int | None = None):
        if not os.path.isfile(file_path):
            raise FileNotFoundError
        try:
            with open(file_path, 'r', encoding = "utf-8") as file:
                self._words = [line.strip().upper() for line in file]
        except Exception as e:
            logger.exception(e)
            raise Exception

        if size and len(self._words) < size:
            raise ValueError(f"Provided number of words ({len(self._words)}) is insufficient. consider lowering the size param if intentional")
        elif size and len(self._words) >= size:
            random.seed(seed)
            random.shuffle(self._words)
            self._words = self._words[:size]

        self._word_to_idx = { word: idx for idx, word in enumerate(self._words)}
        self._rng = np.random.default_rng(seed)
    
    def __len__(self) -> int:
        return len(self._words)

    def _validate_word(self, word: str) -> bool:
        if not len(word) == WORD_LENGTH:
            raise ValueError(f"Word '{word}' has incorrect length")
        if not word.isalpha():
            raise ValueError(f"Word '{word}' has non alphabetic characters")
        return True
    
    def get_word(self, index:int)->str:
        if not 0<= index < len(self._words):
            raise IndexError
        return self._words[index]
    
    def get_index(self, word: str) -> int:
        word = word.upper()
        if word not in self._word_to_idx:
            raise ValueError(f"Word '{word}' not in vocab")
            
        return self._word_to_idx[word]
    
    def sample(self) -> str:
        return self._rng.choice(self._words)

    def contains(self, word) -> bool:
        if word.upper() not in self._words:
            return False
        return True
    
    def get_all_words(self) -> list:
        return self._words.copy()


