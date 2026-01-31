import gymnasium as gym
from gymnasium import spaces
import numpy as np

from .vocabulary import Vocabulary
from .feedback import generate_feedback
from .privacy import LDPMechanism
from src.utils.constants import(Tile, WORD_LENGTH, MAX_STEPS, ALPHABET, REWARD_SUCCESS, REWARD_FAILURE)
from typing import Any

class WordleEnv(gym.Env):
    metadata = {'render_modes': ['human']}

    def __init__(self,
                 vocabulary: Vocabulary,
                 epsilon: float = 1.0,
                 max_steps: int = MAX_STEPS,
                 seed: int | None = None):
        super().__init__()
        self.vocabulary = vocabulary
        self.epsilon = epsilon
        self.max_steps = max_steps
        self.ldp = LDPMechanism(epsilon=self.epsilon, seed = seed)
        self.action_space = spaces.Discrete(len(vocabulary))
        self._obs_per_guess = WORD_LENGTH * len(ALPHABET) + WORD_LENGTH * 3
        self._obs_size = self._obs_per_guess * max_steps + 1

        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(self._obs_size,),
            dtype=np.float32
        )

        self._target_word: str | None = None
        self._current_step: int = 0
        self._guess_history: list[str] = []
        self._feedback_history: list[list[Tile]] = []
        self._done: bool = False
        self._rng = np.random.default_rng(seed)
        

    def reset(self, seed: int | None = None, options: dict[str, Any] | None = None) -> tuple[np.ndarray, dict[str | Any]]:
        super().reset(seed=seed, options=options)

        if seed is not None:
            self._rng = np.random.default_rng(seed)
        
        if options and "target_word" in options:
            self._target_word = options["target_word"].upper()
            if not self.vocabulary.contains(self._target_word):
                raise ValueError(f"Target word '{self._target_word} not in vocabulary")
        else:
            self._target_word = self.vocabulary.sample()

        self._current_step = 0
        self._guess_history = []
        self._feedback_history = []
        self._done = False

        observation = self._encode_observation()

        info = {
            "target_word": self._target_word,
            "step": self._current_step,
            "max_steps": self.max_steps
        }

        return observation, info
    

    def step(self, action: int)-> tuple[np.ndarray, float, bool, bool, dict[str | Any ]]:
        if self._done:
            raise RuntimeError("Episode is done, call reset() before step()")
        
        if not 0 <= action < len(self.vocabulary):
            raise ValueError(f"Action {action} out of bounds [0, {len(self.vocabulary)}]")
        
        guess_word = self.vocabulary.get_word(action)
        true_feedback = generate_feedback(self._target_word, guess_word)
        noisy_feedback = self.ldp.apply(true_feedback=true_feedback, rng = self._rng)
        self._guess_history.append(guess_word)
        self._feedback_history.append(noisy_feedback)
        self._current_step += 1

        guess_correct = (guess_word == self._target_word)
        max_steps_reached = (self._current_step >= self.max_steps)
        terminated = guess_correct or max_steps_reached
        self._done = terminated

        reward = REWARD_SUCCESS if guess_correct else REWARD_FAILURE
        observation = self._encode_observation()

        num_flips = sum(1 for i in range(len(true_feedback)) if true_feedback[i] != noisy_feedback[i])
        info = {
            "target_word": self._target_word,
            "guess_word": guess_word,
            "guess_correct": guess_correct,
            "true_feedback": true_feedback,
            "noisy_feedback": noisy_feedback,
            "num_flips": num_flips,
            "step": self._current_step,
            "max_steps": self.max_steps
            }
        truncated = False
        return observation, reward, terminated, truncated, info
    
    def _encode_observation(self) -> np.ndarray:
        """ 
        encode string as a fixed-size feature vector
        """

        obs = np.zeros(self._obs_size, dtype=np.float32)

        for idx in range(len(self._guess_history)):
            guess = self._guess_history[idx]
            feedback = self._feedback_history[idx]

            start_pos = idx * self._obs_per_guess

            for letter_idx, letter in enumerate(guess):
                one_hot = self._one_hot_letter(letter)
                letter_start = start_pos + letter_idx * len(ALPHABET)
                letter_end = letter_start + len(ALPHABET)
                obs[letter_start:letter_end] = one_hot

            feedback_start = start_pos + WORD_LENGTH * len(ALPHABET)
            for tile_idx, tile in enumerate(feedback):
                one_hot = self._one_hot_tile(tile)
                tile_start = feedback_start + tile_idx * 3
                tile_end = tile_start + 3
                obs[tile_start:tile_end] = one_hot

        obs[-1] = self._current_step / self.max_steps
        return obs
    

    def _one_hot_letter(self, letter:str) -> np.ndarray:
        one_hot = np.zeros(len(ALPHABET), dtype = np.float32)
        try:
            idx= ALPHABET.index(letter)
            one_hot[idx] = 1.0
        except ValueError:
            raise ValueError(f"Letter '{letter}' not in alphabet")
        return one_hot
    

    def _one_hot_tile(self, tile:Tile) -> np.ndarray:
        one_hot = np.zeros(3, dtype=np.float32)
        one_hot[int(tile)] = 1.0
        # Tile.CORRECT=0 → [1, 0, 0]
        # Tile.PRESENT=1 → [0, 1, 0]
        # Tile.ABSENT=2  → [0, 0, 1]
        return one_hot
    

    def render(self, mode = "human"):
        print("\n=== Wordl Environment ===")
        print(f"Step: {self._current_step}/{self.max_steps}")
        print(f"Epsilon: {self.epsilon} (p_truthful={self.ldp.get_truthful_probability():.3f})")
        print(f"Target: {'?????' if not self._done else self._target_word}")
        print()

        if len(self._guess_history) == 0:
            print("No guessed yet")
        else:
            for i, (guess, feedback) in enumerate(zip(self._guess_history, self._feedback_history)):
                feedback_str = ""
                for tile in feedback:
                    if tile == Tile.CORRECT:
                        feedback_str += "🟩"
                    elif tile == Tile.PRESENT:
                        feedback_str += "🟨"
                    else:
                        feedback_str += "⬜"
                print(f"Guess {i+1}: {guess} -> {feedback_str}")
        
        print()
        if self._done:
            if self._guess_history[-1] == self._target_word:
                print(f"SUCCESS !! Guessed '{self._target_word}'. in {self._current_step} steps")
            else:
                print(f"FAILED :(. Target word was '{self._target_word}'")
        print("="*50)

    def close(self):
        pass

    def get_current_step(self) -> int:
        return self._current_step
    
    def get_target_word(self) -> str | None:
        return self._target_word
    
    def get_guess_history(self)  -> list[str]:
        return self._guess_history.copy()
    
    def get_feedback_history(self) -> list[list[Tile]]:
        return [fb.copy() for fb in self._feedback_history]
    


