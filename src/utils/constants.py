from enum import IntEnum

class Tile(IntEnum):
    "tile feedback synbols for wordle style feedback"
    CORRECT = 0 #green
    PRESENT = 1 #yellow
    ABSENT = 2 #grey

WORD_LENGTH = 5
MAX_STEPS = 6

ALPHABET = [
    "A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M",
    "N", "O", "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "Z"
]

VOCAB_SIZE_DEV = 500
VOCAB_SIZE_FULL = 3000

REWARD_SUCCESS = 1.0
REWARD_FAILURE = 0.0

DEFAULT_EPSILON = 1.0 # default privacy budget
EPSILON_INFINITY = float('inf') # no privacy