from src.environment.vocabulary import Vocabulary
from src.environment.wordle_env import WordleEnv

# Test 1: Basic episode flow
vocab = Vocabulary('data/words_5letter.txt', size=100, seed=42)
env = WordleEnv(vocabulary=vocab, epsilon=1.0, seed=42)

obs, info = env.reset()
print(obs.shape)  # Should be (871,)
print(info['target_word'])

action = vocab.get_index('TOPAZ')
obs, reward, terminated, truncated, info = env.step(action)
print(reward)  # Should be 0.0 or 1.0

env.render()
# Test 2: Win condition
obs, info = env.reset(options={'target_word': 'NUDGE'})
action = vocab.get_index('NUDGE')
obs, reward, terminated, truncated, info = env.step(action)
assert reward == 1.0
assert terminated == True

env.render()

# Test 3: Lose condition
obs, info = env.reset()
for _ in range(6):
    action = 0  # Always guess first word
    obs, reward, term, trunc, info = env.step(action)
assert term == True
assert reward == 0.0  # Unless we got lucky!

env.render()


# Test 4: Observation encoding
obs, info = env.reset()
assert obs[-1] == 0.0  # Step 0
action = 0
obs, reward, term, trunc, info = env.step(action)
assert obs[-1] == 1/6  # Step 1

env.render()

# Test 5: Invalid action
try:
    env.step(9999)
    assert False, "Should raise ValueError"
except ValueError:
    pass