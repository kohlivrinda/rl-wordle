# rl-wordle: can rl learn with noisy feedback?

Wordle is pretty fun for RL:
- huge action space  
- short episodes  
- super sparse rewards (you only get +1 if you guess the word) 

Now add **local differential privacy**:
- tile feedback (🟩🟨⬜) gets randomly flipped
- lower ε = noisier, less informative hints

So the question is basically:

**can PPO / RLHF / RLVR still learn anything when the oracle itself is noisy?**

This repo is a small testbed for RL under privacy-constrained feedback.

