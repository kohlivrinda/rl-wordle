# experiments/evaluate_ppo.py

import numpy as np
from stable_baselines3 import PPO
from src.environment.vocabulary import Vocabulary
from src.environment.wordle_env import WordleEnv


def evaluate_ppo(model_path, epsilon, num_episodes=100, vocab_size=1000, seed=42):
    """Evaluate a trained PPO model"""
    
    print(f"Evaluating model: {model_path}")
    print(f"Epsilon: {epsilon}")
    
    # Load model
    model = PPO.load(model_path)
    
    # Create environment
    vocab = Vocabulary('data/words_5letter.txt', size=vocab_size, seed=seed)
    env = WordleEnv(vocabulary=vocab, epsilon=epsilon, seed=seed)
    
    # Evaluate
    wins = 0
    total_guesses = []
    guesses_when_won = []
    
    for episode in range(num_episodes):
        obs, info = env.reset()
        done = False
        episode_guesses = 0
        
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            episode_guesses += 1
        
        total_guesses.append(episode_guesses)
        if reward > 0:
            wins += 1
            guesses_when_won.append(episode_guesses)
        
        if (episode + 1) % 10 == 0:
            print(f"Episode {episode + 1}/{num_episodes}: Win rate: {wins/(episode+1)*100:.1f}%")
    
    # Print results
    win_rate = wins / num_episodes
    print(f"\n--- Results ---")
    print(f"Win Rate: {win_rate*100:.2f}%")
    print(f"Wins: {wins}/{num_episodes}")
    print(f"Avg Guesses: {np.mean(total_guesses):.2f}")
    if guesses_when_won:
        print(f"Avg Guesses When Won: {np.mean(guesses_when_won):.2f}")


if __name__ == '__main__':
    # Evaluate the trained model
    evaluate_ppo(
        model_path="models/ppo_mlp_eps_inf/final_model.zip",
        epsilon=float('inf'),
        num_episodes=100
    )