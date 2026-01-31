# experiments/evaluate_random.py

import numpy as np
from src.environment.vocabulary import Vocabulary
from src.environment.wordle_env import WordleEnv
from src.agents.random_agent import RandomAgent

def evaluate_agent(agent, env, num_episodes=100, verbose=True):
    """
    Evaluate an agent over multiple episodes.
    
    Args:
        agent: Agent to evaluate
        env: Environment
        num_episodes: Number of episodes to run
        verbose: Print progress
    
    Returns:
        Dictionary of metrics
    """
    wins = 0
    total_guesses = []
    guesses_when_won = []
    
    for episode in range(num_episodes):
        obs, info = env.reset()
        agent.reset()
        done = False
        episode_guesses = 0
        
        while not done:
            action = agent.select_action(obs)
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            episode_guesses += 1
        
        total_guesses.append(episode_guesses)
        
        if reward > 0:  # Won
            wins += 1
            guesses_when_won.append(episode_guesses)
        
        if verbose and (episode + 1) % 10 == 0:
            print(f"Episode {episode + 1}/{num_episodes}: "
                  f"Win rate: {wins/(episode+1)*100:.1f}%")
    
    win_rate = wins / num_episodes
    avg_guesses = np.mean(total_guesses)
    avg_guesses_when_won = np.mean(guesses_when_won) if guesses_when_won else 0
    
    return {
        'win_rate': win_rate,
        'num_wins': wins,
        'avg_guesses': avg_guesses,
        'avg_guesses_when_won': avg_guesses_when_won,
        'total_episodes': num_episodes
    }


def main():
    print("=" * 60)
    print("RANDOM AGENT BASELINE EVALUATION")
    print("=" * 60)
    
    # Test at different epsilon values
    epsilons = [float('inf'), 5.0, 2.0, 1.0, 0.5]
    
    for epsilon in epsilons:
        print(f"\n{'='*60}")
        print(f"Testing with ε = {epsilon}")
        print(f"{'='*60}")
        
        # Setup
        vocab = Vocabulary('data/words_5letter.txt', size=1000, seed=42)
        env = WordleEnv(vocabulary=vocab, epsilon=epsilon, seed=42)
        agent = RandomAgent(vocab_size=len(vocab), seed=None)
        
        # Evaluate
        metrics = evaluate_agent(agent, env, num_episodes=100, verbose=True)
        
        # Print results
        print(f"\n--- Results for ε = {epsilon} ---")
        print(f"Win Rate: {metrics['win_rate']*100:.2f}%")
        print(f"Wins: {metrics['num_wins']}/{metrics['total_episodes']}")
        print(f"Avg Guesses: {metrics['avg_guesses']:.2f}")
        if metrics['avg_guesses_when_won'] > 0:
            print(f"Avg Guesses When Won: {metrics['avg_guesses_when_won']:.2f}")
    
    print(f"\n{'='*60}")
    print("BASELINE COMPLETE")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()