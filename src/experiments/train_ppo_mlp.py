import os
import torch.nn as nn
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from src.environment.vocabulary import Vocabulary
from src.environment.wordle_env import WordleEnv
from src.utils.constants import EPSILON_INFINITY


def make_env(vocab, epsilon, seed):
    def _init():
        env = WordleEnv(vocabulary=vocab, epsilon=epsilon, seed=seed)
        env = Monitor(env)
        return env
    return _init


def train_ppo_mlp(
        vocab_size=1,
        epsilon = EPSILON_INFINITY,
        total_timesteps = 1_000_000,
        save_path = "models/ppo_mlp",
        log_path = "logs/ppo_mlp",
        seed = 42
):
    print("=" * 60)
    print(f"TRAINING PPO (MLP) with ε = {epsilon}")
    print("=" * 60)
    
    # Create vocabulary
    print(f"\n1. Loading vocabulary ({vocab_size} words)...")
    vocab = Vocabulary('data/words_5letter.txt', size=vocab_size, seed=seed)
    print(f"   ✓ Loaded {len(vocab)} words")

    # Create environment
    print("\n2. Creating environment...")
    env = DummyVecEnv([make_env(vocab, epsilon, seed)])
    print(f"   ✓ Environment created")
    
    # Create evaluation environment
    print("\n3. Creating evaluation environment...")
    eval_env = DummyVecEnv([make_env(vocab, epsilon, seed + 1)])
    print("   ✓ Eval environment created")

    policy_kwargs = dict(
        net_arch= [256, 256],
        activation_fn = nn.ReLU
    )

    print(f"\n4. creating ppo model")
    print(f" Network architecture: {policy_kwargs["net_arch"]}")

    model = PPO(
        "MlpPolicy",
        env,
        policy_kwargs=policy_kwargs,
        learning_rate=3e-4,
        n_steps=2048,           # Steps per environment per update
        batch_size=64,
        n_epochs=10,            # Epochs per update
        gamma=0.99,             # Discount factor
        gae_lambda=0.95,        # GAE parameter
        clip_range=0.2,         # PPO clipping
        ent_coef=0.05,          # Entropy bonus (encourage exploration)
        vf_coef=0.5,            # Value function coefficient
        max_grad_norm=0.5,      # Gradient clipping
        verbose=1,
        tensorboard_log=log_path,
        seed=seed
    )


    print(f"   ✓ Model created")
    
    # Setup callbacks
    print(f"\n5. Setting up callbacks...")
    
    # Evaluation callback - evaluates every 10k steps
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=f"{save_path}/best",
        log_path=f"{save_path}/eval",
        eval_freq=10000,
        n_eval_episodes=20,
        deterministic=True,
        render=False
    )
    
    # Checkpoint callback - saves every 50k steps
    checkpoint_callback = CheckpointCallback(
        save_freq=50000,
        save_path=f"{save_path}/checkpoints",
        name_prefix="ppo_mlp_ent_0.05"
    )

    callbacks = [eval_callback, checkpoint_callback]
    print(f"   ✓ Callbacks configured")
    
    # Train
    print(f"\n6. Starting training for {total_timesteps:,} timesteps...")
    print(f"   Monitor with: tensorboard - -logdir {log_path}")
    print()
    
    model.learn(
        total_timesteps=total_timesteps,
        callback=callbacks,
        progress_bar=True
    )
    
    # Save final model
    print(f"\n7. Saving final model...")
    os.makedirs(save_path, exist_ok=True)
    model.save(f"{save_path}/final_model")
    print(f"   ✓ Model saved to {save_path}/final_model.zip")
    
    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)
    
    return model

if __name__ == '__main__':
    # Train with no privacy first (ε = ∞)
    model = train_ppo_mlp(
        vocab_size=1000,
        epsilon=float('inf'),
        total_timesteps=1_000_000,
        save_path="models/ppo_mlp_eps_inf",
        log_path="logs/ppo_mlp_eps_inf",
        seed=42
    )