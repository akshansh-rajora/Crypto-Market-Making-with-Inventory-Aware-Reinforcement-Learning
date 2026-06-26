"""
Training script for RL-based market making agent.

This script trains a PPO or SAC agent to replace the closed-form
Avellaneda-Stoikov policy with a learned policy.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.callbacks import EvalCallback, StopTrainingOnRewardThreshold
from stable_baselines3.common.monitor import Monitor
from src.data.fetcher import generate_synthetic_order_book
from src.rl.market_maker_env import MarketMakerEnv


def create_training_data(num_samples: int = 50000) -> pd.DataFrame:
    """
    Generate training data for the RL agent.
    
    Parameters:
    -----------
    num_samples : int
        Number of data points to generate
        
    Returns:
    --------
    pd.DataFrame
        Order book data
    """
    print("Generating training data...")
    data = generate_synthetic_order_book(
        num_samples=num_samples,
        base_price=50000.0,
        volatility=0.002,
        tick_size=0.1
    )
    print(f"Generated {len(data)} training samples")
    return data


def train_ppo_agent(
    env,
    total_timesteps: int = 100000,
    learning_rate: float = 3e-4,
    n_steps: int = 2048,
    batch_size: int = 64,
    n_epochs: int = 10,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    clip_range: float = 0.2,
    save_path: str = "models/ppo_market_maker"
):
    """
    Train a PPO agent for market making.
    
    Parameters:
    -----------
    env : MarketMakerEnv
        The market making environment
    total_timesteps : int
        Total training timesteps
    learning_rate : float
        Learning rate for the optimizer
    n_steps : int
        Number of steps to run for each environment per update
    batch_size : int
        Minibatch size
    n_epochs : int
        Number of epoch when optimizing the surrogate loss
    gamma : float
        Discount factor
    gae_lambda : float
        Factor for trade-off of bias vs variance for GAE
    clip_range : float
        Clipping parameter
    save_path : str
        Path to save the trained model
    """
    print("\n" + "="*60)
    print("Training PPO Agent")
    print("="*60)
    
    # Create PPO model
    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=learning_rate,
        n_steps=n_steps,
        batch_size=batch_size,
        n_epochs=n_epochs,
        gamma=gamma,
        gae_lambda=gae_lambda,
        clip_range=clip_range,
        verbose=1,
        tensorboard_log="./tensorboard/"
    )
    
    print(f"\nTraining for {total_timesteps} timesteps...")
    model.learn(
        total_timesteps=total_timesteps,
        progress_bar=True
    )
    
    # Save model
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    model.save(save_path)
    print(f"\nModel saved to {save_path}")
    
    return model


def train_sac_agent(
    env,
    total_timesteps: int = 100000,
    learning_rate: float = 3e-4,
    buffer_size: int = 1000000,
    batch_size: float = 256,
    gamma: float = 0.99,
    tau: float = 0.005,
    save_path: str = "models/sac_market_maker"
):
    """
    Train a SAC agent for market making.
    
    Parameters:
    -----------
    env : MarketMakerEnv
        The market making environment
    total_timesteps : int
        Total training timesteps
    learning_rate : float
        Learning rate for the optimizer
    buffer_size : int
        Size of the replay buffer
    batch_size : int
        Minibatch size
    gamma : float
        Discount factor
    tau : float
        Target network update rate
    save_path : str
        Path to save the trained model
    """
    print("\n" + "="*60)
    print("Training SAC Agent")
    print("="*60)
    
    # Create SAC model
    model = SAC(
        "MlpPolicy",
        env,
        learning_rate=learning_rate,
        buffer_size=buffer_size,
        batch_size=batch_size,
        gamma=gamma,
        tau=tau,
        verbose=1,
        tensorboard_log="./tensorboard/"
    )
    
    print(f"\nTraining for {total_timesteps} timesteps...")
    model.learn(
        total_timesteps=total_timesteps,
        progress_bar=True
    )
    
    # Save model
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    model.save(save_path)
    print(f"\nModel saved to {save_path}")
    
    return model


def main():
    """Main training function."""
    
    print("="*60)
    print("RL Market Making Agent Training")
    print("="*60)
    
    # Configuration
    ALGORITHM = "PPO"  # Options: "PPO" or "SAC"
    TOTAL_TIMESTEPS = 100000
    TRAINING_SAMPLES = 50000
    
    # Generate training data
    order_book_data = create_training_data(num_samples=TRAINING_SAMPLES)
    
    # Split into train and validation
    split_idx = int(0.8 * len(order_book_data))
    train_data = order_book_data[:split_idx].reset_index(drop=True)
    val_data = order_book_data[split_idx:].reset_index(drop=True)
    
    print(f"\nData split: {len(train_data)} train, {len(val_data)} validation")
    
    # Create training environment
    print("\nCreating training environment...")
    train_env = MarketMakerEnv(
        order_book_data=train_data,
        initial_cash=100000.0,
        order_size=0.1,
        transaction_cost=0.0005,
        max_inventory=5.0,
        max_offset=10.0,
        window_size=100,
        inventory_penalty=0.01,
        reward_scaling=1.0
    )
    
    # Create validation environment
    print("Creating validation environment...")
    val_env = MarketMakerEnv(
        order_book_data=val_data,
        initial_cash=100000.0,
        order_size=0.1,
        transaction_cost=0.0005,
        max_inventory=5.0,
        max_offset=10.0,
        window_size=100,
        inventory_penalty=0.01,
        reward_scaling=1.0
    )
    
    # Train selected algorithm
    if ALGORITHM == "PPO":
        model = train_ppo_agent(
            env=train_env,
            total_timesteps=TOTAL_TIMESTEPS,
            save_path="models/ppo_market_maker"
        )
    elif ALGORITHM == "SAC":
        model = train_sac_agent(
            env=train_env,
            total_timesteps=TOTAL_TIMESTEPS,
            save_path="models/sac_market_maker"
        )
    else:
        raise ValueError(f"Unknown algorithm: {ALGORITHM}")
    
    # Evaluate on validation data
    print("\n" + "="*60)
    print("Evaluating on validation data")
    print("="*60)
    
    obs, _ = val_env.reset()
    total_reward = 0
    episode_rewards = []
    
    for i in range(len(val_data)):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = val_env.step(action)
        total_reward += reward
        
        if terminated or truncated:
            episode_rewards.append(total_reward)
            total_reward = 0
            obs, _ = val_env.reset()
    
    print(f"\nValidation Results:")
    print(f"  Total episodes: {len(episode_rewards)}")
    print(f"  Average reward per episode: {np.mean(episode_rewards):.2f}")
    print(f"  Std reward: {np.std(episode_rewards):.2f}")
    print(f"  Min reward: {np.min(episode_rewards):.2f}")
    print(f"  Max reward: {np.max(episode_rewards):.2f}")
    
    print("\nTraining complete!")


if __name__ == "__main__":
    main()
