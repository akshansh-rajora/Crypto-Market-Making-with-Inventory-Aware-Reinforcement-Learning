"""
Training script for regime-aware RL market making agent.

This script trains a PPO or SAC agent that adapts its quoting strategy
based on detected volatility regimes (calm vs stressed markets).
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
from stable_baselines3 import PPO, SAC
from src.data.fetcher import generate_synthetic_order_book
from src.rl.regime_aware_env import RegimeAwareMarketMakerEnv


def create_training_data(num_samples: int = 50000) -> pd.DataFrame:
    """
    Generate training data with varying volatility regimes.
    
    Parameters:
    -----------
    num_samples : int
        Number of data points to generate
        
    Returns:
    --------
    pd.DataFrame
        Order book data with regime-like volatility patterns
    """
    print("Generating training data with regime-like patterns...")
    
    # Generate base data
    data = generate_synthetic_order_book(
        num_samples=num_samples,
        base_price=50000.0,
        volatility=0.002,
        tick_size=0.1
    )
    
    # Add regime-like volatility patterns
    # First third: low volatility
    # Second third: medium volatility
    # Last third: high volatility
    n = len(data)
    third = n // 3
    
    # Adjust volatility in different segments
    for i in range(third, 2 * third):
        # Medium volatility period
        data.loc[i, 'mid_price'] = data.loc[i, 'mid_price'] * (1 + np.random.normal(0, 0.001))
    
    for i in range(2 * third, n):
        # High volatility period
        data.loc[i, 'mid_price'] = data.loc[i, 'mid_price'] * (1 + np.random.normal(0, 0.003))
    
    # Recalculate bid/ask based on adjusted mid prices
    for i in range(n):
        mid = data.loc[i, 'mid_price']
        spread = np.random.exponential(scale=0.2)
        data.loc[i, 'best_bid'] = mid - spread
        data.loc[i, 'best_ask'] = mid + spread
    
    print(f"Generated {len(data)} training samples with regime patterns")
    return data


def train_regime_aware_agent(
    env,
    total_timesteps: int = 100000,
    algorithm: str = "PPO",
    save_path: str = "models/regime_aware_market_maker"
):
    """
    Train a regime-aware RL agent.
    
    Parameters:
    -----------
    env : RegimeAwareMarketMakerEnv
        The regime-aware environment
    total_timesteps : int
        Total training timesteps
    algorithm : str
        Algorithm to use: "PPO" or "SAC"
    save_path : str
        Path to save the trained model
    """
    print("\n" + "="*60)
    print(f"Training Regime-Aware {algorithm} Agent")
    print("="*60)
    
    # Create model
    if algorithm == "PPO":
        model = PPO(
            "MlpPolicy",
            env,
            learning_rate=3e-4,
            n_steps=2048,
            batch_size=64,
            n_epochs=10,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            verbose=1,
            tensorboard_log="./tensorboard_regime/"
        )
    elif algorithm == "SAC":
        model = SAC(
            "MlpPolicy",
            env,
            learning_rate=3e-4,
            buffer_size=1000000,
            batch_size=256,
            gamma=0.99,
            tau=0.005,
            verbose=1,
            tensorboard_log="./tensorboard_regime/"
        )
    else:
        raise ValueError(f"Unknown algorithm: {algorithm}")
    
    print(f"\nTraining for {total_timesteps} timesteps...")
    print(f"Regime detector type: {env.regime_detector_type}")
    print(f"Regime adjustment enabled: {env.regime_adjustment}")
    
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
    print("Regime-Aware RL Market Making Agent Training")
    print("="*60)
    
    # Configuration
    ALGORITHM = "PPO"  # Options: "PPO" or "SAC"
    REGIME_DETECTOR = "hmm"  # Options: "hmm" or "garch"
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
    print("\nCreating regime-aware training environment...")
    train_env = RegimeAwareMarketMakerEnv(
        order_book_data=train_data,
        regime_detector_type=REGIME_DETECTOR,
        initial_cash=100000.0,
        order_size=0.1,
        transaction_cost=0.0005,
        max_inventory=5.0,
        max_offset=10.0,
        window_size=100,
        inventory_penalty=0.01,
        reward_scaling=1.0,
        regime_adjustment=True
    )
    
    # Create validation environment
    print("Creating regime-aware validation environment...")
    val_env = RegimeAwareMarketMakerEnv(
        order_book_data=val_data,
        regime_detector_type=REGIME_DETECTOR,
        initial_cash=100000.0,
        order_size=0.1,
        transaction_cost=0.0005,
        max_inventory=5.0,
        max_offset=10.0,
        window_size=100,
        inventory_penalty=0.01,
        reward_scaling=1.0,
        regime_adjustment=True
    )
    
    # Train agent
    model = train_regime_aware_agent(
        env=train_env,
        total_timesteps=TOTAL_TIMESTEPS,
        algorithm=ALGORITHM,
        save_path=f"models/regime_aware_{ALGORITHM.lower()}_market_maker"
    )
    
    # Evaluate on validation data
    print("\n" + "="*60)
    print("Evaluating on validation data")
    print("="*60)
    
    obs, _ = val_env.reset()
    total_reward = 0
    episode_rewards = []
    regime_counts = {0: 0, 1: 0}
    
    for i in range(len(val_data)):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = val_env.step(action)
        total_reward += reward
        
        # Track regimes
        regime_counts[info['regime']] += 1
        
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
    print(f"\nRegime Distribution:")
    print(f"  Low volatility periods: {regime_counts[0]} ({regime_counts[0]/sum(regime_counts.values())*100:.1f}%)")
    print(f"  High volatility periods: {regime_counts[1]} ({regime_counts[1]/sum(regime_counts.values())*100:.1f}%)")
    
    print("\nTraining complete!")


if __name__ == "__main__":
    main()
