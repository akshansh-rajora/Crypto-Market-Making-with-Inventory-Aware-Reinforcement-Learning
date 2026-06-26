"""
Evaluation script for trained RL market making agent.

This script loads a trained model and evaluates it on held-out test data,
comparing performance against the baseline Avellaneda-Stoikov model.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
from stable_baselines3 import PPO, SAC
from src.data.fetcher import generate_synthetic_order_book
from src.rl.market_maker_env import MarketMakerEnv
from src.models.avellaneda_stoikov import AvellanedaStoikov
from src.visualization.dashboard import BacktestDashboard


def evaluate_rl_agent(
    model_path: str,
    test_data: pd.DataFrame,
    algorithm: str = "PPO"
):
    """
    Evaluate a trained RL agent on test data.
    
    Parameters:
    -----------
    model_path : str
        Path to the trained model
    test_data : pd.DataFrame
        Test order book data
    algorithm : str
        Algorithm used ("PPO" or "SAC")
        
    Returns:
    --------
    dict
        Evaluation metrics
    """
    print(f"\nLoading {algorithm} model from {model_path}...")
    
    # Create test environment
    env = MarketMakerEnv(
        order_book_data=test_data,
        initial_cash=100000.0,
        order_size=0.1,
        transaction_cost=0.0005,
        max_inventory=5.0,
        max_offset=10.0,
        window_size=100,
        inventory_penalty=0.01,
        reward_scaling=1.0
    )
    
    # Load model
    if algorithm == "PPO":
        model = PPO.load(model_path)
    elif algorithm == "SAC":
        model = SAC.load(model_path)
    else:
        raise ValueError(f"Unknown algorithm: {algorithm}")
    
    # Run evaluation
    print("Running evaluation...")
    obs, _ = env.reset()
    
    rewards = []
    inventories = []
    cash_values = []
    pnls = []
    actions = []
    
    total_reward = 0
    
    for i in range(len(test_data)):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        
        total_reward += reward
        rewards.append(reward)
        inventories.append(info['inventory'])
        cash_values.append(info['cash'])
        pnls.append(info['total_pnl'])
        actions.append(action)
        
        if terminated or truncated:
            obs, _ = env.reset()
    
    # Calculate metrics
    metrics = {
        'total_reward': total_reward,
        'average_reward': np.mean(rewards),
        'std_reward': np.std(rewards),
        'final_pnl': pnls[-1] if pnls else 0,
        'max_inventory': np.max(np.abs(inventories)),
        'avg_inventory': np.mean(np.abs(inventories)),
        'final_cash': cash_values[-1] if cash_values else 0,
        'total_steps': len(rewards)
    }
    
    return metrics


def evaluate_baseline_as(
    test_data: pd.DataFrame,
    gamma: float = 0.0001,
    sigma: float = 0.000001,
    T: float = 1.0,
    kappa: float = 10.0
):
    """
    Evaluate the baseline Avellaneda-Stoikov model on test data.
    
    Parameters:
    -----------
    test_data : pd.DataFrame
        Test order book data
    gamma : float
        Risk aversion parameter
    sigma : float
        Volatility parameter
    T : float
        Time horizon
    kappa : float
        Order intensity
        
    Returns:
    --------
    dict
        Evaluation metrics
    """
    print("\nEvaluating baseline Avellaneda-Stoikov model...")
    
    from src.backtest.engine import BacktestEngine
    
    # Initialize AS model
    model = AvellanedaStoikov(gamma=gamma, sigma=sigma, T=T, kappa=kappa)
    
    # Initialize backtest engine
    engine = BacktestEngine(
        initial_cash=100000.0,
        order_size=0.1,
        transaction_cost=0.0005
    )
    
    # Define strategy function
    def as_strategy(mid_price, inventory, current_time, params):
        model = params['model']
        total_steps = params['total_steps']
        normalized_time = current_time / total_steps * model.T
        return model.get_quotes(mid_price, inventory, normalized_time)
    
    # Run backtest
    strategy_params = {
        'model': model,
        'total_steps': len(test_data)
    }
    
    result = engine.run_backtest(
        order_book_data=test_data,
        strategy_func=as_strategy,
        strategy_params=strategy_params
    )
    
    metrics = {
        'total_reward': sum(result.total_pnl),
        'average_reward': np.mean(result.total_pnl),
        'std_reward': np.std(result.total_pnl),
        'final_pnl': result.final_pnl,
        'max_inventory': max(abs(result.max_inventory), abs(result.min_inventory)),
        'avg_inventory': result.avg_inventory,
        'final_cash': result.cash[-1] if result.cash else 0,
        'total_steps': len(result.total_pnl),
        'fill_rate': result.fill_rate,
        'total_trades': len(result.trades)
    }
    
    return metrics


def compare_models(rl_metrics: dict, as_metrics: dict):
    """
    Compare RL agent performance against baseline.
    
    Parameters:
    -----------
    rl_metrics : dict
        RL agent metrics
    as_metrics : dict
        Avellaneda-Stoikov metrics
    """
    print("\n" + "="*60)
    print("MODEL COMPARISON")
    print("="*60)
    
    print(f"\n{'Metric':<25} {'RL Agent':<15} {'AS Baseline':<15} {'Improvement':<15}")
    print("-" * 70)
    
    metrics_to_compare = [
        ('Final P&L', 'final_pnl', '$'),
        ('Avg Reward', 'average_reward', ''),
        ('Max Inventory', 'max_inventory', ''),
        ('Avg Inventory', 'avg_inventory', ''),
        ('Final Cash', 'final_cash', '$')
    ]
    
    for name, key, prefix in metrics_to_compare:
        rl_val = rl_metrics.get(key, 0)
        as_val = as_metrics.get(key, 0)
        
        if as_val != 0:
            improvement = ((rl_val - as_val) / abs(as_val)) * 100
            improvement_str = f"{improvement:+.2f}%"
        else:
            improvement_str = "N/A"
        
        print(f"{name:<25} {prefix}{rl_val:<14.2f} {prefix}{as_val:<14.2f} {improvement_str:<15}")
    
    print("\n" + "="*60)


def main():
    """Main evaluation function."""
    
    print("="*60)
    print("RL Agent Evaluation")
    print("="*60)
    
    # Configuration
    MODEL_PATH = "models/ppo_market_maker.zip"
    ALGORITHM = "PPO"
    TEST_SAMPLES = 10000
    
    # Generate test data
    print("\nGenerating test data...")
    test_data = generate_synthetic_order_book(
        num_samples=TEST_SAMPLES,
        base_price=50000.0,
        volatility=0.002,
        tick_size=0.1
    )
    print(f"Generated {len(test_data)} test samples")
    
    # Check if trained model exists
    if not os.path.exists(MODEL_PATH):
        print(f"\nWarning: Model file not found at {MODEL_PATH}")
        print("Please train the model first using train_rl_agent.py")
        print("\nEvaluating baseline AS model only...")
        as_metrics = evaluate_baseline_as(test_data)
        
        print("\n" + "="*60)
        print("BASELINE RESULTS (Avellaneda-Stoikov)")
        print("="*60)
        for key, value in as_metrics.items():
            print(f"  {key}: {value:.4f}")
        
        return
    
    # Evaluate RL agent
    rl_metrics = evaluate_rl_agent(MODEL_PATH, test_data, ALGORITHM)
    
    # Evaluate baseline
    as_metrics = evaluate_baseline_as(test_data)
    
    # Compare
    compare_models(rl_metrics, as_metrics)
    
    # Print detailed results
    print("\n" + "="*60)
    print("RL AGENT DETAILED RESULTS")
    print("="*60)
    for key, value in rl_metrics.items():
        print(f"  {key}: {value:.4f}")
    
    print("\n" + "="*60)
    print("BASELINE DETAILED RESULTS")
    print("="*60)
    for key, value in as_metrics.items():
        print(f"  {key}: {value:.4f}")
    
    print("\nEvaluation complete!")


if __name__ == "__main__":
    main()
