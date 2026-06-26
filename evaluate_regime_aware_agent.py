"""
Evaluation script for regime-aware RL market making agent.

This script loads a trained regime-aware model and evaluates it on held-out test data,
comparing performance against both the baseline Avellaneda-Stoikov model and
the standard RL agent without regime awareness.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
from stable_baselines3 import PPO, SAC
from src.data.fetcher import generate_synthetic_order_book
from src.rl.regime_aware_env import RegimeAwareMarketMakerEnv
from src.rl.market_maker_env import MarketMakerEnv
from src.models.avellaneda_stoikov import AvellanedaStoikov


def evaluate_regime_aware_agent(
    model_path: str,
    test_data: pd.DataFrame,
    algorithm: str = "PPO",
    regime_detector: str = "hmm"
):
    """
    Evaluate a trained regime-aware RL agent on test data.
    
    Parameters:
    -----------
    model_path : str
        Path to the trained model
    test_data : pd.DataFrame
        Test order book data
    algorithm : str
        Algorithm used ("PPO" or "SAC")
    regime_detector : str
        Regime detector type ("hmm" or "garch")
        
    Returns:
    --------
    dict
        Evaluation metrics
    """
    print(f"\nLoading regime-aware {algorithm} model from {model_path}...")
    
    # Create test environment
    env = RegimeAwareMarketMakerEnv(
        order_book_data=test_data,
        regime_detector_type=regime_detector,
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
    regimes = []
    vol_probs = []
    
    total_reward = 0
    
    for i in range(len(test_data)):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        
        total_reward += reward
        rewards.append(reward)
        inventories.append(info['inventory'])
        cash_values.append(info['cash'])
        pnls.append(info['total_pnl'])
        regimes.append(info['regime'])
        vol_probs.append(info['vol_prob'])
        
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
        'total_steps': len(rewards),
        'high_vol_fraction': np.mean(regimes),
        'avg_vol_prob': np.mean(vol_probs)
    }
    
    return metrics


def evaluate_standard_rl_agent(
    model_path: str,
    test_data: pd.DataFrame,
    algorithm: str = "PPO"
):
    """
    Evaluate a standard (non-regime-aware) RL agent for comparison.
    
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
    print(f"\nLoading standard {algorithm} model from {model_path}...")
    
    # Create test environment (standard)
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
    
    total_reward = 0
    
    for i in range(len(test_data)):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        
        total_reward += reward
        rewards.append(reward)
        inventories.append(info['inventory'])
        cash_values.append(info['cash'])
        pnls.append(info['total_pnl'])
        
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


def compare_all_models(regime_aware_metrics: dict, standard_rl_metrics: dict, as_metrics: dict):
    """
    Compare all three models.
    
    Parameters:
    -----------
    regime_aware_metrics : dict
        Regime-aware RL agent metrics
    standard_rl_metrics : dict
        Standard RL agent metrics
    as_metrics : dict
        Avellaneda-Stoikov metrics
    """
    print("\n" + "="*60)
    print("MODEL COMPARISON")
    print("="*60)
    
    print(f"\n{'Metric':<25} {'Regime-Aware':<15} {'Standard RL':<15} {'AS Baseline':<15}")
    print("-" * 70)
    
    metrics_to_compare = [
        ('Final P&L', 'final_pnl', '$'),
        ('Avg Reward', 'average_reward', ''),
        ('Max Inventory', 'max_inventory', ''),
        ('Avg Inventory', 'avg_inventory', ''),
        ('Final Cash', 'final_cash', '$')
    ]
    
    for name, key, prefix in metrics_to_compare:
        regime_val = regime_aware_metrics.get(key, 0)
        standard_val = standard_rl_metrics.get(key, 0)
        as_val = as_metrics.get(key, 0)
        
        print(f"{name:<25} {prefix}{regime_val:<14.2f} {prefix}{standard_val:<14.2f} {prefix}{as_val:<14.2f}")
    
    # Calculate improvements
    print("\n" + "="*60)
    print("IMPROVEMENT ANALYSIS")
    print("="*60)
    
    if as_metrics['final_pnl'] != 0:
        regime_improvement = ((regime_aware_metrics['final_pnl'] - as_metrics['final_pnl']) / abs(as_metrics['final_pnl'])) * 100
        standard_improvement = ((standard_rl_metrics['final_pnl'] - as_metrics['final_pnl']) / abs(as_metrics['final_pnl'])) * 100
        
        print(f"\nRegime-Aware vs AS Baseline: {regime_improvement:+.2f}%")
        print(f"Standard RL vs AS Baseline: {standard_improvement:+.2f}%")
        
        if standard_rl_metrics['final_pnl'] != 0:
            regime_vs_standard = ((regime_aware_metrics['final_pnl'] - standard_rl_metrics['final_pnl']) / abs(standard_rl_metrics['final_pnl'])) * 100
            print(f"Regime-Aware vs Standard RL: {regime_vs_standard:+.2f}%")
    
    # Regime-specific analysis
    print(f"\nRegime-Aware Agent Statistics:")
    print(f"  High volatility periods: {regime_aware_metrics['high_vol_fraction']*100:.1f}%")
    print(f"  Average volatility probability: {regime_aware_metrics['avg_vol_prob']:.3f}")


def main():
    """Main evaluation function."""
    
    print("="*60)
    print("Regime-Aware RL Agent Evaluation")
    print("="*60)
    
    # Configuration
    REGIME_AWARE_MODEL_PATH = "models/regime_aware_ppo_market_maker.zip"
    STANDARD_RL_MODEL_PATH = "models/ppo_market_maker.zip"
    ALGORITHM = "PPO"
    REGIME_DETECTOR = "hmm"
    TEST_SAMPLES = 10000
    
    # Generate test data with regime patterns
    print("\nGenerating test data with regime patterns...")
    base_data = generate_synthetic_order_book(
        num_samples=TEST_SAMPLES,
        base_price=50000.0,
        volatility=0.002,
        tick_size=0.1
    )
    
    # Add regime-like patterns
    n = len(base_data)
    third = n // 3
    
    for i in range(third, 2 * third):
        base_data.loc[i, 'mid_price'] = base_data.loc[i, 'mid_price'] * (1 + np.random.normal(0, 0.001))
    
    for i in range(2 * third, n):
        base_data.loc[i, 'mid_price'] = base_data.loc[i, 'mid_price'] * (1 + np.random.normal(0, 0.003))
    
    for i in range(n):
        mid = base_data.loc[i, 'mid_price']
        spread = np.random.exponential(scale=0.2)
        base_data.loc[i, 'best_bid'] = mid - spread
        base_data.loc[i, 'best_ask'] = mid + spread
    
    test_data = base_data.reset_index(drop=True)
    print(f"Generated {len(test_data)} test samples")
    
    # Evaluate regime-aware agent
    if os.path.exists(REGIME_AWARE_MODEL_PATH):
        regime_aware_metrics = evaluate_regime_aware_agent(
            REGIME_AWARE_MODEL_PATH,
            test_data,
            ALGORITHM,
            REGIME_DETECTOR
        )
    else:
        print(f"\nWarning: Regime-aware model not found at {REGIME_AWARE_MODEL_PATH}")
        regime_aware_metrics = None
    
    # Evaluate standard RL agent
    if os.path.exists(STANDARD_RL_MODEL_PATH):
        standard_rl_metrics = evaluate_standard_rl_agent(
            STANDARD_RL_MODEL_PATH,
            test_data,
            ALGORITHM
        )
    else:
        print(f"\nWarning: Standard RL model not found at {STANDARD_RL_MODEL_PATH}")
        standard_rl_metrics = None
    
    # Evaluate baseline
    as_metrics = evaluate_baseline_as(test_data)
    
    # Compare
    if regime_aware_metrics and standard_rl_metrics:
        compare_all_models(regime_aware_metrics, standard_rl_metrics, as_metrics)
    elif regime_aware_metrics:
        print("\nRegime-Aware Agent Results:")
        for key, value in regime_aware_metrics.items():
            print(f"  {key}: {value:.4f}")
    elif standard_rl_metrics:
        print("\nStandard RL Agent Results:")
        for key, value in standard_rl_metrics.items():
            print(f"  {key}: {value:.4f}")
    
    print("\nBaseline AS Results:")
    for key, value in as_metrics.items():
        print(f"  {key}: {value:.4f}")
    
    print("\nEvaluation complete!")


if __name__ == "__main__":
    main()
