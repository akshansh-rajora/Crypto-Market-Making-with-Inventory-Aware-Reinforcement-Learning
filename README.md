# Market Making Agent with Reinforcement Learning

A project to build a market making agent that dynamically quotes bid-ask spreads on a crypto order book, managing inventory risk using reinforcement learning rather than closed-form solutions.

## Project Phases

### Phase 1 — Classical Baseline ✅
Implement the Avellaneda-Stoikov (2008) model:
- Derive reservation price and optimal spread analytically
- Backtest on Level 2 order book data (Tardis.dev has free historical crypto order book data)
- Measure P&L, inventory exposure, and fill rate

### Phase 2 — RL Agent ✅
Replace the closed-form policy with a PPO or SAC agent:
- State space: mid-price, inventory position, volatility estimate, order book imbalance, time of day
- Action space: bid/ask offset from mid (continuous)
- Reward: realised spread captured minus inventory penalty minus transaction costs
- Train on historical data, evaluate on held-out periods

### Phase 3 — Regime Awareness ✅
Add a volatility regime detector (HMM or GARCH-based) that switches the agent's risk appetite — tightening spreads in calm markets, widening in stressed ones.

## Tech Stack

- **Data**: Tardis.dev (free tier) or Binance historical klines + order book snapshots
- **Backtesting**: Custom event-driven engine
- **RL**: Stable-Baselines3 (SAC or PPO) - for Phase 2
- **Regime detection**: hmmlearn or arch (GARCH) - for Phase 3
- **Visualization**: Plotly dashboard

## Installation

```bash
pip install -r requirements.txt
```

## Project Structure

```
.
├── src/
│   ├── models/
│   │   └── avellaneda_stoikov.py    # Avellaneda-Stoikov model implementation
│   ├── data/
│   │   └── fetcher.py                # Data fetching from Tardis.dev
│   ├── backtest/
│   │   └── engine.py                 # Event-driven backtesting engine
│   ├── rl/
│   │   ├── market_maker_env.py       # Gym environment for RL training
│   │   └── regime_aware_env.py       # Regime-aware Gym environment
│   ├── regime/
│   │   └── hmm_detector.py           # HMM and GARCH regime detectors
│   └── visualization/
│       └── dashboard.py              # Plotly visualization dashboard
├── run_backtest.py                   # Main script to run Phase 1 backtest
├── train_rl_agent.py                 # Script to train RL agent (Phase 2)
├── evaluate_rl_agent.py              # Script to evaluate trained agent
├── train_regime_aware_agent.py       # Script to train regime-aware agent (Phase 3)
├── evaluate_regime_aware_agent.py    # Script to evaluate regime-aware agent
├── requirements.txt
└── README.md
```

## Phase 1 Usage

### Running the Backtest

```bash
python run_backtest.py
```

This will:
1. Generate synthetic order book data (or fetch real data from Tardis.dev if configured)
2. Initialize the Avellaneda-Stoikov model with default parameters
3. Run the backtest using the event-driven engine
4. Display results and generate interactive Plotly visualizations
5. Save the dashboard as `backtest_results.html`

### Using Real Data

To use real historical data from Tardis.dev:

1. Sign up for a free API key at [tardis.dev](https://tardis.dev)
2. Modify `run_backtest.py` to uncomment the real data fetching section
3. Add your API key

```python
fetcher = OrderBookFetcher(api_key="your_api_key_here")
order_book_data = fetcher.fetch_order_book(
    exchange="binance",
    symbol="BTC-USDT",
    from_date="2024-01-01",
    to_date="2024-01-02"
)
```

### Model Parameters

The Avellaneda-Stoikov model has the following key parameters:

- **gamma (γ)**: Risk aversion parameter (higher = more risk averse)
- **sigma (σ)**: Volatility of the asset (per unit time)
- **T**: Terminal time (time horizon for the strategy)
- **kappa (κ)**: Intensity parameter of Poisson process for order arrivals

These can be adjusted in `run_backtest.py` to experiment with different risk profiles.

### Exchange Fees

The backtest engine supports two fee models:

**Legacy Model (default in older code):**
- Single `transaction_cost` parameter applied to all trades
- Default: 0.05% (0.0005)

**Exchange Fee Model (recommended for market makers):**
- `maker_fee`: Fee for limit orders that provide liquidity (typical: 0.01% = 0.0001)
- `taker_fee`: Fee for market orders that take liquidity (typical: 0.05% = 0.0005)
- `use_exchange_fees`: Set to True to use separate maker/taker fees

Since market makers place limit orders and provide liquidity, they pay the maker fee (typically lower than taker fee). The backtest engine automatically uses the maker fee when `use_exchange_fees=True`.

Example:
```python
engine = BacktestEngine(
    initial_cash=100000.0,
    order_size=0.1,
    transaction_cost=0.0005,  # Legacy fee (not used if use_exchange_fees=True)
    maker_fee=0.0001,  # 0.01% maker fee (typical for Binance)
    taker_fee=0.0005,  # 0.05% taker fee
    use_exchange_fees=True  # Use separate maker/taker fees
)
```

### Key Formulas

**Reservation Price:**
```
r = s - γ * σ² * (T - t) * q
```
where s is the mid-price, q is inventory, and (T-t) is time remaining.

**Optimal Half-Spread:**
```
δ = γ * σ² * (T - t) + (2/γ) * ln(1 + γ/κ)
```

**Bid and Ask Quotes:**
```
bid = r - δ
ask = r + δ
```

## Metrics

The backtest engine tracks the following metrics:

- **Total P&L**: Realized + unrealized profit and loss
- **Inventory Position**: Current holdings of the base asset
- **Fill Rate**: Percentage of orders that get filled
- **Cash Balance**: Available cash in USD
- **Trade Statistics**: Number of buy/sell trades, average size

## Phase 2 Usage

### Training the RL Agent

```bash
python train_rl_agent.py
```

This will:
1. Generate synthetic training data (50,000 samples)
2. Split into train/validation sets (80/20)
3. Create the Gym environment with state/action/reward definitions
4. Train a PPO or SAC agent (configurable via ALGORITHM variable)
5. Save the trained model to `models/` directory
6. Evaluate on validation data

### Environment Details

**State Space (5 dimensions):**
- Mid-price return (normalized)
- Inventory position (normalized by max_inventory)
- Volatility estimate (rolling std of returns)
- Order book imbalance (bid_size - ask_size) / total_size
- Time normalized (current_step / max_steps)

**Action Space (2 continuous):**
- Bid offset from mid-price (in [-max_offset, max_offset])
- Ask offset from mid-price (in [-max_offset, max_offset])

**Reward Function:**
```
reward = (spread_captured - inventory_penalty - transaction_costs) * scaling_factor
```

### Evaluating the Trained Agent

```bash
python evaluate_rl_agent.py
```

This will:
1. Load the trained model
2. Evaluate on held-out test data
3. Compare against the baseline Avellaneda-Stoikov model
4. Display performance metrics and improvement percentages

### Training Configuration

Key parameters in `train_rl_agent.py`:
- `ALGORITHM`: "PPO" or "SAC"
- `TOTAL_TIMESTEPS`: Training duration (default: 100,000)
- `TRAINING_SAMPLES`: Number of synthetic samples (default: 50,000)
- `max_inventory`: Maximum allowed inventory (default: 5.0)
- `max_offset`: Maximum bid/ask offset (default: 10.0)
- `inventory_penalty`: Penalty for holding inventory (default: 0.01)

## Phase 3 Usage

### Training the Regime-Aware Agent

```bash
python train_regime_aware_agent.py
```

This will:
1. Generate synthetic training data with regime-like volatility patterns
2. Split into train/validation sets (80/20)
3. Initialize HMM or GARCH regime detector on historical data
4. Create the regime-aware Gym environment
5. Train a PPO or SAC agent that adapts to volatility regimes
6. Save the trained model to `models/` directory
7. Evaluate on validation data with regime statistics

### Regime Detection Methods

**HMM (Hidden Markov Model):**
- Learns hidden volatility states from historical data
- Provides probabilistic regime classification
- Uses rolling volatility, mean absolute return, and range as features
- Automatically identifies high/low volatility states
- **Fallback**: If hmmlearn cannot be installed (requires C++ build tools on Windows), uses simple threshold-based regime detection

**GARCH (Generalized Autoregressive Conditional Heteroskedasticity):**
- Models conditional volatility using GARCH(1,1)
- Provides time-varying volatility estimates
- Classifies regimes based on volatility threshold
- Better for capturing volatility clustering
- **Fallback**: If arch cannot be installed, uses EWMA (Exponentially Weighted Moving Average) with λ=0.94 (RiskMetrics standard)

**Note**: The fallback implementations are simpler but still provide effective regime detection without requiring C++ build tools. To use the full HMM/GARCH implementations, install the optional dependencies:
```bash
pip install hmmlearn arch
```

### Regime-Aware Behavior

**Low Volatility (Calm) Regime:**
- Tighter spreads (more competitive quoting)
- Higher inventory tolerance (up to max_inventory)
- Lower inventory penalty
- More aggressive market making

**High Volatility (Stressed) Regime:**
- Wider spreads (more conservative quoting)
- Lower inventory tolerance (50% of max_inventory)
- Higher inventory penalty (2x base)
- More risk-averse market making

### Extended State Space

The regime-aware environment extends the state space from 5 to 7 dimensions:
- Original 5 dimensions (mid-price return, inventory, volatility, imbalance, time)
- **Regime label** (0 = low vol, 1 = high vol)
- **Volatility probability** (confidence in regime classification)

### Evaluating the Regime-Aware Agent

```bash
python evaluate_regime_aware_agent.py
```

This will:
1. Load the trained regime-aware model
2. Evaluate on held-out test data with regime patterns
3. Compare against standard RL agent (without regime awareness)
4. Compare against baseline Avellaneda-Stoikov model
5. Display performance metrics and regime statistics
6. Show improvement percentages across all three approaches

### Regime-Aware Configuration

Key parameters in `train_regime_aware_agent.py`:
- `ALGORITHM`: "PPO" or "SAC"
- `REGIME_DETECTOR`: "hmm" or "garch"
- `TOTAL_TIMESTEPS`: Training duration (default: 100,000)
- `TRAINING_SAMPLES`: Number of synthetic samples (default: 50,000)
- `regime_adjustment`: Whether to adjust parameters based on regime (default: True)

## References

- Avellaneda, M., & Stoikov, S. (2008). High-frequency trading in a limit order book. Quantitative Finance, 8(3), 217-224.
- Tardis.dev: Historical cryptocurrency market data

## License

This project is for educational and research purposes.
# Crypto-Market-Making-with-Inventory-Aware-Reinforcement-Learning
# Crypto-Market-Making-with-Inventory-Aware-Reinforcement-Learning
