import numpy as np
import pandas as pd
import gymnasium as gym
from gymnasium import spaces
from typing import Optional, Tuple, Dict, Any
from src.backtest.engine import BacktestEngine, Side
from src.regime.hmm_detector import HMMVolatilityRegimeDetector, GARCHVolatilityEstimator


class RegimeAwareMarketMakerEnv(gym.Env):
    """
    Regime-aware market making environment with volatility detection.
    
    This environment extends the basic market making environment by:
    1. Detecting volatility regimes using HMM or GARCH
    2. Adjusting risk parameters based on regime
    3. Including regime information in the state space
    
    In calm (low-volatility) regimes:
    - Tighter spreads (more competitive quoting)
    - Higher inventory tolerance
    
    In stressed (high-volatility) regimes:
    - Wider spreads (more conservative quoting)
    - Lower inventory tolerance
    """
    
    metadata = {'render_modes': ['human']}
    
    def __init__(
        self,
        order_book_data: pd.DataFrame,
        regime_detector_type: str = "hmm",  # "hmm" or "garch"
        initial_cash: float = 100000.0,
        order_size: float = 0.1,
        transaction_cost: float = 0.0005,
        maker_fee: float = 0.0001,
        taker_fee: float = 0.0005,
        use_exchange_fees: bool = False,
        max_inventory: float = 5.0,
        max_offset: float = 10.0,
        window_size: int = 100,
        inventory_penalty: float = 0.01,
        reward_scaling: float = 1.0,
        regime_adjustment: bool = True
    ):
        """
        Initialize the regime-aware market making environment.
        
        Parameters:
        -----------
        order_book_data : pd.DataFrame
            Historical order book data
        regime_detector_type : str
            Type of regime detector: "hmm" or "garch"
        initial_cash : float
            Starting cash in USD
        order_size : float
            Size of each limit order
        transaction_cost : float
            Transaction cost as fraction of trade value (legacy)
        maker_fee : float
            Exchange maker fee as fraction of trade value (typical: 0.01%)
        taker_fee : float
            Exchange taker fee as fraction of trade value (typical: 0.05%)
        use_exchange_fees : bool
            If True, use maker_fee for limit orders (market makers are makers)
        max_inventory : float
            Maximum absolute inventory position
        max_offset : float
            Maximum bid/ask offset from mid-price
        window_size : int
            Window size for calculations
        inventory_penalty : float
            Penalty coefficient for holding inventory
        reward_scaling : float
            Scaling factor for rewards
        regime_adjustment : bool
            Whether to adjust parameters based on regime
        """
        super().__init__()
        
        self.order_book_data = order_book_data.reset_index(drop=True)
        self.regime_detector_type = regime_detector_type
        self.initial_cash = initial_cash
        self.order_size = order_size
        self.transaction_cost = transaction_cost
        self.maker_fee = maker_fee
        self.taker_fee = taker_fee
        self.use_exchange_fees = use_exchange_fees
        self.base_max_inventory = max_inventory
        self.base_max_offset = max_offset
        self.window_size = window_size
        self.base_inventory_penalty = inventory_penalty
        self.reward_scaling = reward_scaling
        self.regime_adjustment = regime_adjustment
        
        # Initialize backtest engine
        self.engine = BacktestEngine(
            initial_cash=initial_cash,
            order_size=order_size,
            transaction_cost=transaction_cost,
            maker_fee=maker_fee,
            taker_fee=taker_fee,
            use_exchange_fees=use_exchange_fees
        )
        
        # Initialize regime detector
        self.regime_detector = self._init_regime_detector()
        
        # Fit regime detector on historical data
        self._fit_regime_detector()
        
        # Current regime state
        self.current_regime = 0  # 0 = low vol, 1 = high vol
        self.current_vol_prob = 0.0
        
        # Action space: [bid_offset, ask_offset] from mid-price
        self.action_space = spaces.Box(
            low=-max_offset,
            high=max_offset,
            shape=(2,),
            dtype=np.float32
        )
        
        # State space: [mid_price_return, inventory, volatility, imbalance, time, regime, vol_prob]
        # Extended to include regime information
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(7,),
            dtype=np.float32
        )
        
        # Episode state
        self.current_step = 0
        self.max_steps = len(self.order_book_data)
        self.price_history = []
        self.last_mid_price = None
        self.last_pnl = 0.0
        
        # Dynamic parameters based on regime
        self.current_max_inventory = max_inventory
        self.current_max_offset = max_offset
        self.current_inventory_penalty = inventory_penalty
        
    def _init_regime_detector(self):
        """Initialize the regime detector based on type."""
        if self.regime_detector_type == "hmm":
            return HMMVolatilityRegimeDetector(
                n_components=2,
                covariance_type="full",
                n_iter=100,
                random_state=42
            )
        elif self.regime_detector_type == "garch":
            return GARCHVolatilityEstimator(
                p=1,
                q=1,
                mean="Constant",
                vol="GARCH",
                dist="normal"
            )
        else:
            raise ValueError(f"Unknown regime detector type: {self.regime_detector_type}")
    
    def _fit_regime_detector(self):
        """Fit the regime detector on historical data."""
        # Calculate returns from mid prices
        mid_prices = self.order_book_data['mid_price']
        returns = mid_prices.pct_change().dropna()
        
        if len(returns) > self.window_size:
            try:
                if self.regime_detector_type == "hmm":
                    self.regime_detector.fit(returns, window=self.window_size)
                else:
                    self.regime_detector.fit(returns)
            except Exception as e:
                print(f"Warning: Failed to fit regime detector: {e}")
                print("Proceeding without regime detection")
                self.regime_adjustment = False
    
    def _update_regime_state(self):
        """Update current regime based on recent data."""
        if not self.regime_adjustment or len(self.price_history) < self.window_size:
            return
        
        # Get recent returns
        recent_prices = pd.Series(self.price_history[-self.window_size:])
        recent_returns = recent_prices.pct_change().dropna()
        
        if len(recent_returns) < 10:
            return
        
        try:
            if self.regime_detector_type == "hmm":
                # Predict regime
                regimes = self.regime_detector.predict(recent_returns, window=min(20, len(recent_returns)))
                self.current_regime = regimes[-1] if len(regimes) > 0 else 0
                
                # Get probability
                vol_prob = self.regime_detector.predict_proba(recent_returns, window=min(20, len(recent_returns)))
                self.current_vol_prob = vol_prob[-1] if len(vol_prob) > 0 else 0.0
            else:
                # GARCH-based regime detection
                regimes = self.regime_detector.detect_regime(recent_returns, threshold=0.02)
                self.current_regime = regimes[-1] if len(regimes) > 0 else 0
                self.current_vol_prob = 1.0 if self.current_regime == 1 else 0.0
            
            # Adjust parameters based on regime
            self._adjust_parameters()
            
        except Exception as e:
            # Fallback to default if prediction fails
            self.current_regime = 0
            self.current_vol_prob = 0.0
    
    def _adjust_parameters(self):
        """Adjust trading parameters based on regime."""
        if not self.regime_adjustment:
            return
        
        if self.current_regime == 1:  # High volatility regime
            # More conservative: wider spreads, lower inventory tolerance
            self.current_max_inventory = self.base_max_inventory * 0.5
            self.current_max_offset = self.base_max_offset * 1.5
            self.current_inventory_penalty = self.base_inventory_penalty * 2.0
        else:  # Low volatility regime
            # More aggressive: tighter spreads, higher inventory tolerance
            self.current_max_inventory = self.base_max_inventory
            self.current_max_offset = self.base_max_offset
            self.current_inventory_penalty = self.base_inventory_penalty * 0.5
    
    def reset(self, seed: Optional[int] = None) -> Tuple[np.ndarray, Dict]:
        """Reset the environment to initial state."""
        super().reset(seed=seed)
        
        # Reset engine
        self.engine.reset()
        
        # Reset episode state
        self.current_step = 0
        self.price_history = []
        self.last_mid_price = None
        self.last_pnl = 0.0
        
        # Reset regime state
        self.current_regime = 0
        self.current_vol_prob = 0.0
        self.current_max_inventory = self.base_max_inventory
        self.current_max_offset = self.base_max_offset
        self.current_inventory_penalty = self.base_inventory_penalty
        
        # Get initial state
        observation = self._get_observation()
        
        info = {
            'step': self.current_step,
            'cash': self.engine.cash,
            'inventory': self.engine.inventory,
            'regime': self.current_regime,
            'vol_prob': self.current_vol_prob
        }
        
        return observation, info
    
    def _get_observation(self) -> np.ndarray:
        """Get current state observation."""
        if self.current_step >= len(self.order_book_data):
            return np.zeros(7, dtype=np.float32)
        
        row = self.order_book_data.iloc[self.current_step]
        mid_price = row['mid_price']
        best_bid = row['best_bid']
        best_ask = row['best_ask']
        bid_size = row['bid_size']
        ask_size = row['ask_size']
        
        # 1. Mid-price return
        if self.last_mid_price is not None:
            mid_return = (mid_price - self.last_mid_price) / self.last_mid_price
        else:
            mid_return = 0.0
        
        self.last_mid_price = mid_price
        self.price_history.append(mid_price)
        
        # 2. Inventory (normalized)
        inventory = self.engine.inventory / self.base_max_inventory
        
        # 3. Volatility (rolling std)
        if len(self.price_history) >= self.window_size:
            returns = pd.Series(self.price_history[-self.window_size:]).pct_change().dropna()
            volatility = returns.std() if len(returns) > 0 else 0.0
        else:
            volatility = 0.0
        
        # 4. Order book imbalance
        total_size = bid_size + ask_size
        imbalance = (bid_size - ask_size) / total_size if total_size > 0 else 0.0
        
        # 5. Time (normalized)
        time_normalized = self.current_step / self.max_steps
        
        # 6. Regime (0 or 1)
        regime = self.current_regime
        
        # 7. Volatility probability
        vol_prob = self.current_vol_prob
        
        state = np.array([
            mid_return,
            inventory,
            volatility,
            imbalance,
            time_normalized,
            regime,
            vol_prob
        ], dtype=np.float32)
        
        return state
    
    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """Execute one step in the environment."""
        bid_offset, ask_offset = action
        
        # Clamp offsets to current regime-adjusted limits
        bid_offset = np.clip(bid_offset, -self.current_max_offset, self.current_max_offset)
        ask_offset = np.clip(ask_offset, -self.current_max_offset, self.current_max_offset)
        
        # Get current market data
        if self.current_step >= len(self.order_book_data):
            observation = np.zeros(7, dtype=np.float32)
            return observation, 0.0, True, False, {}
        
        row = self.order_book_data.iloc[self.current_step]
        mid_price = row['mid_price']
        best_bid = row['best_bid']
        best_ask = row['best_ask']
        
        # Calculate quotes from offsets
        bid_price = mid_price + bid_offset
        ask_price = mid_price + ask_offset
        
        # Ensure bid < ask
        if bid_price >= ask_price:
            bid_price = mid_price - abs(bid_offset)
            ask_price = mid_price + abs(ask_offset)
        
        # Cancel previous orders
        self.engine.cancel_all_orders()
        
        # Place new orders
        if bid_price > 0:
            self.engine.place_order(Side.BUY, bid_price, row['timestamp'])
        if ask_price > 0:
            self.engine.place_order(Side.SELL, ask_price, row['timestamp'])
        
        # Check for fills
        fills = self.engine.check_fills(best_bid, best_ask, row['timestamp'])
        
        # Calculate reward
        current_pnl = self.engine.calculate_total_pnl(mid_price)
        pnl_change = current_pnl - self.last_pnl
        self.last_pnl = current_pnl
        
        # Reward components
        spread_reward = 0.0
        inventory_penalty = self.current_inventory_penalty * abs(self.engine.inventory)
        cost_penalty = 0.0
        
        for fill in fills:
            spread_reward += abs(mid_price - fill.price) * fill.size
            cost_penalty += fill.price * fill.size * self.transaction_cost
        
        # Total reward
        reward = (spread_reward - inventory_penalty - cost_penalty) * self.reward_scaling
        
        # Update engine history
        self.engine.update_history(row['timestamp'], mid_price, bid_price, ask_price)
        
        # Move to next step
        self.current_step += 1
        
        # Update regime state
        self._update_regime_state()
        
        # Check termination
        terminated = self.current_step >= self.max_steps
        truncated = abs(self.engine.inventory) > self.current_max_inventory
        
        # Get next observation
        observation = self._get_observation()
        
        info = {
            'step': self.current_step,
            'cash': self.engine.cash,
            'inventory': self.engine.inventory,
            'total_pnl': current_pnl,
            'fills': len(fills),
            'bid_price': bid_price,
            'ask_price': ask_price,
            'regime': self.current_regime,
            'vol_prob': self.current_vol_prob,
            'current_max_inventory': self.current_max_inventory,
            'current_max_offset': self.current_max_offset
        }
        
        return observation, reward, terminated, truncated, info
    
    def render(self):
        """Render the environment (optional)."""
        pass
    
    def close(self):
        """Clean up environment resources."""
        pass
