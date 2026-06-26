import numpy as np
import pandas as pd
import gymnasium as gym
from gymnasium import spaces
from typing import Optional, Tuple, Dict, Any
from src.backtest.engine import BacktestEngine, Side


class MarketMakerEnv(gym.Env):
    """
    Gym environment for market making with reinforcement learning.
    
    State space:
    - Normalized mid-price returns
    - Inventory position (normalized)
    - Volatility estimate (rolling std)
    - Order book imbalance
    - Time of day (normalized)
    
    Action space:
    - Continuous bid offset from mid-price
    - Continuous ask offset from mid-price
    
    Reward:
    - Realized spread captured
    - Minus inventory penalty
    - Minus transaction costs
    """
    
    metadata = {'render_modes': ['human']}
    
    def __init__(
        self,
        order_book_data: pd.DataFrame,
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
        reward_scaling: float = 1.0
    ):
        """
        Initialize the market making environment.
        
        Parameters:
        -----------
        order_book_data : pd.DataFrame
            Historical order book data with columns: timestamp, mid_price, 
            best_bid, best_ask, bid_size, ask_size
        initial_cash : float
            Starting cash in USD
        order_size : float
            Size of each limit order (in base asset)
        transaction_cost : float
            Transaction cost as a fraction of trade value (legacy)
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
            Window size for volatility and imbalance calculations
        inventory_penalty : float
            Penalty coefficient for holding inventory
        reward_scaling : float
            Scaling factor for rewards
        """
        super().__init__()
        
        self.order_book_data = order_book_data.reset_index(drop=True)
        self.initial_cash = initial_cash
        self.order_size = order_size
        self.transaction_cost = transaction_cost
        self.maker_fee = maker_fee
        self.taker_fee = taker_fee
        self.use_exchange_fees = use_exchange_fees
        self.max_inventory = max_inventory
        self.max_offset = max_offset
        self.window_size = window_size
        self.inventory_penalty = inventory_penalty
        self.reward_scaling = reward_scaling
        
        # Initialize backtest engine
        self.engine = BacktestEngine(
            initial_cash=initial_cash,
            order_size=order_size,
            transaction_cost=transaction_cost,
            maker_fee=maker_fee,
            taker_fee=taker_fee,
            use_exchange_fees=use_exchange_fees
        )
        
        # Action space: [bid_offset, ask_offset] from mid-price
        # Continuous values in [-max_offset, max_offset]
        self.action_space = spaces.Box(
            low=-max_offset,
            high=max_offset,
            shape=(2,),
            dtype=np.float32
        )
        
        # State space: [mid_price_return, inventory, volatility, imbalance, time]
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(5,),
            dtype=np.float32
        )
        
        # Episode state
        self.current_step = 0
        self.max_steps = len(self.order_book_data)
        self.price_history = []
        self.last_mid_price = None
        self.last_pnl = 0.0
        
    def reset(self, seed: Optional[int] = None) -> Tuple[np.ndarray, Dict]:
        """
        Reset the environment to initial state.
        
        Returns:
        --------
        observation : np.ndarray
            Initial state observation
        info : dict
            Additional information
        """
        super().reset(seed=seed)
        
        # Reset engine
        self.engine.reset()
        
        # Reset episode state
        self.current_step = 0
        self.price_history = []
        self.last_mid_price = None
        self.last_pnl = 0.0
        
        # Get initial state
        observation = self._get_observation()
        
        info = {
            'step': self.current_step,
            'cash': self.engine.cash,
            'inventory': self.engine.inventory
        }
        
        return observation, info
    
    def _get_observation(self) -> np.ndarray:
        """
        Get current state observation.
        
        Returns:
        --------
        np.ndarray
            State vector: [mid_price_return, inventory, volatility, imbalance, time]
        """
        if self.current_step >= len(self.order_book_data):
            return np.zeros(5, dtype=np.float32)
        
        row = self.order_book_data.iloc[self.current_step]
        mid_price = row['mid_price']
        best_bid = row['best_bid']
        best_ask = row['best_ask']
        bid_size = row['bid_size']
        ask_size = row['ask_size']
        
        # 1. Mid-price return (normalized)
        if self.last_mid_price is not None:
            mid_return = (mid_price - self.last_mid_price) / self.last_mid_price
        else:
            mid_return = 0.0
        
        self.last_mid_price = mid_price
        self.price_history.append(mid_price)
        
        # 2. Inventory (normalized)
        inventory = self.engine.inventory / self.max_inventory
        
        # 3. Volatility (rolling std of returns)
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
        
        state = np.array([
            mid_return,
            inventory,
            volatility,
            imbalance,
            time_normalized
        ], dtype=np.float32)
        
        return state
    
    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """
        Execute one step in the environment.
        
        Parameters:
        -----------
        action : np.ndarray
            [bid_offset, ask_offset] from mid-price
            
        Returns:
        --------
        observation : np.ndarray
            Next state observation
        reward : float
            Reward for this step
        terminated : bool
            Whether the episode has terminated
        truncated : bool
            Whether the episode was truncated
        info : dict
            Additional information
        """
        bid_offset, ask_offset = action
        
        # Clamp offsets to valid range
        bid_offset = np.clip(bid_offset, -self.max_offset, self.max_offset)
        ask_offset = np.clip(ask_offset, -self.max_offset, self.max_offset)
        
        # Get current market data
        if self.current_step >= len(self.order_book_data):
            observation = np.zeros(5, dtype=np.float32)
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
        inventory_penalty = self.inventory_penalty * abs(self.engine.inventory)
        cost_penalty = 0.0
        
        for fill in fills:
            # Spread captured (difference between mid and fill price)
            spread_reward += abs(mid_price - fill.price) * fill.size
            # Transaction cost
            cost_penalty += fill.price * fill.size * self.transaction_cost
        
        # Total reward
        reward = (spread_reward - inventory_penalty - cost_penalty) * self.reward_scaling
        
        # Update engine history
        self.engine.update_history(row['timestamp'], mid_price, bid_price, ask_price)
        
        # Move to next step
        self.current_step += 1
        
        # Check termination
        terminated = self.current_step >= self.max_steps
        truncated = abs(self.engine.inventory) > self.max_inventory
        
        # Get next observation
        observation = self._get_observation()
        
        info = {
            'step': self.current_step,
            'cash': self.engine.cash,
            'inventory': self.engine.inventory,
            'total_pnl': current_pnl,
            'fills': len(fills),
            'bid_price': bid_price,
            'ask_price': ask_price
        }
        
        return observation, reward, terminated, truncated, info
    
    def render(self):
        """Render the environment (optional)."""
        pass
    
    def close(self):
        """Clean up environment resources."""
        pass
