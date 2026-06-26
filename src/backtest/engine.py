import numpy as np
import pandas as pd
from typing import List, Dict, Optional, Callable
from dataclasses import dataclass
from enum import Enum


class Side(Enum):
    BUY = "buy"
    SELL = "sell"


@dataclass
class Order:
    """Represents a limit order placed by the market maker."""
    side: Side
    price: float
    size: float
    timestamp: pd.Timestamp
    order_id: str


@dataclass
class Trade:
    """Represents a filled trade."""
    side: Side
    price: float
    size: float
    timestamp: pd.Timestamp
    order_id: str


@dataclass
class BacktestResult:
    """Results from a backtest."""
    timestamps: List[pd.Timestamp]
    inventory: List[float]
    cash: List[float]
    total_pnl: List[float]
    mid_prices: List[float]
    bid_quotes: List[float]
    ask_quotes: List[float]
    trades: List[Trade]
    fill_rate: float
    final_pnl: float
    max_inventory: float
    min_inventory: float
    avg_inventory: float


class BacktestEngine:
    """
    Event-driven backtesting engine for market making strategies.
    
    This engine simulates a market maker placing limit orders on an order book
    and tracks fills, inventory, and P&L over time.
    """
    
    def __init__(
        self,
        initial_cash: float = 100000.0,
        order_size: float = 0.1,
        transaction_cost: float = 0.0005,  # 0.05% per trade (legacy)
        maker_fee: float = 0.0001,  # 0.01% maker fee (typical for market makers)
        taker_fee: float = 0.0005,  # 0.05% taker fee
        use_exchange_fees: bool = False  # Use separate maker/taker fees
    ):
        """
        Initialize the backtesting engine.
        
        Parameters:
        -----------
        initial_cash : float
            Starting cash in USD
        order_size : float
            Size of each limit order (in base asset)
        transaction_cost : float
            Transaction cost as a fraction of trade value (legacy, used if use_exchange_fees=False)
        maker_fee : float
            Exchange maker fee as fraction of trade value (typical: 0.01% = 0.0001)
        taker_fee : float
            Exchange taker fee as fraction of trade value (typical: 0.05% = 0.0005)
        use_exchange_fees : bool
            If True, use maker_fee for limit orders (market makers are makers)
            If False, use transaction_cost for all trades (legacy behavior)
        """
        self.initial_cash = initial_cash
        self.order_size = order_size
        self.transaction_cost = transaction_cost
        self.maker_fee = maker_fee
        self.taker_fee = taker_fee
        self.use_exchange_fees = use_exchange_fees
        
        # State variables
        self.cash = initial_cash
        self.inventory = 0.0
        self.current_time = None
        self.trades: List[Trade] = []
        self.active_orders: List[Order] = []
        
        # History for analysis
        self.history = {
            'timestamp': [],
            'inventory': [],
            'cash': [],
            'total_pnl': [],
            'mid_price': [],
            'bid_quote': [],
            'ask_quote': []
        }
        
        self.order_counter = 0
    
    def reset(self):
        """Reset the engine to initial state."""
        self.cash = self.initial_cash
        self.inventory = 0.0
        self.current_time = None
        self.trades = []
        self.active_orders = []
        self.order_counter = 0
        self.history = {
            'timestamp': [],
            'inventory': [],
            'cash': [],
            'total_pnl': [],
            'mid_price': [],
            'bid_quote': [],
            'ask_quote': []
        }
    
    def _generate_order_id(self) -> str:
        """Generate a unique order ID."""
        self.order_counter += 1
        return f"order_{self.order_counter}"
    
    def place_order(self, side: Side, price: float, timestamp: pd.Timestamp):
        """
        Place a limit order.
        
        Parameters:
        -----------
        side : Side
            BUY or SELL
        price : float
            Limit price
        timestamp : pd.Timestamp
            Order placement time
        """
        order = Order(
            side=side,
            price=price,
            size=self.order_size,
            timestamp=timestamp,
            order_id=self._generate_order_id()
        )
        self.active_orders.append(order)
    
    def cancel_all_orders(self):
        """Cancel all active orders."""
        self.active_orders = []
    
    def check_fills(
        self,
        best_bid: float,
        best_ask: float,
        timestamp: pd.Timestamp
    ) -> List[Trade]:
        """
        Check if any active orders would be filled.
        
        Uses probabilistic fill logic: orders are more likely to fill
        when they're closer to the market prices.
        
        Parameters:
        -----------
        best_bid : float
            Current best bid in the market
        best_ask : float
            Current best ask in the market
        timestamp : pd.Timestamp
            Current timestamp
            
        Returns:
        --------
        List[Trade]
            List of filled trades
        """
        filled_trades = []
        remaining_orders = []
        
        for order in self.active_orders:
            filled = False
            
            if order.side == Side.BUY:
                # Buy order: probability increases as our bid approaches market ask
                distance = order.price - best_ask
                # If our bid is at or above market ask, guaranteed fill
                if distance >= 0:
                    filled = True
                # Otherwise, probabilistic fill based on proximity
                else:
                    # Fill probability increases as we get closer to market
                    mid_price = (best_bid + best_ask) / 2
                    spread = best_ask - best_bid
                    our_distance_from_mid = abs(order.price - mid_price)
                    fill_prob = max(0, 1 - (our_distance_from_mid / (spread * 2)))
                    filled = np.random.random() < fill_prob
            else:  # Side.SELL
                # Sell order: probability increases as our ask approaches market bid
                distance = best_bid - order.price
                # If our ask is at or below market bid, guaranteed fill
                if distance >= 0:
                    filled = True
                # Otherwise, probabilistic fill based on proximity
                else:
                    mid_price = (best_bid + best_ask) / 2
                    spread = best_ask - best_bid
                    our_distance_from_mid = abs(order.price - mid_price)
                    fill_prob = max(0, 1 - (our_distance_from_mid / (spread * 2)))
                    filled = np.random.random() < fill_prob
            
            if filled:
                trade = Trade(
                    side=order.side,
                    price=order.price,
                    size=order.size,
                    timestamp=timestamp,
                    order_id=order.order_id
                )
                filled_trades.append(trade)
                
                # Update inventory and cash
                cost = order.price * order.size
                
                # Calculate fee based on fee model
                if self.use_exchange_fees:
                    # Market makers are makers, so use maker fee
                    fee = cost * self.maker_fee
                else:
                    # Legacy behavior: use transaction cost
                    fee = cost * self.transaction_cost
                
                if order.side == Side.BUY:
                    self.inventory += order.size
                    self.cash -= (cost + fee)
                else:
                    self.inventory -= order.size
                    self.cash += (cost - fee)
            else:
                remaining_orders.append(order)
        
        self.active_orders = remaining_orders
        self.trades.extend(filled_trades)
        
        return filled_trades
    
    def calculate_total_pnl(self, mid_price: float) -> float:
        """
        Calculate total P&L including unrealized P&L.
        
        Parameters:
        -----------
        mid_price : float
            Current mid-price for marking inventory
            
        Returns:
        --------
        float
            Total P&L (realized + unrealized)
        """
        realized_pnl = self.cash - self.initial_cash
        unrealized_pnl = self.inventory * mid_price
        return realized_pnl + unrealized_pnl
    
    def update_history(
        self,
        timestamp: pd.Timestamp,
        mid_price: float,
        bid_quote: Optional[float] = None,
        ask_quote: Optional[float] = None
    ):
        """
        Update history with current state.
        
        Parameters:
        -----------
        timestamp : pd.Timestamp
            Current timestamp
        mid_price : float
            Current mid-price
        bid_quote : float, optional
            Current bid quote
        ask_quote : float, optional
            Current ask quote
        """
        self.history['timestamp'].append(timestamp)
        self.history['inventory'].append(self.inventory)
        self.history['cash'].append(self.cash)
        self.history['total_pnl'].append(self.calculate_total_pnl(mid_price))
        self.history['mid_price'].append(mid_price)
        self.history['bid_quote'].append(bid_quote if bid_quote else np.nan)
        self.history['ask_quote'].append(ask_quote if ask_quote else np.nan)
    
    def run_backtest(
        self,
        order_book_data: pd.DataFrame,
        strategy_func: Callable,
        strategy_params: Optional[Dict] = None
    ) -> BacktestResult:
        """
        Run a backtest on historical order book data.
        
        Parameters:
        -----------
        order_book_data : pd.DataFrame
            Order book data with columns: timestamp, mid_price, 
            best_bid, best_ask, bid_size, ask_size
        strategy_func : Callable
            Function that takes (mid_price, inventory, current_time, params)
            and returns (bid_price, ask_price)
        strategy_params : Dict, optional
            Parameters to pass to the strategy function
            
        Returns:
        --------
        BacktestResult
            Results of the backtest
        """
        self.reset()
        
        if strategy_params is None:
            strategy_params = {}
        
        orders_placed = 0
        orders_filled = 0
        
        for idx, row in order_book_data.iterrows():
            timestamp = row['timestamp']
            mid_price = row['mid_price']
            best_bid = row['best_bid']
            best_ask = row['best_ask']
            
            self.current_time = timestamp
            
            # Cancel previous orders
            self.cancel_all_orders()
            
            # Get new quotes from strategy
            bid_quote, ask_quote = strategy_func(
                mid_price=mid_price,
                inventory=self.inventory,
                current_time=idx,
                params=strategy_params
            )
            
            # Place new orders
            if bid_quote is not None and bid_quote > 0:
                self.place_order(Side.BUY, bid_quote, timestamp)
                orders_placed += 1
            
            if ask_quote is not None and ask_quote > 0:
                self.place_order(Side.SELL, ask_quote, timestamp)
                orders_placed += 1
            
            # Check for fills
            fills = self.check_fills(best_bid, best_ask, timestamp)
            orders_filled += len(fills)
            
            # Update history
            self.update_history(timestamp, mid_price, bid_quote, ask_quote)
        
        # Calculate final metrics
        final_mid_price = order_book_data['mid_price'].iloc[-1]
        final_pnl = self.calculate_total_pnl(final_mid_price)
        
        inventory_history = np.array(self.history['inventory'])
        max_inventory = np.max(inventory_history)
        min_inventory = np.min(inventory_history)
        avg_inventory = np.mean(inventory_history)
        
        fill_rate = orders_filled / orders_placed if orders_placed > 0 else 0.0
        
        return BacktestResult(
            timestamps=self.history['timestamp'],
            inventory=self.history['inventory'],
            cash=self.history['cash'],
            total_pnl=self.history['total_pnl'],
            mid_prices=self.history['mid_price'],
            bid_quotes=self.history['bid_quote'],
            ask_quotes=self.history['ask_quote'],
            trades=self.trades,
            fill_rate=fill_rate,
            final_pnl=final_pnl,
            max_inventory=max_inventory,
            min_inventory=min_inventory,
            avg_inventory=avg_inventory
        )
