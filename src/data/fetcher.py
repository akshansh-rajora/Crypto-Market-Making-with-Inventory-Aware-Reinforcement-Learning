import pandas as pd
from tardis_dev import download_datasets
from typing import Optional, List
from datetime import datetime, timedelta
import os
import glob


class OrderBookFetcher:
    """
    Fetch historical order book data from Tardis.dev.
    
    Tardis.dev provides free historical cryptocurrency market data including
    Level 2 order book snapshots, trades, and quotes.
    """
    
    def __init__(self, api_key: Optional[str] = None, data_dir: str = "data"):
        """
        Initialize the order book fetcher.
        
        Parameters:
        -----------
        api_key : str, optional
            Tardis.dev API key (free tier available without key)
        data_dir : str
            Directory to store downloaded data
        """
        self.api_key = api_key
        self.data_dir = data_dir
        os.makedirs(data_dir, exist_ok=True)
    
    def download_data(
        self,
        exchange: str = "binance",
        symbols: List[str] = ["BTCUSDT"],
        data_types: List[str] = ["trades", "incremental_book_L2"],
        from_date: str = "2024-03-01",
        to_date: str = "2024-03-02"
    ):
        """
        Download data from Tardis.dev using download_datasets.
        
        Parameters:
        -----------
        exchange : str
            Exchange name (e.g., 'binance', 'coinbase')
        symbols : List[str]
            List of trading pairs (e.g., ['BTCUSDT', 'ETHUSDT'])
        data_types : List[str]
            Types of data to download
        from_date : str
            Start date in 'YYYY-MM-DD' format
        to_date : str
            End date in 'YYYY-MM-DD' format
        """
        try:
            download_datasets(
                exchange=exchange,
                data_types=data_types,
                symbols=symbols,
                from_date=from_date,
                to_date=to_date,
                api_key=self.api_key,
                data_dir=self.data_dir
            )
            print(f"Data downloaded successfully to {self.data_dir}")
        except Exception as e:
            print(f"Error downloading data: {e}")
    
    def load_downloaded_data(
        self,
        exchange: str = "binance",
        symbol: str = "BTCUSDT",
        data_type: str = "incremental_book_L2"
    ) -> pd.DataFrame:
        """
        Load downloaded CSV data from the data directory.
        
        Parameters:
        -----------
        exchange : str
            Exchange name
        symbol : str
            Trading pair
        data_type : str
            Type of data to load
            
        Returns:
        --------
        pd.DataFrame
            Loaded data
        """
        try:
            # Find matching CSV files
            pattern = os.path.join(self.data_dir, f"{exchange}-{symbol}-{data_type}-*.csv")
            files = glob.glob(pattern)
            
            if not files:
                print(f"No files found matching pattern: {pattern}")
                return pd.DataFrame()
            
            # Load and concatenate all matching files
            dfs = []
            for file in files:
                df = pd.read_csv(file)
                dfs.append(df)
            
            if dfs:
                combined_df = pd.concat(dfs, ignore_index=True)
                
                # Parse timestamp if present
                if 'timestamp' in combined_df.columns:
                    combined_df['timestamp'] = pd.to_datetime(combined_df['timestamp'], unit='ms')
                
                # Sort by timestamp
                combined_df = combined_df.sort_values('timestamp').reset_index(drop=True)
                
                return combined_df
            
            return pd.DataFrame()
            
        except Exception as e:
            print(f"Error loading data: {e}")
            return pd.DataFrame()
    
    def process_order_book_data(self, raw_df: pd.DataFrame) -> pd.DataFrame:
        """
        Process raw order book data into the format needed for backtesting.
        
        Parameters:
        -----------
        raw_df : pd.DataFrame
            Raw order book data from Tardis.dev
            
        Returns:
        --------
        pd.DataFrame
            Processed data with columns: timestamp, mid_price, best_bid, best_ask, bid_size, ask_size
        """
        if raw_df.empty:
            return raw_df
        
        # Extract best bid and ask from the order book
        # Tardis.dev format: bids and asks are lists of [price, size]
        processed_data = []
        
        for _, row in raw_df.iterrows():
            timestamp = row['timestamp']
            
            # Get best bid and ask
            if 'bids' in row and 'asks' in row:
                bids = eval(row['bids']) if isinstance(row['bids'], str) else row['bids']
                asks = eval(row['asks']) if isinstance(row['asks'], str) else row['asks']
                
                if bids and asks:
                    best_bid = float(bids[0][0]) if bids else None
                    best_ask = float(asks[0][0]) if asks else None
                    bid_size = float(bids[0][1]) if bids else None
                    ask_size = float(asks[0][1]) if asks else None
                    
                    if best_bid and best_ask:
                        mid_price = (best_bid + best_ask) / 2
                        
                        processed_data.append({
                            'timestamp': timestamp,
                            'mid_price': mid_price,
                            'best_bid': best_bid,
                            'best_ask': best_ask,
                            'bid_size': bid_size,
                            'ask_size': ask_size
                        })
        
        return pd.DataFrame(processed_data)
    


def generate_synthetic_order_book(
    num_samples: int = 10000,
    base_price: float = 50000.0,
    volatility: float = 0.002,
    tick_size: float = 0.1
) -> pd.DataFrame:
    """
    Generate synthetic order book data for testing.
    
    This creates a simulated order book with random walks for prices
    and realistic market spreads.
    
    Parameters:
    -----------
    num_samples : int
        Number of time steps to generate
    base_price : float
        Starting mid-price
    volatility : float
        Price volatility per step
    tick_size : float
        Minimum price increment
        
    Returns:
    --------
    pd.DataFrame
        Synthetic order book with columns: timestamp, mid_price, 
        best_bid, best_ask, bid_size, ask_size
    """
    import numpy as np
    
    # Generate price path using geometric Brownian motion
    dt = 1.0  # time step
    returns = np.random.normal(0, volatility * np.sqrt(dt), num_samples)
    prices = base_price * np.exp(np.cumsum(returns))
    
    # Generate realistic market spreads (narrower to allow fills)
    # For BTC at $50k, typical spread is $1-5
    spread_scale = 0.2  # Average spread of $0.2
    bid_spreads = np.random.exponential(scale=spread_scale, size=num_samples)
    ask_spreads = np.random.exponential(scale=spread_scale, size=num_samples)
    
    # Ensure spreads are at least tick_size
    bid_spreads = np.maximum(bid_spreads, tick_size)
    ask_spreads = np.maximum(ask_spreads, tick_size)
    
    bid_sizes = np.random.exponential(scale=1.0, size=num_samples)
    ask_sizes = np.random.exponential(scale=1.0, size=num_samples)
    
    # Create DataFrame
    timestamps = pd.date_range(start="2024-01-01", periods=num_samples, freq="1s")
    
    df = pd.DataFrame({
        'timestamp': timestamps,
        'mid_price': prices,
        'best_bid': prices - bid_spreads,
        'best_ask': prices + ask_spreads,
        'bid_size': bid_sizes,
        'ask_size': ask_sizes
    })
    
    return df
