"""
Main script to run the Avellaneda-Stoikov market making backtest.

This script demonstrates:
1. Loading or generating order book data
2. Initializing the Avellaneda-Stoikov model
3. Running the backtest
4. Visualizing results
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from src.models.avellaneda_stoikov import AvellanedaStoikov
from src.data.fetcher import OrderBookFetcher, generate_synthetic_order_book
from src.backtest.engine import BacktestEngine
from src.visualization.dashboard import BacktestDashboard


def avellaneda_stoikov_strategy(mid_price, inventory, current_time, params):
    """
    Strategy function that uses the Avellaneda-Stoikov model.
    
    Parameters:
    -----------
    mid_price : float
        Current mid-price
    inventory : float
        Current inventory position
    current_time : int
        Current time step
    params : dict
        Strategy parameters including the AS model
        
    Returns:
    --------
    tuple
        (bid_price, ask_price)
    """
    model = params['model']
    total_steps = params['total_steps']
    
    # Normalize current time to [0, T]
    normalized_time = current_time / total_steps * model.T
    
    # Get quotes from the model
    bid_price, ask_price = model.get_quotes(
        mid_price=mid_price,
        inventory=inventory,
        current_time=normalized_time
    )
    
    return bid_price, ask_price


def main():
    """Main execution function."""
    
    print("="*60)
    print("Avellaneda-Stoikov Market Making Backtest")
    print("="*60)
    
    # Step 1: Get order book data
    print("\n[Step 1] Loading order book data...")
    
    # Option 1: Generate synthetic data (for testing)
    print("Generating synthetic order book data...")
    order_book_data = generate_synthetic_order_book(
        num_samples=10000,
        base_price=50000.0,
        volatility=0.0001,
        tick_size=0.01
    )
    print(f"Generated {len(order_book_data)} data points")
    
    # Option 2: Load real data from Tardis.dev (commented out)
    # Uncomment and add your API key if you want to use real data
    """
    fetcher = OrderBookFetcher(api_key="your_api_key_here")
    
    # Download the data first
    fetcher.download_data(
        exchange="binance",
        symbols=["BTCUSDT"],
        data_types=["trades", "incremental_book_L2"],
        from_date="2024-03-01",
        to_date="2024-03-02"
    )
    
    # Load and process the downloaded data
    raw_data = fetcher.load_downloaded_data(
        exchange="binance",
        symbol="BTCUSDT",
        data_type="incremental_book_L2"
    )
    
    if not raw_data.empty:
        order_book_data = fetcher.process_order_book_data(raw_data)
        print(f"Loaded {len(order_book_data)} data points from Tardis.dev")
    else:
        print("Failed to load data, using synthetic data instead")
        order_book_data = generate_synthetic_order_book()
    """
    
    # Step 2: Initialize the Avellaneda-Stoikov model
    print("\n[Step 2] Initializing Avellaneda-Stoikov model...")
    
    # Model parameters
    gamma = 0.0001   # Risk aversion (lower = more aggressive)
    sigma = 0.000001 # Volatility (lower = smaller spreads)
    T = 1.0          # Time horizon
    kappa = 10.0     # Order arrival intensity (higher = tighter spreads)
    
    model = AvellanedaStoikov(gamma=gamma, sigma=sigma, T=T, kappa=kappa)
    
    print(f"Model parameters:")
    print(f"  Risk aversion (γ): {gamma}")
    print(f"  Volatility (σ): {sigma}")
    print(f"  Time horizon (T): {T}")
    print(f"  Order intensity (κ): {kappa}")
    
    # Step 3: Initialize backtest engine
    print("\n[Step 3] Initializing backtest engine...")
    
    # Use exchange fees (maker fee for market makers)
    engine = BacktestEngine(
        initial_cash=100000.0,
        order_size=0.1,
        transaction_cost=0.0005,  # Legacy fee (not used if use_exchange_fees=True)
        maker_fee=0.0001,  # 0.01% maker fee (typical for market makers)
        taker_fee=0.0005,  # 0.05% taker fee
        use_exchange_fees=True  # Use separate maker/taker fees
    )
    
    print(f"Engine parameters:")
    print(f"  Initial cash: ${engine.initial_cash:,.2f}")
    print(f"  Order size: {engine.order_size} units")
    print(f"  Fee model: {'Exchange fees (maker/taker)' if engine.use_exchange_fees else 'Legacy transaction cost'}")
    if engine.use_exchange_fees:
        print(f"  Maker fee: {engine.maker_fee:.2%}")
        print(f"  Taker fee: {engine.taker_fee:.2%}")
    else:
        print(f"  Transaction cost: {engine.transaction_cost:.2%}")
    
    # Step 4: Run backtest
    print("\n[Step 4] Running backtest...")
    print("This may take a moment...")
    
    strategy_params = {
        'model': model,
        'total_steps': len(order_book_data)
    }
    
    result = engine.run_backtest(
        order_book_data=order_book_data,
        strategy_func=avellaneda_stoikov_strategy,
        strategy_params=strategy_params
    )
    
    print("Backtest completed!")
    
    # Step 5: Display results
    print("\n[Step 5] Backtest Results")
    BacktestDashboard.print_summary(result)
    
    # Step 6: Visualize results
    print("\n[Step 6] Generating visualizations...")
    
    # Main dashboard
    fig = BacktestDashboard.plot_results(result)
    fig.show()
    
    # Additional analysis plots
    inventory_fig = BacktestDashboard.plot_inventory_distribution(result)
    inventory_fig.show()
    
    pnl_fig = BacktestDashboard.plot_pnl_distribution(result)
    pnl_fig.show()
    
    if result.trades:
        trade_fig = BacktestDashboard.plot_trade_analysis(result)
        trade_fig.show()
    
    # Save dashboard to HTML
    output_path = os.path.join(os.path.dirname(__file__), "backtest_results.html")
    BacktestDashboard.plot_results(result, save_path=output_path)
    
    print(f"\nDashboard saved to: {output_path}")
    print("\nBacktest complete!")


if __name__ == "__main__":
    main()
