import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
from typing import List
from src.backtest.engine import BacktestResult


class BacktestDashboard:
    """
    Interactive dashboard for visualizing backtest results using Plotly.
    """
    
    @staticmethod
    def plot_results(result: BacktestResult, save_path: str = None):
        """
        Create comprehensive dashboard plots for backtest results.
        
        Parameters:
        -----------
        result : BacktestResult
            Backtest results to visualize
        save_path : str, optional
            Path to save the HTML file
        """
        # Create subplots
        fig = make_subplots(
            rows=4, cols=1,
            subplot_titles=(
                'Mid Price & Quotes',
                'Inventory Position',
                'Total P&L',
                'Cash Balance'
            ),
            vertical_spacing=0.08,
            row_heights=[0.25, 0.25, 0.25, 0.25]
        )
        
        # Convert timestamps to numeric for plotting
        timestamps = result.timestamps
        
        # Plot 1: Mid Price and Quotes
        fig.add_trace(
            go.Scatter(
                x=timestamps,
                y=result.mid_prices,
                mode='lines',
                name='Mid Price',
                line=dict(color='black', width=1)
            ),
            row=1, col=1
        )
        
        fig.add_trace(
            go.Scatter(
                x=timestamps,
                y=result.bid_quotes,
                mode='lines',
                name='Bid Quote',
                line=dict(color='green', width=1, dash='dot')
            ),
            row=1, col=1
        )
        
        fig.add_trace(
            go.Scatter(
                x=timestamps,
                y=result.ask_quotes,
                mode='lines',
                name='Ask Quote',
                line=dict(color='red', width=1, dash='dot')
            ),
            row=1, col=1
        )
        
        # Plot 2: Inventory
        fig.add_trace(
            go.Scatter(
                x=timestamps,
                y=result.inventory,
                mode='lines',
                name='Inventory',
                line=dict(color='blue', width=2),
                fill='tozeroy'
            ),
            row=2, col=1
        )
        
        # Add zero line for inventory
        fig.add_hline(y=0, line_dash="dash", line_color="gray", row=2, col=1)
        
        # Plot 3: Total P&L
        fig.add_trace(
            go.Scatter(
                x=timestamps,
                y=result.total_pnl,
                mode='lines',
                name='Total P&L',
                line=dict(color='purple', width=2)
            ),
            row=3, col=1
        )
        
        # Add zero line for P&L
        fig.add_hline(y=0, line_dash="dash", line_color="gray", row=3, col=1)
        
        # Plot 4: Cash Balance
        fig.add_trace(
            go.Scatter(
                x=timestamps,
                y=result.cash,
                mode='lines',
                name='Cash',
                line=dict(color='orange', width=2)
            ),
            row=4, col=1
        )
        
        # Update layout
        fig.update_layout(
            height=1200,
            title_text=f"Market Making Backtest Results<br>"
                       f"Final P&L: ${result.final_pnl:.2f} | "
                       f"Fill Rate: {result.fill_rate:.2%} | "
                       f"Avg Inventory: {result.avg_inventory:.3f}",
            showlegend=True,
            hovermode='x unified'
        )
        
        # Update x-axis labels
        fig.update_xaxes(title_text="Time", row=4, col=1)
        
        # Update y-axis labels
        fig.update_yaxes(title_text="Price ($)", row=1, col=1)
        fig.update_yaxes(title_text="Inventory (units)", row=2, col=1)
        fig.update_yaxes(title_text="P&L ($)", row=3, col=1)
        fig.update_yaxes(title_text="Cash ($)", row=4, col=1)
        
        if save_path:
            fig.write_html(save_path)
            print(f"Dashboard saved to {save_path}")
        
        return fig
    
    @staticmethod
    def plot_inventory_distribution(result: BacktestResult):
        """
        Plot histogram of inventory distribution.
        
        Parameters:
        -----------
        result : BacktestResult
            Backtest results
        """
        fig = go.Figure()
        
        fig.add_trace(
            go.Histogram(
                x=result.inventory,
                name='Inventory Distribution',
                nbinsx=50,
                marker_color='blue'
            )
        )
        
        fig.update_layout(
            title='Inventory Position Distribution',
            xaxis_title='Inventory (units)',
            yaxis_title='Frequency',
            showlegend=False
        )
        
        return fig
    
    @staticmethod
    def plot_pnl_distribution(result: BacktestResult):
        """
        Plot histogram of P&L distribution.
        
        Parameters:
        -----------
        result : BacktestResult
            Backtest results
        """
        fig = go.Figure()
        
        fig.add_trace(
            go.Histogram(
                x=result.total_pnl,
                name='P&L Distribution',
                nbinsx=50,
                marker_color='purple'
            )
        )
        
        # Add mean line
        mean_pnl = sum(result.total_pnl) / len(result.total_pnl)
        fig.add_vline(x=mean_pnl, line_dash="dash", line_color="red",
                      annotation_text=f"Mean: ${mean_pnl:.2f}")
        
        fig.update_layout(
            title='P&L Distribution',
            xaxis_title='P&L ($)',
            yaxis_title='Frequency',
            showlegend=False
        )
        
        return fig
    
    @staticmethod
    def plot_trade_analysis(result: BacktestResult):
        """
        Analyze and plot trade characteristics.
        
        Parameters:
        -----------
        result : BacktestResult
            Backtest results
        """
        if not result.trades:
            print("No trades to analyze")
            return None
        
        trades_df = pd.DataFrame([
            {
                'timestamp': t.timestamp,
                'side': t.side.value,
                'price': t.price,
                'size': t.size
            }
            for t in result.trades
        ])
        
        fig = make_subplots(
            rows=2, cols=1,
            subplot_titles=('Trade Prices Over Time', 'Trade Sizes'),
            vertical_spacing=0.1
        )
        
        # Plot trade prices
        buy_trades = trades_df[trades_df['side'] == 'buy']
        sell_trades = trades_df[trades_df['side'] == 'sell']
        
        fig.add_trace(
            go.Scatter(
                x=buy_trades['timestamp'],
                y=buy_trades['price'],
                mode='markers',
                name='Buy Trades',
                marker=dict(color='green', size=8)
            ),
            row=1, col=1
        )
        
        fig.add_trace(
            go.Scatter(
                x=sell_trades['timestamp'],
                y=sell_trades['price'],
                mode='markers',
                name='Sell Trades',
                marker=dict(color='red', size=8)
            ),
            row=1, col=1
        )
        
        # Plot trade sizes
        fig.add_trace(
            go.Scatter(
                x=trades_df['timestamp'],
                y=trades_df['size'],
                mode='markers',
                name='Trade Size',
                marker=dict(color='blue', size=6)
            ),
            row=2, col=1
        )
        
        fig.update_layout(
            height=600,
            title_text=f'Trade Analysis (Total Trades: {len(result.trades)})',
            showlegend=True
        )
        
        fig.update_xaxes(title_text="Time", row=2, col=1)
        fig.update_yaxes(title_text="Price ($)", row=1, col=1)
        fig.update_yaxes(title_text="Size (units)", row=2, col=1)
        
        return fig
    
    @staticmethod
    def print_summary(result: BacktestResult):
        """
        Print a text summary of backtest results.
        
        Parameters:
        -----------
        result : BacktestResult
            Backtest results
        """
        print("\n" + "="*50)
        print("BACKTEST SUMMARY")
        print("="*50)
        print(f"Final P&L: ${result.final_pnl:.2f}")
        print(f"Fill Rate: {result.fill_rate:.2%}")
        print(f"Total Trades: {len(result.trades)}")
        print(f"\nInventory Statistics:")
        print(f"  Maximum: {result.max_inventory:.3f} units")
        print(f"  Minimum: {result.min_inventory:.3f} units")
        print(f"  Average: {result.avg_inventory:.3f} units")
        print(f"\nTrade Breakdown:")
        buy_trades = sum(1 for t in result.trades if t.side.value == 'buy')
        sell_trades = sum(1 for t in result.trades if t.side.value == 'sell')
        print(f"  Buy Trades: {buy_trades}")
        print(f"  Sell Trades: {sell_trades}")
        print("="*50 + "\n")
