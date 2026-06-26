import numpy as np
from typing import Tuple


class AvellanedaStoikov:
    """
    Avellaneda-Stoikov (2008) market making model.
    
    This model provides analytical solutions for:
    - Reservation price: the price at which the market maker is indifferent 
      between holding inventory and closing the position
    - Optimal spread: the bid-ask spread that maximizes expected utility 
      given inventory risk
    
    Reference: Avellaneda, M., & Stoikov, S. (2008). High-frequency trading 
    in a limit order book. Quantitative Finance, 8(3), 217-224.
    """
    
    def __init__(
        self,
        gamma: float = 0.1,
        sigma: float = 0.01,
        T: float = 1.0,
        kappa: float = 0.1
    ):
        """
        Initialize the Avellaneda-Stoikov model.
        
        Parameters:
        -----------
        gamma : float
            Risk aversion parameter (higher = more risk averse)
        sigma : float
            Volatility of the asset (per unit time)
        T : float
            Terminal time (time horizon for the strategy)
        kappa : float
            Intensity parameter of Poisson process for order arrivals
        """
        self.gamma = gamma
        self.sigma = sigma
        self.T = T
        self.kappa = kappa
    
    def reservation_price(
        self, 
        mid_price: float, 
        inventory: float, 
        time_remaining: float
    ) -> float:
        """
        Calculate the reservation price.
        
        The reservation price is the price at which the market maker is 
        indifferent between holding inventory and closing the position.
        
        Formula: r = s - γ * σ² * (T - t) * q
        
        Parameters:
        -----------
        mid_price : float
            Current mid-price of the asset
        inventory : float
            Current inventory position (positive = long, negative = short)
        time_remaining : float
            Time remaining until terminal time (T - t)
            
        Returns:
        --------
        float
            Reservation price
        """
        inventory_penalty = self.gamma * (self.sigma ** 2) * time_remaining * inventory
        return mid_price - inventory_penalty
    
    def optimal_spread(self, time_remaining: float) -> float:
        """
        Calculate the optimal half-spread (distance from reservation price).
        
        Formula: δ = γ * σ² * (T - t) + (2/γ) * ln(1 + γ/κ)
        
        Parameters:
        -----------
        time_remaining : float
            Time remaining until terminal time (T - t)
            
        Returns:
        --------
        float
            Optimal half-spread (distance from reservation price to bid/ask)
        """
        risk_term = self.gamma * (self.sigma ** 2) * time_remaining
        liquidity_term = (2 / self.gamma) * np.log(1 + self.gamma / self.kappa)
        return risk_term + liquidity_term
    
    def get_quotes(
        self, 
        mid_price: float, 
        inventory: float, 
        current_time: float
    ) -> Tuple[float, float]:
        """
        Calculate optimal bid and ask quotes.
        
        Parameters:
        -----------
        mid_price : float
            Current mid-price of the asset
        inventory : float
            Current inventory position
        current_time : float
            Current time (must be <= T)
            
        Returns:
        --------
        tuple
            (bid_price, ask_price)
        """
        time_remaining = self.T - current_time
        
        if time_remaining < 0:
            time_remaining = 0
        
        r = self.reservation_price(mid_price, inventory, time_remaining)
        delta = self.optimal_spread(time_remaining)
        
        bid_price = r - delta
        ask_price = r + delta
        
        return bid_price, ask_price
    
    def update_volatility(self, new_sigma: float):
        """
        Update the volatility estimate.
        
        Parameters:
        -----------
        new_sigma : float
            New volatility estimate
        """
        self.sigma = new_sigma
    
    def update_risk_aversion(self, new_gamma: float):
        """
        Update the risk aversion parameter.
        
        Parameters:
        -----------
        new_gamma : float
            New risk aversion parameter
        """
        self.gamma = new_gamma
