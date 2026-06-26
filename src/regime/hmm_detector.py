import numpy as np
import pandas as pd
from typing import Optional, Tuple, List
from sklearn.preprocessing import StandardScaler

# Optional import for HMM
try:
    from hmmlearn import hmm
    HMM_AVAILABLE = True
except ImportError:
    HMM_AVAILABLE = False
    print("Warning: hmmlearn not available. Using simple volatility-based regime detection instead.")


class HMMVolatilityRegimeDetector:
    """
    Hidden Markov Model (HMM) based volatility regime detector.
    
    This class uses HMM to identify different volatility regimes in price data.
    It can detect low-volatility (calm) and high-volatility (stressed) market states.
    """
    
    def __init__(
        self,
        n_components: int = 2,
        covariance_type: str = "full",
        n_iter: int = 100,
        random_state: int = 42,
        volatility_threshold: float = 0.002
    ):
        """
        Initialize the HMM regime detector.
        
        Parameters:
        -----------
        n_components : int
            Number of hidden states (regimes). Default 2 for calm/stressed.
        covariance_type : str
            Type of covariance parameters: "spherical", "diag", "tied", "full"
        n_iter : int
            Maximum number of EM iterations
        random_state : int
            Random seed for reproducibility
        volatility_threshold : float
            Volatility threshold for simple regime detection (fallback)
        """
        self.n_components = n_components
        self.covariance_type = covariance_type
        self.n_iter = n_iter
        self.random_state = random_state
        self.volatility_threshold = volatility_threshold
        
        self.model = None
        self.scaler = StandardScaler()
        self.is_fitted = False
        self.use_fallback = not HMM_AVAILABLE
        
    def _prepare_features(self, returns: pd.Series, window: int = 20) -> np.ndarray:
        """
        Prepare features for HMM training.
        
        Parameters:
        -----------
        returns : pd.Series
            Price returns
        window : int
            Window size for rolling statistics
            
        Returns:
        --------
        np.ndarray
            Feature matrix
        """
        features = pd.DataFrame()
        
        # Rolling volatility
        features['volatility'] = returns.rolling(window=window).std()
        
        # Rolling mean absolute return
        features['mean_abs_return'] = returns.abs().rolling(window=window).mean()
        
        # Rolling range
        features['range'] = returns.rolling(window=window).max() - returns.rolling(window=window).min()
        
        # Drop NaN values
        features = features.dropna()
        
        return features.values
    
    def fit(self, returns: pd.Series, window: int = 20):
        """
        Fit the HMM model to historical returns.
        
        Parameters:
        -----------
        returns : pd.Series
            Historical price returns
        window : int
            Window size for feature calculation
        """
        if self.use_fallback:
            # Simple fallback: just calculate rolling volatility
            self.rolling_volatility = returns.rolling(window=window).std()
            self.is_fitted = True
            return
        
        # Prepare features
        features = self._prepare_features(returns, window)
        
        # Scale features
        features_scaled = self.scaler.fit_transform(features)
        
        # Initialize and fit HMM
        self.model = hmm.GaussianHMM(
            n_components=self.n_components,
            covariance_type=self.covariance_type,
            n_iter=self.n_iter,
            random_state=self.random_state
        )
        
        self.model.fit(features_scaled)
        self.is_fitted = True
        
        # Identify which state corresponds to high volatility
        self._identify_regimes(features_scaled)
        
    def _identify_regimes(self, features_scaled: np.ndarray):
        """
        Identify which hidden state corresponds to high/low volatility.
        
        Parameters:
        -----------
        features_scaled : np.ndarray
            Scaled features
        """
        # Get state means
        state_means = self.model.means_
        
        # Use volatility (first feature) to identify regimes
        vol_means = state_means[:, 0]
        
        # State with higher mean volatility is the high-volatility regime
        self.high_vol_state = np.argmax(vol_means)
        self.low_vol_state = np.argmin(vol_means)
        
    def predict(self, returns: pd.Series, window: int = 20) -> np.ndarray:
        """
        Predict volatility regimes for new data.
        
        Parameters:
        -----------
        returns : pd.Series
            Price returns
        window : int
            Window size for feature calculation
            
        Returns:
        --------
        np.ndarray
            Regime labels (0 = low vol, 1 = high vol)
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")
        
        if self.use_fallback:
            # Simple threshold-based regime detection
            vol = returns.rolling(window=window).std()
            regime_labels = np.where(vol > self.volatility_threshold, 1, 0)
            return regime_labels
        
        # Prepare features
        features = self._prepare_features(returns, window)
        
        # Scale features
        features_scaled = self.scaler.transform(features)
        
        # Predict hidden states
        hidden_states = self.model.predict(features_scaled)
        
        # Convert to binary regime labels (0 = low vol, 1 = high vol)
        regime_labels = np.where(
            hidden_states == self.high_vol_state,
            1,  # High volatility
            0   # Low volatility
        )
        
        return regime_labels
    
    def predict_proba(self, returns: pd.Series, window: int = 20) -> np.ndarray:
        """
        Predict probability of being in high-volatility regime.
        
        Parameters:
        -----------
        returns : pd.Series
            Price returns
        window : int
            Window size for feature calculation
            
        Returns:
        --------
        np.ndarray
            Probability of high-volatility regime
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")
        
        if self.use_fallback:
            # Simple probability based on distance from threshold
            vol = returns.rolling(window=window).std()
            # Sigmoid-like probability
            prob = 1 / (1 + np.exp(-(vol - self.volatility_threshold) / (self.volatility_threshold * 0.5)))
            return prob.values
        
        # Prepare features
        features = self._prepare_features(returns, window)
        
        # Scale features
        features_scaled = self.scaler.transform(features)
        
        # Get posterior probabilities
        posteriors = self.model.predict_proba(features_scaled)
        
        # Probability of high-volatility state
        high_vol_prob = posteriors[:, self.high_vol_state]
        
        return high_vol_prob
    
    def get_regime_statistics(self, returns: pd.Series, window: int = 20) -> dict:
        """
        Get statistics about detected regimes.
        
        Parameters:
        -----------
        returns : pd.Series
            Price returns
        window : int
            Window size for feature calculation
            
        Returns:
        --------
        dict
            Dictionary with regime statistics
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before analysis")
        
        regimes = self.predict(returns, window)
        high_vol_prob = self.predict_proba(returns, window)
        
        stats = {
            'n_high_vol_periods': np.sum(regimes),
            'n_low_vol_periods': np.sum(1 - regimes),
            'high_vol_fraction': np.mean(regimes),
            'avg_high_vol_prob': np.mean(high_vol_prob),
            'regime_transitions': np.sum(np.diff(regimes) != 0)
        }
        
        return stats


class GARCHVolatilityEstimator:
    """
    GARCH-based volatility estimator.
    
    Uses GARCH(1,1) model to estimate conditional volatility.
    Falls back to EWMA if arch package is not available.
    """
    
    def __init__(
        self,
        p: int = 1,
        q: int = 1,
        mean: str = "Constant",
        vol: str = "GARCH",
        dist: str = "normal",
        ewma_lambda: float = 0.94
    ):
        """
        Initialize the GARCH estimator.
        
        Parameters:
        -----------
        p : int
            GARCH lag order
        q : int
            ARCH lag order
        mean : str
            Mean model: "Constant", "Zero", "AR", etc.
        vol : str
            Volatility model: "GARCH", "EGARCH", "GJR-GARCH", etc.
        dist : str
            Error distribution: "normal", "t", "skewt", etc.
        ewma_lambda : float
            Decay factor for EWMA fallback (default 0.94 as in RiskMetrics)
        """
        try:
            from arch import arch_model
            ARCH_AVAILABLE = True
        except ImportError:
            ARCH_AVAILABLE = False
            print("Warning: arch package not available. Using EWMA fallback instead.")
        
        self.p = p
        self.q = q
        self.mean = mean
        self.vol = vol
        self.dist = dist
        self.ewma_lambda = ewma_lambda
        
        self.model = None
        self.is_fitted = False
        self.use_fallback = not ARCH_AVAILABLE
        
    def fit(self, returns: pd.Series):
        """
        Fit the GARCH model to returns.
        
        Parameters:
        -----------
        returns : pd.Series
            Price returns (should be percentage returns)
        """
        if self.use_fallback:
            # EWMA fallback
            self.ewma_variance = pd.Series(index=returns.index, dtype=float)
            variance = returns.var()
            for i, ret in enumerate(returns):
                variance = self.ewma_lambda * variance + (1 - self.ewma_lambda) * ret**2
                self.ewma_variance.iloc[i] = variance
            self.is_fitted = True
            return
        
        from arch import arch_model
        
        # Convert to percentage returns if needed
        returns_pct = returns * 100 if returns.abs().max() < 1 else returns
        
        # Create and fit GARCH model
        self.model = arch_model(
            returns_pct,
            mean=self.mean,
            vol=self.vol,
            p=self.p,
            q=self.q,
            dist=self.dist
        )
        
        self.fitted_model = self.model.fit(disp='off')
        self.is_fitted = True
        
    def forecast(self, horizon: int = 1) -> np.ndarray:
        """
        Forecast future volatility.
        
        Parameters:
        -----------
        horizon : int
            Forecast horizon
            
        Returns:
        --------
        np.ndarray
            Forecasted volatility (in percentage)
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before forecasting")
        
        if self.use_fallback:
            # EWMA forecast: last variance persists
            last_variance = self.ewma_variance.iloc[-1]
            volatility = np.sqrt(last_variance)
            return np.full(horizon, volatility)
        
        forecast = self.fitted_model.forecast(horizon=horizon)
        
        # Get conditional variance and convert to std dev
        variance = forecast.variance.values[-1, :]
        volatility = np.sqrt(variance)
        
        return volatility
    
    def get_conditional_volatility(self) -> pd.Series:
        """
        Get the conditional volatility from fitted model.
        
        Returns:
        --------
        pd.Series
            Conditional volatility series
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before getting volatility")
        
        if self.use_fallback:
            # EWMA conditional volatility
            cond_vol = np.sqrt(self.ewma_variance)
            return cond_vol
        
        # Get conditional volatility (in percentage)
        cond_vol = self.fitted_model.conditional_volatility
        
        # Convert back to decimal
        cond_vol_decimal = cond_vol / 100
        
        return cond_vol_decimal
    
    def detect_regime(
        self,
        returns: pd.Series,
        threshold: float = 0.02
    ) -> np.ndarray:
        """
        Detect volatility regimes based on GARCH estimates.
        
        Parameters:
        -----------
        returns : pd.Series
            Price returns
        threshold : float
            Volatility threshold for regime classification
            
        Returns:
        --------
        np.ndarray
            Regime labels (0 = low vol, 1 = high vol)
        """
        if not self.is_fitted:
            self.fit(returns)
        
        cond_vol = self.get_conditional_volatility()
        
        # Classify based on threshold
        regimes = np.where(cond_vol > threshold, 1, 0)
        
        return regimes
