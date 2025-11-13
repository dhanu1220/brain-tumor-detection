"""
Classification Module
"""

from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
import numpy as np


class Classifier:
    """Classification model wrapper."""
    
    def __init__(self, method: str = 'random_forest'):
        """
        Initialize classifier.
        
        Args:
            method: Classification method
        """
        self.method = method
        self.model = RandomForestClassifier(n_estimators=100, random_state=42)
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.is_trained = False
    
    def fit(self, X: np.ndarray, y: np.ndarray):
        """Train the classifier."""
        X_scaled = self.scaler.fit_transform(X)
        y_encoded = self.label_encoder.fit_transform(y)
        self.model.fit(X_scaled, y_encoded)
        self.is_trained = True
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions."""
        if not self.is_trained:
            raise ValueError("Model must be trained first")
        X_scaled = self.scaler.transform(X)
        predictions = self.model.predict(X_scaled)
        return self.label_encoder.inverse_transform(predictions)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict class probabilities."""
        if not self.is_trained:
            raise ValueError("Model must be trained first")
        X_scaled = self.scaler.transform(X)
        return self.model.predict_proba(X_scaled)


