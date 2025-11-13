"""
Feature Fusion Module
Combines features from multiple sources.
"""

import numpy as np
from typing import Dict


class FeatureFusion:
    """Fuse features from multiple sources."""
    
    def __init__(self, method: str = 'concatenation'):
        """
        Initialize feature fusion.
        
        Args:
            method: Fusion method ('concatenation', 'averaging', 'weighted')
        """
        self.method = method
    
    def fuse_features(self, feature_dict: Dict[str, np.ndarray]) -> np.ndarray:
        """
        Fuse features from multiple sources.
        
        Args:
            feature_dict: Dictionary of feature arrays
            
        Returns:
            Fused feature vector
        """
        if self.method == 'concatenation':
            features_list = []
            for key, features in feature_dict.items():
                if isinstance(features, (list, np.ndarray)):
                    features_flat = np.array(features).flatten()
                    features_list.append(features_flat)
            return np.concatenate(features_list)
        
        elif self.method == 'averaging':
            features_list = []
            for key, features in feature_dict.items():
                if isinstance(features, (list, np.ndarray)):
                    features_flat = np.array(features).flatten()
                    features_list.append(features_flat)
            # Pad to same length
            max_len = max(len(f) for f in features_list)
            features_padded = [np.pad(f, (0, max_len - len(f)), 'constant') for f in features_list]
            return np.mean(features_padded, axis=0)
        
        else:
            # Default: concatenation
            features_list = []
            for key, features in feature_dict.items():
                if isinstance(features, (list, np.ndarray)):
                    features_flat = np.array(features).flatten()
                    features_list.append(features_flat)
            return np.concatenate(features_list)


