"""
Color Feature Extraction Module
Extracts color features including histograms, moments, and dominant colors.
"""

import cv2
import numpy as np
from sklearn.cluster import KMeans
from typing import Dict, List, Tuple


class ColorFeatureExtractor:
    """Extract color features from images."""
    
    def __init__(self):
        """Initialize color feature extractor."""
        pass
    
    def extract_all_features(self, image: np.ndarray) -> Dict:
        """
        Extract all color features.
        
        Args:
            image: Input image (must be RGB)
            
        Returns:
            Dictionary of color features
        """
        if len(image.shape) != 3:
            return {}
        
        features = {}
        
        # RGB color moments
        rgb_moments = self._extract_color_moments(image)
        features.update(rgb_moments)
        
        # HSV color features
        hsv_features = self._extract_hsv_features(image)
        features.update(hsv_features)
        
        # LAB color features
        lab_features = self._extract_lab_features(image)
        features.update(lab_features)
        
        # Color histograms
        hist_features = self._extract_color_histograms(image)
        features.update(hist_features)
        
        # Dominant colors
        dominant_colors = self._extract_dominant_colors(image)
        features.update(dominant_colors)
        
        return features
    
    def _extract_color_moments(self, image: np.ndarray) -> Dict:
        """Extract color moments for RGB channels."""
        features = {}
        
        for i, channel_name in enumerate(['R', 'G', 'B']):
            channel = image[:, :, i].flatten()
            features[f'{channel_name}_moment_mean'] = np.mean(channel)
            features[f'{channel_name}_moment_std'] = np.std(channel)
            features[f'{channel_name}_moment_skewness'] = self._skewness(channel)
        
        return features
    
    def _extract_hsv_features(self, image: np.ndarray) -> Dict:
        """Extract HSV color space features."""
        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
        features = {}
        
        h, s, v = cv2.split(hsv)
        features['H_mean'] = np.mean(h)
        features['S_mean'] = np.mean(s)
        features['V_mean'] = np.mean(v)
        features['H_std'] = np.std(h)
        features['S_std'] = np.std(s)
        features['V_std'] = np.std(v)
        
        return features
    
    def _extract_lab_features(self, image: np.ndarray) -> Dict:
        """Extract LAB color space features."""
        lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
        features = {}
        
        l, a, b = cv2.split(lab)
        features['L_mean'] = np.mean(l)
        features['a_mean'] = np.mean(a)
        features['b_mean'] = np.mean(b)
        features['L_std'] = np.std(l)
        features['a_std'] = np.std(a)
        features['b_std'] = np.std(b)
        
        return features
    
    def _extract_color_histograms(self, image: np.ndarray, bins: int = 32) -> Dict:
        """Extract color histograms."""
        features = {}
        
        # RGB histograms
        for i, channel_name in enumerate(['R', 'G', 'B']):
            hist = cv2.calcHist([image], [i], None, [bins], [0, 256])
            hist = hist.flatten() / hist.sum()
            
            # Store histogram statistics
            features[f'{channel_name}_hist_mean'] = np.mean(hist)
            features[f'{channel_name}_hist_std'] = np.std(hist)
            features[f'{channel_name}_hist_max'] = np.max(hist)
            
            # Store a few histogram bins
            for j in range(min(10, bins)):
                features[f'{channel_name}_hist_bin_{j}'] = hist[j]
        
        return features
    
    def _extract_dominant_colors(self, image: np.ndarray, n_colors: int = 5) -> Dict:
        """Extract dominant colors using K-means."""
        try:
            # Reshape image to list of pixels
            pixels = image.reshape(-1, 3)
            
            # Sample pixels for faster computation
            if len(pixels) > 10000:
                indices = np.random.choice(len(pixels), 10000, replace=False)
                pixels = pixels[indices]
            
            # Apply K-means
            kmeans = KMeans(n_clusters=n_colors, random_state=42, n_init=10)
            kmeans.fit(pixels)
            
            features = {}
            labels = kmeans.labels_
            centers = kmeans.cluster_centers_
            
            # Calculate proportions
            unique, counts = np.unique(labels, return_counts=True)
            proportions = counts / len(labels)
            
            for i, (center, proportion) in enumerate(zip(centers, proportions)):
                features[f'dominant_color_{i}_R'] = center[0]
                features[f'dominant_color_{i}_G'] = center[1]
                features[f'dominant_color_{i}_B'] = center[2]
                features[f'dominant_color_{i}_proportion'] = proportion
            
            return features
        except Exception as e:
            return {f'dominant_color_{i}_R': 0 for i in range(5)}
    
    def _skewness(self, data: np.ndarray) -> float:
        """Calculate skewness."""
        mean = np.mean(data)
        std = np.std(data)
        if std > 0:
            return np.mean(((data - mean) / std) ** 3)
        return 0.0
