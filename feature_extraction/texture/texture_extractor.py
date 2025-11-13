"""
Texture Feature Extraction Module
Extracts texture features using LBP, GLCM, and Gabor filters.
"""

import cv2
import numpy as np
from skimage.feature import local_binary_pattern, graycomatrix, graycoprops
from skimage.filters import gabor
from typing import Dict


class TextureFeatureExtractor:
    """Extract texture features from images."""
    
    def __init__(self):
        """Initialize texture feature extractor."""
        pass
    
    def extract_all_features(self, image: np.ndarray) -> Dict:
        """
        Extract all texture features.
        
        Args:
            image: Input image
            
        Returns:
            Dictionary of texture features
        """
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image.copy()
        
        features = {}
        
        # Basic statistical features
        features['texture_mean'] = np.mean(gray)
        features['texture_std'] = np.std(gray)
        features['texture_variance'] = np.var(gray)
        features['texture_skewness'] = self._skewness(gray)
        features['texture_kurtosis'] = self._kurtosis(gray)
        
        # Entropy
        hist, _ = np.histogram(gray.flatten(), 256, [0, 256])
        hist = hist / hist.sum()
        hist = hist[hist > 0]  # Remove zeros
        entropy = -np.sum(hist * np.log2(hist))
        features['texture_entropy'] = entropy
        
        # Local Binary Pattern (LBP)
        lbp_features = self._extract_lbp_features(gray)
        features.update(lbp_features)
        
        # GLCM features
        glcm_features = self._extract_glcm_features(gray)
        features.update(glcm_features)
        
        # Gabor filter features
        gabor_features = self._extract_gabor_features(gray)
        features.update(gabor_features)
        
        return features
    
    def _skewness(self, image: np.ndarray) -> float:
        """Calculate skewness."""
        flat = image.flatten()
        mean = np.mean(flat)
        std = np.std(flat)
        if std > 0:
            return np.mean(((flat - mean) / std) ** 3)
        return 0.0
    
    def _kurtosis(self, image: np.ndarray) -> float:
        """Calculate kurtosis."""
        flat = image.flatten()
        mean = np.mean(flat)
        std = np.std(flat)
        if std > 0:
            return np.mean(((flat - mean) / std) ** 4)
        return 0.0
    
    def _extract_lbp_features(self, image: np.ndarray, radius: int = 3, n_points: int = 24) -> Dict:
        """Extract Local Binary Pattern features."""
        try:
            lbp = local_binary_pattern(image, n_points, radius, method='uniform')
            hist, _ = np.histogram(lbp.ravel(), bins=n_points + 2, range=(0, n_points + 2))
            hist = hist.astype(float)
            hist /= (hist.sum() + 1e-7)
            
            features = {
                'lbp_uniformity': np.sum(hist ** 2),
                'lbp_entropy': -np.sum(hist * np.log2(hist + 1e-7)),
                'lbp_mean': np.mean(lbp),
                'lbp_std': np.std(lbp)
            }
            
            # Add histogram bins
            for i, val in enumerate(hist):
                features[f'lbp_hist_{i}'] = val
            
            return features
        except Exception as e:
            return {'lbp_uniformity': 0, 'lbp_entropy': 0, 'lbp_mean': 0, 'lbp_std': 0}
    
    def _extract_glcm_features(self, image: np.ndarray) -> Dict:
        """Extract Gray-Level Co-occurrence Matrix features."""
        try:
            # Quantize image to reduce levels
            quantized = (image // 32).astype(np.uint8)
            
            # Calculate GLCM
            glcm = graycomatrix(quantized, [1], [0, np.pi/4, np.pi/2, 3*np.pi/4], levels=8, symmetric=True, normed=True)
            
            features = {}
            properties = ['contrast', 'dissimilarity', 'homogeneity', 'energy', 'correlation']
            
            for prop in properties:
                prop_values = graycoprops(glcm, prop)[0]
                features[f'glcm_{prop}_mean'] = np.mean(prop_values)
                features[f'glcm_{prop}_std'] = np.std(prop_values)
            
            return features
        except Exception as e:
            return {f'glcm_{prop}_mean': 0 for prop in ['contrast', 'dissimilarity', 'homogeneity', 'energy', 'correlation']}
    
    def _extract_gabor_features(self, image: np.ndarray) -> Dict:
        """Extract Gabor filter features."""
        try:
            features = {}
            frequencies = [0.1, 0.2, 0.3]
            orientations = [0, np.pi/4, np.pi/2, 3*np.pi/4]
            
            for freq in frequencies:
                for theta in orientations:
                    filt_real, filt_imag = gabor(image, frequency=freq, theta=theta)
                    features[f'gabor_f{freq:.1f}_t{theta:.2f}_mean'] = np.mean(filt_real)
                    features[f'gabor_f{freq:.1f}_t{theta:.2f}_std'] = np.std(filt_real)
            
            return features
        except Exception as e:
            return {}
