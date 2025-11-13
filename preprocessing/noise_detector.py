#!/usr/bin/env python3
"""
Noise Detection Module
Detects noise type in images: Gaussian, Salt & Pepper, Speckle, or Rayleigh.
"""

import cv2
import numpy as np
from scipy import stats
from scipy.fft import fft2, fftshift
from typing import Dict
import warnings


class NoiseDetector:
    """Detects and identifies noise types in images."""
    
    def __init__(self):
        """Initialize noise detection module."""
        pass
    
    def detect_noise_type(self, image: np.ndarray) -> Dict[str, float]:
        """
        Detect the type of noise in an image.
        
        Args:
            image: Input image (grayscale or color)
            
        Returns:
            Dictionary with noise type probabilities and detected type
        """
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image.copy()
        
        # Calculate various noise metrics
        gaussian_score = self._detect_gaussian_noise(gray)
        salt_pepper_score = self._detect_salt_pepper_noise(gray)
        speckle_score = self._detect_speckle_noise(gray)
        rayleigh_score = self._detect_rayleigh_noise(gray)
        
        # Normalize scores
        total = gaussian_score + salt_pepper_score + speckle_score + rayleigh_score
        if total > 0:
            gaussian_prob = gaussian_score / total
            salt_pepper_prob = salt_pepper_score / total
            speckle_prob = speckle_score / total
            rayleigh_prob = rayleigh_score / total
        else:
            gaussian_prob = salt_pepper_prob = speckle_prob = rayleigh_prob = 0.25
        
        # Determine dominant noise type
        probs = {
            'gaussian': gaussian_prob,
            'salt_pepper': salt_pepper_prob,
            'speckle': speckle_prob,
            'rayleigh': rayleigh_prob
        }
        detected_type = max(probs, key=probs.get)
        
        return {
            'gaussian': gaussian_prob,
            'salt_pepper': salt_pepper_prob,
            'speckle': speckle_prob,
            'rayleigh': rayleigh_prob,
            'detected_type': detected_type,
            'noise_variance': np.var(gray),
            'noise_level': 'high' if np.var(gray) > 1000 else 'medium' if np.var(gray) > 500 else 'low'
        }
    
    def _detect_gaussian_noise(self, image: np.ndarray) -> float:
        """Detect Gaussian noise characteristics."""
        # Calculate local variance
        kernel = np.ones((5, 5), np.float32) / 25
        local_mean = cv2.filter2D(image.astype(np.float32), -1, kernel)
        local_var = cv2.filter2D((image.astype(np.float32) - local_mean) ** 2, -1, kernel)
        
        # Gaussian noise has relatively uniform variance
        var_std = np.std(local_var)
        return 1.0 / (1.0 + var_std)
    
    def _detect_salt_pepper_noise(self, image: np.ndarray) -> float:
        """Detect Salt & Pepper noise characteristics."""
        # Salt & pepper noise has extreme pixel values
        extreme_pixels = np.sum((image == 0) | (image == 255))
        total_pixels = image.size
        extreme_ratio = extreme_pixels / total_pixels
        
        return extreme_ratio * 10
    
    def _detect_speckle_noise(self, image: np.ndarray) -> float:
        """Detect Speckle noise characteristics."""
        # Speckle noise is multiplicative, shows up in frequency domain
        f_transform = fftshift(fft2(image.astype(np.float32)))
        magnitude = np.abs(f_transform)
        
        # Speckle noise creates high-frequency components
        h, w = magnitude.shape
        center = (h // 2, w // 2)
        high_freq = magnitude[center[0]-h//4:center[0]+h//4, center[1]-w//4:center[1]+w//4]
        high_freq_energy = np.sum(high_freq)
        total_energy = np.sum(magnitude)
        
        return high_freq_energy / total_energy if total_energy > 0 else 0
    
    def _detect_rayleigh_noise(self, image: np.ndarray) -> float:
        """Detect Rayleigh noise characteristics."""
        # Rayleigh noise has specific distribution characteristics
        flat_image = image.flatten()
        
        # Check if distribution matches Rayleigh characteristics
        try:
            # Estimate parameters
            loc, scale = stats.rayleigh.fit(flat_image)
            # Calculate fit quality
            _, p_value = stats.kstest(flat_image, lambda x: stats.rayleigh.cdf(x, loc, scale))
            return p_value
        except:
            return 0.1


