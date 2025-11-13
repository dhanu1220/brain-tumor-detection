"""
RST Invariant Feature Extraction Module
Extracts RST (Rotation, Scale, Translation) invariant features using Hu moments, Zernike moments, and Fourier descriptors.
"""

import cv2
import numpy as np
from scipy import ndimage
from skimage.feature import local_binary_pattern
from typing import Dict
import warnings


class RSTInvariantFeatureExtractor:
    """Extract RST invariant features."""
    
    def __init__(self):
        """Initialize RST invariant feature extractor."""
        pass
    
    def extract_all_features(self, image: np.ndarray) -> Dict:
        """
        Extract all RST invariant features.
        
        Args:
            image: Input image
            
        Returns:
            Dictionary of RST invariant features
        """
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image.copy()
        
        features = {}
        
        # Hu moments
        hu_moments = self._extract_hu_moments(gray)
        features.update(hu_moments)
        
        # Zernike moments (simplified)
        zernike_moments = self._extract_zernike_moments(gray)
        features.update(zernike_moments)
        
        # Fourier descriptors
        fourier_descriptors = self._extract_fourier_descriptors(gray)
        features.update(fourier_descriptors)
        
        # Log-polar transform features
        log_polar_features = self._extract_log_polar_features(gray)
        features.update(log_polar_features)
        
        return features
    
    def _extract_hu_moments(self, image: np.ndarray) -> Dict:
        """Extract Hu moments."""
        moments = cv2.moments(image)
        hu_moments = cv2.HuMoments(moments).flatten()
        
        # Log scale to reduce dynamic range
        hu_moments_log = -np.sign(hu_moments) * np.log10(np.abs(hu_moments) + 1e-10)
        
        features = {}
        for i, hu in enumerate(hu_moments_log):
            features[f'hu_moment_{i+1}'] = hu
        
        return features
    
    def _extract_zernike_moments(self, image: np.ndarray, max_order: int = 4) -> Dict:
        """Extract Zernike moments (simplified implementation)."""
        try:
            # Normalize image
            image_norm = image.astype(np.float64) / 255.0
            
            # Calculate Zernike moments (simplified)
            features = {}
            for n in range(max_order + 1):
                for m in range(-n, n + 1, 2):
                    if abs(m) <= n:
                        # Simplified Zernike calculation
                        zernike_val = self._zernike_moment(image_norm, n, m)
                        features[f'zernike_n{n}_m{m}'] = abs(zernike_val)
            
            return features
        except Exception as e:
            warnings.warn(f"Zernike moments extraction failed: {e}")
            return {}
    
    def _zernike_moment(self, image: np.ndarray, n: int, m: int) -> complex:
        """Calculate single Zernike moment (simplified)."""
        h, w = image.shape
        center_y, center_x = h / 2, w / 2
        
        total = 0.0
        for y in range(h):
            for x in range(w):
                # Convert to polar coordinates
                dx = x - center_x
                dy = y - center_y
                r = np.sqrt(dx**2 + dy**2) / max(h, w)
                theta = np.arctan2(dy, dx)
                
                if r <= 1.0:
                    # Zernike polynomial (simplified)
                    zernike_poly = self._zernike_polynomial(r, theta, n, m)
                    total += image[y, x] * zernike_poly * r
        
        return total
    
    def _zernike_polynomial(self, r: float, theta: float, n: int, m: int) -> complex:
        """Calculate Zernike polynomial value (simplified)."""
        if abs(m) > n:
            return 0.0
        
        # Simplified radial polynomial
        if n == 0 and m == 0:
            return 1.0
        elif n == 1 and m == 1:
            return r * np.exp(1j * m * theta)
        elif n == 2 and m == 0:
            return 2 * r**2 - 1
        elif n == 2 and m == 2:
            return r**2 * np.exp(1j * m * theta)
        else:
            # Fallback for higher orders
            return r**n * np.exp(1j * m * theta)
    
    def _extract_fourier_descriptors(self, image: np.ndarray) -> Dict:
        """Extract Fourier descriptors from contour."""
        try:
            # Find contours
            _, binary = cv2.threshold(image, 127, 255, cv2.THRESH_BINARY)
            contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            if len(contours) == 0:
                return {'fourier_desc_mean': 0, 'fourier_desc_std': 0}
            
            # Use largest contour
            largest_contour = max(contours, key=cv2.contourArea)
            
            # Convert contour to complex numbers
            contour_complex = largest_contour[:, 0, 0] + 1j * largest_contour[:, 0, 1]
            
            # Apply FFT
            fourier_desc = np.fft.fft(contour_complex)
            
            # Normalize (make translation invariant)
            fourier_desc = fourier_desc / (np.abs(fourier_desc[1]) + 1e-10)
            
            # Store magnitude and phase
            features = {
                'fourier_desc_mean': np.mean(np.abs(fourier_desc[:20])),
                'fourier_desc_std': np.std(np.abs(fourier_desc[:20]))
            }
            
            # Store first few descriptors
            for i in range(min(10, len(fourier_desc))):
                features[f'fourier_desc_{i}_magnitude'] = np.abs(fourier_desc[i])
            
            return features
        except Exception as e:
            warnings.warn(f"Fourier descriptors extraction failed: {e}")
            return {'fourier_desc_mean': 0, 'fourier_desc_std': 0}
    
    def _extract_log_polar_features(self, image: np.ndarray) -> Dict:
        """Extract log-polar transform features."""
        try:
            h, w = image.shape
            center = (w // 2, h // 2)
            
            # Log-polar transform
            max_radius = min(w, h) // 2
            log_polar = cv2.logPolar(image, center, max_radius, cv2.WARP_FILL_OUTLIERS)
            
            features = {
                'log_polar_mean': np.mean(log_polar),
                'log_polar_std': np.std(log_polar),
                'log_polar_variance': np.var(log_polar)
            }
            
            return features
        except Exception as e:
            warnings.warn(f"Log-polar transform failed: {e}")
            return {'log_polar_mean': 0, 'log_polar_std': 0, 'log_polar_variance': 0}
