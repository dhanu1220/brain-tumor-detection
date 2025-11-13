"""
Boundary Feature Extraction Module
Extracts boundary and edge features using Canny, Sobel, Laplacian, and Harris methods.
"""

import cv2
import numpy as np
from typing import Dict


class BoundaryFeatureExtractor:
    """Extract boundary/edge features from images."""
    
    def __init__(self):
        """Initialize boundary feature extractor."""
        pass
    
    def extract_all_features(self, image: np.ndarray) -> Dict:
        """
        Extract all boundary features.
        
        Args:
            image: Input image
            
        Returns:
            Dictionary of boundary features
        """
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image.copy()
        
        features = {}
        
        # Canny edges
        canny_edges = cv2.Canny(gray, 100, 200)
        features['canny_edge_density'] = np.sum(canny_edges > 0) / canny_edges.size
        features['canny_edge_count'] = np.sum(canny_edges > 0)
        
        # Sobel edges
        sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        sobel_magnitude = np.sqrt(sobel_x**2 + sobel_y**2)
        features['sobel_edge_density'] = np.sum(sobel_magnitude > 50) / sobel_magnitude.size
        features['sobel_magnitude_mean'] = np.mean(sobel_magnitude)
        features['sobel_magnitude_std'] = np.std(sobel_magnitude)
        
        # Laplacian edges
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        laplacian_abs = np.abs(laplacian)
        features['laplacian_edge_density'] = np.sum(laplacian_abs > 30) / laplacian_abs.size
        features['laplacian_variance'] = np.var(laplacian)
        
        # Edge magnitude statistics
        edge_magnitude = np.sqrt(sobel_x**2 + sobel_y**2)
        features['edge_magnitude_mean'] = np.mean(edge_magnitude)
        features['edge_magnitude_max'] = np.max(edge_magnitude)
        features['edge_magnitude_std'] = np.std(edge_magnitude)
        
        # Boundary density (overall)
        features['boundary_density'] = (features['canny_edge_density'] + 
                                       features['sobel_edge_density'] + 
                                       features['laplacian_edge_density']) / 3
        
        return features
    
    def get_boundary_image(self, image: np.ndarray, method: str = 'canny') -> np.ndarray:
        """
        Get boundary image using specified method.
        
        Args:
            image: Input image
            method: 'canny', 'sobel', or 'laplacian'
            
        Returns:
            Boundary image
        """
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image.copy()
        
        if method == 'canny':
            return cv2.Canny(gray, 100, 200)
        elif method == 'sobel':
            sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
            sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
            sobel_magnitude = np.sqrt(sobel_x**2 + sobel_y**2)
            return (sobel_magnitude / sobel_magnitude.max() * 255).astype(np.uint8)
        elif method == 'laplacian':
            laplacian = cv2.Laplacian(gray, cv2.CV_64F)
            laplacian_abs = np.abs(laplacian)
            return (laplacian_abs / laplacian_abs.max() * 255).astype(np.uint8)
        else:
            return cv2.Canny(gray, 100, 200)
    
    def detect_harris_edges(self, image: np.ndarray) -> np.ndarray:
        """
        Detect edges using Harris corner detection.
        
        Args:
            image: Input image
            
        Returns:
            Harris response image
        """
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image.copy()
        
        gray_float = np.float32(gray)
        harris = cv2.cornerHarris(gray_float, 2, 3, 0.04)
        harris = cv2.dilate(harris, None)
        
        # Normalize for visualization
        harris_normalized = np.zeros_like(gray)
        cv2.normalize(harris, harris_normalized, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
        
        return harris_normalized
