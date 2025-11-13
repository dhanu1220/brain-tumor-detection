#!/usr/bin/env python3
"""
Image Enhancer Module
Enhances images using histogram equalization, morphological operations, etc.
"""

import cv2
import numpy as np
from typing import Dict


class ImageEnhancer:
    """Enhance images using various techniques."""
    
    def __init__(self):
        """Initialize image enhancer."""
        pass
    
    def apply_histogram_equalization(self, image: np.ndarray) -> np.ndarray:
        """
        Apply histogram equalization.
        
        Args:
            image: Input image
            
        Returns:
            Enhanced image
        """
        if len(image.shape) == 3:
            # Convert to LAB color space
            lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
            lab[:, :, 0] = cv2.equalizeHist(lab[:, :, 0])
            return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        else:
            return cv2.equalizeHist(image)
    
    def apply_clahe(self, image: np.ndarray, clip_limit: float = 2.0, tile_grid_size: tuple = (8, 8)) -> np.ndarray:
        """
        Apply CLAHE (Contrast Limited Adaptive Histogram Equalization).
        
        Args:
            image: Input image
            clip_limit: Clip limit for CLAHE (lower = less aggressive)
            tile_grid_size: Grid size for CLAHE (smaller = more adaptive)
            
        Returns:
            Enhanced image
        """
        # Use more conservative parameters to reduce blurring
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
        
        if len(image.shape) == 3:
            lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
            # Apply CLAHE only to luminance channel
            lab[:, :, 0] = clahe.apply(lab[:, :, 0])
            return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        else:
            return clahe.apply(image)
    
    def apply_bilateral_filter(self, image: np.ndarray, d: int = 5, sigma_color: float = 50, sigma_space: float = 50) -> np.ndarray:
        """
        Apply bilateral filter for edge-preserving smoothing.
        
        Args:
            image: Input image
            d: Diameter of pixel neighborhood (smaller = less blur)
            sigma_color: Filter sigma in the color space (smaller = preserves more color variation)
            sigma_space: Filter sigma in the coordinate space (smaller = preserves more edges)
            
        Returns:
            Filtered image
        """
        # Reduced parameters to minimize blurring while still smoothing
        return cv2.bilateralFilter(image, d, sigma_color, sigma_space)
    
    def apply_morphological_operations(self, image: np.ndarray, kernel_size: int = 3) -> Dict[str, np.ndarray]:
        """
        Apply morphological operations.
        
        Args:
            image: Input image
            kernel_size: Size of morphological kernel
            
        Returns:
            Dictionary with different morphological operations
        """
        kernel = np.ones((kernel_size, kernel_size), np.uint8)
        
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
            operations = {
                'eroded': cv2.erode(gray, kernel, iterations=1),
                'dilated': cv2.dilate(gray, kernel, iterations=1),
                'opened': cv2.morphologyEx(gray, cv2.MORPH_OPEN, kernel),
                'closed': cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
            }
        else:
            operations = {
                'eroded': cv2.erode(image, kernel, iterations=1),
                'dilated': cv2.dilate(image, kernel, iterations=1),
                'opened': cv2.morphologyEx(image, cv2.MORPH_OPEN, kernel),
                'closed': cv2.morphologyEx(image, cv2.MORPH_CLOSE, kernel)
            }
        
        return operations

