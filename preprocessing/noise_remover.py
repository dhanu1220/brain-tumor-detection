#!/usr/bin/env python3
"""
Noise Remover Module
Removes noise based on detected noise type.
"""

import cv2
import numpy as np
from typing import Optional


class NoiseRemover:
    """Remove noise from images based on noise type."""
    
    def __init__(self):
        """Initialize noise remover."""
        pass
    
    def remove_noise(self, image: np.ndarray, noise_type: str, **kwargs) -> np.ndarray:
        """
        Remove noise from image based on noise type.
        
        Args:
            image: Noisy image
            noise_type: Type of noise ('gaussian', 'salt_pepper', 'speckle', 'rayleigh')
            **kwargs: Additional parameters for noise removal
            
        Returns:
            Denoised image
        """
        if noise_type == 'gaussian':
            return self.remove_gaussian_noise(image, **kwargs)
        elif noise_type == 'salt_pepper':
            return self.remove_salt_pepper_noise(image, **kwargs)
        elif noise_type == 'speckle':
            return self.remove_speckle_noise(image, **kwargs)
        elif noise_type == 'rayleigh':
            return self.remove_rayleigh_noise(image, **kwargs)
        else:
            # Default: Gaussian filter
            return cv2.GaussianBlur(image, (5, 5), 0)
    
    def remove_gaussian_noise(self, image: np.ndarray, kernel_size: int = 5) -> np.ndarray:
        """Remove Gaussian noise using Wiener filter or Gaussian blur."""
        return cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)
    
    def remove_salt_pepper_noise(self, image: np.ndarray, kernel_size: int = 5) -> np.ndarray:
        """Remove Salt & Pepper noise using Median filter."""
        if len(image.shape) == 3:
            denoised = np.zeros_like(image)
            for i in range(image.shape[2]):
                denoised[:, :, i] = cv2.medianBlur(image[:, :, i], kernel_size)
            return denoised
        else:
            return cv2.medianBlur(image, kernel_size)
    
    def remove_speckle_noise(self, image: np.ndarray, kernel_size: int = 5) -> np.ndarray:
        """Remove Speckle noise using Lee/Kuan filter."""
        # Simplified: Use median filter as approximation
        return cv2.medianBlur(image, kernel_size)
    
    def remove_rayleigh_noise(self, image: np.ndarray, kernel_size: int = 5) -> np.ndarray:
        """Remove Rayleigh noise using Gaussian filter."""
        return cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)


