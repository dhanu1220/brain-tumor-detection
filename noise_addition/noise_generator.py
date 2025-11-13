#!/usr/bin/env python3
"""
Noise Generator Module
Adds random noise to images: Gaussian, Salt & Pepper, Speckle, or Rayleigh.
"""

import cv2
import numpy as np
from typing import Tuple, Dict
import random


class NoiseGenerator:
    """Generate and add various types of noise to images."""
    
    def __init__(self, seed: int = None):
        """
        Initialize noise generator.
        
        Args:
            seed: Random seed for reproducibility
        """
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
    
    def add_gaussian_noise(self, image: np.ndarray, mean: float = 0, std: float = 25) -> np.ndarray:
        """
        Add Gaussian noise to image.
        
        Args:
            image: Input image
            mean: Mean of Gaussian noise
            std: Standard deviation of Gaussian noise
            
        Returns:
            Noisy image
        """
        noise = np.random.normal(mean, std, image.shape).astype(np.float32)
        noisy = image.astype(np.float32) + noise
        return np.clip(noisy, 0, 255).astype(np.uint8)
    
    def add_salt_pepper_noise(self, image: np.ndarray, salt_prob: float = 0.05, pepper_prob: float = 0.05) -> np.ndarray:
        """
        Add Salt & Pepper noise to image.
        
        Args:
            image: Input image
            salt_prob: Probability of salt noise
            pepper_prob: Probability of pepper noise
            
        Returns:
            Noisy image
        """
        noisy = image.copy()
        h, w = image.shape[:2]
        
        # Salt noise (white pixels)
        salt_mask = np.random.random((h, w)) < salt_prob
        noisy[salt_mask] = 255
        
        # Pepper noise (black pixels)
        pepper_mask = np.random.random((h, w)) < pepper_prob
        if len(image.shape) == 3:
            noisy[pepper_mask] = [0, 0, 0]
        else:
            noisy[pepper_mask] = 0
        
        return noisy
    
    def add_speckle_noise(self, image: np.ndarray, var: float = 0.1) -> np.ndarray:
        """
        Add Speckle noise to image.
        
        Args:
            image: Input image
            var: Variance of speckle noise
            
        Returns:
            Noisy image
        """
        noise = np.random.randn(*image.shape) * var
        noisy = image.astype(np.float32) + image.astype(np.float32) * noise
        return np.clip(noisy, 0, 255).astype(np.uint8)
    
    def add_rayleigh_noise(self, image: np.ndarray, scale: float = 30) -> np.ndarray:
        """
        Add Rayleigh noise to image.
        
        Args:
            image: Input image
            scale: Scale parameter for Rayleigh distribution
            
        Returns:
            Noisy image
        """
        noise = np.random.rayleigh(scale, image.shape).astype(np.float32)
        noisy = image.astype(np.float32) + noise
        return np.clip(noisy, 0, 255).astype(np.uint8)
    
    def add_random_noise(self, image: np.ndarray) -> Tuple[np.ndarray, str]:
        """
        Add random noise type to image.
        
        Args:
            image: Input image
            
        Returns:
            Tuple of (noisy_image, noise_type)
        """
        noise_types = ['gaussian', 'salt_pepper', 'speckle', 'rayleigh']
        noise_type = random.choice(noise_types)
        
        if noise_type == 'gaussian':
            noisy = self.add_gaussian_noise(image, std=random.uniform(10, 50))
        elif noise_type == 'salt_pepper':
            prob = random.uniform(0.01, 0.1)
            noisy = self.add_salt_pepper_noise(image, salt_prob=prob, pepper_prob=prob)
        elif noise_type == 'speckle':
            noisy = self.add_speckle_noise(image, var=random.uniform(0.05, 0.2))
        elif noise_type == 'rayleigh':
            noisy = self.add_rayleigh_noise(image, scale=random.uniform(10, 50))
        else:
            noisy = image.copy()
        
        return noisy, noise_type
    
    def add_noise_to_batch(self, images: list) -> Tuple[list, list]:
        """
        Add random noise to a batch of images.
        
        Args:
            images: List of images
            
        Returns:
            Tuple of (noisy_images, noise_types)
        """
        noisy_images = []
        noise_types = []
        
        for img in images:
            noisy, noise_type = self.add_random_noise(img)
            noisy_images.append(noisy)
            noise_types.append(noise_type)
        
        return noisy_images, noise_types


