"""
Shape Feature Extraction Module
Extracts shape features including perimeter, area, moments, and boundary detection.
"""

import cv2
import numpy as np
from typing import Dict


class ShapeFeatureExtractor:
    """Extract shape features from images."""
    
    def __init__(self):
        """Initialize shape feature extractor."""
        pass
    
    def extract_all_features(self, image: np.ndarray) -> Dict:
        """
        Extract all shape features.
        
        Args:
            image: Input image
            
        Returns:
            Dictionary of shape features
        """
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image.copy()
        
        features = {}
        
        # Binary threshold for shape analysis
        _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
        
        # Find contours
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if len(contours) > 0:
            # Use largest contour
            largest_contour = max(contours, key=cv2.contourArea)
            
            # Area
            area = cv2.contourArea(largest_contour)
            features['area'] = area
            
            # Perimeter
            perimeter = cv2.arcLength(largest_contour, True)
            features['perimeter'] = perimeter
            
            # Bounding box
            x, y, w, h = cv2.boundingRect(largest_contour)
            bounding_rect_area = w * h
            
            # Aspect ratio
            if h > 0:
                aspect_ratio = float(w) / h
            else:
                aspect_ratio = 0.0
            features['aspect_ratio'] = aspect_ratio
            
            # Extent (ratio of contour area to bounding box area)
            if bounding_rect_area > 0:
                extent = float(area) / bounding_rect_area
            else:
                extent = 0.0
            features['extent'] = extent
            
            # Convex hull
            hull = cv2.convexHull(largest_contour)
            hull_area = cv2.contourArea(hull)
            
            # Solidity (ratio of contour area to convex hull area)
            if hull_area > 0:
                solidity = float(area) / hull_area
            else:
                solidity = 0.0
            features['solidity'] = solidity
            
            # Equivalent diameter
            equivalent_diameter = np.sqrt(4 * area / np.pi)
            features['equivalent_diameter'] = equivalent_diameter
            
            # Moments
            M = cv2.moments(largest_contour)
            if M['m00'] != 0:
                cx = int(M['m10'] / M['m00'])
                cy = int(M['m01'] / M['m00'])
            else:
                cx, cy = 0, 0
            
            # Eccentricity
            if M['m00'] != 0:
                mu20 = M['mu20'] / M['m00']
                mu02 = M['mu02'] / M['m00']
                mu11 = M['mu11'] / M['m00']
                
                # Calculate eigenvalues
                cov = np.array([[mu20, mu11], [mu11, mu02]])
                eigenvals = np.linalg.eigvals(cov)
                eigenvals = np.sort(eigenvals)[::-1]
                
                if eigenvals[1] > 0:
                    eccentricity = np.sqrt(1 - (eigenvals[1] / eigenvals[0]))
                else:
                    eccentricity = 0.0
            else:
                eccentricity = 0.0
            features['eccentricity'] = eccentricity
            
            # Roundness (4π * area / perimeter^2)
            if perimeter > 0:
                roundness = (4 * np.pi * area) / (perimeter ** 2)
            else:
                roundness = 0.0
            features['roundness'] = roundness
            
            # Hu moments
            hu_moments = cv2.HuMoments(M).flatten()
            for i, hu in enumerate(hu_moments):
                features[f'hu_moment_{i+1}'] = hu
        else:
            # Default values if no contours found
            features['area'] = 0
            features['perimeter'] = 0
            features['aspect_ratio'] = 0
            features['extent'] = 0
            features['solidity'] = 0
            features['equivalent_diameter'] = 0
            features['eccentricity'] = 0
            features['roundness'] = 0
            for i in range(7):
                features[f'hu_moment_{i+1}'] = 0.0
        
        # Overall image dimensions
        features['image_height'] = gray.shape[0]
        features['image_width'] = gray.shape[1]
        features['image_area'] = gray.shape[0] * gray.shape[1]
        
        return features
    
    def detect_boundary(self, image: np.ndarray) -> np.ndarray:
        """
        Detect image boundary.
        
        Args:
            image: Input image
            
        Returns:
            Boundary image
        """
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image.copy()
        
        edges = cv2.Canny(gray, 100, 200)
        return edges
    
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
