"""
Keypoint Feature Extraction Module
Extracts keypoint features using SIFT, ORB, AKAZE, and FAST.
"""

import cv2
import numpy as np
from typing import Dict


class KeypointFeatureExtractor:
    """Extract keypoint features from images."""
    
    def __init__(self):
        """Initialize keypoint feature extractor."""
        self.sift = cv2.SIFT_create()
        self.orb = cv2.ORB_create()
        self.akaze = cv2.AKAZE_create()
        self.fast = cv2.FastFeatureDetector_create()
    
    def extract_all_features(self, image: np.ndarray) -> Dict:
        """
        Extract all keypoint features.
        
        Args:
            image: Input image
            
        Returns:
            Dictionary of keypoint features
        """
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image.copy()
        
        features = {}
        
        # SIFT features
        sift_kp, sift_des = self.sift.detectAndCompute(gray, None)
        features['sift_num_keypoints'] = len(sift_kp) if sift_kp else 0
        if sift_des is not None and len(sift_des) > 0:
            features['sift_descriptor_mean'] = np.mean(sift_des)
            features['sift_descriptor_std'] = np.std(sift_des)
            # Store first few descriptor values
            for i in range(min(10, sift_des.shape[1])):
                features[f'sift_des_{i}'] = np.mean(sift_des[:, i])
        else:
            features['sift_descriptor_mean'] = 0
            features['sift_descriptor_std'] = 0
        
        # ORB features
        orb_kp, orb_des = self.orb.detectAndCompute(gray, None)
        features['orb_num_keypoints'] = len(orb_kp) if orb_kp else 0
        if orb_des is not None and len(orb_des) > 0:
            features['orb_descriptor_mean'] = np.mean(orb_des)
            features['orb_descriptor_std'] = np.std(orb_des)
        else:
            features['orb_descriptor_mean'] = 0
            features['orb_descriptor_std'] = 0
        
        # AKAZE features
        akaze_kp, akaze_des = self.akaze.detectAndCompute(gray, None)
        features['akaze_num_keypoints'] = len(akaze_kp) if akaze_kp else 0
        if akaze_des is not None and len(akaze_des) > 0:
            features['akaze_descriptor_mean'] = np.mean(akaze_des)
            features['akaze_descriptor_std'] = np.std(akaze_des)
        else:
            features['akaze_descriptor_mean'] = 0
            features['akaze_descriptor_std'] = 0
        
        # FAST features
        fast_kp = self.fast.detect(gray, None)
        features['fast_num_keypoints'] = len(fast_kp) if fast_kp else 0
        
        # Keypoint density
        total_pixels = gray.shape[0] * gray.shape[1]
        total_keypoints = features['sift_num_keypoints'] + features['orb_num_keypoints'] + features['akaze_num_keypoints']
        features['keypoint_density'] = total_keypoints / total_pixels if total_pixels > 0 else 0
        
        # Keypoint distribution statistics
        if sift_kp:
            responses = [kp.response for kp in sift_kp]
            features['sift_response_mean'] = np.mean(responses)
            features['sift_response_std'] = np.std(responses)
        else:
            features['sift_response_mean'] = 0
            features['sift_response_std'] = 0
        
        return features
