#!/usr/bin/env python3
"""
Main Pipeline Script
Handles the complete pipeline for inference: preprocessing, reconstruction, feature extraction, classification.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cv2
import numpy as np
import pickle
from pathlib import Path
import argparse
from image_acquisition import DatasetLoader
from noise_addition import NoiseGenerator
from preprocessing import NoiseDetector, NoiseRemover, ImageEnhancer
from reconstruction import BackProjectionReconstructor
from feature_extraction import (
    ShapeFeatureExtractor,
    TextureFeatureExtractor,
    ColorFeatureExtractor,
    KeypointFeatureExtractor,
    CNNFeatureExtractor,
    BoundaryFeatureExtractor,
    RSTInvariantFeatureExtractor
)
from feature_fusion import FeatureFusion


def process_image_with_reconstruction(image: np.ndarray, noise_type: str = None):
    """
    Process image through complete pipeline WITH reconstruction for inference.
    
    Args:
        image: Input image
        noise_type: Type of noise added
        
    Returns:
        Dictionary with all processing results
    """
    results = {
        'original': image.copy(),
        'noise_type': noise_type
    }
    
    # Initialize modules
    noise_detector = NoiseDetector()
    noise_remover = NoiseRemover()
    enhancer = ImageEnhancer()
    reconstructor = BackProjectionReconstructor()
    
    shape_extractor = ShapeFeatureExtractor()
    texture_extractor = TextureFeatureExtractor()
    color_extractor = ColorFeatureExtractor()
    keypoint_extractor = KeypointFeatureExtractor()
    cnn_extractor = CNNFeatureExtractor(use_gpu=False)
    boundary_extractor = BoundaryFeatureExtractor()
    rst_extractor = RSTInvariantFeatureExtractor()
    
    # Step 1: Noise Detection
    noise_analysis = noise_detector.detect_noise_type(image)
    detected_noise_type = noise_analysis.get('detected_type', 'gaussian')
    results['noise_analysis'] = noise_analysis
    results['detected_noise_type'] = detected_noise_type
    
    # Step 2: Noise Removal
    denoised = noise_remover.remove_noise(image, detected_noise_type)
    results['denoised'] = denoised
    
    # Step 3: Image Enhancement
    # Apply CLAHE directly (better than histogram equalization + CLAHE which is redundant)
    enhanced_clahe = enhancer.apply_clahe(denoised)
    # Apply bilateral filter with reduced parameters to preserve sharpness
    enhanced_final = enhancer.apply_bilateral_filter(enhanced_clahe, d=5, sigma_color=50, sigma_space=50)
    results['enhanced'] = enhanced_final
    
    # Store intermediate results for visualization
    results['histogram_equalized'] = enhancer.apply_histogram_equalization(denoised)
    results['clahe_enhanced'] = enhanced_clahe
    
    # Morphological operations
    morphological = enhancer.apply_morphological_operations(enhanced_final)
    results['morphological'] = morphological
    
    # Step 4: Image Reconstruction
    reconstructions = reconstructor.reconstruct_images(enhanced_final)
    results['reconstructions'] = reconstructions
    
    # Step 5: Feature Extraction from ALL reconstructed images
    all_features = {}
    
    for recon_name, recon_image in reconstructions.items():
        features = {}
        
        if len(recon_image.shape) == 3:
            recon_gray = cv2.cvtColor(recon_image, cv2.COLOR_RGB2GRAY)
        else:
            recon_gray = recon_image.copy()
        
        features['shape'] = shape_extractor.extract_all_features(recon_image)
        features['texture'] = texture_extractor.extract_all_features(recon_image)
        
        if len(recon_image.shape) == 3:
            features['color'] = color_extractor.extract_all_features(recon_image)
        else:
            features['color'] = {}
        
        features['keypoints'] = keypoint_extractor.extract_all_features(recon_image)
        features['boundary'] = boundary_extractor.extract_all_features(recon_image)
        features['rst'] = rst_extractor.extract_all_features(recon_image)
        
        if len(recon_image.shape) == 3:
            features['cnn'] = cnn_extractor.extract_all_features(recon_image)
        else:
            features['cnn'] = {}
        
        all_features[recon_name] = features
    
    results['features_by_reconstruction'] = all_features
    
    # Step 6: Feature Extraction from ENHANCED image (matching training)
    # IMPORTANT: For prediction, we use features from enhanced image (same as training)
    # Reconstructed images are shown for visualization only
    enhanced_features = {}
    enhanced_features['shape'] = shape_extractor.extract_all_features(enhanced_final)
    enhanced_features['texture'] = texture_extractor.extract_all_features(enhanced_final)
    
    if len(enhanced_final.shape) == 3:
        enhanced_features['color'] = color_extractor.extract_all_features(enhanced_final)
    else:
        enhanced_features['color'] = {}
    
    enhanced_features['keypoints'] = keypoint_extractor.extract_all_features(enhanced_final)
    enhanced_features['boundary'] = boundary_extractor.extract_all_features(enhanced_final)
    enhanced_features['rst'] = rst_extractor.extract_all_features(enhanced_final)
    
    if len(enhanced_final.shape) == 3:
        enhanced_features['cnn'] = cnn_extractor.extract_all_features(enhanced_final)
    else:
        enhanced_features['cnn'] = {}
    
    # Step 7: Feature Fusion (same as training pipeline)
    feature_fusion = FeatureFusion(method='concatenation')
    feature_arrays = {}
    
    for key, value in enhanced_features.items():
        if isinstance(value, dict):
            feature_list = []
            for k, v in value.items():
                if v is None:
                    continue
                if isinstance(v, (list, np.ndarray)):
                    if isinstance(v, list):
                        feature_list.extend(v)
                    else:
                        feature_list.extend(v.tolist())
                elif isinstance(v, (int, float)):
                    feature_list.append(float(v))
                else:
                    try:
                        feature_list.append(float(v))
                    except (ValueError, TypeError):
                        continue
            if feature_list:
                feature_arrays[key] = np.array(feature_list)
        elif value is not None:
            try:
                feature_arrays[key] = np.array(value).flatten()
            except:
                pass
    
    if not feature_arrays:
        feature_arrays['dummy'] = np.zeros(10)
    
    final_features = feature_fusion.fuse_features(feature_arrays)
    
    if not isinstance(final_features, np.ndarray):
        final_features = np.array(final_features)
    final_features = final_features.flatten()
    
    # Handle NaN/Inf
    final_features = np.nan_to_num(final_features, nan=0.0, posinf=1e6, neginf=-1e6)
    
    results['final_fused_features'] = final_features
    results['enhanced_features'] = enhanced_features  # Store for debugging
    
    return results


def predict_image(model_path: str, image: np.ndarray, noise_type: str = None):
    """
    Predict class for a single image.
    
    Args:
        model_path: Path to trained model
        image: Input image
        noise_type: Type of noise added
        
    Returns:
        Dictionary with prediction results
    """
    # Load model
    with open(model_path, 'rb') as f:
        model_data = pickle.load(f)
    
    classifier = model_data['classifier']
    scaler = model_data['scaler']
    feature_dimension = model_data.get('feature_dimension', None)
    
    # Process image
    results = process_image_with_reconstruction(image, noise_type)
    
    # Prepare features
    features = results['final_fused_features']
    
    # Pad/truncate to match training feature dimension
    if feature_dimension:
        if len(features) < feature_dimension:
            features = np.pad(features, (0, feature_dimension - len(features)), 'constant')
        elif len(features) > feature_dimension:
            features = features[:feature_dimension]
    
    features = features.reshape(1, -1)
    features = np.nan_to_num(features, nan=0.0, posinf=1e6, neginf=-1e6)
    
    # Normalize
    features_normalized = scaler.transform(features)
    
    # Predict
    prediction = classifier.predict(features_normalized)[0]
    probabilities = classifier.predict_proba(features_normalized)[0]
    
    results['prediction'] = prediction
    results['probabilities'] = probabilities
    results['class_names'] = model_data['class_names']
    
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Run inference on images')
    parser.add_argument('--model_path', type=str, required=True,
                       help='Path to trained model')
    parser.add_argument('--dataset_path', type=str, required=True,
                       help='Path to dataset')
    parser.add_argument('--num_images', type=int, default=5,
                       help='Number of random images to process')
    
    args = parser.parse_args()
    
    # Load random images
    loader = DatasetLoader(args.dataset_path)
    test_images = loader.load_random_test_images(num_images=args.num_images)
    
    print(f"Processing {len(test_images)} images...")
    
    noise_generator = NoiseGenerator(seed=42)
    
    for img, img_path, true_label in test_images:
        noisy_img, noise_type = noise_generator.add_random_noise(img)
        
        results = predict_image(args.model_path, noisy_img, noise_type)
        
        print(f"\nImage: {Path(img_path).name}")
        print(f"True label: {true_label}")
        print(f"Noise type: {noise_type}")
        print(f"Predicted: {results['prediction']}")
        print(f"Confidence: {np.max(results['probabilities']):.2%}")
