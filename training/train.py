#!/usr/bin/env python3
"""
Training Script
Trains classification model on Intel Image Classification dataset with noise.
Separate from main inference code.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np
import pickle
from pathlib import Path
import argparse
from tqdm import tqdm
from image_acquisition import DatasetLoader
from noise_addition import NoiseGenerator
from preprocessing import NoiseDetector, NoiseRemover, ImageEnhancer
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
from classification import Classifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import cross_val_score


def process_image_pipeline(image: np.ndarray, noise_type: str = None, use_reconstruction: bool = False):
    """
    Process image through complete pipeline (without reconstruction for training).
    
    Args:
        image: Input image
        noise_type: Type of noise added (for logging)
        use_reconstruction: Whether to use reconstruction (False for training)
        
    Returns:
        Dictionary with processed results
    """
    results = {
        'original': image.copy(),
        'noise_type': noise_type
    }
    
    # Initialize modules
    noise_detector = NoiseDetector()
    noise_remover = NoiseRemover()
    enhancer = ImageEnhancer()
    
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
    enhanced = enhancer.apply_bilateral_filter(enhanced_clahe, d=5, sigma_color=50, sigma_space=50)
    results['enhanced'] = enhanced
    
    # Step 4: Feature Extraction (NO reconstruction for training)
    features = {}
    features['shape'] = shape_extractor.extract_all_features(enhanced)
    features['texture'] = texture_extractor.extract_all_features(enhanced)
    
    if len(enhanced.shape) == 3:
        features['color'] = color_extractor.extract_all_features(enhanced)
    else:
        features['color'] = {}
    
    features['keypoints'] = keypoint_extractor.extract_all_features(enhanced)
    features['boundary'] = boundary_extractor.extract_all_features(enhanced)
    features['rst'] = rst_extractor.extract_all_features(enhanced)
    
    if len(enhanced.shape) == 3:
        features['cnn'] = cnn_extractor.extract_all_features(enhanced)
    else:
        features['cnn'] = {}
    
    results['features'] = features
    
    # Step 5: Feature Fusion
    feature_arrays = {}
    for key, value in features.items():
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
    
    feature_fusion = FeatureFusion(method='concatenation')
    fused_features = feature_fusion.fuse_features(feature_arrays)
    
    if not isinstance(fused_features, np.ndarray):
        fused_features = np.array(fused_features)
    fused_features = fused_features.flatten()
    
    # Handle NaN/Inf
    fused_features = np.nan_to_num(fused_features, nan=0.0, posinf=1e6, neginf=-1e6)
    
    results['fused_features'] = fused_features
    
    return results


def train_model(dataset_path: str, output_model: str = "trained_model.pkl", images_per_class: int = 30):
    """
    Train classification model on dataset.
    
    Args:
        dataset_path: Path to Intel Image Classification dataset
        output_model: Output path for trained model
        images_per_class: Number of images per class to use
    """
    print("=" * 60)
    print("Training Classification Model")
    print("=" * 60)
    print(f"Dataset: {dataset_path}")
    print(f"Images per class: {images_per_class}")
    print()
    
    # Load dataset
    print("Loading images from dataset...")
    loader = DatasetLoader(dataset_path)
    images_by_class = loader.segment_images(images_per_class=images_per_class)
    
    print(f"\nFound {len(images_by_class)} classes")
    print(f"Classes: {', '.join(sorted(images_by_class.keys()))}")
    
    # Add noise to images
    print("\nAdding random noise to images...")
    noise_generator = NoiseGenerator(seed=42)
    
    all_images = []
    all_labels = []
    
    for class_name, image_list in images_by_class.items():
        noisy_images, noise_types = noise_generator.add_noise_to_batch([img for img, _ in image_list])
        for noisy_img, noise_type in zip(noisy_images, noise_types):
            all_images.append((noisy_img, noise_type))
            all_labels.append(class_name)
    
    print(f"Total images: {len(all_images)}")
    
    # Process images through pipeline
    print("\nProcessing images through pipeline...")
    processed_results = []
    
    for idx, (img, noise_type) in enumerate(tqdm(all_images, desc="Processing")):
        try:
            result = process_image_pipeline(img, noise_type, use_reconstruction=False)
            result['label'] = all_labels[idx]
            processed_results.append(result)
        except Exception as e:
            print(f"Warning: Failed to process image {idx}: {e}")
            continue
    
    print(f"Successfully processed {len(processed_results)} images")
    
    # Prepare features
    print("\nPreparing features...")
    feature_vectors = []
    labels = []
    
    for result in processed_results:
        feature_vectors.append(result['fused_features'])
        labels.append(result['label'])
    
    X = np.array(feature_vectors)
    y = np.array(labels)
    
    # Handle different feature vector lengths
    feature_lengths = [len(fv) for fv in feature_vectors]
    if len(set(feature_lengths)) > 1:
        print(f"Warning: Feature vectors have different lengths: min={min(feature_lengths)}, max={max(feature_lengths)}")
        max_len = max(feature_lengths)
        X_padded = []
        for fv in feature_vectors:
            if len(fv) < max_len:
                fv_padded = np.pad(fv, (0, max_len - len(fv)), 'constant')
            else:
                fv_padded = fv[:max_len]
            X_padded.append(fv_padded)
        X = np.array(X_padded)
    
    # Handle NaN/Inf
    X = np.nan_to_num(X, nan=0.0, posinf=1e6, neginf=-1e6)
    
    # Normalize features
    scaler = StandardScaler()
    X_normalized = scaler.fit_transform(X)
    
    # Encode labels
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)
    
    print(f"Feature dimension: {X_normalized.shape[1]}")
    print(f"Number of samples: {len(X_normalized)}")
    print(f"Number of classes: {len(label_encoder.classes_)}")
    
    # Train classifier
    print("\nTraining Random Forest classifier...")
    classifier = Classifier(method='random_forest')
    classifier.model.fit(X_normalized, y_encoded)
    classifier.scaler = scaler
    classifier.label_encoder = label_encoder
    classifier.is_trained = True
    
    # Cross-validation
    print("\nPerforming cross-validation...")
    try:
        cv_scores = cross_val_score(classifier.model, X_normalized, y_encoded, cv=5)
        cv_mean = cv_scores.mean()
        cv_std = cv_scores.std()
        print(f"Cross-validation accuracy: {cv_mean:.2%} ± {cv_std:.2%}")
    except Exception as e:
        print(f"Cross-validation failed: {e}")
        cv_mean = classifier.model.score(X_normalized, y_encoded)
        cv_std = 0.0
    
    train_accuracy = classifier.model.score(X_normalized, y_encoded)
    print(f"Training accuracy: {train_accuracy:.2%}")
    
    # Save model
    print(f"\nSaving model to {output_model}...")
    model_data = {
        'classifier': classifier,
        'scaler': scaler,
        'label_encoder': label_encoder,
        'train_accuracy': train_accuracy,
        'cv_mean': cv_mean,
        'cv_std': cv_std,
        'feature_dimension': X_normalized.shape[1],
        'class_names': label_encoder.classes_.tolist()
    }
    
    with open(output_model, 'wb') as f:
        pickle.dump(model_data, f)
    
    print(f"✅ Model saved successfully!")
    print(f"\nModel can be used in:")
    print(f"  - Streamlit frontend: frontend/app.py")
    print(f"  - Inference script: main.py")
    
    return model_data


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train classification model on Intel Image Classification dataset')
    parser.add_argument('--dataset_path', type=str, required=True,
                       help='Path to Intel Image Classification dataset')
    parser.add_argument('--output_model', type=str, default='trained_model.pkl',
                       help='Output path for trained model')
    parser.add_argument('--images_per_class', type=int, default=30,
                       help='Number of images per class to use for training')
    
    args = parser.parse_args()
    
    train_model(args.dataset_path, args.output_model, args.images_per_class)
