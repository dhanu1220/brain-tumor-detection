#!/usr/bin/env python3
"""
Dataset Loader for Intel Image Classification Dataset
Loads images from class folders and segments them for training/testing.
"""

import cv2
import numpy as np
from pathlib import Path
from typing import List, Tuple, Dict
import random


class DatasetLoader:
    """Load and segment images from Intel Image Classification dataset."""
    
    def __init__(self, dataset_path: str):
        """
        Initialize dataset loader.
        
        Args:
            dataset_path: Path to Intel Image Classification dataset
        """
        self.dataset_path = Path(dataset_path)
        
    def get_classes(self) -> List[str]:
        """
        Get list of class names from dataset.
        
        Returns:
            List of class names
        """
        if (self.dataset_path / "seg_train").exists():
            train_dir = self.dataset_path / "seg_train"
        elif (self.dataset_path / "train").exists():
            train_dir = self.dataset_path / "train"
        else:
            train_dir = self.dataset_path
            
        classes = [d.name for d in train_dir.iterdir() if d.is_dir()]
        return sorted(classes)
    
    def load_image_rgb(self, image_path: Path) -> np.ndarray:
        """
        Load image in RGB format.
        
        Args:
            image_path: Path to image file
            
        Returns:
            RGB image array
        """
        img = cv2.imread(str(image_path))
        if img is None:
            raise ValueError(f"Could not load image: {image_path}")
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    def segment_images(self, 
                      images_per_class: int = 30,
                      seed: int = 42) -> Dict[str, List[Tuple[np.ndarray, str]]]:
        """
        Segment images from dataset (30 per class).
        
        Args:
            images_per_class: Number of images per class to load
            seed: Random seed for reproducibility
            
        Returns:
            Dictionary mapping class names to list of (image, image_path) tuples
        """
        random.seed(seed)
        
        # Find train directory
        if (self.dataset_path / "seg_train").exists():
            train_dir = self.dataset_path / "seg_train"
        elif (self.dataset_path / "train").exists():
            train_dir = self.dataset_path / "train"
        else:
            train_dir = self.dataset_path
        
        images_by_class = {}
        classes = self.get_classes()
        
        print(f"Loading {images_per_class} images per class from {len(classes)} classes...")
        
        for class_name in classes:
            class_dir = train_dir / class_name
            if not class_dir.exists():
                print(f"Warning: Class directory not found: {class_dir}")
                continue
            
            # Get all image files
            image_files = []
            for ext in ['.jpg', '.jpeg', '.png', '.bmp']:
                image_files.extend(list(class_dir.glob(f"*{ext}")))
            
            if len(image_files) < images_per_class:
                print(f"Warning: Class {class_name} has only {len(image_files)} images, requested {images_per_class}")
                selected_files = image_files
            else:
                selected_files = random.sample(image_files, images_per_class)
            
            # Load images
            class_images = []
            for img_path in selected_files:
                try:
                    img = self.load_image_rgb(img_path)
                    class_images.append((img, str(img_path)))
                except Exception as e:
                    print(f"Warning: Could not load {img_path}: {e}")
                    continue
            
            images_by_class[class_name] = class_images
            print(f"  {class_name}: {len(class_images)} images loaded")
        
        return images_by_class
    
    def load_random_test_images(self, 
                               num_images: int = 5,
                               seed: int = 42) -> List[Tuple[np.ndarray, str, str]]:
        """
        Load random test images from any class.
        
        Args:
            num_images: Number of random images to load
            seed: Random seed for reproducibility
            
        Returns:
            List of (image, image_path, class_name) tuples
        """
        random.seed(seed)
        
        # Find test directory
        if (self.dataset_path / "seg_test").exists():
            test_dir = self.dataset_path / "seg_test"
        elif (self.dataset_path / "test").exists():
            test_dir = self.dataset_path / "test"
        else:
            # Use train directory if test doesn't exist
            if (self.dataset_path / "seg_train").exists():
                test_dir = self.dataset_path / "seg_train"
            elif (self.dataset_path / "train").exists():
                test_dir = self.dataset_path / "train"
            else:
                test_dir = self.dataset_path
        
        all_images = []
        
        # Collect all images from all classes
        classes = self.get_classes()
        for class_name in classes:
            class_dir = test_dir / class_name
            if not class_dir.exists():
                continue
            
            for ext in ['.jpg', '.jpeg', '.png', '.bmp']:
                for img_path in class_dir.glob(f"*{ext}"):
                    all_images.append((img_path, class_name))
        
        if len(all_images) < num_images:
            print(f"Warning: Only {len(all_images)} images available, requested {num_images}")
            selected = all_images
        else:
            selected = random.sample(all_images, num_images)
        
        # Load selected images
        loaded_images = []
        for img_path, class_name in selected:
            try:
                img = self.load_image_rgb(img_path)
                loaded_images.append((img, str(img_path), class_name))
            except Exception as e:
                print(f"Warning: Could not load {img_path}: {e}")
                continue
        
        return loaded_images


