"""
CNN Feature Extraction Module
Extracts deep features using pretrained CNNs (ResNet50, VGG16, EfficientNet).
"""

import torch
import torchvision.models as models
import torchvision.transforms as transforms
import numpy as np
from PIL import Image
from typing import Dict
import warnings


class CNNFeatureExtractor:
    """Extract CNN features from images."""
    
    def __init__(self, use_gpu: bool = False):
        """
        Initialize CNN feature extractor.
        
        Args:
            use_gpu: Whether to use GPU
        """
        self.use_gpu = use_gpu and torch.cuda.is_available()
        self.device = torch.device('cuda' if self.use_gpu else 'cpu')
        
        # Initialize models
        self._init_models()
        
        # Image preprocessing
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    
    def _init_models(self):
        """Initialize pretrained models."""
        # Try to load models, but handle failures gracefully
        self.has_resnet = False
        self.has_vgg = False
        self.has_efficientnet = False
        
        try:
            # ResNet50
            self.resnet = models.resnet50(pretrained=True)
            self.resnet.fc = torch.nn.Identity()
            self.resnet.eval()
            self.resnet.to(self.device)
            self.has_resnet = True
        except Exception as e:
            warnings.warn(f"Error loading ResNet50: {e}")
            self.resnet = None
        
        try:
            # VGG16
            self.vgg = models.vgg16(pretrained=True)
            self.vgg.classifier = torch.nn.Identity()
            self.vgg.eval()
            self.vgg.to(self.device)
            self.has_vgg = True
        except Exception as e:
            warnings.warn(f"Error loading VGG16: {e}")
            self.vgg = None
        
        try:
            # EfficientNet
            self.efficientnet = models.efficientnet_b0(pretrained=True)
            self.efficientnet.classifier = torch.nn.Identity()
            self.efficientnet.eval()
            self.efficientnet.to(self.device)
            self.has_efficientnet = True
        except Exception as e:
            warnings.warn(f"Error loading EfficientNet: {e}")
            self.efficientnet = None
    
    def extract_all_features(self, image: np.ndarray) -> Dict:
        """
        Extract all CNN features.
        
        Args:
            image: Input image (RGB format)
            
        Returns:
            Dictionary of CNN features
        """
        features = {}
        
        try:
            # Convert numpy array to PIL Image
            if len(image.shape) == 3:
                pil_image = Image.fromarray(image.astype(np.uint8))
            else:
                # Convert grayscale to RGB
                pil_image = Image.fromarray(image.astype(np.uint8)).convert('RGB')
            
            # Preprocess
            input_tensor = self.transform(pil_image).unsqueeze(0).to(self.device)
            
            # Extract features from each model
            with torch.no_grad():
                # ResNet50 features
                if self.has_resnet and self.resnet is not None:
                    resnet_features = self.resnet(input_tensor).cpu().numpy().flatten()
                    features['resnet_features'] = resnet_features.tolist()
                    features['resnet_mean'] = np.mean(resnet_features)
                    features['resnet_std'] = np.std(resnet_features)
                else:
                    features['resnet_mean'] = 0
                    features['resnet_std'] = 0
                
                # VGG16 features
                if self.has_vgg and self.vgg is not None:
                    vgg_features = self.vgg(input_tensor).cpu().numpy().flatten()
                    features['vgg_features'] = vgg_features.tolist()
                    features['vgg_mean'] = np.mean(vgg_features)
                    features['vgg_std'] = np.std(vgg_features)
                else:
                    features['vgg_mean'] = 0
                    features['vgg_std'] = 0
                
                # EfficientNet features
                if self.has_efficientnet and self.efficientnet is not None:
                    efficientnet_features = self.efficientnet(input_tensor).cpu().numpy().flatten()
                    features['efficientnet_features'] = efficientnet_features.tolist()
                    features['efficientnet_mean'] = np.mean(efficientnet_features)
                    features['efficientnet_std'] = np.std(efficientnet_features)
                else:
                    features['efficientnet_mean'] = 0
                    features['efficientnet_std'] = 0
        except Exception as e:
            warnings.warn(f"Error extracting CNN features: {e}")
            features['resnet_mean'] = 0
            features['vgg_mean'] = 0
            features['efficientnet_mean'] = 0
        
        return features
