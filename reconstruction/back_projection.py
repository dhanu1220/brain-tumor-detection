#!/usr/bin/env python3
"""
Geometric Projection Reconstructor Module
Reconstructs images using geometric transformations: rotations, scaling, translations, affine, perspective.
"""

import cv2
import numpy as np
from typing import Dict


class BackProjectionReconstructor:
    """Reconstruct images using geometric projection techniques."""
    
    def __init__(self):
        """Initialize geometric projection reconstructor."""
        pass
    
    def reconstruct_images(self, image: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Generate multiple reconstructed versions using geometric projections.
        
        Args:
            image: Input image
            
        Returns:
            Dictionary of reconstructed images using geometric transformations
        """
        reconstructions = {}
        
        # Original image
        reconstructions['original'] = image.copy()
        
        # Get image dimensions
        h, w = image.shape[:2]
        center = (w // 2, h // 2)
        
        # 1. Rotation projection (30 degrees)
        reconstructions['rotation_30'] = self._rotate_image(image, 30, center)
        
        # 2. Rotation projection (45 degrees)
        reconstructions['rotation_45'] = self._rotate_image(image, 45, center)
        
        # 3. Rotation projection (-30 degrees)
        reconstructions['rotation_minus_30'] = self._rotate_image(image, -30, center)
        
        # 4. Scale projection (zoom in 1.2x)
        reconstructions['scaled_1_2'] = self._scale_image(image, 1.2, center)
        
        # 5. Scale projection (zoom out 0.8x)
        reconstructions['scaled_0_8'] = self._scale_image(image, 0.8, center)
        
        # 6. Translation projection (shift right)
        reconstructions['translated_right'] = self._translate_image(image, 20, 0)
        
        # 7. Translation projection (shift down)
        reconstructions['translated_down'] = self._translate_image(image, 0, 20)
        
        # 8. Affine transformation
        reconstructions['affine'] = self._affine_transform(image)
        
        # 9. Perspective transformation
        reconstructions['perspective'] = self._perspective_transform(image)
        
        # 10. Horizontal flip
        reconstructions['flipped_horizontal'] = cv2.flip(image, 1)
        
        # 11. Vertical flip
        reconstructions['flipped_vertical'] = cv2.flip(image, 0)
        
        # 12. Shear transformation
        reconstructions['sheared'] = self._shear_image(image)
        
        return reconstructions
    
    def _rotate_image(self, image: np.ndarray, angle: float, center: tuple) -> np.ndarray:
        """
        Rotate image around center using geometric transformation.
        
        Args:
            image: Input image
            angle: Rotation angle in degrees
            center: Rotation center (x, y)
            
        Returns:
            Rotated image
        """
        # Get rotation matrix
        rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        
        # Get image dimensions
        h, w = image.shape[:2]
        
        # Calculate new bounding box
        cos = np.abs(rotation_matrix[0, 0])
        sin = np.abs(rotation_matrix[0, 1])
        new_w = int((h * sin) + (w * cos))
        new_h = int((h * cos) + (w * sin))
        
        # Adjust rotation matrix for new center
        rotation_matrix[0, 2] += (new_w / 2) - center[0]
        rotation_matrix[1, 2] += (new_h / 2) - center[1]
        
        # Apply rotation
        rotated = cv2.warpAffine(image, rotation_matrix, (new_w, new_h), 
                                 flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        
        # Crop to original size (centered)
        h_orig, w_orig = image.shape[:2]
        start_y = (new_h - h_orig) // 2
        start_x = (new_w - w_orig) // 2
        rotated_cropped = rotated[start_y:start_y+h_orig, start_x:start_x+w_orig]
        
        # If cropped image is smaller, pad it
        if rotated_cropped.shape[:2] != (h_orig, w_orig):
            rotated_cropped = cv2.resize(rotated_cropped, (w_orig, h_orig))
        
        return rotated_cropped
    
    def _scale_image(self, image: np.ndarray, scale: float, center: tuple) -> np.ndarray:
        """
        Scale image around center point.
        
        Args:
            image: Input image
            scale: Scale factor (>1 = zoom in, <1 = zoom out)
            center: Scaling center (x, y)
            
        Returns:
            Scaled image
        """
        h, w = image.shape[:2]
        
        # Get scale matrix
        scale_matrix = cv2.getRotationMatrix2D(center, 0, scale)
        
        # Apply scaling
        scaled = cv2.warpAffine(image, scale_matrix, (w, h), 
                                flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        
        return scaled
    
    def _translate_image(self, image: np.ndarray, tx: float, ty: float) -> np.ndarray:
        """
        Translate (shift) image.
        
        Args:
            image: Input image
            tx: Translation in x direction
            ty: Translation in y direction
            
        Returns:
            Translated image
        """
        h, w = image.shape[:2]
        
        # Translation matrix
        translation_matrix = np.float32([[1, 0, tx], [0, 1, ty]])
        
        # Apply translation
        translated = cv2.warpAffine(image, translation_matrix, (w, h), 
                                   flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        
        return translated
    
    def _affine_transform(self, image: np.ndarray) -> np.ndarray:
        """
        Apply affine transformation (preserves parallel lines).
        
        Args:
            image: Input image
            
        Returns:
            Affine transformed image
        """
        h, w = image.shape[:2]
        
        # Define three points in original image
        pts1 = np.float32([[0, 0], [w, 0], [w, h]])
        
        # Define corresponding points in transformed image
        # Create slight distortion
        pts2 = np.float32([[w*0.05, h*0.05], [w*0.95, h*0.05], [w*0.95, h*0.95]])
        
        # Get affine transformation matrix
        affine_matrix = cv2.getAffineTransform(pts1, pts2)
        
        # Apply affine transformation
        affine = cv2.warpAffine(image, affine_matrix, (w, h), 
                               flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        
        return affine
    
    def _perspective_transform(self, image: np.ndarray) -> np.ndarray:
        """
        Apply perspective transformation.
        
        Args:
            image: Input image
            
        Returns:
            Perspective transformed image
        """
        h, w = image.shape[:2]
        
        # Define four points in original image (corners)
        pts1 = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        
        # Define corresponding points in transformed image
        # Create perspective effect
        pts2 = np.float32([[w*0.05, h*0.05], [w*0.95, h*0.05], 
                          [w*0.95, h*0.95], [w*0.05, h*0.95]])
        
        # Get perspective transformation matrix
        perspective_matrix = cv2.getPerspectiveTransform(pts1, pts2)
        
        # Apply perspective transformation
        perspective = cv2.warpPerspective(image, perspective_matrix, (w, h), 
                                         flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        
        return perspective
    
    def _shear_image(self, image: np.ndarray) -> np.ndarray:
        """
        Apply shear transformation.
        
        Args:
            image: Input image
            
        Returns:
            Sheared image
        """
        h, w = image.shape[:2]
        
        # Shear matrix (horizontal shear)
        shear_x = 0.1  # Shear factor
        shear_matrix = np.float32([[1, shear_x, 0], [0, 1, 0]])
        
        # Adjust width to accommodate shear
        new_w = int(w + h * abs(shear_x))
        
        # Apply shear
        sheared = cv2.warpAffine(image, shear_matrix, (new_w, h), 
                                 flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        
        # Crop to original size
        if new_w > w:
            start_x = (new_w - w) // 2
            sheared = sheared[:, start_x:start_x+w]
        else:
            sheared = cv2.resize(sheared, (w, h))
        
        return sheared
