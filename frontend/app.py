#!/usr/bin/env python3
"""
Streamlit Frontend
Interactive web interface for image classification with noise addition and reconstruction.
"""

import streamlit as st
import numpy as np
from PIL import Image
import cv2
from pathlib import Path
import pickle
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from image_acquisition import DatasetLoader
from noise_addition import NoiseGenerator
from preprocessing import NoiseDetector, NoiseRemover, ImageEnhancer
from reconstruction import BackProjectionReconstructor
from feature_extraction import (
    ShapeFeatureExtractor,
    TextureFeatureExtractor,
    ColorFeatureExtractor,
    BoundaryFeatureExtractor
)
# Import main pipeline functions
import importlib.util
main_spec = importlib.util.spec_from_file_location("main", os.path.join(os.path.dirname(os.path.dirname(__file__)), "main.py"))
main_module = importlib.util.module_from_spec(main_spec)
main_spec.loader.exec_module(main_module)
process_image_with_reconstruction = main_module.process_image_with_reconstruction
predict_image = main_module.predict_image

def ensure_image_display(image):
    """Ensure image is in correct format for Streamlit display."""
    if image is None:
        return None
    
    # Convert to numpy array if PIL Image
    if isinstance(image, Image.Image):
        image = np.array(image)
    
    # Ensure it's numpy array
    if not isinstance(image, np.ndarray):
        return None
    
    # Handle grayscale
    if len(image.shape) == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    
    # Ensure 3 channels
    if len(image.shape) == 3 and image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)
    
    # Ensure RGB (not BGR)
    if len(image.shape) == 3 and image.shape[2] == 3:
        # Check if it's BGR (OpenCV format)
        if image.dtype == np.uint8:
            # Assume it's RGB if from our pipeline, but ensure it's uint8
            pass
        else:
            # Normalize to 0-255 if needed
            if image.max() <= 1.0:
                image = (image * 255).astype(np.uint8)
            else:
                image = image.astype(np.uint8)
    
    # Ensure uint8
    if image.dtype != np.uint8:
        if image.max() <= 1.0:
            image = (image * 255).astype(np.uint8)
        else:
            image = image.astype(np.uint8)
    
    # Clip values to valid range
    image = np.clip(image, 0, 255).astype(np.uint8)
    
    return image

# Page config
st.set_page_config(
    page_title="Image Classification Pipeline",
    page_icon="🖼️",
    layout="wide"
)

# Initialize session state
if 'images_loaded' not in st.session_state:
    st.session_state.images_loaded = False
if 'processed_images' not in st.session_state:
    st.session_state.processed_images = []
if 'model_data' not in st.session_state:
    st.session_state.model_data = None

st.title("🖼️ Image Classification Pipeline")
st.markdown("---")

# Sidebar
with st.sidebar:
    st.header("⚙️ Configuration")
    
    # Dataset path
    dataset_path = st.text_input(
        "Dataset Path",
        value="./Intel Image Classification/seg_train/seg_train",
        help="Path to Intel Image Classification dataset"
    )
    
    # Model path
    model_path = st.text_input(
        "Trained Model Path",
        value="trained_model.pkl",
        help="Path to the pre-trained model file"
    )
    
    # Load model button
    if st.button("📥 Load Model", type="primary"):
        # Resolve model path (handle relative paths)
        model_path_resolved = Path(model_path)
        if not model_path_resolved.is_absolute():
            # Try relative to project root
            project_root = Path(__file__).parent.parent
            model_path_resolved = project_root / model_path
        
        if model_path_resolved.exists():
            try:
                with open(model_path_resolved, 'rb') as f:
                    model_data = pickle.load(f)
                st.session_state.model_data = model_data
                st.session_state.model_path = str(model_path_resolved)
                st.success("✅ Model loaded successfully!")
                st.info(f"Classes: {', '.join(model_data.get('class_names', []))}")
            except Exception as e:
                st.error(f"❌ Error loading model: {str(e)}")
                import traceback
                st.code(traceback.format_exc())
        else:
            st.error(f"❌ Model file not found at: {model_path_resolved}")
            st.info("💡 Make sure the model path is correct. Training will create 'trained_model.pkl' in the project root.")
    
    # Load random images button
    if st.button("🖼️ Load Random 5 Images", type="primary"):
        try:
            loader = DatasetLoader(dataset_path)
            test_images = loader.load_random_test_images(num_images=5)
            
            if len(test_images) == 0:
                st.error("❌ No images found in dataset!")
            else:
                noise_generator = NoiseGenerator(seed=42)
                processed = []
                
                with st.spinner("Processing images..."):
                    for img, img_path, true_label in test_images:
                        # Add noise
                        noisy_img, noise_type = noise_generator.add_random_noise(img)
                        
                        # Process if model is loaded
                        if st.session_state.model_data:
                            try:
                                model_path_to_use = st.session_state.get('model_path', model_path)
                                result = predict_image(model_path_to_use, noisy_img, noise_type)
                                result['original_image'] = img
                                result['noisy_image'] = noisy_img
                                result['image_path'] = img_path
                                result['true_label'] = true_label
                                processed.append(result)
                            except Exception as e:
                                st.warning(f"Processing failed for {Path(img_path).name}: {e}")
                                # Still add basic info
                                processed.append({
                                    'original_image': img,
                                    'noisy_image': noisy_img,
                                    'image_path': img_path,
                                    'true_label': true_label,
                                    'noise_type': noise_type
                                })
                        else:
                            # Just add noise if no model
                            processed.append({
                                'original_image': img,
                                'noisy_image': noisy_img,
                                'image_path': img_path,
                                'true_label': true_label,
                                'noise_type': noise_type
                            })
                
                st.session_state.processed_images = processed
                st.session_state.images_loaded = True
                st.success(f"✅ Loaded and processed {len(processed)} images!")
                st.info("💡 Check Tab 4 (Reconstruction) to see geometric projections!")
        except Exception as e:
            st.error(f"❌ Error loading images: {str(e)}")
            import traceback
            st.code(traceback.format_exc())
    
    # Clear cache button
    if st.button("🔄 Clear Cache & Reload", help="Clear cached images and force reload with new geometric projections"):
        st.session_state.processed_images = []
        st.session_state.images_loaded = False
        st.success("✅ Cache cleared! Click 'Load Random 5 Images' to reload with geometric projections.")

# Main content
if not st.session_state.images_loaded:
    st.info("👈 Please load images using the sidebar")
    st.stop()

# Main page - Original image and prediction
st.header("📊 Original Image & Prediction")

if st.session_state.processed_images:
    image_idx = st.selectbox("Select Image", range(len(st.session_state.processed_images)), 
                             key="main_select", format_func=lambda x: f"Image {x+1}")
    
    result = st.session_state.processed_images[image_idx]
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Original Image")
        if 'original_image' in result:
            display_img = ensure_image_display(result['original_image'])
            if display_img is not None:
                st.image(display_img, use_container_width=True)
            else:
                st.error("Could not display image")
        if 'true_label' in result:
            st.info(f"**True Label:** {result['true_label']}")
    
    with col2:
        st.subheader("Prediction")
        if 'prediction' in result:
            st.success(f"**Predicted Class:** {result['prediction']}")
            if 'probabilities' in result:
                max_prob_idx = np.argmax(result['probabilities'])
                max_prob = result['probabilities'][max_prob_idx]
                st.metric("Confidence", f"{max_prob:.2%}")
                
                # Show top 3 predictions
                prob_indices = np.argsort(result['probabilities'])[::-1][:3]
                st.write("**Top 3 Predictions:**")
                for idx in prob_indices:
                    class_name = result['class_names'][idx]
                    prob = result['probabilities'][idx]
                    st.write(f"- {class_name}: {prob:.2%}")
        else:
            st.info("Process image with model loaded to see predictions")

# Tabs
tab1, tab2, tab3, tab4 = st.tabs([
    "🔍 Noise",
    "🔧 Preprocessing",
    "📐 Feature Extraction",
    "🔄 Reconstruction"
])

with tab1:
    st.header("🔍 Noise Analysis")
    
    if st.session_state.processed_images:
        image_idx = st.selectbox("Select Image", range(len(st.session_state.processed_images)), 
                                 key="noise_select", format_func=lambda x: f"Image {x+1}")
        
        result = st.session_state.processed_images[image_idx]
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.subheader("1. Noise Added")
            if 'noisy_image' in result:
                display_img = ensure_image_display(result['noisy_image'])
                if display_img is not None:
                    st.image(display_img, caption="Noisy Image", use_container_width=True)
            if 'noise_type' in result:
                st.info(f"**Noise Type:** {result['noise_type']}")
        
        with col2:
            st.subheader("2. Noise Prediction")
            if 'noise_analysis' in result:
                noise_analysis = result['noise_analysis']
                detected = noise_analysis.get('detected_type', 'unknown')
                st.success(f"**Detected:** {detected}")
                
                st.write("**Probabilities:**")
                for noise_type in ['gaussian', 'salt_pepper', 'speckle', 'rayleigh']:
                    prob = noise_analysis.get(noise_type, 0)
                    st.progress(prob, text=f"{noise_type}: {prob:.2%}")
            else:
                st.info("Process with model to see noise detection")
        
        with col3:
            st.subheader("3. Noise Removal")
            if 'denoised' in result:
                display_img = ensure_image_display(result['denoised'])
                if display_img is not None:
                    st.image(display_img, caption="Denoised Image", use_container_width=True)
            else:
                st.info("Denoised image will appear here")

with tab2:
    st.header("🔧 Preprocessing")
    
    if st.session_state.processed_images:
        image_idx = st.selectbox("Select Image", range(len(st.session_state.processed_images)), 
                                 key="preprocessing_select", format_func=lambda x: f"Image {x+1}")
        
        result = st.session_state.processed_images[image_idx]
        
        # Histogram Equalization
        st.subheader("1. Histogram Equalization")
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("**Original**")
            if 'original_image' in result:
                display_img = ensure_image_display(result['original_image'])
                if display_img is not None:
                    st.image(display_img, use_container_width=True)
        
        with col2:
            st.write("**Histogram Equalized**")
            if 'enhanced' in result:
                enhancer = ImageEnhancer()
                hist_eq = enhancer.apply_histogram_equalization(result['original_image'])
                display_img = ensure_image_display(hist_eq)
                if display_img is not None:
                    st.image(display_img, use_container_width=True)
        
        # Morphological Operations
        st.subheader("2. Morphological Operations")
        if 'enhanced' in result:
            enhancer = ImageEnhancer()
            morph_ops = enhancer.apply_morphological_operations(result['enhanced'])
            
            cols = st.columns(4)
            op_names = ['eroded', 'dilated', 'opened', 'closed']
            descriptions = {
                'eroded': 'Erosion',
                'dilated': 'Dilation',
                'opened': 'Opening',
                'closed': 'Closing'
            }
            
            for i, (op_name, op_img) in enumerate(morph_ops.items()):
                with cols[i]:
                    display_img = ensure_image_display(op_img)
                    if display_img is not None:
                        st.image(display_img, caption=descriptions.get(op_name, op_name), use_container_width=True)
        
        # Other Enhancements
        st.subheader("3. Other Enhancements")
        if 'enhanced' in result:
            enhancer = ImageEnhancer()
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.write("**CLAHE**")
                # Use denoised image as base for CLAHE (not the already enhanced image)
                if 'denoised' in result:
                    clahe_img = enhancer.apply_clahe(result['denoised'])
                elif 'clahe_enhanced' in result:
                    clahe_img = result['clahe_enhanced']
                else:
                    clahe_img = enhancer.apply_clahe(result.get('original_image', result['enhanced']))
                display_img = ensure_image_display(clahe_img)
                if display_img is not None:
                    st.image(display_img, use_container_width=True)
            
            with col2:
                st.write("**Bilateral Filter**")
                # Use CLAHE image as base for bilateral filter (not the already enhanced image)
                if 'clahe_enhanced' in result:
                    bilateral_img = enhancer.apply_bilateral_filter(result['clahe_enhanced'], d=5, sigma_color=50, sigma_space=50)
                elif 'denoised' in result:
                    clahe_base = enhancer.apply_clahe(result['denoised'])
                    bilateral_img = enhancer.apply_bilateral_filter(clahe_base, d=5, sigma_color=50, sigma_space=50)
                else:
                    bilateral_img = enhancer.apply_bilateral_filter(result['enhanced'], d=5, sigma_color=50, sigma_space=50)
                display_img = ensure_image_display(bilateral_img)
                if display_img is not None:
                    st.image(display_img, use_container_width=True)

with tab3:
    st.header("📐 Feature Extraction")
    
    if st.session_state.processed_images:
        image_idx = st.selectbox("Select Image", range(len(st.session_state.processed_images)), 
                                 key="features_select", format_func=lambda x: f"Image {x+1}")
        
        result = st.session_state.processed_images[image_idx]
        
        sub_tab1, sub_tab2, sub_tab3 = st.tabs(["Shape", "Texture", "Color"])
        
        with sub_tab1:
            st.subheader("Shape Features")
            
            if 'enhanced' in result:
                shape_extractor = ShapeFeatureExtractor()
                boundary_extractor = BoundaryFeatureExtractor()
                
                # Extract shape features
                shape_features = shape_extractor.extract_all_features(result['enhanced'])
                
                # Display metrics
                col1, col2 = st.columns(2)
                
                with col1:
                    display_img = ensure_image_display(result['enhanced'])
                    if display_img is not None:
                        st.image(display_img, caption="Enhanced Image", use_container_width=True)
                
                with col2:
                    st.write("**Shape Metrics:**")
                    metrics = ['area', 'perimeter', 'aspect_ratio', 'extent', 'solidity', 
                              'equivalent_diameter', 'eccentricity', 'roundness']
                    for metric in metrics:
                        if metric in shape_features:
                            st.metric(metric.replace('_', ' ').title(), f"{shape_features[metric]:.4f}")
                
                # Boundary Detection
                st.subheader("Boundary Detection")
                boundary_img = shape_extractor.detect_boundary(result['enhanced'])
                display_img = ensure_image_display(boundary_img)
                if display_img is not None:
                    st.image(display_img, caption="Boundary Image", use_container_width=True)
                
                # Harris Edge Detection
                st.subheader("Harris Edge Detection")
                harris_img = shape_extractor.detect_harris_edges(result['enhanced'])
                display_img = ensure_image_display(harris_img)
                if display_img is not None:
                    st.image(display_img, caption="Harris Response", use_container_width=True)
        
        with sub_tab2:
            st.subheader("Texture Features")
            
            if 'enhanced' in result:
                texture_extractor = TextureFeatureExtractor()
                texture_features = texture_extractor.extract_all_features(result['enhanced'])
                
                col1, col2 = st.columns(2)
                
                with col1:
                    display_img = ensure_image_display(result['enhanced'])
                    if display_img is not None:
                        st.image(display_img, caption="Enhanced Image", use_container_width=True)
                
                with col2:
                    st.write("**Texture Metrics:**")
                    key_features = ['texture_mean', 'texture_std', 'texture_entropy', 
                                   'lbp_uniformity', 'lbp_entropy']
                    for feat in key_features:
                        if feat in texture_features:
                            st.metric(feat.replace('_', ' ').title(), f"{texture_features[feat]:.4f}")
        
        with sub_tab3:
            st.subheader("Color Features")
            
            if 'enhanced' in result:
                color_extractor = ColorFeatureExtractor()
                color_features = color_extractor.extract_all_features(result['enhanced'])
                
                col1, col2 = st.columns(2)
                
                with col1:
                    display_img = ensure_image_display(result['enhanced'])
                    if display_img is not None:
                        st.image(display_img, caption="Enhanced Image", use_container_width=True)
                
                with col2:
                    st.write("**Color Metrics:**")
                    rgb_features = ['R_moment_mean', 'G_moment_mean', 'B_moment_mean']
                    for feat in rgb_features:
                        if feat in color_features:
                            st.metric(feat.replace('_moment_mean', ''), f"{color_features[feat]:.2f}")

with tab4:
    st.header("🔄 Image Reconstruction")
    
    if st.session_state.processed_images:
        image_idx = st.selectbox("Select Image", range(len(st.session_state.processed_images)), 
                                 key="reconstruction_select", format_func=lambda x: f"Image {x+1}")
        
        result = st.session_state.processed_images[image_idx]
        
        if 'reconstructions' in result:
            st.subheader("Reconstructed Images")
            
            reconstructions = result['reconstructions']
            recon_names = list(reconstructions.keys())
            
            # Display reconstructions in grid
            n_cols = 3
            for i in range(0, len(recon_names), n_cols):
                cols = st.columns(n_cols)
                for j, recon_name in enumerate(recon_names[i:i+n_cols]):
                    with cols[j]:
                        display_img = ensure_image_display(reconstructions[recon_name])
                        if display_img is not None:
                            st.image(display_img, 
                                    caption=recon_name.replace('_', ' ').title(), 
                                    use_container_width=True)
            
            # Feature vectors and final prediction
            st.subheader("Feature Vectors & Final Prediction")
            
            if 'features_by_reconstruction' in result:
                st.write("**Features extracted from each reconstruction:**")
                for recon_name, features in result['features_by_reconstruction'].items():
                    with st.expander(f"{recon_name.replace('_', ' ').title()} Features"):
                        st.json({k: str(v)[:100] if isinstance(v, (list, np.ndarray)) else v 
                                for k, v in features.items()})
            
            if 'prediction' in result:
                st.success(f"**Final Prediction:** {result['prediction']}")
                if 'probabilities' in result:
                    st.write("**Prediction Probabilities:**")
                    for i, (class_name, prob) in enumerate(zip(result['class_names'], result['probabilities'])):
                        st.progress(prob, text=f"{class_name}: {prob:.2%}")
        else:
            st.info("Reconstructions will be shown here after processing")

if __name__ == '__main__':
    pass
