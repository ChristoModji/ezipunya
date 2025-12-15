"""
Klasifikasi Kualitas Jeruk Nipis - Flask Web Application
Multi-Feature (GLCM 20 + Color HSV 90 + Shape 7 + Statistical 14) + PCA + KNN + GrabCut
"""

from flask import Flask, render_template, request, jsonify
import cv2
import numpy as np
import pickle
import os
from werkzeug.utils import secure_filename
from skimage.feature import graycomatrix, graycoprops
from scipy import stats
import base64
from datetime import datetime
import json

app = Flask(__name__)

# Configuration
UPLOAD_FOLDER = 'static/uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}
MODEL_PATH = 'models/knn_jeruknipis_final.pkl'

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Create necessary directories
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs('models', exist_ok=True)

# Global variables for model
model = None
scaler = None
pca = None
class_names = ["Segar", "Busuk", "Terinfeksi", "BusukTerinfeksi"]


def load_model_pipeline():
    """Load the trained model, scaler, and PCA"""
    global model, scaler, pca
    
    try:
        if os.path.exists(MODEL_PATH):
            with open(MODEL_PATH, 'rb') as f:
                data = pickle.load(f)
                
                if isinstance(data, dict):
                    scaler = data.get('scaler')
                    pca = data.get('pca')
                    model = data.get('model')
                    print(f"✓ Model loaded: {type(model).__name__}")
                    if pca:
                        print(f"✓ PCA loaded: {pca.n_components_} components")
                    return True
                else:
                    model = data
                    print("⚠ Old format model loaded (no scaler/PCA)")
                    return True
        else:
            print(f"⚠ Model file not found: {MODEL_PATH}")
            return False
    except Exception as e:
        print(f"✗ Error loading model: {str(e)}")
        return False


def allowed_file(filename):
    """Check if file extension is allowed"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def grabcut_segmentation(image):
    """Apply GrabCut segmentation"""
    try:
        if image is None or image.size == 0:
            return None
        
        height, width = image.shape[:2]
        
        if height < 50 or width < 50:
            return image
        
        mask = np.zeros(image.shape[:2], np.uint8)
        bgd_model = np.zeros((1, 65), np.float64)
        fgd_model = np.zeros((1, 65), np.float64)
        
        margin = 10
        rect = (margin, margin, width - 2*margin, height - 2*margin)
        
        cv2.grabCut(image, mask, rect, bgd_model, fgd_model, 5, cv2.GC_INIT_WITH_RECT)
        
        mask2 = np.where((mask == 2) | (mask == 0), 0, 1).astype('uint8')
        result = image * mask2[:, :, np.newaxis]
        
        return result
    except Exception as e:
        print(f"GrabCut error: {str(e)}")
        return image


def extract_glcm_features(gray_image, distances=[1], angles=[0, np.pi/4, np.pi/2, 3*np.pi/4]):
    """Extract GLCM texture features (20 features)"""
    try:
        gray_image = np.uint8(gray_image)
        
        glcm = graycomatrix(
            gray_image,
            distances=distances,
            angles=angles,
            levels=256,
            symmetric=True,
            normed=True
        )
        
        features = []
        properties = ['contrast', 'dissimilarity', 'homogeneity', 'energy', 'correlation']
        
        for prop in properties:
            prop_values = graycoprops(glcm, prop)
            features.extend(prop_values.flatten())
        
        return features[:20]
    except Exception as e:
        print(f"GLCM extraction error: {str(e)}")
        return [0] * 20


def extract_color_hsv_features(image, bins=30):
    """Extract HSV color histogram features (90 features)"""
    try:
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        
        features = []
        for i in range(3):
            channel = hsv[:, :, i]
            hist = cv2.calcHist([channel], [0], None, [bins], [0, 256])
            hist = hist.flatten() / (hist.sum() + 1e-7)
            features.extend(hist)
        
        return features[:90]
    except Exception as e:
        print(f"Color HSV extraction error: {str(e)}")
        return [0] * 90


def extract_shape_features(image):
    """Extract shape features (7 features)"""
    try:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        _, binary = cv2.threshold(gray, 10, 255, cv2.THRESH_BINARY)
        
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if len(contours) == 0:
            return [0] * 7
        
        largest_contour = max(contours, key=cv2.contourArea)
        
        area = cv2.contourArea(largest_contour)
        perimeter = cv2.arcLength(largest_contour, True)
        
        if perimeter == 0:
            circularity = 0
        else:
            circularity = (4 * np.pi * area) / (perimeter ** 2)
        
        x, y, w, h = cv2.boundingRect(largest_contour)
        aspect_ratio = float(w) / h if h != 0 else 0
        
        rect_area = w * h
        extent = float(area) / rect_area if rect_area != 0 else 0
        
        hull = cv2.convexHull(largest_contour)
        hull_area = cv2.contourArea(hull)
        solidity = float(area) / hull_area if hull_area != 0 else 0
        
        equiv_diameter = np.sqrt(4 * area / np.pi) if area > 0 else 0
        
        return [area, perimeter, circularity, aspect_ratio, extent, solidity, equiv_diameter]
    except Exception as e:
        print(f"Shape extraction error: {str(e)}")
        return [0] * 7


def extract_statistical_features(image):
    """Extract statistical features from grayscale and V channel (14 features)"""
    try:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        v_channel = hsv[:, :, 2]
        
        def get_stats(channel):
            mask = channel > 0
            if not np.any(mask):
                return [0] * 7
            
            values = channel[mask].flatten()
            
            mean = np.mean(values)
            std = np.std(values)
            var = np.var(values)
            skew = stats.skew(values)
            kurt = stats.kurtosis(values)
            min_val = np.min(values)
            max_val = np.max(values)
            
            return [mean, std, var, skew, kurt, min_val, max_val]
        
        gray_stats = get_stats(gray)
        v_stats = get_stats(v_channel)
        
        return gray_stats + v_stats
    except Exception as e:
        print(f"Statistical extraction error: {str(e)}")
        return [0] * 14


def extract_all_features(image):
    """Extract all 131 features from image"""
    try:
        start_time = datetime.now()
        
        # Segmentation
        segmented = grabcut_segmentation(image)
        if segmented is None:
            segmented = image
        
        # Resize for consistency
        resized = cv2.resize(segmented, (256, 256))
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        
        # Extract features
        glcm_features = extract_glcm_features(gray)
        color_features = extract_color_hsv_features(resized)
        shape_features = extract_shape_features(resized)
        stat_features = extract_statistical_features(resized)
        
        # Combine all features
        all_features = glcm_features + color_features + shape_features + stat_features
        
        extraction_time = (datetime.now() - start_time).total_seconds()
        
        feature_dict = {
            'GLCM': glcm_features,
            'Color_HSV': color_features,
            'Shape': shape_features,
            'Statistical': stat_features,
            'extraction_time': extraction_time
        }
        
        return np.array(all_features).reshape(1, -1), feature_dict
    except Exception as e:
        print(f"Feature extraction error: {str(e)}")
        return None, None


def predict_class(features):
    """Predict class using loaded model"""
    try:
        if model is None:
            return None, None, None
        
        # Apply scaler if available
        if scaler is not None:
            features = scaler.transform(features)
        
        # Apply PCA if available
        if pca is not None:
            features = pca.transform(features)
        
        # Predict
        prediction = model.predict(features)
        class_idx = int(prediction[0])
        
        # Get probabilities if available
        if hasattr(model, 'predict_proba'):
            proba = model.predict_proba(features)[0]
            confidence = float(proba[class_idx] * 100)
            probabilities = {class_names[i]: float(proba[i] * 100) for i in range(len(class_names))}
        else:
            # For models without predict_proba, use distance-based confidence
            if hasattr(model, 'kneighbors'):
                distances, _ = model.kneighbors(features)
                avg_distance = np.mean(distances)
                confidence = max(0, min(100, 100 - (avg_distance * 10)))
                probabilities = None
            else:
                confidence = None
                probabilities = None
        
        return class_idx, confidence, probabilities
    except Exception as e:
        print(f"Prediction error: {str(e)}")
        return None, None, None


def image_to_base64(image):
    """Convert image to base64 string"""
    try:
        _, buffer = cv2.imencode('.jpg', image)
        return base64.b64encode(buffer).decode('utf-8')
    except:
        return None


@app.route('/')
def index():
    """Render main page"""
    model_loaded = model is not None
    return render_template('index.html', model_loaded=model_loaded)


@app.route('/classify', methods=['POST'])
def classify():
    """Handle image classification"""
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file uploaded'}), 400
        
        file = request.files['file']
        
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        if not allowed_file(file.filename):
            return jsonify({'error': 'Invalid file type. Use PNG, JPG, or JPEG'}), 400
        
        # Save uploaded file
        filename = secure_filename(file.filename)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f"{timestamp}_{filename}"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        # Read image
        image = cv2.imread(filepath)
        
        if image is None:
            return jsonify({'error': 'Failed to read image'}), 400
        
        # Process image
        start_time = datetime.now()
        
        # Segmentation
        segmented = grabcut_segmentation(image)
        segmented_b64 = image_to_base64(segmented if segmented is not None else image)
        
        # Extract features
        features, feature_dict = extract_all_features(image)
        
        if features is None:
            return jsonify({'error': 'Feature extraction failed'}), 500
        
        # Predict
        class_idx, confidence, probabilities = predict_class(features)
        
        if class_idx is None:
            return jsonify({'error': 'Prediction failed'}), 500
        
        processing_time = (datetime.now() - start_time).total_seconds()
        
        # Prepare response
        result = {
            'success': True,
            'class': class_names[class_idx],
            'class_index': class_idx,
            'confidence': confidence,
            'probabilities': probabilities,
            'processing_time': processing_time,
            'original_image': f'/static/uploads/{filename}',
            'segmented_image': f'data:image/jpeg;base64,{segmented_b64}' if segmented_b64 else None,
            'features': {
                'glcm_count': len(feature_dict['GLCM']),
                'color_count': len(feature_dict['Color_HSV']),
                'shape_count': len(feature_dict['Shape']),
                'stat_count': len(feature_dict['Statistical']),
                'total_count': len(feature_dict['GLCM']) + len(feature_dict['Color_HSV']) + 
                              len(feature_dict['Shape']) + len(feature_dict['Statistical']),
                'extraction_time': feature_dict['extraction_time'],
                'glcm_sample': feature_dict['GLCM'][:5],
                'shape_features': {
                    'Area': feature_dict['Shape'][0],
                    'Perimeter': feature_dict['Shape'][1],
                    'Circularity': feature_dict['Shape'][2],
                    'AspectRatio': feature_dict['Shape'][3],
                    'Extent': feature_dict['Shape'][4],
                    'Solidity': feature_dict['Shape'][5],
                    'EquivDiameter': feature_dict['Shape'][6]
                }
            }
        }
        
        return jsonify(result)
    
    except Exception as e:
        print(f"Classification error: {str(e)}")
        return jsonify({'error': str(e)}), 500


@app.route('/model_status')
def model_status():
    """Check model status"""
    return jsonify({
        'loaded': model is not None,
        'has_scaler': scaler is not None,
        'has_pca': pca is not None,
        'pca_components': pca.n_components_ if pca else None,
        'classes': class_names
    })


if __name__ == '__main__':
    print("=" * 60)
    print("Klasifikasi Jeruk Nipis - Flask Web Application")
    print("=" * 60)
    
    # Load model
    if load_model_pipeline():
        print("✓ Model loaded successfully")
    else:
        print("⚠ Running without model - place model file in 'models/' folder")
    
    print("=" * 60)
    print("Starting Flask server...")
    print("Access the app at: http://127.0.0.1:5000")
    print("=" * 60)
    
    app.run(debug=True, host='0.0.0.0', port=5000)