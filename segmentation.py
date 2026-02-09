from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from skimage.segmentation import slic
from skimage.measure import regionprops
import numpy as np
import time

class SegmentationModel:
    def __init__(self, C=1.0, kernel='rbf'):
        self.model = make_pipeline(StandardScaler(), SVC(C=C, kernel=kernel, cache_size=1000))
        self.training_time = 0
        self.inference_time = 0

    def train(self, X_train, y_train):
        start = time.time()
        print(f"Training SVM with {len(X_train)} samples...")
        self.model.fit(X_train, y_train)
        end = time.time()
        self.training_time = end - start
        print(f"Training done in {self.training_time:.2f}s")

    def predict(self, X):
        start = time.time()
        preds = self.model.predict(X)
        end = time.time()
        self.inference_time += (end - start)
        return preds

class PixelRGBSVM(SegmentationModel):
    def segment_image(self, image):
        """Segments a single image using RGB features."""
        h, w, _ = image.shape
        pixels = image.reshape(-1, 3)
        preds = self.predict(pixels)
        return preds.reshape(h, w)

class PixelRGBXYSVM(SegmentationModel):
    def segment_image(self, image):
        """Segments a single image using RGB+XY features."""
        h, w, _ = image.shape
        
        # Generate coordinates
        yy, xx = np.mgrid[0:h, 0:w]
        xx = xx.astype(float) / w
        yy = yy.astype(float) / h
        coords = np.stack((xx, yy), axis=2).reshape(-1, 2)
        
        pixels = image.reshape(-1, 3)
        features = np.hstack((pixels, coords))
        
        preds = self.predict(features)
        return preds.reshape(h, w)

class RegionSVM(SegmentationModel):
    def segment_image(self, image, n_segments=100):
        """Segments a single image using Region-based SVM."""
        # 1. SLIC
        segments = slic(image, n_segments=n_segments, compactness=10, sigma=1, start_label=1)
        
        # 2. Extract features
        n_regions = segments.max()
        features = []
        region_indices = []
        
        for region_idx in range(1, n_regions + 1):
            mask_region = (segments == region_idx)
            if not np.any(mask_region):
                features.append([0, 0, 0]) # Placeholder
                region_indices.append(region_idx)
                continue
                
            mean_color = image[mask_region].mean(axis=0)
            features.append(mean_color)
            region_indices.append(region_idx)
            
        if not features:
            return np.zeros(image.shape[:2], dtype=np.uint8)
            
        features = np.array(features)
        
        # 3. Predict region labels
        preds = self.predict(features)
        
        # 4. Map back to image
        segmentation = np.zeros(image.shape[:2], dtype=np.uint8)
        
        for region_idx, pred in zip(region_indices, preds):
            segmentation[segments == region_idx] = pred
            
        return segmentation
