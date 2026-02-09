import cv2
import numpy as np
import os
import glob
from skimage.segmentation import slic
from skimage.measure import regionprops

class Dataset:
    def __init__(self, image_dir='images', mask_dir='masks', target_size=(320, 240)):
        """
        Args:
            image_dir: Path to images
            mask_dir: Path to ground truth masks
            target_size: (width, height) to resize images for faster processing
        """
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.target_size = target_size
        self.data = [] # List of (image, mask, filename) tuples

    def load_data(self):
        """Loads images and corresponding masks."""
        mask_paths = glob.glob(os.path.join(self.mask_dir, '*.png'))
        if not mask_paths:
            print("No masks found! Please annotate images first.")
            return

        for mask_path in mask_paths:
            basename = os.path.basename(mask_path)
            # Support multiple image extensions
            img_filename = None
            for ext in ['.jpg', '.jpeg', '.png', '.bmp']:
                temp_name = os.path.splitext(basename)[0] + ext
                temp_path = os.path.join(self.image_dir, temp_name)
                if os.path.exists(temp_path):
                    img_filename = temp_name
                    img_path = temp_path
                    break
            
            if img_path is None:
                continue

            img = cv2.imread(img_path)
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

            if img is None or mask is None:
                continue

            # Resize to reduce computation time
            if self.target_size:
                img = cv2.resize(img, self.target_size)
                mask = cv2.resize(mask, self.target_size, interpolation=cv2.INTER_NEAREST)

            # Binarize mask (0 vs 255) -> 0 vs 1
            _, mask = cv2.threshold(mask, 127, 1, cv2.THRESH_BINARY)
            
            self.data.append((img, mask, basename))
        
        print(f"Loaded {len(self.data)} image-mask pairs.")
        return self.data

    def get_pixel_features_rgb(self, train_split=0.8):
        """
        Extracts RGB pixel features and labels.
        Returns flattened X (N, 3) and y (N,) for all training images.
        """
        X_train, y_train = [], []
        X_test, y_test = [], []
        
        split_idx = int(len(self.data) * train_split)
        
        for i, (img, mask, _) in enumerate(self.data):
            # Flatten image and mask
            pixels = img.reshape(-1, 3)
            labels = mask.reshape(-1)
            
            # Subsample if too large? 
            # For 320x240 = 76,800 pixels per image. 15 images = ~1.1M points.
            # SVM might be slow with >100k points. Let's subsample for training.
            if i < split_idx:
                # Training: Subsample to avoid memory/speed issues
                # Take 10% of pixels per image or max 1000
                n_pixels = len(labels)
                idx = np.random.choice(n_pixels, size=min(n_pixels, 1000), replace=False)
                X_train.append(pixels[idx])
                y_train.append(labels[idx])
            else:
                # Testing: We usually want full evaluation, but for 'pixel classification' 
                # we can also just list the images for full inference later.
                # Here we return full vectors for testing to check pixel accuracy.
                X_test.append(pixels)
                y_test.append(labels)
                
        if X_train:
            X_train = np.vstack(X_train)
            y_train = np.hstack(y_train)
            
        return X_train, y_train, self.data[split_idx:]

    def get_pixel_features_rgbxy(self, train_split=0.8):
        """
        Extracts RGB + XY features.
        X: (r, g, b, x, y) where x,y are normalized coordinates [0,1].
        """
        X_train, y_train = [], []
        split_idx = int(len(self.data) * train_split)

        for i, (img, mask, _) in enumerate(self.data):
            h, w, _ = img.shape
            
            # Create grid of coordinates
            yy, xx = np.mgrid[0:h, 0:w]
            
            # Normalize coordinates
            xx = xx.astype(float) / w
            yy = yy.astype(float) / h
            
            # Flatten
            coords = np.stack((xx, yy), axis=2).reshape(-1, 2)
            pixels = img.reshape(-1, 3)
            features = np.hstack((pixels, coords)) # (N, 5)
            labels = mask.reshape(-1)

            if i < split_idx:
                n_pixels = len(labels)
                idx = np.random.choice(n_pixels, size=min(n_pixels, 1000), replace=False)
                X_train.append(features[idx])
                y_train.append(labels[idx])
        
        if X_train:
            X_train = np.vstack(X_train)
            y_train = np.hstack(y_train)

        return X_train, y_train, self.data[split_idx:]

    def get_superpixel_features(self, train_split=0.8, n_segments=100):
        """
        Extracts features for region-based classification.
        Features: Mean RGB of superpixel.
        Label: Majority label of pixels in superpixel.
        """
        X_train, y_train = [], []
        test_data_regions = [] # List of (features, labels, regions_map, mask)
        
        split_idx = int(len(self.data) * train_split)

        for i, (img, mask, _) in enumerate(self.data):
            # 1. Generate Superpixels
            segments = slic(img, n_segments=n_segments, compactness=10, sigma=1, start_label=1)
            
            # 2. Extract features per segment
            props = regionprops(segments, intensity_image=img) # intensity_image needed? No, RGB handled manually usually or via specialized libs
            
            # Manual mean extraction for RGB
            n_regions = segments.max()
            features = []
            labels = []
            
            for region_idx in range(1, n_regions + 1):
                mask_region = (segments == region_idx)
                
                # Mean Color
                mean_color = img[mask_region].mean(axis=0)
                
                # Ground Truth Label (Majority Vote)
                region_labels = mask[mask_region]
                if len(region_labels) == 0: continue
                
                # If >50% is floor, label as floor
                label = 1 if np.mean(region_labels) > 0.5 else 0
                
                features.append(mean_color)
                labels.append(label)
            
            if not features: continue
            
            features = np.array(features)
            labels = np.array(labels)
            
            if i < split_idx:
                X_train.append(features)
                y_train.append(labels)
            else:
                test_data_regions.append({
                    'image': img,
                    'mask': mask,
                    'segments': segments,
                    'features': features,
                    'labels': labels
                })

        if X_train:
            X_train = np.vstack(X_train)
            y_train = np.hstack(y_train)
            
        return X_train, y_train, test_data_regions
