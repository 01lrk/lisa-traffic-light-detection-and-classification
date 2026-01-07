"""
LISA Traffic Light Detection + Classification System
True detection: locates traffic lights in full images AND classifies them
TensorFlow 2.19+ with TFLite conversion and OV2640 color calibration
Uses SSD-style architecture optimized for edge devices
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import pandas as pd
import numpy as np
import cv2
import os
import random
from pathlib import Path
from sklearn.model_selection import train_test_split
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from datetime import datetime

# Configuration
# could test 352 x 288 for better accuracy
IMG_HEIGHT = 240
IMG_WIDTH = 320
GRID_SIZE = 16
CELL_HEIGHT = IMG_HEIGHT // GRID_SIZE
CELL_WIDTH = IMG_WIDTH // GRID_SIZE
NUM_ANCHORS = 3
BATCH_SIZE = 8
EPOCHS = 60
LEARNING_RATE = 0.0001 
IOU_THRESHOLD_EVAL = 0.5
IOU_THRESHOLD_NMS = 0.25   # aggresive NMS 
CONF_THRESHOLD = 0.65 # 0.75 reduced for testing
MAX_SAMPLES = 43016 # Total Lisa Traffic Light Dataset samples (43016 total based on dataset ninja)

# Dataset paths
DATASET_ROOT = "LISA Traffic Light Dataset"
ANNOTATIONS_ROOT = os.path.join(DATASET_ROOT, "Annotations", "Annotations")

# Global anchor boxes (will be computed dynamically)
ANCHORS = None

CONTINUE_FROM_CHECKPOINT = False  # Cambiar a True cuando quieras continuar
CHECKPOINT_PATH = 'best_detection_model.h5'
INITIAL_EPOCH = 5  # ← Ajustar a tu época actual si CONTINUE_FROM_CHECKPOINT es True

def apply_realistic_camera_augmentation(image, add_noise=True):
    """
    Apply realistic camera augmentation that covers various lighting/color conditions
    This helps the model be robust to color shifts from OV2640
    """
    # Ensure input is uint8
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    
    image = image.astype(np.float32) / 255.0
    
    # Random exposure adjustment (simulates under/over exposure)
    if random.random() < 0.6:
        gamma = random.uniform(0.6, 2.0)
        image = np.power(image, 1.0 / gamma)
    
    # Random white balance shift
    if random.random() < 0.7:
        r_shift = random.uniform(0.85, 1.15)
        g_shift = random.uniform(0.85, 1.15) 
        b_shift = random.uniform(0.85, 1.15)
        
        color_matrix = np.array([
            [r_shift, 0.00, 0.00],
            [0.00, g_shift, 0.00],
            [0.00, 0.00, b_shift]
        ], dtype=np.float32)  # ← Added dtype
        image = np.dot(image, color_matrix.T)
        image = np.clip(image, 0, 1)
    
    # HSV augmentation
    if random.random() < 0.5:
        # Convert to uint8 first for OpenCV
        image_uint8 = (image * 255).astype(np.uint8)
        hsv = cv2.cvtColor(image_uint8, cv2.COLOR_RGB2HSV).astype(np.float32) / 255.0
        
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * random.uniform(0.7, 1.3), 0, 1)
        hsv[:, :, 2] = np.clip(hsv[:, :, 2] * random.uniform(0.8, 1.2), 0, 1)
        
        if random.random() < 0.3:
            hue_shift = random.uniform(-0.05, 0.05)
            hsv[:, :, 0] = np.mod(hsv[:, :, 0] + hue_shift, 1.0)
        
        # Convert back
        hsv_uint8 = (hsv * 255).astype(np.uint8)
        image = cv2.cvtColor(hsv_uint8, cv2.COLOR_HSV2RGB).astype(np.float32) / 255.0
    
    # Add sensor noise
    if add_noise and random.random() < 0.5:
        noise_level = random.uniform(0.005, 0.02)
        noise = np.random.normal(0, noise_level, image.shape).astype(np.float32)
        image = np.clip(image + noise, 0, 1)
    
    # Random blur
    if random.random() < 0.3:
        k = random.choice([3, 5])
        image_uint8 = (image * 255).astype(np.uint8)
        image_uint8 = cv2.GaussianBlur(image_uint8, (k, k), 0)
        image = image_uint8.astype(np.float32) / 255.0
    
    return (image * 255).astype(np.uint8)

class DetectionPreview(keras.callbacks.Callback):
    def __init__(self, val_data, loader, num_samples=3):
        super().__init__()
        self.val_data = val_data
        self.loader = loader
        self.num_samples = num_samples

    def on_epoch_end(self, epoch, logs=None):
        sample_data = random.sample(self.val_data, min(self.num_samples, len(self.val_data)))
        results = []
        for item in sample_data:
            img = self.loader.preprocess_image(item['img_path'], item['apply_calibration'])
            if img is None:
                continue
            preds = self.model.predict(np.expand_dims(img/255.0, axis=0), verbose=0)[0]
            boxes = decode_predictions(preds)
            boxes = non_max_suppression(boxes)

            results.append({
                'filename': item['filename'],
                'ground_truth_count': len(item['boxes']),
                'predicted_count': len(boxes),
                'detections': {self.loader.class_names[b[5]]: 1 for b in boxes},
                'boxes': boxes,
                'image': img,
                'gt_boxes': item['boxes'],
                'orig_w': item['orig_w'], 
                'orig_h': item['orig_h']   
            })

        visualize_detections(results, num_display=self.num_samples)
        print(f"Epoch {epoch+1}: detection preview saved")

class MAPCallback(keras.callbacks.Callback):
    def __init__(self, val_data, loader, class_names, iou_threshold=IOU_THRESHOLD_EVAL , num_samples=200):
        super().__init__()
        self.val_data = val_data
        self.loader = loader
        self.class_names = class_names
        self.iou_threshold = iou_threshold
        self.num_samples = num_samples

    def on_epoch_end(self, epoch, logs=None):
        sample_data = random.sample(self.val_data, min(self.num_samples, len(self.val_data)))
        
        results = []
        for item in sample_data:
            img = self.loader.preprocess_image(item['img_path'], item['apply_calibration'])
            if img is None:
                continue
            preds = self.model.predict(np.expand_dims(img/255.0, axis=0), verbose=0)[0]
            boxes = decode_predictions(preds)
            boxes = non_max_suppression(boxes)
            results.append({
                'filename': item['filename'],
                'boxes': boxes,
                'ground_truth_count': len(item['boxes']), 
                'predicted_count': len(boxes),              
                'gt_boxes': item['boxes'],
                'orig_w': item['orig_w'],
                'orig_h': item['orig_h']
            })
        
        aps, map_score = evaluate_map(results, self.class_names, iou_threshold=self.iou_threshold)
        
        logs = logs or {}
        logs['val_mAP'] = map_score
        print(f"\nEpoch {epoch+1}: val_mAP={map_score:.3f}")

class LISADetectionDataLoader:
    """Load LISA dataset for detection + classification"""
    
    def __init__(self, dataset_root, annotations_root):
        self.dataset_root = dataset_root
        self.annotations_root = annotations_root
        self.class_names = ['go', 'goLeft', 'stop', 'stopLeft', 'warning', 'warningLeft']

        self.class_mapping = {
            # Go variants
            'go': 'go',
            'goLeft': 'goLeft',
            'go_forward': 'go',  # go_forward → go
            'go_traffic_light': 'go',
            'goLeft_traffic_light': 'goLeft',
            'go_forward_traffic_light': 'go',
            
            # Stop variants
            'stop': 'stop',
            'stopLeft': 'stopLeft',
            'stop_traffic_light': 'stop',
            'stopLeft_traffic_light': 'stopLeft',
            
            # Warning variants
            'warning': 'warning',
            'warningLeft': 'warningLeft',
            'warning_traffic_light': 'warning',
            'warningLeft_traffic_light': 'warningLeft',
        }

        self.class_to_idx = {name: idx for idx, name in enumerate(self.class_names)}
        self.num_classes = len(self.class_names)
        self.anchors = None  # Will be computed dynamically
        
    def normalize_class_name(self, raw_class):
        """
        Normaliza nombre de clase y mapea a clase base
        """
        # Limpiar espacios y guiones
        clean = str(raw_class).strip().lower().replace(' ', '').replace('-', '')
        
        # Buscar en mapeo
        for original, mapped in self.class_mapping.items():
            if clean == original.lower().replace('_', ''):
                return mapped
        
        # Si no se encuentra, intentar match parcial
        if 'goleft' in clean or 'leftgo' in clean:
            return 'goLeft'
        elif 'go' in clean or 'green' in clean:
            return 'go'
        elif 'stopleft' in clean or 'leftstop' in clean:
            return 'stopLeft'
        elif 'stop' in clean or 'red' in clean:
            return 'stop'
        elif 'warningleft' in clean or 'leftwarning' in clean:
            return 'warningLeft'
        elif 'warning' in clean or 'yellow' in clean:
            return 'warning'
        
        # Si no se pudo mapear, retornar None (será filtrado)
        return None
        
    def parse_annotations(self, csv_path):
        """Parse annotation CSV file"""
        df = pd.read_csv(csv_path, delimiter=';')
        
        grouped = {}
        for _, row in df.iterrows():
            filename = row['Filename']
            
            # Fix filename path
            if '/' in filename:
                filename = filename.split('/')[-1]
            if '\\' in filename:
                filename = filename.split('\\')[-1]
            
            if filename not in grouped:
                grouped[filename] = []
            
            # Normalize class/annotation tag
            raw_tag = str(row['Annotation tag']).strip()

            matched_label = None
            for cname in self.class_names:
                if raw_tag.lower().replace(' ', '').replace('-', '') == cname.lower().replace(' ', '').replace('-', ''):
                    matched_label = cname
                    break

            if matched_label is None:
                matched_label = self.normalize_class_name(matched_label)
            if matched_label is None or matched_label not in self.class_to_idx:
                continue  # Skip unknown classes
            annotation = {
                'x1': int(row['Upper left corner X']),
                'y1': int(row['Upper left corner Y']),
                'x2': int(row['Lower right corner X']),
                'y2': int(row['Lower right corner Y']),
                'class': matched_label
            }
            grouped[filename].append(annotation)
        
        return grouped
    
    def compute_optimal_anchors_fixed(self, all_data, num_anchors=3):
        """Compute 3 anchors instead of 4"""
        box_sizes = []
        for item in all_data:
            img_path = os.path.join(item['img_dir'], item['filename'])
            if not os.path.exists(img_path):
                continue
            
            img = cv2.imread(img_path)
            if img is None:
                continue
            orig_h, orig_w = img.shape[:2]
            
            for box in item['boxes']:
                w = (box['x2'] - box['x1']) / orig_w
                h = (box['y2'] - box['y1']) / orig_h
                box_sizes.append([w, h])
        
        box_sizes = np.array(box_sizes)
        print(f"Collected {len(box_sizes)} boxes for anchor computation")
        
        from sklearn.cluster import KMeans
        kmeans = KMeans(n_clusters=num_anchors, random_state=42, n_init=10)
        kmeans.fit(box_sizes)
        
        anchors = kmeans.cluster_centers_
        areas = anchors[:, 0] * anchors[:, 1]
        sorted_indices = np.argsort(areas)
        self.anchors = anchors[sorted_indices]
        
        print(f"\nOptimal {num_anchors} anchors:")
        for i, anchor in enumerate(self.anchors):
            print(f"  Anchor {i}: [{anchor[0]:.4f}, {anchor[1]:.4f}]") 

    def compute_optimal_anchors(self, all_data):
        """Compute optimal anchor boxes using K-means clustering"""
        print("\n[Computing optimal anchors using K-means...]")
        
        # Collect all box sizes (normalized to image fractions)
        box_sizes = []
        for item in all_data:
            # Get original image dimensions
            img_path = os.path.join(item['img_dir'], item['filename'])
            if not os.path.exists(img_path):
                continue
            
            img = cv2.imread(img_path)
            if img is None:
                continue
            orig_h, orig_w = img.shape[:2]
            
            for box in item['boxes']:
                # Skip unknown classes
                if box['class'] not in self.class_to_idx:
                    continue
                
                # Normalize to [0,1] image fractions
                w = (box['x2'] - box['x1']) / orig_w
                h = (box['y2'] - box['y1']) / orig_h
                box_sizes.append([w, h])
        
        box_sizes = np.array(box_sizes)
        print(f"Collected {len(box_sizes)} bounding boxes for anchor computation")
        
        if len(box_sizes) == 0:
            print("WARNING: No valid boxes found! Using default anchors.")
            self.anchors = np.array([
                [0.05, 0.05],
                [0.08, 0.08],
                [0.12, 0.12],
                [0.15, 0.15]
            ])
            return
        
        # Print statistics
        print(f"Box size statistics (image fractions):")
        print(f"  Width  - min: {box_sizes[:, 0].min():.4f}, max: {box_sizes[:, 0].max():.4f}, mean: {box_sizes[:, 0].mean():.4f}")
        print(f"  Height - min: {box_sizes[:, 1].min():.4f}, max: {box_sizes[:, 1].max():.4f}, mean: {box_sizes[:, 1].mean():.4f}")
        
        # K-means clustering
        from sklearn.cluster import KMeans
        kmeans = KMeans(n_clusters=NUM_ANCHORS, random_state=42, n_init=10)
        kmeans.fit(box_sizes)
        
        # Sort anchors by area (small to large)
        anchors = kmeans.cluster_centers_
        areas = anchors[:, 0] * anchors[:, 1]
        sorted_indices = np.argsort(areas)
        self.anchors = anchors[sorted_indices]
        
        print(f"\nOptimal anchors (image fractions [width, height]):")
        for i, anchor in enumerate(self.anchors):
            area = anchor[0] * anchor[1]
            print(f"  Anchor {i}: [{anchor[0]:.4f}, {anchor[1]:.4f}] - area: {area:.6f}")
        
        # Also print in pixel dimensions for reference
        print(f"\nOptimal anchors (pixel dimensions @ {IMG_WIDTH}x{IMG_HEIGHT}):")
        for i, anchor in enumerate(self.anchors):
            w_px = anchor[0] * IMG_WIDTH
            h_px = anchor[1] * IMG_HEIGHT
            print(f"  Anchor {i}: [{w_px:.1f}px, {h_px:.1f}px]")
    
    def load_dataset(self):
        """
        Load dataset with PROPER sequence-aware splitting
        Key principle: entire video clips stay together in one split
        """
        all_data = []
        
        # Track which clip each sample belongs to
        clip_to_samples = {}
        
        # === DAY TRAINING CLIPS ===
        day_train_path = os.path.join(self.annotations_root, "dayTrain")
        if os.path.exists(day_train_path):
            for clip in os.listdir(day_train_path):
                clip_path = os.path.join(day_train_path, clip)
                if os.path.isdir(clip_path):
                    box_csv = os.path.join(clip_path, "frameAnnotationsBox.csv")
                    if os.path.exists(box_csv):
                        annotations = self.parse_annotations(box_csv)
                        img_dir = os.path.join(self.dataset_root, "dayTrain", "dayTrain", clip, "frames")
                        
                        clip_id = f"dayTrain/{clip}"
                        clip_to_samples[clip_id] = []
                        
                        for filename, boxes in annotations.items():
                            sample = {
                                'filename': filename,
                                'img_dir': img_dir,
                                'boxes': boxes,
                                'clip_id': clip_id  # Track source clip
                            }
                            all_data.append(sample)
                            clip_to_samples[clip_id].append(sample)
        
        # === NIGHT TRAINING CLIPS ===
        night_train_path = os.path.join(self.annotations_root, "nightTrain")
        if os.path.exists(night_train_path):
            for clip in os.listdir(night_train_path):
                clip_path = os.path.join(night_train_path, clip)
                if os.path.isdir(clip_path):
                    box_csv = os.path.join(clip_path, "frameAnnotationsBOX.csv")
                    if os.path.exists(box_csv):
                        annotations = self.parse_annotations(box_csv)
                        img_dir = os.path.join(self.dataset_root, "nightTrain", "nightTrain", clip, "frames")
                        
                        clip_id = f"nightTrain/{clip}"
                        clip_to_samples[clip_id] = []
                        
                        for filename, boxes in annotations.items():
                            sample = {
                                'filename': filename,
                                'img_dir': img_dir,
                                'boxes': boxes,
                                'clip_id': clip_id
                            }
                            all_data.append(sample)
                            clip_to_samples[clip_id].append(sample)
        
        # === TEST SEQUENCES (HELD OUT) ===
        test_clips = {}
        for seq in ['daySequence1', 'daySequence2', 'nightSequence1', 'nightSequence2',
                    'sample-dayClip6', 'sample-nightClip1']:
            seq_path = os.path.join(self.annotations_root, seq)
            if os.path.exists(seq_path):
                box_csv = os.path.join(seq_path, "frameAnnotationsBOX.csv")
                if os.path.exists(box_csv):
                    annotations = self.parse_annotations(box_csv)
                    img_dir = os.path.join(self.dataset_root, seq, seq, "frames")
                    
                    clip_id = f"test/{seq}"
                    test_clips[clip_id] = []
                    
                    for filename, boxes in annotations.items():
                        sample = {
                            'filename': filename,
                            'img_dir': img_dir,
                            'boxes': boxes,
                            'clip_id': clip_id,
                            'split': 'test'  # Mark as test
                        }
                        test_clips[clip_id].append(sample)
        
        # === COMPUTE ANCHORS FROM TRAINING DATA ONLY ===
        print(f"\n[Computing anchors from {len(all_data)} training samples...]")
        self.compute_optimal_anchors_fixed(all_data)
        global ANCHORS
        ANCHORS = self.anchors
        
        # === SPLIT TRAINING CLIPS INTO TRAIN/VAL ===
        # Key: split by CLIP, not by individual frames
        clip_ids = list(clip_to_samples.keys())
        
        # Shuffle clips (not frames!)
        random.seed(42)
        random.shuffle(clip_ids)
        
        # 85% train, 15% val (by number of clips)
        split_idx = int(0.85 * len(clip_ids))
        train_clip_ids = clip_ids[:split_idx]
        val_clip_ids = clip_ids[split_idx:]
        
        # Gather samples by clip assignment
        train_samples = []
        for clip_id in train_clip_ids:
            train_samples.extend(clip_to_samples[clip_id])
        
        val_samples = []
        for clip_id in val_clip_ids:
            val_samples.extend(clip_to_samples[clip_id])
        
        # Test samples
        test_samples = []
        for clip_id, samples in test_clips.items():
            test_samples.extend(samples)
        
        print(f"\n{'='*80}")
        print("SEQUENCE-AWARE DATASET SPLIT")
        print(f"{'='*80}")
        print(f"Train clips: {len(train_clip_ids)} → {len(train_samples)} frames")
        print(f"Val clips:   {len(val_clip_ids)} → {len(val_samples)} frames")
        print(f"Test clips:  {len(test_clips)} → {len(test_samples)} frames")
        print(f"\nTrain clips: {', '.join(train_clip_ids[:5])}...")
        print(f"Val clips:   {', '.join(val_clip_ids[:3])}...")
        print(f"Test clips:  {', '.join(test_clips.keys())}")
        print(f"{'='*80}\n")
        
        return train_samples, val_samples, test_samples

    def encode_ground_truth(self, boxes, img_width, img_height):
        """YOLO-style anchor-based encoding with SIZE FILTERING"""
        target = np.zeros((GRID_SIZE, GRID_SIZE, NUM_ANCHORS, 5 + self.num_classes))
        
        MIN_BOX_SIZE_PX = 3  # Ignore boxes smaller than 3x3 pixels
        
        for box in boxes:
            if box['class'] not in self.class_to_idx:
                continue
            
            # FILTER: Skip impossibly small boxes (likely annotation errors)
            box_w_px = box['x2'] - box['x1']
            box_h_px = box['y2'] - box['y1']
            
            if box_w_px < MIN_BOX_SIZE_PX or box_h_px < MIN_BOX_SIZE_PX:
                continue  # Skip this box
            
            # Normalize to [0,1] relative to full image
            x_center = ((box['x1'] + box['x2']) / 2) / img_width
            y_center = ((box['y1'] + box['y2']) / 2) / img_height
            box_w = (box['x2'] - box['x1']) / img_width
            box_h = (box['y2'] - box['y1']) / img_height
            
            # Find grid cell
            grid_x = int(x_center * GRID_SIZE)
            grid_y = int(y_center * GRID_SIZE)
            grid_x = min(grid_x, GRID_SIZE - 1)
            grid_y = min(grid_y, GRID_SIZE - 1)
            
            # Find best anchor by IoU
            best_anchor = 0
            best_iou = 0
            for anchor_idx, anchor in enumerate(self.anchors):
                anchor_w = anchor[0]
                anchor_h = anchor[1]
                
                intersection = min(box_w, anchor_w) * min(box_h, anchor_h)
                union = box_w * box_h + anchor_w * anchor_h - intersection
                iou = intersection / union if union > 0 else 0
                
                if iou > best_iou:
                    best_iou = iou
                    best_anchor = anchor_idx
            
            # Cell-relative position [0,1]
            cell_x = x_center * GRID_SIZE - grid_x
            cell_y = y_center * GRID_SIZE - grid_y
            
            # Encode box size relative to anchor
            anchor_w = self.anchors[best_anchor][0]
            anchor_h = self.anchors[best_anchor][1]
            
            # YOLO-style: log of ratio
            tw = np.log(box_w / (anchor_w + 1e-16))
            th = np.log(box_h / (anchor_h + 1e-16))
            
            # Store in target
            class_idx = self.class_to_idx[box['class']]
            target[grid_y, grid_x, best_anchor, 0] = 1.0  # objectness
            target[grid_y, grid_x, best_anchor, 1] = cell_x
            target[grid_y, grid_x, best_anchor, 2] = cell_y
            target[grid_y, grid_x, best_anchor, 3] = tw
            target[grid_y, grid_x, best_anchor, 4] = th
            target[grid_y, grid_x, best_anchor, 5 + class_idx] = 1.0
        
        return target
    
    def preprocess_image(self, img_path, apply_calibration=False):
        """Load and preprocess full image"""
        img = cv2.imread(img_path)
        
        if img is None:
            return None

        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (IMG_WIDTH, IMG_HEIGHT))

        if apply_calibration:
            # img = apply_ov2640_color_calibration(img, add_noise=True)
            img = apply_realistic_camera_augmentation(img)

            # Random brightness jitter
            if random.random() < 0.5:
                factor = 1.0 + np.random.uniform(-0.2, 0.2)
                img = np.clip(img.astype(np.float32) * factor, 0, 255).astype(np.uint8)

            # Random HSV/value jitter
            if random.random() < 0.5:
                hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV).astype(np.float32)
                hsv[:, :, 2] = np.clip(hsv[:, :, 2] * (1.0 + np.random.uniform(-0.15, 0.15)), 0, 255)
                hsv[:, :, 1] = np.clip(hsv[:, :, 1] * (1.0 + np.random.uniform(-0.1, 0.1)), 0, 255)
                img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)

            # Small Gaussian blur sometimes
            if random.random() < 0.3:
                k = random.choice([3, 5])
                img = cv2.GaussianBlur(img, (k, k), 0)

            # Add small Gaussian noise
            if random.random() < 0.3:
                noise = np.random.normal(0, 4, img.shape).astype(np.float32)
                img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)

        return img
    
    def create_dataset(self, data, apply_calibration=False):
        """Create dataset metadata (paths only, not loaded into memory)"""
        valid_data = []
        
        print(f"Validating samples (max {MAX_SAMPLES})...")
        
        for idx, item in enumerate(data):
            if idx % 500 == 0 and idx > 0:
                print(f"  Validated {idx} samples...")
            
            # Apply MAX_SAMPLES limit
            if len(valid_data) >= MAX_SAMPLES:
                print(f"  Reached MAX_SAMPLES limit ({MAX_SAMPLES})")
                break
            
            img_path = os.path.join(item['img_dir'], item['filename'])
            
            if not os.path.exists(img_path):
                continue
            
            # Get original image size for encoding
            orig_img = cv2.imread(img_path)
            if orig_img is None:
                continue
            orig_h, orig_w = orig_img.shape[:2]
            
            # Store metadata
            item['img_path'] = img_path
            item['orig_w'] = orig_w
            item['orig_h'] = orig_h
            item['apply_calibration'] = apply_calibration
            valid_data.append(item)
        
        print(f"  Valid samples: {len(valid_data)}")
        return valid_data
    
    def data_generator(self, data, batch_size, shuffle=True):
        """Generator that yields batches of (images, targets)"""
        indices = np.arange(len(data))
        
        while True:
            if shuffle:
                np.random.shuffle(indices)
            
            for start_idx in range(0, len(data), batch_size):
                batch_indices = indices[start_idx:start_idx + batch_size]
                
                batch_images = []
                batch_targets = []
                
                for idx in batch_indices:
                    item = data[idx]
                    
                    # Load and preprocess image
                    img = self.preprocess_image(item['img_path'], item['apply_calibration'])
                    if img is None:
                        continue
                    
                    # Encode ground truth
                    target = self.encode_ground_truth(item['boxes'], item['orig_w'], item['orig_h'])
                    
                    batch_images.append(img / 255.0)
                    batch_targets.append(target)
                
                if len(batch_images) > 0:
                    yield (np.array(batch_images, dtype=np.float32), 
                           np.array(batch_targets, dtype=np.float32))

def classification_metrics(y_true, y_pred):
    """Métricas más informativas"""
    cls_true = y_true[..., 5:]
    cls_pred = tf.sigmoid(y_pred[..., 5:])
    obj_true = y_true[..., 0]
    obj_pred = tf.sigmoid(y_pred[..., 0])
    
    # Accuracy solo en celdas positivas (tu métrica actual)
    cls_true_idx = tf.argmax(cls_true, axis=-1)
    cls_pred_idx = tf.argmax(cls_pred, axis=-1)
    obj_mask = tf.cast(obj_true > 0.5, tf.float32)
    
    correct = tf.cast(tf.equal(cls_true_idx, cls_pred_idx), tf.float32) * obj_mask
    pos_accuracy = tf.reduce_sum(correct) / (tf.reduce_sum(obj_mask) + 1e-7)
    
    # NUEVO: Accuracy en todas las predicciones confiadas
    pred_mask = tf.cast(obj_pred > 0.5, tf.float32)  # Predicciones confiadas
    has_gt = tf.cast(obj_true > 0.5, tf.float32)  # Tiene GT
    
    # TP: predicción confiada con GT correcto
    tp = correct
    # FP: predicción confiada sin GT o con clase incorrecta
    fp = pred_mask * (1 - has_gt) + pred_mask * has_gt * (1 - tf.cast(tf.equal(cls_true_idx, cls_pred_idx), tf.float32))
    
    precision = tf.reduce_sum(tp) / (tf.reduce_sum(tp + fp) + 1e-7)
    
    return {
        'cls_acc_positive': pos_accuracy,  # Tu métrica actual
        'cls_precision': precision  # Nueva métrica más realista
    }

def classification_accuracy(y_true, y_pred):
    """Classification accuracy metric"""
    cls_true = y_true[..., 5:]
    cls_pred = tf.sigmoid(y_pred[..., 5:])
    cls_true_idx = tf.argmax(cls_true, axis=-1)
    cls_pred_idx = tf.argmax(cls_pred, axis=-1)

    obj_mask = tf.cast(y_true[..., 0], tf.float32)
    correct = tf.cast(tf.equal(cls_true_idx, cls_pred_idx), tf.float32) * tf.cast(obj_mask, tf.float32)

    return tf.reduce_sum(correct) / (tf.reduce_sum(tf.cast(obj_mask, tf.float32)) + 1e-7)

def create_simple_detector(num_classes=6):
    """
    Simplified SSD-style detector without complex anchor matching
    Directly predicts: [objectness, x, y, w, h, class0...class5]
    Per grid cell: 11 values total
    """
    inputs = keras.Input(shape=(IMG_HEIGHT, IMG_WIDTH, 3))
    
    # Backbone: MobileNetV2 (α=0.35 for size)
    backbone = keras.applications.MobileNetV2(
        input_shape=(IMG_HEIGHT, IMG_WIDTH, 3),
        include_top=False,
        weights='imagenet',
        alpha=0.35
    )
    
    # Freeze early layers
    backbone.trainable = True
    for layer in backbone.layers[:-30]:  # Only train last 30 layers
        layer.trainable = False
    
    x = backbone(inputs, training=False)
    
    # Upsample to 8×8 grid (simpler than 16×16)
    x = layers.UpSampling2D(size=(2, 2))(x)  # Aumenta resolución
    x = layers.Conv2D(128, 3, padding='same', activation='relu')(x)
    x = layers.BatchNormalization()(x)
    
    # Resize to exactly GRID_SIZE × GRID_SIZE
    x = layers.Resizing(GRID_SIZE, GRID_SIZE)(x)
    
    # Detection head: predict directly (no anchors!)
    x = layers.Conv2D(64, 3, padding='same', activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.2)(x)
    
    # Output: [objectness, cx, cy, w, h, class0...class5]
    # Total: 1 + 4 + 6 = 11 values per cell
    outputs = layers.Conv2D(
        11,  # objectness + 4 box + 6 classes
        1,
        padding='same',
        kernel_initializer='he_normal',
        bias_initializer='zeros'
    )(x)
    
    # Reshape to [batch, grid_h, grid_w, 11]
    outputs = layers.Reshape((GRID_SIZE, GRID_SIZE, 11))(outputs)
    
    return keras.Model(inputs, outputs, name='simple_traffic_detector')

def create_detection_model(num_classes):
    """Fixed model with conservative initialization"""
    inputs = keras.Input(shape=(240, 320, 3))
    
    backbone = keras.applications.MobileNetV2(
        input_shape=(240, 320, 3),
        include_top=False,
        weights='imagenet',
        alpha=0.35
    )
    
    # Keep backbone mostly frozen
    backbone.trainable = True
    for layer in backbone.layers[:-30]:  # Only last 30 layers trainable
        layer.trainable = False

    x = backbone(inputs, training=False)
    
    # Lighter regularization
    reg = keras.regularizers.l2(5e-5)  # ← REDUCED from 1e-4
    
    x = layers.Resizing(16, 16)(x)
    
    x = layers.Conv2D(96, 3, padding='same', activation='relu', kernel_regularizer=reg)(x)  # ← REDUCED from 128
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.2)(x)
    
    box_features = layers.Conv2D(48, 3, padding='same', activation='relu', kernel_regularizer=reg)(x)  # ← REDUCED from 64
    box_features = layers.BatchNormalization()(box_features)
    
    cls_features = layers.Conv2D(96, 3, padding='same', activation='relu', kernel_regularizer=reg)(x)  # ← REDUCED from 128
    cls_features = layers.BatchNormalization()(cls_features)
    cls_features = layers.Dropout(0.3)(cls_features)
    cls_features = layers.Conv2D(48, 3, padding='same', activation='relu', kernel_regularizer=reg)(x)  # ← REDUCED from 64
    cls_features = layers.BatchNormalization()(cls_features)
    
    # CRITICAL: MUCH MORE NEGATIVE objectness bias
    objectness_init = keras.initializers.Constant(-5.5)  # ← Changed from -5.0 → sigmoid(0.002) = 0.2% FP rate
    
    box_head = layers.Conv2D(
        NUM_ANCHORS * 5, 1, padding='same',
        kernel_initializer=keras.initializers.RandomNormal(stddev=0.01),
        bias_initializer=objectness_init
    )(box_features)
    
    # Class bias (balanced)
    class_counts = np.array([93960, 4966, 88892, 25484, 5419, 701])
    class_probs = class_counts / class_counts.sum()
    cls_bias_init = np.tile(np.log(class_probs + 1e-8), NUM_ANCHORS)
    
    cls_head = layers.Conv2D(
        NUM_ANCHORS * num_classes, 1, padding='same',
        kernel_initializer=keras.initializers.RandomNormal(stddev=0.01),
        bias_initializer=keras.initializers.Constant(cls_bias_init)
    )(cls_features)
    
    box_out = layers.Reshape((16, 16, NUM_ANCHORS, 5))(box_head)
    cls_out = layers.Reshape((16, 16, NUM_ANCHORS, num_classes))(cls_head)
    outputs = layers.Concatenate(axis=-1)([box_out, cls_out])

    return keras.Model(inputs, outputs)

def compute_giou_loss(box_true, box_pred, anchors, obj_mask, epsilon=1e-7):
    """
    Correctly compute GIoU loss in YOLO format
    
    Args:
        box_true: [batch, grid_h, grid_w, anchors, 4] - YOLO format [tx, ty, tw, th]
        box_pred: [batch, grid_h, grid_w, anchors, 4] - YOLO format [tx, ty, tw, th]
        anchors: [num_anchors, 2] - anchor dimensions as image fractions [w, h]
        obj_mask: [batch, grid_h, grid_w, anchors, 1] - 1 where objects exist
    """
    # Extract components
    tx_true, ty_true = box_true[..., 0:1], box_true[..., 1:2]
    tw_true, th_true = box_true[..., 2:3], box_true[..., 3:4]
    
    tx_pred, ty_pred = box_pred[..., 0:1], box_pred[..., 1:2]
    tw_pred, th_pred = box_pred[..., 2:3], box_pred[..., 3:4]
    
    # Convert to absolute coordinates (image fractions)
    # CRITICAL: Account for grid position properly
    
    # Get grid coordinates
    batch_size = tf.shape(box_true)[0]
    grid_h = tf.shape(box_true)[1]
    grid_w = tf.shape(box_true)[2]
    num_anchors = tf.shape(box_true)[3]
    
    # Create grid offset tensors
    grid_x = tf.range(grid_w, dtype=tf.float32)
    grid_y = tf.range(grid_h, dtype=tf.float32)
    grid_x, grid_y = tf.meshgrid(grid_x, grid_y)
    grid_x = tf.reshape(grid_x, [1, grid_h, grid_w, 1, 1])
    grid_y = tf.reshape(grid_y, [1, grid_h, grid_w, 1, 1])
    
    # Convert to image-space coordinates [0, 1]
    # x_center = (grid_x + tx) / grid_w
    x_center_true = (grid_x + tx_true) / tf.cast(grid_w, tf.float32)
    y_center_true = (grid_y + ty_true) / tf.cast(grid_h, tf.float32)
    x_center_pred = (grid_x + tx_pred) / tf.cast(grid_w, tf.float32)
    y_center_pred = (grid_y + ty_pred) / tf.cast(grid_h, tf.float32)
    
    # Convert width/height from log-space
    # Expand anchors to match shape
    anchor_w = tf.reshape(tf.constant(anchors[:, 0], dtype=tf.float32), [1, 1, 1, num_anchors, 1])
    anchor_h = tf.reshape(tf.constant(anchors[:, 1], dtype=tf.float32), [1, 1, 1, num_anchors, 1])
    
    w_true = anchor_w * tf.exp(tw_true)
    h_true = anchor_h * tf.exp(th_true)
    w_pred = anchor_w * tf.exp(tw_pred)
    h_pred = anchor_h * tf.exp(th_pred)
    
    # Convert to corner coordinates [x1, y1, x2, y2]
    x1_true = x_center_true - w_true / 2
    y1_true = y_center_true - h_true / 2
    x2_true = x_center_true + w_true / 2
    y2_true = y_center_true + h_true / 2
    
    x1_pred = x_center_pred - w_pred / 2
    y1_pred = y_center_pred - h_pred / 2
    x2_pred = x_center_pred + w_pred / 2
    y2_pred = y_center_pred + h_pred / 2
    
    # Compute intersection
    xi1 = tf.maximum(x1_true, x1_pred)
    yi1 = tf.maximum(y1_true, y1_pred)
    xi2 = tf.minimum(x2_true, x2_pred)
    yi2 = tf.minimum(y2_true, y2_pred)
    
    inter_w = tf.maximum(0.0, xi2 - xi1)
    inter_h = tf.maximum(0.0, yi2 - yi1)
    inter_area = inter_w * inter_h
    
    # Compute union
    area_true = w_true * h_true
    area_pred = w_pred * h_pred
    union_area = area_true + area_pred - inter_area
    
    # IoU
    iou = inter_area / (union_area + epsilon)
    
    # Compute enclosing box (for GIoU)
    xc1 = tf.minimum(x1_true, x1_pred)
    yc1 = tf.minimum(y1_true, y1_pred)
    xc2 = tf.maximum(x2_true, x2_pred)
    yc2 = tf.maximum(y2_true, y2_pred)
    
    enclose_w = xc2 - xc1
    enclose_h = yc2 - yc1
    enclose_area = enclose_w * enclose_h
    
    # GIoU
    giou = iou - (enclose_area - union_area) / (enclose_area + epsilon)
    
    # GIoU loss (1 - GIoU), masked by objectness
    giou_loss = obj_mask * (1.0 - giou)
    giou_loss = tf.reduce_sum(giou_loss) / (tf.reduce_sum(obj_mask) + epsilon)
    
    return giou_loss, iou

def detection_loss(y_true, y_pred):
    """Simplified loss with MILD focal loss"""
    epsilon = 1e-7
    
    # Class weights (same as before)
    class_counts = np.array([93960, 4966, 88892, 25484, 5419, 701])
    total = class_counts.sum()
    raw_weights = np.sqrt(total / (len(class_counts) * class_counts + 1.0))
    class_weights = tf.constant(raw_weights / raw_weights.mean(), dtype=tf.float32)
    
    obj_true = y_true[..., 0:1]
    box_true = y_true[..., 1:5]
    cls_true = y_true[..., 5:]
    
    obj_pred_logits = y_pred[..., 0:1]
    obj_pred = tf.sigmoid(obj_pred_logits)
    box_pred = y_pred[..., 1:5]
    cls_pred_logits = y_pred[..., 5:]
    
    obj_mask = obj_true
    noobj_mask = 1 - obj_true
    
    num_pos = tf.reduce_sum(obj_mask) + epsilon
    num_neg = tf.reduce_sum(noobj_mask) + epsilon
    
    # CRITICAL: MUCH MILDER focal loss
    gamma = 1.0  # ← REDUCED from 2.5 (gamma=1 is almost BCE)
    alpha = 0.25
    
    # Positive samples
    pos_loss = -alpha * tf.pow(1 - obj_pred, gamma) * tf.math.log(obj_pred + epsilon)
    pos_loss = tf.reduce_sum(obj_mask * pos_loss) / num_pos
    
    # Negative samples - LESS weight
    neg_loss = -(1 - alpha) * tf.pow(obj_pred, gamma) * tf.math.log(1 - obj_pred + epsilon)
    neg_loss = tf.reduce_sum(noobj_mask * neg_loss) / num_neg
    
    # CRITICAL: Lower negative weight
    objectness_loss = pos_loss + 0.5 * neg_loss  # ← REDUCED from 0.8
    
    # Box loss (CIoU) - same as before but with ANCHORS passed correctly
    tx_true, ty_true = box_true[..., 0:1], box_true[..., 1:2]
    tw_true, th_true = box_true[..., 2:3], box_true[..., 3:4]
    
    tx_pred = tf.sigmoid(box_pred[..., 0:1])
    ty_pred = tf.sigmoid(box_pred[..., 1:2])
    tw_pred = box_pred[..., 2:3]
    th_pred = box_pred[..., 3:4]
    
    batch_size = tf.shape(box_true)[0]
    grid_h = tf.shape(box_true)[1]
    grid_w = tf.shape(box_true)[2]
    num_anchors = tf.shape(box_true)[3]
    
    grid_x = tf.range(grid_w, dtype=tf.float32)
    grid_y = tf.range(grid_h, dtype=tf.float32)
    grid_x, grid_y = tf.meshgrid(grid_x, grid_y)
    grid_x = tf.reshape(grid_x, [1, grid_h, grid_w, 1, 1])
    grid_y = tf.reshape(grid_y, [1, grid_h, grid_w, 1, 1])
    
    x_center_true = (grid_x + tx_true) / tf.cast(grid_w, tf.float32)
    y_center_true = (grid_y + ty_true) / tf.cast(grid_h, tf.float32)
    x_center_pred = (grid_x + tx_pred) / tf.cast(grid_w, tf.float32)
    y_center_pred = (grid_y + ty_pred) / tf.cast(grid_h, tf.float32)
    
    # Use global ANCHORS (must be set before training)
    anchor_w = tf.reshape(tf.constant(ANCHORS[:, 0], dtype=tf.float32), [1, 1, 1, num_anchors, 1])
    anchor_h = tf.reshape(tf.constant(ANCHORS[:, 1], dtype=tf.float32), [1, 1, 1, num_anchors, 1])
    
    w_true = anchor_w * tf.exp(tw_true)
    h_true = anchor_h * tf.exp(th_true)
    w_pred = anchor_w * tf.exp(tw_pred)
    h_pred = anchor_h * tf.exp(th_pred)
    
    x1_true = x_center_true - w_true / 2
    y1_true = y_center_true - h_true / 2
    x2_true = x_center_true + w_true / 2
    y2_true = y_center_true + h_true / 2
    
    x1_pred = x_center_pred - w_pred / 2
    y1_pred = y_center_pred - h_pred / 2
    x2_pred = x_center_pred + w_pred / 2
    y2_pred = y_center_pred + h_pred / 2
    
    xi1 = tf.maximum(x1_true, x1_pred)
    yi1 = tf.maximum(y1_true, y1_pred)
    xi2 = tf.minimum(x2_true, x2_pred)
    yi2 = tf.minimum(y2_true, y2_pred)
    
    inter_w = tf.maximum(0.0, xi2 - xi1)
    inter_h = tf.maximum(0.0, yi2 - yi1)
    inter_area = inter_w * inter_h
    
    area_true = w_true * h_true
    area_pred = w_pred * h_pred
    union_area = area_true + area_pred - inter_area
    
    iou = inter_area / (union_area + epsilon)
    
    center_dist = tf.square(x_center_true - x_center_pred) + tf.square(y_center_true - y_center_pred)
    
    xc1 = tf.minimum(x1_true, x1_pred)
    yc1 = tf.minimum(y1_true, y1_pred)
    xc2 = tf.maximum(x2_true, x2_pred)
    yc2 = tf.maximum(y2_true, y2_pred)
    diag = tf.square(xc2 - xc1) + tf.square(yc2 - yc1) + epsilon
    
    v = 4 / (np.pi ** 2) * tf.square(
        tf.atan(w_true / (h_true + epsilon)) - tf.atan(w_pred / (h_pred + epsilon))
    )
    alpha_ciou = v / (1 - iou + v + epsilon)
    
    ciou = iou - center_dist / diag - alpha_ciou * v
    box_loss = obj_mask * (1.0 - ciou)
    box_loss = tf.reduce_sum(box_loss) / num_pos
    
    # Classification loss (same as before)
    quality_gate = tf.cast(iou > 0.5, tf.float32) * obj_mask
    gated_count = tf.reduce_sum(quality_gate) + epsilon
    
    logits_max = tf.reduce_max(cls_pred_logits, axis=-1, keepdims=True)
    logits_stable = cls_pred_logits - logits_max
    exp_logits = tf.exp(logits_stable)
    sum_exp = tf.reduce_sum(exp_logits, axis=-1, keepdims=True)
    log_probs = logits_stable - tf.math.log(sum_exp + epsilon)
    
    cls_ce = -tf.reduce_sum(cls_true * log_probs, axis=-1, keepdims=True)
    cls_true_idx = tf.argmax(cls_true, axis=-1)
    cls_weights_per_sample = tf.gather(class_weights, cls_true_idx)
    cls_weights_per_sample = tf.expand_dims(cls_weights_per_sample, axis=-1)
    
    cls_loss = quality_gate * cls_ce * cls_weights_per_sample
    cls_loss = tf.reduce_sum(cls_loss) / gated_count
    
    # CRITICAL: MUCH LOWER objectness weight
    total_loss = (
        6.0 * objectness_loss +  # ← REDUCED from 10.0
        8.0 * box_loss +
        2.0 * cls_loss
    )
        
    return total_loss

def classification_precision(y_true, y_pred):
    """Classification precision metric"""
    cls_true = y_true[..., 5:]
    cls_pred = tf.sigmoid(y_pred[..., 5:])
    obj_true = y_true[..., 0]
    
    cls_true_idx = tf.argmax(cls_true, axis=-1)
    cls_pred_idx = tf.argmax(cls_pred, axis=-1)
    obj_mask = tf.cast(obj_true > 0.5, tf.float32)
    
    correct = tf.cast(tf.equal(cls_true_idx, cls_pred_idx), tf.float32) * obj_mask
    precision = tf.reduce_sum(correct) / (tf.reduce_sum(obj_mask) + 1e-7)
    
    return precision

def train_model(model, train_data, val_data, train_loader, val_loader):
    """Ultra-conservative training schedule"""
    
    def lr_schedule(epoch):
        if epoch < 15:  # ← CAMBIAR de 20 a 15
            return 1e-5 + (3e-5 - 1e-5) * (epoch / 15)  # ← CAMBIAR max a 3e-5 (no 2e-5)
        elif epoch < 35:
            return 3e-5  # ← CAMBIAR de 2e-5 a 3e-5
        else:
            return 1e-5
    
    # CRITICAL: Add gradient clipping
    optimizer = keras.optimizers.Adam(learning_rate=1e-5, clipnorm=1.0)
    
    model.compile(
        optimizer=optimizer,
        loss=detection_loss,
        metrics=[classification_precision]
    )
    
    train_steps = len(train_data) // BATCH_SIZE
    val_steps = len(val_data) // BATCH_SIZE
    
    callbacks = [
        keras.callbacks.LearningRateScheduler(lr_schedule, verbose=1),
        keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=15,  # ← INCREASED from 10
            restore_best_weights=True
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=7,  # ← INCREASED from 5
            min_lr=1e-6
        ),
        keras.callbacks.ModelCheckpoint(
            'best_detection_model.h5',
            monitor='val_loss',
            save_best_only=True,
            verbose=1
        ),
        MAPCallback(val_data, val_loader, train_loader.class_names, num_samples=100),  # ← REDUCED from 200
        DetectionPreview(val_data, val_loader, num_samples=3)  # ← REDUCED from 6
    ]
    
    train_gen = train_loader.data_generator(train_data, BATCH_SIZE, shuffle=True)
    val_gen = val_loader.data_generator(val_data, BATCH_SIZE, shuffle=False)
    
    initial_epoch = INITIAL_EPOCH if CONTINUE_FROM_CHECKPOINT else 0
    
    history = model.fit(
        train_gen,
        steps_per_epoch=train_steps,
        validation_data=val_gen,
        validation_steps=val_steps,
        epochs=EPOCHS,
        initial_epoch=initial_epoch,
        callbacks=callbacks,
        verbose=1
    )
    
    return history

def classification_precision(y_true, y_pred):
    """Classification precision on positive cells"""
    cls_true = y_true[..., 5:]
    cls_pred_logits = y_pred[..., 5:]
    obj_true = y_true[..., 0]
    
    # Softmax
    cls_pred = tf.nn.softmax(cls_pred_logits, axis=-1)
    
    cls_true_idx = tf.argmax(cls_true, axis=-1)
    cls_pred_idx = tf.argmax(cls_pred, axis=-1)
    obj_mask = tf.cast(obj_true > 0.5, tf.float32)
    
    correct = tf.cast(tf.equal(cls_true_idx, cls_pred_idx), tf.float32) * obj_mask
    precision = tf.reduce_sum(correct) / (tf.reduce_sum(obj_mask) + 1e-7)
    
    return precision

def verify_model_size(model):
    """Verify model fits ESP32 constraints"""
    # Save to temp file to check size
    model.save('temp_model.h5')
    import os
    size_mb = os.path.getsize('temp_model.h5') / (1024 * 1024)
    os.remove('temp_model.h5')
    
    print(f"\n{'='*80}")
    print(f"MODEL SIZE VERIFICATION")
    print(f"{'='*80}")
    print(f"Keras model: {size_mb:.2f} MB")
    print(f"Estimated TFLite INT8: {size_mb * 0.3:.2f} MB (30% of Keras)")
    print(f"ESP32 PSRAM available: 8 MB")
    print(f"Tensor arena estimate: {8 - (size_mb * 0.3):.2f} MB remaining")
    
    if size_mb * 0.3 < 2.0:
        print(f"✅ FITS! Model is small enough for ESP32")
    else:
        print(f"⚠️ WARNING: Model might be too large")
    print(f"{'='*80}\n")

def decode_predictions(predictions, conf_threshold=CONF_THRESHOLD):
    """
    FIXED: Ensure cell offsets are properly applied
    
    Common bugs:
    - Using wrong grid size in calculation
    - Not matching encode/decode offset computation
    """
    boxes = []
    
    if isinstance(predictions, tf.Tensor):
        predictions = predictions.numpy()
    
    for i in range(GRID_SIZE):
        for j in range(GRID_SIZE):
            for a in range(NUM_ANCHORS):
                # Objectness
                obj_logit = np.clip(predictions[i, j, a, 0], -10, 10)
                obj_conf = 1 / (1 + np.exp(-obj_logit))
                
                if obj_conf < conf_threshold:
                    continue
                
                # Decode position - MUST MATCH encode_ground_truth()
                tx_raw = predictions[i, j, a, 1]
                ty_raw = predictions[i, j, a, 2]
                
                # Apply sigmoid to get cell offset [0,1]
                tx_raw = np.clip(tx_raw, -10, 10)
                ty_raw = np.clip(ty_raw, -10, 10)
                cell_x = 1 / (1 + np.exp(-tx_raw))  # Sigmoid
                cell_y = 1 / (1 + np.exp(-ty_raw))
                
                # CRITICAL: Convert to image coordinates
                # x_center = (grid_x + cell_x) / GRID_SIZE
                x_center = (j + cell_x) / GRID_SIZE  # j is column (x)
                y_center = (i + cell_y) / GRID_SIZE  # i is row (y)
                
                # Decode size with anchors
                tw = np.clip(predictions[i, j, a, 3], -3, 3)
                th = np.clip(predictions[i, j, a, 4], -3, 3)
                
                anchor_w = ANCHORS[a][0]
                anchor_h = ANCHORS[a][1]
                
                box_w = anchor_w * np.exp(tw)
                box_h = anchor_h * np.exp(th)
                
                # Convert to pixel coordinates
                x1 = int((x_center - box_w / 2) * IMG_WIDTH)
                y1 = int((y_center - box_h / 2) * IMG_HEIGHT)
                x2 = int((x_center + box_w / 2) * IMG_WIDTH)
                y2 = int((y_center + box_h / 2) * IMG_HEIGHT)
                
                # Clip to image bounds
                x1 = max(0, min(IMG_WIDTH, x1))
                y1 = max(0, min(IMG_HEIGHT, y1))
                x2 = max(0, min(IMG_WIDTH, x2))
                y2 = max(0, min(IMG_HEIGHT, y2))
                
                if x2 <= x1 or y2 <= y1:
                    continue
                
                # Classification
                class_logits = np.clip(predictions[i, j, a, 5:], -10, 10)
                class_logits = class_logits - np.max(class_logits)
                class_probs = np.exp(class_logits) / np.sum(np.exp(class_logits))
                class_id = np.argmax(class_probs)
                class_conf = class_probs[class_id]
                
                confidence = obj_conf * class_conf
                
                boxes.append((x1, y1, x2, y2, confidence, int(class_id)))
    
    return boxes
    
def non_max_suppression(boxes, iou_threshold=IOU_THRESHOLD_NMS):
    """
    NMS mejorado específicamente para semáforos
    
    Cambios clave:
    1. Class-aware NMS: solo suprimir cajas de la MISMA clase
    2. Soft-NMS opcional para objetos pequeños
    3. Threshold más estricto para reducir duplicados
    
    Paper: "Improving Object Detection With One Line of Code" (ICCV 2017)
    Aplicado en LISA por: "Traffic Light Recognition in Varying Illumination" (IV 2018)
    
    Args:
        boxes: Lista de (x1, y1, x2, y2, confidence, class_id)
        iou_threshold: 0.3 es mejor para semáforos pequeños (vs 0.4-0.5 genérico)
        conf_threshold: Umbral mínimo de confianza
    """
    if len(boxes) == 0:
        return []
    
    boxes = sorted(boxes, key=lambda x: x[4], reverse=True)
    keep = []
    
    while len(boxes) > 0:
        current = boxes[0]
        keep.append(current)
        boxes = boxes[1:]
        
        filtered = []
        for box in boxes:
            iou = compute_iou(current, box)
            
            # Si son la MISMA clase y IoU alto → eliminar
            # Si son DIFERENTE clase → mantener incluso con IoU alto
            if box[5] == current[5]:  # Misma clase
                if iou < iou_threshold:
                    filtered.append(box)
            else:  # Diferente clase
                if iou < 0.7:  # Umbral más alto para clases diferentes
                    filtered.append(box)
        
        boxes = filtered
    
    return keep


def compute_iou(box1, box2):
    """Standard IoU computation"""
    x1_1, y1_1, x2_1, y2_1 = box1[:4]
    x1_2, y1_2, x2_2, y2_2 = box2[:4]
    
    xi1 = max(x1_1, x1_2)
    yi1 = max(y1_1, y1_2)
    xi2 = min(x2_1, x2_2)
    yi2 = min(y2_1, y2_2)
    
    inter_area = max(0, xi2 - xi1) * max(0, yi2 - yi1)
    box1_area = (x2_1 - x1_1) * (y2_1 - y1_1)
    box2_area = (x2_2 - x1_2) * (y2_2 - y1_2)
    union_area = box1_area + box2_area - inter_area
    
    return inter_area / union_area if union_area > 0 else 0


def convert_to_tflite(model, train_data, loader, output_path='traffic_light_detector.tflite', num_calibration_samples=250):
    """Convert to TFLite with INT8 quantization"""
    
    def representative_dataset():
        """Generate representative samples for quantization calibration"""
        calibration_samples = random.sample(train_data, min(num_calibration_samples, len(train_data)))
        
        for item in calibration_samples:
            img = loader.preprocess_image(item['img_path'], False)  # No augmentation for calibration
            if img is None:
                continue
            
            img_normalized = np.expand_dims(img / 255.0, axis=0).astype(np.float32)
            yield [img_normalized]
    
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = representative_dataset
    
    # Enforce full integer quantization
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.uint8
    converter.inference_output_type = tf.uint8
    
    print(f"Converting to INT8 quantized TFLite (using {num_calibration_samples} calibration samples)...")
    tflite_model = converter.convert()
    
    with open(output_path, 'wb') as f:
        f.write(tflite_model)
    
    print(f"\nINT8 TFLite model saved: {output_path}")
    print(f"Model size: {len(tflite_model) / 1024:.2f} KB")

    # Export anchors to a C header for firmware inclusion (if computed)
    try:
        if ANCHORS is not None:
            header_path = Path('anchors.h')
            with open(header_path, 'w') as hf:
                hf.write('// Auto-generated anchors header (from light_model.py)\n')
                hf.write('#ifndef ANCHORS_H\n')
                hf.write('#define ANCHORS_H\n\n')
                hf.write(f'#define GRID_SIZE {GRID_SIZE}\n')
                hf.write(f'#define NUM_ANCHORS {NUM_ANCHORS}\n')
                hf.write(f'static const float ANCHORS[NUM_ANCHORS][2] = {{\n')
                for a in ANCHORS:
                    hf.write(f'  {{{a[0]:.6f}f, {a[1]:.6f}f}},\n')
                hf.write('};\n\n#endif // ANCHORS_H\n')
            print(f"Exported anchors header: {header_path}")
    except Exception as e:
        print("WARNING: Failed to export anchors header:", e)
    
    return output_path

def evaluate_map(results, class_names, iou_threshold=IOU_THRESHOLD_EVAL, img_width=IMG_WIDTH, 
                 img_height=IMG_HEIGHT, verbose=True):
    """
    CRITICAL FIX: Don't scale GT boxes - they're already in model space in results!
    
    The bug: results['gt_boxes'] come from encode_ground_truth(), which ALREADY
    scales boxes to model space. Then evaluate_map() scales them AGAIN.
    """
    class_to_idx = {name: idx for idx, name in enumerate(class_names)}
    
    total_predictions = 0
    total_gt = 0
    total_matches = 0
    
    failure_reasons = {
        'no_predictions': 0,
        'wrong_class': 0,
        'low_iou': 0,
        'already_matched': 0,
        'successful_match': 0
    }
    
    class_stats = {cn: {'tp': 0, 'fp': 0, 'fn': 0, 'gt_count': 0, 'pred_count': 0} for cn in class_names}
    iou_values = []
    
    print("\n" + "="*80)
    print(f"mAP EVALUATION DEBUG (IoU threshold = {iou_threshold})")
    print("="*80)
    
    for result_idx, result in enumerate(results):
        orig_w = result.get('orig_w', img_width)
        orig_h = result.get('orig_h', img_height)
        
        # Scale GT boxes to MODEL space
        scale_x = img_width / orig_w
        scale_y = img_height / orig_h
        
        scaled_gts = []
        for gt in result['gt_boxes']:
            class_name = gt['class']
            if class_name not in class_to_idx:
                continue
            
            # CRITICAL: Scale to model dimensions
            x1_model = int(gt['x1'] * scale_x)
            y1_model = int(gt['y1'] * scale_y)
            x2_model = int(gt['x2'] * scale_x)
            y2_model = int(gt['y2'] * scale_y)
            
            # Clamp to image bounds
            x1_model = max(0, min(img_width, x1_model))
            y1_model = max(0, min(img_height, y1_model))
            x2_model = max(0, min(img_width, x2_model))
            y2_model = max(0, min(img_height, y2_model))
            
            # Filter invalid boxes
            if x2_model <= x1_model or y2_model <= y1_model:
                continue
            
            scaled_gt = {
                'x1': x1_model,
                'y1': y1_model,
                'x2': x2_model,
                'y2': y2_model,
                'class': class_name,
                'class_id': class_to_idx[class_name],
                'matched': False
            }
            scaled_gts.append(scaled_gt)
            class_stats[class_name]['gt_count'] += 1
            total_gt += 1
        
        pred_boxes = result['boxes']
        total_predictions += len(pred_boxes)
        
        if verbose and result_idx < 5:
            print(f"\n--- Image {result_idx + 1}: {result.get('filename', 'unknown')} ---")
            print(f"GT boxes: {len(scaled_gts)}, Predictions: {len(pred_boxes)}")
        
        if len(pred_boxes) == 0:
            failure_reasons['no_predictions'] += len(scaled_gts)
            for gt in scaled_gts:
                class_stats[gt['class']]['fn'] += 1
            if verbose and result_idx < 5:
                print("  ⚠️ NO PREDICTIONS for this image")
            continue
        
        # Process each prediction
        for pred_idx, pred in enumerate(pred_boxes):
            x1, y1, x2, y2, conf, pred_class_id = pred
            pred_class_name = class_names[pred_class_id]
            class_stats[pred_class_name]['pred_count'] += 1
            
            # Find best matching GT
            best_iou = 0
            best_gt = None
            
            for gt in scaled_gts:
                # Must match class
                if gt['class_id'] != pred_class_id:
                    continue
                
                # Compute IoU
                gt_box = (gt['x1'], gt['y1'], gt['x2'], gt['y2'], 1.0, gt['class_id'])
                iou = compute_iou(pred, gt_box)
                iou_values.append(iou)
                
                if iou > best_iou:
                    best_iou = iou
                    best_gt = gt
            
            # Check if valid match
            if best_gt is None:
                failure_reasons['wrong_class'] += 1
                class_stats[pred_class_name]['fp'] += 1
                if verbose and result_idx < 5 and pred_idx < 3:
                    print(f"  Pred {pred_idx}: {pred_class_name} @ ({x1},{y1},{x2},{y2}) conf={conf:.3f}")
                    print(f"    ❌ WRONG CLASS - no GT of class '{pred_class_name}'")
                    
            elif best_iou < iou_threshold:
                failure_reasons['low_iou'] += 1
                class_stats[pred_class_name]['fp'] += 1
                if verbose and result_idx < 5 and pred_idx < 3:
                    gt_size = f"{best_gt['x2']-best_gt['x1']}x{best_gt['y2']-best_gt['y1']}"
                    pred_size = f"{x2-x1}x{y2-y1}"
                    print(f"  Pred {pred_idx}: {pred_class_name} @ ({x1},{y1},{x2},{y2}) conf={conf:.3f}")
                    print(f"    ❌ LOW IoU = {best_iou:.3f} < {iou_threshold}")
                    print(f"       GT @ ({best_gt['x1']},{best_gt['y1']},{best_gt['x2']},{best_gt['y2']}) size={gt_size}")
                    print(f"       Pred size={pred_size}")
                    
            elif best_gt['matched']:
                failure_reasons['already_matched'] += 1
                class_stats[pred_class_name]['fp'] += 1
                if verbose and result_idx < 5 and pred_idx < 3:
                    print(f"  Pred {pred_idx}: {pred_class_name} @ ({x1},{y1},{x2},{y2}) conf={conf:.3f}")
                    print(f"    ❌ GT ALREADY MATCHED")
                    
            else:
                # Valid match!
                best_gt['matched'] = True
                failure_reasons['successful_match'] += 1
                class_stats[pred_class_name]['tp'] += 1
                total_matches += 1
                if verbose and result_idx < 5 and pred_idx < 3:
                    print(f"  Pred {pred_idx}: {pred_class_name} @ ({x1},{y1},{x2},{y2}) conf={conf:.3f}")
                    print(f"    ✅ MATCH! IoU = {best_iou:.3f}")
        
        # Count false negatives
        for gt in scaled_gts:
            if not gt['matched']:
                class_stats[gt['class']]['fn'] += 1
                if verbose and result_idx < 5:
                    gt_size = f"{gt['x2']-gt['x1']}x{gt['y2']-gt['y1']}"
                    print(f"  GT: {gt['class']} @ ({gt['x1']},{gt['y1']},{gt['x2']},{gt['y2']}) size={gt_size}")
                    print(f"    ❌ UNMATCHED (False Negative)")
    
    # Compute per-class AP
    aps = {}
    for class_name in class_names:
        stats = class_stats[class_name]
        if stats['gt_count'] == 0:
            continue
        
        tp = stats['tp']
        fp = stats['fp']
        fn = stats['fn']
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        
        ap = precision * recall if recall > 0 else 0
        aps[class_name] = ap
    
    map_score = np.mean(list(aps.values())) if aps else 0.0
    
    # Print summary
    print("\n" + "="*80)
    print("SUMMARY")
    print("="*80)
    print(f"\nTotal GT boxes: {total_gt}")
    print(f"Total Predictions: {total_predictions}")
    print(f"Successful Matches: {total_matches} ({100*total_matches/total_gt if total_gt > 0 else 0:.1f}% recall)")
    
    print(f"\nFailure breakdown:")
    for reason, count in failure_reasons.items():
        if reason != 'successful_match':
            pct = 100 * count / total_gt if total_gt > 0 else 0
            print(f"  {reason}: {count} ({pct:.1f}%)")
    
    print(f"\nPer-class statistics:")
    print(f"{'Class':<15} {'GT':<6} {'Pred':<6} {'TP':<6} {'FP':<6} {'FN':<6} {'Precision':<10} {'Recall':<10} {'AP':<10}")
    print("-" * 85)
    for class_name in class_names:
        stats = class_stats[class_name]
        if stats['gt_count'] == 0:
            continue
        
        precision = stats['tp'] / (stats['tp'] + stats['fp']) if (stats['tp'] + stats['fp']) > 0 else 0
        recall = stats['tp'] / stats['gt_count'] if stats['gt_count'] > 0 else 0
        ap = aps.get(class_name, 0)
        
        print(f"{class_name:<15} {stats['gt_count']:<6} {stats['pred_count']:<6} {stats['tp']:<6} {stats['fp']:<6} {stats['fn']:<6} {precision:<10.3f} {recall:<10.3f} {ap:<10.3f}")
    
    if iou_values:
        iou_array = np.array(iou_values)
        print(f"\nIoU distribution (pred-GT pairs of same class):")
        print(f"  Mean: {iou_array.mean():.3f}, Median: {np.median(iou_array):.3f}")
        print(f"  <0.3: {100*np.sum(iou_array < 0.3)/len(iou_array):.1f}%")
        print(f"  0.3-0.5: {100*np.sum((iou_array >= 0.3) & (iou_array < 0.5))/len(iou_array):.1f}%")
        print(f"  >=0.5: {100*np.sum(iou_array >= 0.5)/len(iou_array):.1f}%")
    
    print(f"\n{'='*80}")
    print(f"FINAL mAP @ IoU={iou_threshold}: {map_score:.3f}")
    print(f"{'='*80}\n")
    
    return aps, map_score

def test_tflite_model(tflite_path, test_data, class_names, num_samples=30):
    """Test TFLite detection model"""
    interpreter = tf.lite.Interpreter(model_path=tflite_path)
    interpreter.allocate_tensors()
    
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    
    input_dtype = input_details[0]['dtype']
    is_quantized = input_dtype == np.uint8 or input_dtype == np.int8
    
    if is_quantized:
        input_scale, input_zero_point = input_details[0]['quantization']
        output_scale, output_zero_point = output_details[0]['quantization']
        print(f"INT8 quantized model detected")
    else:
        print(f"FLOAT32 model detected")
    
    loader = LISADetectionDataLoader(DATASET_ROOT, ANNOTATIONS_ROOT)
    loader.anchors = ANCHORS  # Use computed anchors
    
    random_samples = random.sample(test_data, min(num_samples, len(test_data)))
    
    print(f"\n{'='*80}")
    print(f"Testing TFLite Model on {len(random_samples)} samples")
    print(f"{'='*80}\n")
    
    results = []
    
    for idx, item in enumerate(random_samples):
        img = loader.preprocess_image(item['img_path'], False)  # No augmentation for testing
        
        if img is None:
            continue
        
        # Prepare input
        if is_quantized:
            img_normalized = img.astype(np.float32)
            input_data = (img_normalized / input_scale + input_zero_point).astype(input_dtype)
            input_data = np.expand_dims(input_data, axis=0)
        else:
            input_data = np.expand_dims(img / 255.0, axis=0).astype(np.float32)
        
        # Run inference
        interpreter.set_tensor(input_details[0]['index'], input_data)
        interpreter.invoke()
        predictions = interpreter.get_tensor(output_details[0]['index'])[0]
        
        # Dequantize if needed
        if is_quantized:
            predictions = (predictions.astype(np.float32) - output_zero_point) * output_scale
        
        # Decode predictions
        boxes = decode_predictions(predictions)
        boxes = non_max_suppression(boxes)
        
        # Count detections
        detections = {}
        for box in boxes:
            class_id = int(box[5])
            class_name = class_names[class_id]
            detections[class_name] = detections.get(class_name, 0) + 1
        
        results.append({
            'filename': item['filename'],
            'ground_truth_count': len(item['boxes']),  
            'predicted_count': len(boxes),             
            'detections': detections,
            'boxes': boxes,
            'image': img,
            'gt_boxes': item['boxes'],
            'orig_w': item['orig_w'],
            'orig_h': item['orig_h']
        })
        
        det_str = ', '.join([f"{k}:{v}" for k, v in detections.items()]) if detections else "none"
        print(f"{idx+1:2d}. {item['filename']:35s} | GT: {len(item['boxes'])} | Pred: {len(boxes)} | {det_str}")
    
    print(f"\n{'='*80}\n")
    
    return results


def visualize_detections(results, num_display=6):
    """Visualize detection results"""
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.flatten()
    
    display_results = random.sample(results, min(num_display, len(results)))
    class_names = ['go', 'goLeft', 'stop', 'stopLeft', 'warning', 'warningLeft']
    
    for idx, result in enumerate(display_results):
        ax = axes[idx]
        ax.imshow(result['image'])
        
        orig_w = result.get('orig_w')
        orig_h = result.get('orig_h')
        
        if orig_w is None or orig_h is None:
            orig_w, orig_h = 1280, 960
        
        scale_x = IMG_WIDTH / orig_w
        scale_y = IMG_HEIGHT / orig_h
        
        # Draw ground truth (green)
        for box in result['gt_boxes']:
            x1 = int(box['x1'] * scale_x)
            y1 = int(box['y1'] * scale_y)
            x2 = int(box['x2'] * scale_x)
            y2 = int(box['y2'] * scale_y)
            
            x1 = max(0, min(IMG_WIDTH, x1))
            y1 = max(0, min(IMG_HEIGHT, y1))
            x2 = max(0, min(IMG_WIDTH, x2))
            y2 = max(0, min(IMG_HEIGHT, y2))
            
            w, h = x2 - x1, y2 - y1
            rect = patches.Rectangle((x1, y1), w, h, linewidth=2,
                                     edgecolor='green', facecolor='none', label='GT')
            ax.add_patch(rect)
        
        # Draw predictions (red)
        for box in result['boxes']:
            x1, y1, x2, y2, conf, class_id = box
            w, h = x2 - x1, y2 - y1
            rect = patches.Rectangle((x1, y1), w, h, linewidth=2,
                                     edgecolor='red', facecolor='none')
            ax.add_patch(rect)
            label = f"{class_names[class_id]}: {conf:.2f}"
            ax.text(x1, y1-5, label, color='red', fontsize=8,
                    bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))
        
        ax.set_title(f"{result['filename']}\nGT: {result['ground_truth_count']} | Pred: {result['predicted_count']}",
                     fontsize=9)
        ax.axis('off')
    
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    plt.savefig(f'detection_results-{timestamp}.png', dpi=150, bbox_inches='tight')
    print(f"Visualization saved: detection_results-{timestamp}.png")
    plt.close()

def debug_predictions_detailed(model, test_data, loader, num_samples=3):
    """Muestra TODAS las predicciones antes de filtrar por confianza"""
    print("\n" + "="*80)
    print("DEBUG: Predicciones antes de filtrado por confianza")
    print("="*80)
    
    samples = random.sample(test_data, min(num_samples, len(test_data)))
    
    for item in samples:
        img = loader.preprocess_image(item['img_path'], False)
        if img is None:
            continue
        
        preds = model.predict(np.expand_dims(img/255.0, axis=0), verbose=0)[0]
        
        print(f"\n{item['filename']}:")
        print(f"  Ground truth: {len(item['boxes'])} objetos")
        
        # Recoger TODAS las predicciones (sin threshold)
        all_boxes = decode_predictions(preds, conf_threshold=0.0)  # SIN FILTRO
        
        if len(all_boxes) == 0:
            print("  ⚠️ NINGUNA predicción generada (incluso con threshold=0.0)")
            continue
        
        # Ordenar por confianza
        all_boxes_sorted = sorted(all_boxes, key=lambda x: x[4], reverse=True)
        
        print(f"  Total predicciones (threshold=0.0): {len(all_boxes_sorted)}")
        print(f"\n  Top 10 predicciones más confiadas:")
        print(f"  {'#':<3} {'x1':<5} {'y1':<5} {'x2':<5} {'y2':<5} {'Conf':<7} {'Class':<10} {'Size (px)'}")
        print(f"  {'-'*70}")
        
        for i, box in enumerate(all_boxes_sorted[:10]):
            x1, y1, x2, y2, conf, class_id = box
            size = f"{x2-x1}x{y2-y1}"
            class_name = loader.class_names[class_id]
            print(f"  {i+1:<3} {x1:<5} {y1:<5} {x2:<5} {y2:<5} {conf:<7.4f} {class_name:<10} {size}")
        
        # Contar por rangos de confianza
        conf_ranges = {
            '>0.75': sum(1 for b in all_boxes_sorted if b[4] > 0.75),
            '0.5-0.75': sum(1 for b in all_boxes_sorted if 0.5 <= b[4] <= 0.75),
            '0.3-0.5': sum(1 for b in all_boxes_sorted if 0.3 <= b[4] < 0.5),
            '0.1-0.3': sum(1 for b in all_boxes_sorted if 0.1 <= b[4] < 0.3),
            '<0.1': sum(1 for b in all_boxes_sorted if b[4] < 0.1),
        }
        
        print(f"\n  Distribución de confianzas:")
        for range_name, count in conf_ranges.items():
            print(f"    {range_name}: {count}")
        
        # Mostrar tamaños de GT
        print(f"\n  Ground truth boxes (tamaños en imagen modelo):")
        for gt in item['boxes']:
            x1_scaled = int(gt['x1'] * IMG_WIDTH / item['orig_w'])
            y1_scaled = int(gt['y1'] * IMG_HEIGHT / item['orig_h'])
            x2_scaled = int(gt['x2'] * IMG_WIDTH / item['orig_w'])
            y2_scaled = int(gt['y2'] * IMG_HEIGHT / item['orig_h'])
            size = f"{x2_scaled-x1_scaled}x{y2_scaled-y1_scaled}"
            print(f"    {gt['class']}: {size} píxeles")
    
def main():
    """Main training pipeline - FIXED VERSION"""
    print("="*80)
    print("LISA Traffic Light DETECTION + CLASSIFICATION System")
    print("TensorFlow Version:", tf.__version__)
    print(f"Configuration: EPOCHS={EPOCHS}, BATCH_SIZE={BATCH_SIZE}")
    print("="*80)
    
    # [1/6] Load dataset with proper split
    print("\n[1/6] Loading dataset with sequence-aware split...")
    loader = LISADetectionDataLoader(DATASET_ROOT, ANNOTATIONS_ROOT)
    train_samples, val_samples, test_samples = loader.load_dataset()
    
    # [2/6] Create datasets (validate paths, add metadata)
    print("\n[2/6] Creating datasets...")
    train_items = loader.create_dataset(train_samples, apply_calibration=True)
    val_items = loader.create_dataset(val_samples, apply_calibration=False)
    test_items = loader.create_dataset(test_samples, apply_calibration=False)
    
    print(f"\nFinal dataset sizes:")
    print(f"  Train: {len(train_items)} ({100*len(train_items)/(len(train_items)+len(val_items)+len(test_items)):.1f}%)")
    print(f"  Val:   {len(val_items)} ({100*len(val_items)/(len(train_items)+len(val_items)+len(test_items)):.1f}%)")
    print(f"  Test:  {len(test_items)} ({100*len(test_items)/(len(train_items)+len(val_items)+len(test_items)):.1f}%)")
    
    if CONTINUE_FROM_CHECKPOINT:
        print(f"\n[3/6] MODO CONTINUACIÓN: Cargando desde {CHECKPOINT_PATH}")
        model = keras.models.load_model(
            CHECKPOINT_PATH,
            custom_objects={
                'detection_loss': detection_loss,
                'classification_precision': classification_precision
            },
            compile=False
        )
        print(f"Modelo cargado desde época {INITIAL_EPOCH}")
    else:
         # Create model
        print("\n[3/6] Creating detection model...")
        model = create_detection_model(num_classes=loader.num_classes)
        model.summary()
    
    # Train
    print("\n[4/6] Training model...")
    # history = train_model(model, train_items, val_items, loader, loader)
    history = train_model(
        model, train_items, val_items, loader, loader
    )

    # Convert to TFLite
    print("\n[5/6] Converting to TFLite...")
    tflite_path = convert_to_tflite(model, train_items, loader)
    
    # Test on the HELD-OUT test set
    print("\n[6/6] Testing on held-out test set...")
    
    # First test Keras model
    print("\n--- Testing Keras Model on Test Set ---")
    keras_test_results = []
    for item in test_items[:30]:  # Test on 30 samples
        img = loader.preprocess_image(item['img_path'], False)
        if img is None:
            continue
        preds = model.predict(np.expand_dims(img/255.0, axis=0), verbose=0)[0]
        boxes = decode_predictions(preds)
        boxes = non_max_suppression(boxes)
        keras_test_results.append({
            'filename': item['filename'],
            'boxes': boxes,
            'ground_truth_count': len(item['boxes']),  
            'predicted_count': len(boxes),          
            'gt_boxes': item['boxes'],
            'orig_w': item['orig_w'],
            'orig_h': item['orig_h'],
            'image': img
        })
    
    keras_aps, keras_map = evaluate_map(keras_test_results, loader.class_names, verbose=True)
    
    # Then test TFLite model
    print("\n--- Testing TFLite Model on Test Set ---")
    tflite_test_results = test_tflite_model(tflite_path, test_items, loader.class_names, num_samples=30)
    tflite_aps, tflite_map = evaluate_map(tflite_test_results, loader.class_names, verbose=True)

    # Visualize
    visualize_detections(keras_test_results, num_display=6)
    
    print("\n" + "="*80)
    print("✅ TRAINING COMPLETE!")
    print("="*80)
    print(f"Keras model mAP (test):  {keras_map:.3f}")
    print(f"TFLite model mAP (test): {tflite_map:.3f}")
    print(f"Model saved: {tflite_path}")
    print("="*80)


if __name__ == "__main__":
    main()