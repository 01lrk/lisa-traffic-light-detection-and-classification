"""
LISA Traffic Light - TWO PHASE TRAINING with SSD-STYLE DETECTION
Phase 1: Classification on crops → Phase 2: SSD Detection with transferred backbone

SSD (Single Shot MultiBox Detector) uses:
- Multiple feature maps at different scales
- Fixed default boxes (not grid-relative like YOLO)
- Direct coordinate regression [cx, cy, w, h]
- Multibox loss: Localization (smooth L1) + Classification (softmax)
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
import cv2
import os
import random
from pathlib import Path
import matplotlib.pyplot as plt
from datetime import datetime

# ============================================================================
# CONFIGURATION
# ============================================================================
IMG_HEIGHT = 240
IMG_WIDTH = 320
CROP_SIZE = 64  # Classification crops

# SSD Configuration (NOT YOLO)
NUM_DEFAULT_BOXES = 4  # Per location (different aspect ratios)
FEATURE_MAP_SIZES = [(30, 40), (15, 20), (8, 10)]  # Multi-scale detection
MIN_SCALE = 0.1
MAX_SCALE = 0.9

BATCH_SIZE_PHASE1 = 32  # Classification
BATCH_SIZE_PHASE2 = 8   # Detection
PHASE1_EPOCHS = 30
PHASE2_EPOCHS = 50
MIN_PADDING_PCT = 0.05
MAX_PADDING_PCT = 0.15

DATASET_ROOT = "LISA Traffic Light Dataset"
ANNOTATIONS_ROOT = os.path.join(DATASET_ROOT, "Annotations", "Annotations")

# SSD Default boxes (aspect ratios)
ASPECT_RATIOS = [1.0, 2.0, 0.5, 3.0]  # Square, wide, tall, very wide

# ============================================================================
# SSD DEFAULT BOXES GENERATION
# ============================================================================
def generate_ssd_default_boxes():
    """
    Generate SSD default boxes for each feature map
    Returns: List of (cx, cy, w, h) normalized to [0, 1]
    """
    default_boxes = []
    
    num_feature_maps = len(FEATURE_MAP_SIZES)
    
    for k, (fmap_h, fmap_w) in enumerate(FEATURE_MAP_SIZES):
        # Scale for this feature map
        scale = MIN_SCALE + (MAX_SCALE - MIN_SCALE) * k / (num_feature_maps - 1)
        
        for i in range(fmap_h):
            for j in range(fmap_w):
                # Center coordinates (normalized)
                cx = (j + 0.5) / fmap_w
                cy = (i + 0.5) / fmap_h
                
                # Generate boxes with different aspect ratios
                for ratio in ASPECT_RATIOS:
                    w = scale * np.sqrt(ratio)
                    h = scale / np.sqrt(ratio)
                    
                    default_boxes.append({
                        'cx': cx,
                        'cy': cy,
                        'w': w,
                        'h': h,
                        'fmap_idx': k,
                        'fmap_h': fmap_h,
                        'fmap_w': fmap_w,
                        'cell_i': i,
                        'cell_j': j
                    })
    
    print(f"Generated {len(default_boxes)} SSD default boxes across {num_feature_maps} feature maps")
    return default_boxes

# ============================================================================
# AUGMENTATION
# ============================================================================
def apply_realistic_camera_augmentation(image, add_noise=True):
    """Camera-realistic augmentation for OV2640"""
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    
    image = image.astype(np.float32) / 255.0
    
    # Exposure
    if random.random() < 0.6:
        gamma = random.uniform(0.6, 2.0)
        image = np.power(image, 1.0 / gamma)
    
    # White balance
    if random.random() < 0.7:
        r_shift = random.uniform(0.85, 1.15)
        g_shift = random.uniform(0.85, 1.15)
        b_shift = random.uniform(0.85, 1.15)
        color_matrix = np.array([
            [r_shift, 0, 0],
            [0, g_shift, 0],
            [0, 0, b_shift]
        ], dtype=np.float32)
        image = np.dot(image, color_matrix.T)
        image = np.clip(image, 0, 1)
    
    # HSV
    if random.random() < 0.5:
        image_uint8 = (image * 255).astype(np.uint8)
        hsv = cv2.cvtColor(image_uint8, cv2.COLOR_RGB2HSV).astype(np.float32) / 255.0
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * random.uniform(0.7, 1.3), 0, 1)
        hsv[:, :, 2] = np.clip(hsv[:, :, 2] * random.uniform(0.8, 1.2), 0, 1)
        if random.random() < 0.3:
            hue_shift = random.uniform(-0.05, 0.05)
            hsv[:, :, 0] = np.mod(hsv[:, :, 0] + hue_shift, 1.0)
        hsv_uint8 = (hsv * 255).astype(np.uint8)
        image = cv2.cvtColor(hsv_uint8, cv2.COLOR_HSV2RGB).astype(np.float32) / 255.0
    
    # Noise
    if add_noise and random.random() < 0.5:
        noise = np.random.normal(0, random.uniform(0.005, 0.02), image.shape).astype(np.float32)
        image = np.clip(image + noise, 0, 1)
    
    # Blur
    if random.random() < 0.3:
        k = random.choice([3, 5])
        image_uint8 = (image * 255).astype(np.uint8)
        image = cv2.GaussianBlur(image_uint8, (k, k), 0).astype(np.float32) / 255.0
    
    return (image * 255).astype(np.uint8)

# ============================================================================
# DATA LOADER (Simplified - reuse original structure)
# ============================================================================
class LISADataLoader:
    """Minimal loader - delegates to original for dataset loading"""
    def __init__(self, dataset_root, annotations_root):
        self.dataset_root = dataset_root
        self.annotations_root = annotations_root
        self.class_names = ['go', 'goLeft', 'stop', 'stopLeft', 'warning', 'warningLeft']
        self.class_to_idx = {name: idx for idx, name in enumerate(self.class_names)}
        self.num_classes = len(self.class_names)
        
        # Import original loader for dataset parsing
        try:
            from light_model import LISADetectionDataLoader as OriginalLoader
            self.original_loader = OriginalLoader(dataset_root, annotations_root)
        except ImportError:
            print("Warning: Could not import original loader, will use basic implementation")
            self.original_loader = None
    
    def load_dataset(self):
        """Delegate to original loader"""
        if self.original_loader:
            return self.original_loader.load_dataset()
        else:
            raise NotImplementedError("Original loader not available")
    
    def create_dataset(self, samples, apply_calibration=False):
        """Add metadata to samples"""
        valid_data = []
        for item in samples:
            img_path = os.path.join(item['img_dir'], item['filename'])
            if not os.path.exists(img_path):
                continue
            
            img = cv2.imread(img_path)
            if img is None:
                continue
            
            orig_h, orig_w = img.shape[:2]
            item['img_path'] = img_path
            item['orig_w'] = orig_w
            item['orig_h'] = orig_h
            item['apply_calibration'] = apply_calibration
            valid_data.append(item)
        
        return valid_data

# ============================================================================
# PHASE 1: CLASSIFICATION DATA GENERATOR
# ============================================================================
class ClassificationCropGenerator:
    """Extract and augment traffic light crops for classification"""
    
    def __init__(self, loader):
        self.loader = loader
        self.class_to_idx = loader.class_to_idx
        self.num_classes = loader.num_classes
    
    def extract_crops_from_data(self, data_samples, augment=False, max_crops=50000):
        """Extract all crops from dataset samples"""
        crops = []
        
        print(f"Extracting crops (augment={augment}, max={max_crops})...")
        
        for idx, item in enumerate(data_samples):
            if len(crops) >= max_crops:
                break
                
            if idx % 500 == 0:
                print(f"  Processed {idx} images, extracted {len(crops)} crops")
            
            img_path = item['img_path']
            if not os.path.exists(img_path):
                continue
            
            img = cv2.imread(img_path)
            if img is None:
                continue
            
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            orig_h, orig_w = img.shape[:2]
            
            for box in item['boxes']:
                if box['class'] not in self.class_to_idx:
                    continue
                
                box_w = box['x2'] - box['x1']
                box_h = box['y2'] - box['y1']
                
                if box_w < 8 or box_h < 8:
                    continue
                
                # Random padding (5-15% for train, fixed 10% for val)
                if augment:
                    padding_pct = random.uniform(MIN_PADDING_PCT, MAX_PADDING_PCT)
                else:
                    padding_pct = 0.10
                
                pad_w = int(box_w * padding_pct)
                pad_h = int(box_h * padding_pct)
                
                x1 = max(0, box['x1'] - pad_w)
                y1 = max(0, box['y1'] - pad_h)
                x2 = min(orig_w, box['x2'] + pad_w)
                y2 = min(orig_h, box['y2'] + pad_h)
                
                crop = img[y1:y2, x1:x2]
                
                if crop.size == 0 or crop.shape[0] < 4 or crop.shape[1] < 4:
                    continue
                
                # Augmentation for training
                if augment:
                    crop = apply_realistic_camera_augmentation(crop, add_noise=True)
                    
                    if random.random() < 0.3:
                        crop = cv2.flip(crop, 1)
                    
                    if random.random() < 0.2:
                        angle = random.uniform(-8, 8)
                        h, w = crop.shape[:2]
                        M = cv2.getRotationMatrix2D((w//2, h//2), angle, 1.0)
                        crop = cv2.warpAffine(crop, M, (w, h))
                
                crop_resized = cv2.resize(crop, (CROP_SIZE, CROP_SIZE))
                
                crops.append({
                    'image': crop_resized,
                    'class_id': self.class_to_idx[box['class']],
                    'class_name': box['class']
                })
        
        print(f"✓ Extracted {len(crops)} crops total")
        
        # Class distribution
        class_counts = {}
        for crop in crops:
            cls = crop['class_name']
            class_counts[cls] = class_counts.get(cls, 0) + 1
        
        print(f"Class distribution: {class_counts}")
        return crops
    
    def create_batch_generator(self, crops, batch_size, shuffle=True):
        """Batch generator from extracted crops"""
        indices = np.arange(len(crops))
        
        while True:
            if shuffle:
                np.random.shuffle(indices)
            
            for start in range(0, len(crops), batch_size):
                batch_idx = indices[start:start + batch_size]
                
                batch_images = []
                batch_labels = []
                
                for idx in batch_idx:
                    crop = crops[idx]
                    batch_images.append(crop['image'] / 255.0)
                    batch_labels.append(crop['class_id'])
                
                if len(batch_images) > 0:
                    yield (
                        np.array(batch_images, dtype=np.float32),
                        tf.keras.utils.to_categorical(batch_labels, self.num_classes)
                    )

# ============================================================================
# PHASE 2: SSD DETECTION DATA GENERATOR
# ============================================================================
class SSDDetectionGenerator:
    """SSD-style detection data generator"""
    
    def __init__(self, loader, default_boxes):
        self.loader = loader
        self.class_to_idx = loader.class_to_idx
        self.num_classes = loader.num_classes
        self.default_boxes = default_boxes
        self.num_boxes = len(default_boxes)
    
    def compute_iou(self, box1, box2):
        """IoU between two boxes [cx, cy, w, h]"""
        # Convert to corners
        x1_min = box1['cx'] - box1['w'] / 2
        y1_min = box1['cy'] - box1['h'] / 2
        x1_max = box1['cx'] + box1['w'] / 2
        y1_max = box1['cy'] + box1['h'] / 2
        
        x2_min = box2[0] - box2[2] / 2
        y2_min = box2[1] - box2[3] / 2
        x2_max = box2[0] + box2[2] / 2
        y2_max = box2[1] + box2[3] / 2
        
        # Intersection
        xi_min = max(x1_min, x2_min)
        yi_min = max(y1_min, y2_min)
        xi_max = min(x1_max, x2_max)
        yi_max = min(y1_max, y2_max)
        
        inter_area = max(0, xi_max - xi_min) * max(0, yi_max - yi_min)
        
        # Union
        box1_area = box1['w'] * box1['h']
        box2_area = box2[2] * box2[3]
        union_area = box1_area + box2_area - inter_area
        
        return inter_area / union_area if union_area > 0 else 0
    
    def encode_ssd_targets(self, gt_boxes, img_width, img_height, iou_threshold=0.5):
        """
        SSD-style encoding: match GT boxes to default boxes
        
        Returns:
            targets: [num_default_boxes, 4 + 1 + num_classes]
                     [Δcx, Δcy, Δw, Δh, objectness, class_0, ..., class_N]
        """
        targets = np.zeros((self.num_boxes, 4 + 1 + self.num_classes), dtype=np.float32)
        
        for gt in gt_boxes:
            if gt['class'] not in self.class_to_idx:
                continue
            
            box_w = gt['x2'] - gt['x1']
            box_h = gt['y2'] - gt['y1']
            
            if box_w < 3 or box_h < 3:
                continue
            
            # Normalize GT box to [0, 1]
            gt_cx = ((gt['x1'] + gt['x2']) / 2) / img_width
            gt_cy = ((gt['y1'] + gt['y2']) / 2) / img_height
            gt_w = box_w / img_width
            gt_h = box_h / img_height
            
            gt_normalized = [gt_cx, gt_cy, gt_w, gt_h]
            
            # Find best matching default box
            best_iou = 0
            best_idx = -1
            
            for idx, dbox in enumerate(self.default_boxes):
                iou = self.compute_iou(dbox, gt_normalized)
                if iou > best_iou:
                    best_iou = iou
                    best_idx = idx
            
            # If IoU is sufficient, encode as positive
            if best_iou >= iou_threshold and best_idx >= 0:
                dbox = self.default_boxes[best_idx]
                
                # SSD offset encoding (variance = 0.1 for center, 0.2 for size)
                var_center = 0.1
                var_size = 0.2
                
                delta_cx = (gt_cx - dbox['cx']) / (dbox['w'] * var_center)
                delta_cy = (gt_cy - dbox['cy']) / (dbox['h'] * var_center)
                delta_w = np.log(gt_w / (dbox['w'] + 1e-8)) / var_size
                delta_h = np.log(gt_h / (dbox['h'] + 1e-8)) / var_size
                
                # Encode
                targets[best_idx, 0] = delta_cx
                targets[best_idx, 1] = delta_cy
                targets[best_idx, 2] = delta_w
                targets[best_idx, 3] = delta_h
                targets[best_idx, 4] = 1.0  # Objectness
                
                class_idx = self.class_to_idx[gt['class']]
                targets[best_idx, 5 + class_idx] = 1.0
        
        return targets
    
    def preprocess_image(self, img_path, apply_augmentation=False):
        """Load and preprocess image"""
        img = cv2.imread(img_path)
        if img is None:
            return None
        
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (IMG_WIDTH, IMG_HEIGHT))
        
        if apply_augmentation:
            img = apply_realistic_camera_augmentation(img, add_noise=True)
            
            if random.random() < 0.3:
                k = random.choice([3, 5])
                img = cv2.GaussianBlur(img, (k, k), 0)
        
        return img
    
    def create_generator(self, data, batch_size, augment=False):
        """Batch generator for SSD detection"""
        indices = np.arange(len(data))
        
        while True:
            if augment:
                np.random.shuffle(indices)
            
            for start in range(0, len(data), batch_size):
                batch_idx = indices[start:start + batch_size]
                
                batch_images = []
                batch_targets = []
                
                for idx in batch_idx:
                    item = data[idx]
                    
                    img = self.preprocess_image(item['img_path'], apply_augmentation=augment)
                    if img is None:
                        continue
                    
                    target = self.encode_ssd_targets(item['boxes'], item['orig_w'], item['orig_h'])
                    
                    batch_images.append(img / 255.0)
                    batch_targets.append(target)
                
                if len(batch_images) > 0:
                    yield (
                        np.array(batch_images, dtype=np.float32),
                        np.array(batch_targets, dtype=np.float32)
                    )

# ============================================================================
# MODELS
# ============================================================================
def create_classification_model(num_classes=6):
    """Phase 1: Pure classification on crops"""
    inputs = keras.Input(shape=(CROP_SIZE, CROP_SIZE, 3))
    
    # MobileNetV2 backbone
    backbone = keras.applications.MobileNetV2(
        input_shape=(CROP_SIZE, CROP_SIZE, 3),
        include_top=False,
        weights='imagenet',
        alpha=0.35
    )
    
    backbone.trainable = True
    for layer in backbone.layers[:-30]:
        layer.trainable = False
    
    x = backbone(inputs)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    
    model = keras.Model(inputs, outputs, name='classifier')
    return model, backbone

def create_ssd_detector(backbone_weights_path, num_classes=6, num_default_boxes=None):
    """
    Phase 2: SSD-style detector with multi-scale feature maps
    
    Architecture:
    - Base network: MobileNetV2 (transferred from Phase 1)
    - Multi-scale feature maps at 3 levels
    - Each location predicts: [Δcx, Δcy, Δw, Δh, conf, class_0, ..., class_N]
    """
    if num_default_boxes is None:
        num_default_boxes = len(generate_ssd_default_boxes())
    
    inputs = keras.Input(shape=(IMG_HEIGHT, IMG_WIDTH, 3))
    
    # Load classification model to extract backbone
    print("Loading classification model...")
    classification_model = keras.models.load_model(backbone_weights_path)
    
    # Extract MobileNetV2
    backbone_layer = None
    for layer in classification_model.layers:
        if 'mobilenetv2' in layer.name.lower():
            backbone_layer = layer
            break
    
    if backbone_layer is None:
        raise ValueError("Could not find MobileNetV2 in classification model")
    
    # Create new backbone with transferred weights
    backbone = keras.applications.MobileNetV2(
        input_shape=(IMG_HEIGHT, IMG_WIDTH, 3),
        include_top=False,
        weights=None,
        alpha=0.35
    )
    
    # Transfer weights
    print("Transferring backbone weights...")
    for src_layer, dst_layer in zip(backbone_layer.layers, backbone.layers):
        if len(src_layer.get_weights()) > 0:
            try:
                dst_layer.set_weights(src_layer.get_weights())
            except:
                pass
    
    backbone.trainable = False  # Freeze initially
    
    # Extract multi-scale features
    base_features = backbone(inputs, training=False)
    
    # Feature pyramid
    # Level 1: High resolution (30x40)
    feat1 = layers.Conv2D(128, 3, padding='same', activation='relu')(base_features)
    feat1 = layers.Resizing(30, 40)(feat1)
    
    # Level 2: Medium resolution (15x20)
    feat2 = layers.Conv2D(128, 3, strides=2, padding='same', activation='relu')(feat1)
    
    # Level 3: Low resolution (8x10)
    feat3 = layers.Conv2D(128, 3, strides=2, padding='same', activation='relu')(feat2)
    
    # Prediction heads for each level
    def create_prediction_head(features, num_boxes_per_location, name_suffix):
        """Create SSD prediction head"""
        # Predict: [Δcx, Δcy, Δw, Δh, objectness, class_probs...]
        num_outputs = num_boxes_per_location * (4 + 1 + num_classes)
        
        x = layers.Conv2D(128, 3, padding='same', activation='relu')(features)
        x = layers.Conv2D(num_outputs, 1, padding='same')(x)
        
        # Flatten spatial dimensions
        x = layers.Reshape((-1, 4 + 1 + num_classes), name=f'predictions_{name_suffix}')(x)
        return x
    
    # Create predictions for each level
    pred1 = create_prediction_head(feat1, NUM_DEFAULT_BOXES, 'level1')
    pred2 = create_prediction_head(feat2, NUM_DEFAULT_BOXES, 'level2')
    pred3 = create_prediction_head(feat3, NUM_DEFAULT_BOXES, 'level3')
    
    # Concatenate all predictions
    all_predictions = layers.Concatenate(axis=1, name='all_predictions')([pred1, pred2, pred3])
    
    model = keras.Model(inputs, all_predictions, name='ssd_detector')
    
    print(f"✓ SSD detector created with {all_predictions.shape[1]} default boxes")
    return model, backbone

# ============================================================================
# SSD MULTIBOX LOSS
# ============================================================================
def ssd_multibox_loss(y_true, y_pred, num_classes=6, neg_pos_ratio=3.0):
    """
    SSD Multibox Loss = Localization Loss (Smooth L1) + Classification Loss (Softmax)
    
    Args:
        y_true: [batch, num_boxes, 4 + 1 + num_classes]
        y_pred: [batch, num_boxes, 4 + 1 + num_classes]
    """
    epsilon = 1e-7
    
    # Split predictions
    loc_true = y_true[..., 0:4]  # [Δcx, Δcy, Δw, Δh]
    obj_true = y_true[..., 4:5]  # Objectness
    cls_true = y_true[..., 5:]   # Classes
    
    loc_pred = y_pred[..., 0:4]
    obj_pred_logits = y_pred[..., 4:5]
    cls_pred_logits = y_pred[..., 5:]
    
    obj_pred = tf.sigmoid(obj_pred_logits)
    
    # Positive/negative masks
    pos_mask = tf.cast(obj_true > 0.5, tf.float32)
    neg_mask = 1 - pos_mask
    
    num_pos = tf.reduce_sum(pos_mask) + epsilon
    num_neg = tf.reduce_sum(neg_mask) + epsilon
    
    # ========== LOCALIZATION LOSS (Smooth L1) ==========
    # Only on positive boxes
    loc_diff = loc_pred - loc_true
    loc_loss_per_box = tf.where(
        tf.abs(loc_diff) < 1.0,
        0.5 * tf.square(loc_diff),
        tf.abs(loc_diff) - 0.5
    )
    loc_loss = tf.reduce_sum(loc_loss_per_box, axis=-1, keepdims=True)  # Sum over 4 coords
    loc_loss = pos_mask * loc_loss
    loc_loss = tf.reduce_sum(loc_loss) / num_pos
    
    # ========== CONFIDENCE LOSS (Focal Loss) ==========
    # Positive samples
    alpha = 0.25
    gamma = 2.0
    
    pos_loss = -alpha * tf.pow(1 - obj_pred, gamma) * tf.math.log(obj_pred + epsilon)
    pos_loss = tf.reduce_sum(pos_mask * pos_loss) / num_pos
    
    # Negative samples (hard negative mining)
    neg_loss_per_box = -(1 - alpha) * tf.pow(obj_pred, gamma) * tf.math.log(1 - obj_pred + epsilon)
    neg_loss_per_box = tf.squeeze(neg_loss_per_box, axis=-1)  # [batch, num_boxes]
    
    # Hard negative mining: select top-K hardest negatives
    num_neg_to_select = tf.cast(num_pos * neg_pos_ratio, tf.int32)
    
    # Get top-K hard negatives
    neg_loss_values = neg_mask * neg_loss_per_box  # Mask positives
    top_k_neg_loss, _ = tf.nn.top_k(
        tf.reshape(neg_loss_values, [-1]),
        k=tf.minimum(num_neg_to_select, tf.shape(neg_loss_values)[1])
    )
    neg_loss = tf.reduce_sum(top_k_neg_loss) / (tf.cast(num_neg_to_select, tf.float32) + epsilon)
    
    conf_loss = pos_loss + 0.5 * neg_loss
    
    # ========== CLASSIFICATION LOSS (Softmax) ==========
    # Only on positive boxes
    cls_pred_softmax = tf.nn.softmax(cls_pred_logits, axis=-1)
    cls_loss = -tf.reduce_sum(cls_true * tf.math.log(cls_pred_softmax + epsilon), axis=-1, keepdims=True)
    cls_loss = pos_mask * cls_loss
    cls_loss = tf.reduce_sum(cls_loss) / num_pos
    
    # ========== TOTAL LOSS ==========
    # SSD paper weights: α_loc = 1.0, α_conf ~ 1.0
    total_loss = loc_loss + conf_loss + cls_loss
    
    return total_loss

# ============================================================================
# TRAINING PHASES
# ============================================================================
def train_phase1_classification(train_crops, val_crops, num_classes=6):
    """Phase 1: Train classifier on crops"""
    print("\n" + "="*80)
    print("PHASE 1: CLASSIFICATION TRAINING")
    print("="*80)
    
    model, backbone = create_classification_model(num_classes)
    
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy', keras.metrics.TopKCategoricalAccuracy(k=2, name='top2_acc')]
    )
    
    model.summary()
    
    callbacks = [
        keras.callbacks.EarlyStopping(monitor='val_accuracy', patience=8, restore_best_weights=True),
        keras.callbacks.ReduceLR