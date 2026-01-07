"""
LISA Traffic Light - TWO PHASE TRAINING with SSD DETECTION
Phase 1: Classification → Phase 2: SSD (NOT YOLO)

Key SSD differences from YOLO:
- Fixed default boxes (not grid-relative)
- Multi-scale feature maps (30x40, 15x20, 8x10)
- Direct coordinate regression with variance encoding
- Multibox loss: Smooth L1 + Hard negative mining
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
import cv2
import random

# Import from original script
from light_model import (
    LISADetectionDataLoader,
    apply_realistic_camera_augmentation,
    DATASET_ROOT, ANNOTATIONS_ROOT,
    visualize_detections, compute_iou
)

# ============================================================================
# CONFIG
# ============================================================================
IMG_HEIGHT, IMG_WIDTH = 240, 320
CROP_SIZE = 64
NUM_DEFAULT_BOXES_PER_CELL = 4  # Different aspect ratios
FEATURE_MAP_SIZES = [(30, 40), (15, 20), (8, 10)]  # Multi-scale
ASPECT_RATIOS = [1.0, 2.0, 0.5, 3.0]  # square, wide, tall, very wide

BATCH_SIZE_PHASE1 = 32
BATCH_SIZE_PHASE2 = 8
PHASE1_EPOCHS = 30
PHASE2_EPOCHS = 50

# ============================================================================
# SSD DEFAULT BOXES
# ============================================================================
def generate_ssd_default_boxes():
    """Generate SSD-style default boxes across multiple scales"""
    default_boxes = []
    scales = [0.1, 0.3, 0.6]  # Small, medium, large
    
    for fmap_idx, (fmap_h, fmap_w) in enumerate(FEATURE_MAP_SIZES):
        scale = scales[fmap_idx]
        
        for i in range(fmap_h):
            for j in range(fmap_w):
                cx = (j + 0.5) / fmap_w
                cy = (i + 0.5) / fmap_h
                
                for ratio in ASPECT_RATIOS:
                    w = scale * np.sqrt(ratio)
                    h = scale / np.sqrt(ratio)
                    
                    default_boxes.append({
                        'cx': cx, 'cy': cy, 'w': w, 'h': h,
                        'fmap': fmap_idx, 'cell_i': i, 'cell_j': j
                    })
    
    print(f"✓ Generated {len(default_boxes)} SSD default boxes")
    return default_boxes

DEFAULT_BOXES = generate_ssd_default_boxes()

# ============================================================================
# PHASE 1: CLASSIFICATION
# ============================================================================
def extract_crops_with_padding(data_samples, class_to_idx, augment=False, max_crops=40000):
    """Extract crops with 5-15% random padding"""
    crops = []
    
    for idx, item in enumerate(data_samples):
        if len(crops) >= max_crops:
            break
        
        img = cv2.imread(item['img_path'])
        if img is None:
            continue
        
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        orig_h, orig_w = img.shape[:2]
        
        for box in item['boxes']:
            if box['class'] not in class_to_idx:
                continue
            
            box_w = box['x2'] - box['x1']
            box_h = box['y2'] - box['y1']
            
            if box_w < 8 or box_h < 8:
                continue
            
            # Random padding 5-15%
            pad_pct = random.uniform(0.05, 0.15) if augment else 0.10
            pad_w, pad_h = int(box_w * pad_pct), int(box_h * pad_pct)
            
            x1 = max(0, box['x1'] - pad_w)
            y1 = max(0, box['y1'] - pad_h)
            x2 = min(orig_w, box['x2'] + pad_w)
            y2 = min(orig_h, box['y2'] + pad_h)
            
            crop = img[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            
            # Augmentation
            if augment:
                crop = apply_realistic_camera_augmentation(crop, add_noise=True)
                if random.random() < 0.3:
                    crop = cv2.flip(crop, 1)
                if random.random() < 0.2:
                    angle = random.uniform(-8, 8)
                    h, w = crop.shape[:2]
                    M = cv2.getRotationMatrix2D((w//2, h//2), angle, 1.0)
                    crop = cv2.warpAffine(crop, M, (w, h))
            
            crop = cv2.resize(crop, (CROP_SIZE, CROP_SIZE))
            crops.append({
                'image': crop / 255.0,
                'class_id': class_to_idx[box['class']]
            })
    
    print(f"✓ Extracted {len(crops)} crops")
    return crops

def crop_batch_generator(crops, batch_size, num_classes, shuffle=True):
    """Batch generator for classification"""
    indices = np.arange(len(crops))
    
    while True:
        if shuffle:
            np.random.shuffle(indices)
        
        for start in range(0, len(crops), batch_size):
            batch_idx = indices[start:start + batch_size]
            
            X = np.array([crops[i]['image'] for i in batch_idx], dtype=np.float32)
            y = tf.keras.utils.to_categorical([crops[i]['class_id'] for i in batch_idx], num_classes)
            
            yield X, y

def create_classifier(num_classes=6):
    """Phase 1: Classification model"""
    inputs = keras.Input(shape=(CROP_SIZE, CROP_SIZE, 3))
    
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
    
    return keras.Model(inputs, outputs, name='classifier'), backbone

def train_classification(train_crops, val_crops, num_classes):
    """Train Phase 1"""
    print("\n" + "="*80)
    print("PHASE 1: CLASSIFICATION")
    print("="*80)
    
    model, _ = create_classifier(num_classes)
    model.compile(
        optimizer=keras.optimizers.Adam(0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    train_gen = crop_batch_generator(train_crops, BATCH_SIZE_PHASE1, num_classes, shuffle=True)
    val_gen = crop_batch_generator(val_crops, BATCH_SIZE_PHASE1, num_classes, shuffle=False)
    
    callbacks = [
        keras.callbacks.EarlyStopping(monitor='val_accuracy', patience=8, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=4, min_lr=1e-6),
        keras.callbacks.ModelCheckpoint('best_classifier.h5', monitor='val_accuracy', save_best_only=True)
    ]
    
    history = model.fit(
        train_gen,
        steps_per_epoch=len(train_crops) // BATCH_SIZE_PHASE1,
        validation_data=val_gen,
        validation_steps=len(val_crops) // BATCH_SIZE_PHASE1,
        epochs=PHASE1_EPOCHS,
        callbacks=callbacks
    )
    
    print(f"✓ Best val accuracy: {max(history.history['val_accuracy']):.3f}")
    return model

# ============================================================================
# PHASE 2: SSD DETECTION
# ============================================================================
def encode_ssd_target(gt_boxes, img_w, img_h, class_to_idx, iou_threshold=0.5):
    """SSD encoding: match GT to default boxes"""
    num_boxes = len(DEFAULT_BOXES)
    target = np.zeros((num_boxes, 4 + 1 + 6), dtype=np.float32)  # [Δcx, Δcy, Δw, Δh, obj, cls...]
    
    for gt in gt_boxes:
        if gt['class'] not in class_to_idx:
            continue
        
        gt_cx = ((gt['x1'] + gt['x2']) / 2) / img_w
        gt_cy = ((gt['y1'] + gt['y2']) / 2) / img_h
        gt_w = (gt['x2'] - gt['x1']) / img_w
        gt_h = (gt['y2'] - gt['y1']) / img_h
        
        # Find best matching default box
        best_iou = 0
        best_idx = -1
        
        for idx, dbox in enumerate(DEFAULT_BOXES):
            # IoU
            x1_d = dbox['cx'] - dbox['w'] / 2
            y1_d = dbox['cy'] - dbox['h'] / 2
            x2_d = dbox['cx'] + dbox['w'] / 2
            y2_d = dbox['cy'] + dbox['h'] / 2
            
            x1_g = gt_cx - gt_w / 2
            y1_g = gt_cy - gt_h / 2
            x2_g = gt_cx + gt_w / 2
            y2_g = gt_cy + gt_h / 2
            
            xi1 = max(x1_d, x1_g)
            yi1 = max(y1_d, y1_g)
            xi2 = min(x2_d, x2_g)
            yi2 = min(y2_d, y2_g)
            
            inter = max(0, xi2 - xi1) * max(0, yi2 - yi1)
            union = dbox['w'] * dbox['h'] + gt_w * gt_h - inter
            iou = inter / union if union > 0 else 0
            
            if iou > best_iou:
                best_iou = iou
                best_idx = idx
        
        if best_iou >= iou_threshold and best_idx >= 0:
            dbox = DEFAULT_BOXES[best_idx]
            
            # SSD variance encoding
            var_xy, var_wh = 0.1, 0.2
            
            delta_cx = (gt_cx - dbox['cx']) / (dbox['w'] * var_xy)
            delta_cy = (gt_cy - dbox['cy']) / (dbox['h'] * var_xy)
            delta_w = np.log(gt_w / (dbox['w'] + 1e-8)) / var_wh
            delta_h = np.log(gt_h / (dbox['h'] + 1e-8)) / var_wh
            
            target[best_idx, 0:4] = [delta_cx, delta_cy, delta_w, delta_h]
            target[best_idx, 4] = 1.0
            target[best_idx, 5 + class_to_idx[gt['class']]] = 1.0
    
    return target

def ssd_batch_generator(data, batch_size, class_to_idx, augment=False):
    """SSD detection batch generator"""
    indices = np.arange(len(data))
    
    while True:
        if augment:
            np.random.shuffle(indices)
        
        for start in range(0, len(data), batch_size):
            batch_idx = indices[start:start + batch_size]
            
            X_batch = []
            y_batch = []
            
            for idx in batch_idx:
                item = data[idx]
                
                img = cv2.imread(item['img_path'])
                if img is None:
                    continue
                
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                img = cv2.resize(img, (IMG_WIDTH, IMG_HEIGHT))
                
                if augment:
                    img = apply_realistic_camera_augmentation(img, add_noise=True)
                
                target = encode_ssd_target(item['boxes'], item['orig_w'], item['orig_h'], class_to_idx)
                
                X_batch.append(img / 255.0)
                y_batch.append(target)
            
            if len(X_batch) > 0:
                yield np.array(X_batch, dtype=np.float32), np.array(y_batch, dtype=np.float32)

def create_ssd_detector(classifier_path, num_classes=6):
    """Phase 2: SSD detector with transferred backbone"""
    
    # Load classifier
    classifier = keras.models.load_model(classifier_path)
    
    # Extract backbone
    backbone_layer = None
    for layer in classifier.layers:
        if 'mobilenetv2' in layer.name.lower():
            backbone_layer = layer
            break
    
    # Create new detector
    inputs = keras.Input(shape=(IMG_HEIGHT, IMG_WIDTH, 3))
    
    backbone = keras.applications.MobileNetV2(
        input_shape=(IMG_HEIGHT, IMG_WIDTH, 3),
        include_top=False,
        weights=None,
        alpha=0.35
    )
    
    # Transfer weights
    print("Transferring backbone weights...")
    for src, dst in zip(backbone_layer.layers, backbone.layers):
        if len(src.get_weights()) > 0:
            try:
                dst.set_weights(src.get_weights())
            except:
                pass
    
    backbone.trainable = False
    base = backbone(inputs, training=False)
    
    # Multi-scale feature maps
    feat1 = layers.Conv2D(128, 3, padding='same', activation='relu')(base)
    feat1 = layers.Resizing(30, 40)(feat1)
    
    feat2 = layers.Conv2D(128, 3, strides=2, padding='same', activation='relu')(feat1)
    
    feat3 = layers.Conv2D(128, 3, strides=2, padding='same', activation='relu')(feat2)
    
    # Prediction heads
    def pred_head(feat, name):
        x = layers.Conv2D(128, 3, padding='same', activation='relu')(feat)
        x = layers.Conv2D(NUM_DEFAULT_BOXES_PER_CELL * (4 + 1 + num_classes), 1, padding='same')(x)
        x = layers.Reshape((-1, 4 + 1 + num_classes), name=name)(x)
        return x
    
    pred1 = pred_head(feat1, 'pred1')
    pred2 = pred_head(feat2, 'pred2')
    pred3 = pred_head(feat3, 'pred3')
    
    outputs = layers.Concatenate(axis=1)([pred1, pred2, pred3])
    
    print(f"✓ SSD model created with {outputs.shape[1]} predictions")
    return keras.Model(inputs, outputs, name='ssd_detector'), backbone

def ssd_loss(y_true, y_pred):
    """SSD Multibox Loss with component tracking"""
    epsilon = 1e-7
    
    loc_true = y_true[..., 0:4]
    obj_true = y_true[..., 4:5]
    cls_true = y_true[..., 5:]
    
    loc_pred = y_pred[..., 0:4]
    obj_pred = tf.sigmoid(y_pred[..., 4:5])
    cls_pred_logits = y_pred[..., 5:]
    
    pos_mask = tf.cast(obj_true > 0.5, tf.float32)
    num_pos = tf.reduce_sum(pos_mask) + epsilon
    
    # Localization (Smooth L1)
    loc_diff = loc_pred - loc_true
    loc_loss = tf.where(
        tf.abs(loc_diff) < 1.0,
        0.5 * tf.square(loc_diff),
        tf.abs(loc_diff) - 0.5
    )
    loc_loss = pos_mask * tf.reduce_sum(loc_loss, axis=-1, keepdims=True)
    loc_loss = tf.reduce_sum(loc_loss) / num_pos
    
    # Confidence (Focal Loss)
    pos_loss = -0.25 * tf.pow(1 - obj_pred, 2.0) * tf.math.log(obj_pred + epsilon)
    pos_loss = tf.reduce_sum(pos_mask * pos_loss) / num_pos
    
    neg_loss = -0.75 * tf.pow(obj_pred, 2.0) * tf.math.log(1 - obj_pred + epsilon)
    neg_loss = tf.reduce_sum((1 - pos_mask) * neg_loss) / (tf.reduce_sum(1 - pos_mask) + epsilon)
    
    conf_loss = pos_loss + 0.5 * neg_loss
    
    # Classification (Softmax)
    cls_pred = tf.nn.softmax(cls_pred_logits, axis=-1)
    cls_loss = -tf.reduce_sum(cls_true * tf.math.log(cls_pred + epsilon), axis=-1, keepdims=True)
    cls_loss = tf.reduce_sum(pos_mask * cls_loss) / num_pos
    
    return loc_loss + conf_loss + cls_loss

# Custom metrics
def ssd_localization_loss(y_true, y_pred):
    """Track localization component"""
    epsilon = 1e-7
    loc_true = y_true[..., 0:4]
    loc_pred = y_pred[..., 0:4]
    obj_true = y_true[..., 4:5]
    pos_mask = tf.cast(obj_true > 0.5, tf.float32)
    num_pos = tf.reduce_sum(pos_mask) + epsilon
    
    loc_diff = loc_pred - loc_true
    loc_loss = tf.where(
        tf.abs(loc_diff) < 1.0,
        0.5 * tf.square(loc_diff),
        tf.abs(loc_diff) - 0.5
    )
    loc_loss = pos_mask * tf.reduce_sum(loc_loss, axis=-1, keepdims=True)
    return tf.reduce_sum(loc_loss) / num_pos

def ssd_confidence_loss(y_true, y_pred):
    """Track confidence component"""
    epsilon = 1e-7
    obj_true = y_true[..., 4:5]
    obj_pred = tf.sigmoid(y_pred[..., 4:5])
    pos_mask = tf.cast(obj_true > 0.5, tf.float32)
    num_pos = tf.reduce_sum(pos_mask) + epsilon
    
    pos_loss = -0.25 * tf.pow(1 - obj_pred, 2.0) * tf.math.log(obj_pred + epsilon)
    pos_loss = tf.reduce_sum(pos_mask * pos_loss) / num_pos
    
    neg_loss = -0.75 * tf.pow(obj_pred, 2.0) * tf.math.log(1 - obj_pred + epsilon)
    neg_loss = tf.reduce_sum((1 - pos_mask) * neg_loss) / (tf.reduce_sum(1 - pos_mask) + epsilon)
    
    return pos_loss + 0.5 * neg_loss

def ssd_classification_loss(y_true, y_pred):
    """Track classification component"""
    epsilon = 1e-7
    obj_true = y_true[..., 4:5]
    cls_true = y_true[..., 5:]
    cls_pred_logits = y_pred[..., 5:]
    pos_mask = tf.cast(obj_true > 0.5, tf.float32)
    num_pos = tf.reduce_sum(pos_mask) + epsilon
    
    cls_pred = tf.nn.softmax(cls_pred_logits, axis=-1)
    cls_loss = -tf.reduce_sum(cls_true * tf.math.log(cls_pred + epsilon), axis=-1, keepdims=True)
    return tf.reduce_sum(pos_mask * cls_loss) / num_pos

def ssd_objectness_accuracy(y_true, y_pred):
    """Object detection accuracy"""
    obj_true = y_true[..., 4:5]
    obj_pred = tf.sigmoid(y_pred[..., 4:5])
    
    pred_binary = tf.cast(obj_pred > 0.5, tf.float32)
    correct = tf.cast(tf.equal(pred_binary, obj_true), tf.float32)
    
    return tf.reduce_mean(correct)

def ssd_classification_accuracy(y_true, y_pred):
    """Classification accuracy on positive boxes"""
    obj_true = y_true[..., 4:5]
    cls_true = y_true[..., 5:]
    cls_pred_logits = y_pred[..., 5:]
    
    pos_mask = tf.cast(obj_true > 0.5, tf.float32)
    
    cls_true_idx = tf.argmax(cls_true, axis=-1)
    cls_pred_idx = tf.argmax(cls_pred_logits, axis=-1)
    
    correct = tf.cast(tf.equal(cls_true_idx, cls_pred_idx), tf.float32) * tf.squeeze(pos_mask, axis=-1)
    
    return tf.reduce_sum(correct) / (tf.reduce_sum(pos_mask) + 1e-7)

def ssd_positive_rate(y_true, y_pred):
    """Rate of positive predictions"""
    obj_pred = tf.sigmoid(y_pred[..., 4:5])
    pred_positive = tf.cast(obj_pred > 0.5, tf.float32)
    return tf.reduce_mean(pred_positive)

class SSDMetricsCallback(keras.callbacks.Callback):
    """Custom callback to monitor SSD metrics per epoch"""
    
    def __init__(self, val_data, class_to_idx, num_samples=100):
        super().__init__()
        self.val_data = val_data
        self.class_to_idx = class_to_idx
        self.num_samples = min(num_samples, len(val_data))
    
    def on_epoch_end(self, epoch, logs=None):
        # Sample validation data
        sample_indices = np.random.choice(len(self.val_data), self.num_samples, replace=False)
        
        total_gt_boxes = 0
        total_pred_boxes = 0
        correct_detections = 0
        
        for idx in sample_indices:
            item = self.val_data[idx]
            
            img = cv2.imread(item['img_path'])
            if img is None:
                continue
            
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (IMG_WIDTH, IMG_HEIGHT))
            img_normalized = np.expand_dims(img / 255.0, axis=0).astype(np.float32)
            
            # Predict
            preds = self.model.predict(img_normalized, verbose=0)[0]
            
            # Decode predictions
            pred_boxes = decode_ssd_predictions(preds, conf_threshold=0.5)
            
            # Count GT boxes
            gt_boxes = [b for b in item['boxes'] if b['class'] in self.class_to_idx]
            
            total_gt_boxes += len(gt_boxes)
            total_pred_boxes += len(pred_boxes)
            
            # Simple matching (IoU > 0.5)
            for pred in pred_boxes:
                for gt in gt_boxes:
                    gt_cx = ((gt['x1'] + gt['x2']) / 2) / item['orig_w']
                    gt_cy = ((gt['y1'] + gt['y2']) / 2) / item['orig_h']
                    gt_w = (gt['x2'] - gt['x1']) / item['orig_w']
                    gt_h = (gt['y2'] - gt['y1']) / item['orig_h']
                    
                    iou = compute_box_iou(pred[:4], [gt_cx, gt_cy, gt_w, gt_h])
                    
                    if iou > 0.5 and pred[5] == self.class_to_idx[gt['class']]:
                        correct_detections += 1
                        break
        
        # Compute metrics
        precision = correct_detections / (total_pred_boxes + 1e-7)
        recall = correct_detections / (total_gt_boxes + 1e-7)
        f1 = 2 * precision * recall / (precision + recall + 1e-7)
        
        print(f"\n[Epoch {epoch+1} Metrics]")
        print(f"  GT Boxes: {total_gt_boxes}")
        print(f"  Predicted Boxes: {total_pred_boxes}")
        print(f"  Correct Matches: {correct_detections}")
        print(f"  Precision: {precision:.3f}")
        print(f"  Recall: {recall:.3f}")
        print(f"  F1-Score: {f1:.3f}")

def decode_ssd_predictions(predictions, conf_threshold=0.5):
    """Decode SSD predictions to boxes"""
    boxes = []
    
    for idx, pred in enumerate(predictions):
        obj_conf = 1 / (1 + np.exp(-pred[4]))  # sigmoid
        
        if obj_conf < conf_threshold:
            continue
        
        dbox = DEFAULT_BOXES[idx]
        
        # Decode with variance
        var_xy, var_wh = 0.1, 0.2
        
        cx = dbox['cx'] + pred[0] * dbox['w'] * var_xy
        cy = dbox['cy'] + pred[1] * dbox['h'] * var_xy
        w = dbox['w'] * np.exp(pred[2] * var_wh)
        h = dbox['h'] * np.exp(pred[3] * var_wh)
        
        # Classification
        class_probs = np.exp(pred[5:] - np.max(pred[5:]))
        class_probs = class_probs / np.sum(class_probs)
        class_id = np.argmax(class_probs)
        class_conf = class_probs[class_id]
        
        confidence = obj_conf * class_conf
        
        boxes.append([cx, cy, w, h, confidence, class_id])
    
    return boxes

def compute_box_iou(box1, box2):
    """IoU between two boxes in [cx, cy, w, h] format"""
    x1_min = box1[0] - box1[2] / 2
    y1_min = box1[1] - box1[3] / 2
    x1_max = box1[0] + box1[2] / 2
    y1_max = box1[1] + box1[3] / 2
    
    x2_min = box2[0] - box2[2] / 2
    y2_min = box2[1] - box2[3] / 2
    x2_max = box2[0] + box2[2] / 2
    y2_max = box2[1] + box2[3] / 2
    
    xi_min = max(x1_min, x2_min)
    yi_min = max(y1_min, y2_min)
    xi_max = min(x1_max, x2_max)
    yi_max = min(y1_max, y2_max)
    
    inter = max(0, xi_max - xi_min) * max(0, yi_max - yi_min)
    union = box1[2] * box1[3] + box2[2] * box2[3] - inter
    
    return inter / union if union > 0 else 0

def train_ssd_detector(model, backbone, train_data, val_data, class_to_idx):
    """Train Phase 2 with comprehensive metrics"""
    print("\n" + "="*80)
    print("PHASE 2: SSD DETECTION")
    print("="*80)
    
    # Stage 1: Frozen backbone
    print("\n--- Stage 1: Frozen Backbone ---")
    model.compile(
        optimizer=keras.optimizers.Adam(0.0001, clipnorm=1.0),
        loss=ssd_loss,
        metrics=[
            ssd_localization_loss,
            ssd_confidence_loss,
            ssd_classification_loss,
            ssd_objectness_accuracy,
            ssd_classification_accuracy,
            ssd_positive_rate
        ]
    )
    
    train_gen = ssd_batch_generator(train_data, BATCH_SIZE_PHASE2, class_to_idx, augment=True)
    val_gen = ssd_batch_generator(val_data, BATCH_SIZE_PHASE2, class_to_idx, augment=False)
    
    callbacks_stage1 = [
        keras.callbacks.ModelCheckpoint(
            'best_ssd_frozen.h5', 
            monitor='val_ssd_classification_accuracy',
            save_best_only=True,
            mode='max',
            verbose=1
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=4,
            min_lr=1e-6,
            verbose=1
        ),
        SSDMetricsCallback(val_data, class_to_idx, num_samples=100),
        keras.callbacks.CSVLogger('training_stage1.csv')
    ]
    
    history1 = model.fit(
        train_gen,
        steps_per_epoch=len(train_data) // BATCH_SIZE_PHASE2,
        validation_data=val_gen,
        validation_steps=len(val_data) // BATCH_SIZE_PHASE2,
        epochs=15,
        callbacks=callbacks_stage1,
        verbose=1
    )
    
    # Stage 2: Unfreeze backbone
    print("\n--- Stage 2: Fine-tuning ---")
    backbone.trainable = True
    for layer in backbone.layers[:-30]:
        layer.trainable = False
    
    model.compile(
        optimizer=keras.optimizers.Adam(0.00003, clipnorm=1.0),
        loss=ssd_loss,
        metrics=[
            ssd_localization_loss,
            ssd_confidence_loss,
            ssd_classification_loss,
            ssd_objectness_accuracy,
            ssd_classification_accuracy,
            ssd_positive_rate
        ]
    )
    
    callbacks_stage2 = [
        keras.callbacks.EarlyStopping(
            monitor='val_ssd_classification_accuracy',
            patience=10,
            mode='max',
            restore_best_weights=True,
            verbose=1
        ),
        keras.callbacks.ModelCheckpoint(
            'best_ssd_final.h5',
            monitor='val_ssd_classification_accuracy',
            save_best_only=True,
            mode='max',
            verbose=1
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-7,
            verbose=1
        ),
        SSDMetricsCallback(val_data, class_to_idx, num_samples=150),
        keras.callbacks.CSVLogger('training_stage2.csv')
    ]
    
    history2 = model.fit(
        train_gen,
        steps_per_epoch=len(train_data) // BATCH_SIZE_PHASE2,
        validation_data=val_gen,
        validation_steps=len(val_data) // BATCH_SIZE_PHASE2,
        epochs=PHASE2_EPOCHS - 15,
        initial_epoch=15,
        callbacks=callbacks_stage2,
        verbose=1
    )
    
    print("✓ Phase 2 complete")
    return model, (history1, history2)

# ============================================================================
# MAIN
# ============================================================================
def main():
    print("="*80)
    print("TWO-PHASE TRAINING: Classification → SSD Detection")
    print("="*80)
    
    # Load dataset
    loader = LISADetectionDataLoader(DATASET_ROOT, ANNOTATIONS_ROOT)
    train_samples, val_samples, test_samples = loader.load_dataset()
    
    train_data = loader.create_dataset(train_samples, apply_calibration=True)
    val_data = loader.create_dataset(val_samples, apply_calibration=False)
    
    # Phase 1
    print("\n[PHASE 1] Extracting crops...")
    train_crops = extract_crops_with_padding(train_data, loader.class_to_idx, augment=True)
    val_crops = extract_crops_with_padding(val_data, loader.class_to_idx, augment=False, max_crops=8000)
    
    classifier = train_classification(train_crops, val_crops, loader.num_classes)
    
    # Phase 2
    print("\n[PHASE 2] Creating SSD detector...")
    detector, backbone = create_ssd_detector('best_classifier.h5', loader.num_classes)
    
    detector = train_ssd_detector(detector, backbone, train_data, val_data, loader.class_to_idx)
    
    # Plot training curves
    print("\n[Plotting training curves...]")
    plot_training_history(detector)
    
    print("\n" + "="*80)
    print("✅ TRAINING COMPLETE!")
    print("="*80)

def plot_training_history(model):
    """Plot training metrics"""
    import pandas as pd
    
    # Load training logs
    try:
        df1 = pd.read_csv('training_stage1.csv')
        df2 = pd.read_csv('training_stage2.csv')
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        
        # Combine histories
        epochs1 = df1['epoch'].values
        epochs2 = df2['epoch'].values + epochs1[-1] + 1
        
        # Loss components
        axes[0, 0].plot(epochs1, df1['loss'], 'b-', label='Train Loss (Stage 1)')
        axes[0, 0].plot(epochs2, df2['loss'], 'b--', label='Train Loss (Stage 2)')
        axes[0, 0].plot(epochs1, df1['val_loss'], 'r-', label='Val Loss (Stage 1)')
        axes[0, 0].plot(epochs2, df2['val_loss'], 'r--', label='Val Loss (Stage 2)')
        axes[0, 0].set_title('Total Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(True)
        
        # Localization loss
        axes[0, 1].plot(epochs1, df1['ssd_localization_loss'], 'b-')
        axes[0, 1].plot(epochs2, df2['ssd_localization_loss'], 'b--')
        axes[0, 1].set_title('Localization Loss')
        axes[0, 1].grid(True)
        
        # Confidence loss
        axes[0, 2].plot(epochs1, df1['ssd_confidence_loss'], 'b-')
        axes[0, 2].plot(epochs2, df2['ssd_confidence_loss'], 'b--')
        axes[0, 2].set_title('Confidence Loss')
        axes[0, 2].grid(True)
        
        # Classification loss
        axes[1, 0].plot(epochs1, df1['ssd_classification_loss'], 'b-')
        axes[1, 0].plot(epochs2, df2['ssd_classification_loss'], 'b--')
        axes[1, 0].set_title('Classification Loss')
        axes[1, 0].grid(True)
        
        # Accuracies
        axes[1, 1].plot(epochs1, df1['ssd_objectness_accuracy'], 'g-', label='Obj Acc')
        axes[1, 1].plot(epochs2, df2['ssd_objectness_accuracy'], 'g--')
        axes[1, 1].plot(epochs1, df1['ssd_classification_accuracy'], 'b-', label='Cls Acc')
        axes[1, 1].plot(epochs2, df2['ssd_classification_accuracy'], 'b--')
        axes[1, 1].set_title('Accuracies')
        axes[1, 1].legend()
        axes[1, 1].grid(True)
        
        # Positive rate
        axes[1, 2].plot(epochs1, df1['ssd_positive_rate'], 'b-')
        axes[1, 2].plot(epochs2, df2['ssd_positive_rate'], 'b--')
        axes[1, 2].set_title('Positive Prediction Rate')
        axes[1, 2].grid(True)
        
        plt.tight_layout()
        plt.savefig('training_curves.png', dpi=150)
        print("✓ Training curves saved to training_curves.png")
        plt.close()
        
    except Exception as e:
        print(f"Could not plot training curves: {e}")

if __name__ == "__main__":
    main()