"""
Standalone SSD Model Testing Script
Tests both Keras and TFLite models with proper SSD decoding
"""

import tensorflow as tf
from tensorflow import keras
import numpy as np
import cv2
import os
import random
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from datetime import datetime

# ============================================================================
# CONFIGURATION
# ============================================================================
KERAS_MODEL = "best_ssd_final.h5"
TFLITE_MODEL = "traffic_detector_ssd.tflite"
DATASET_ROOT = "LISA Traffic Light Dataset"
ANNOTATIONS_ROOT = os.path.join(DATASET_ROOT, "Annotations", "Annotations")

IMG_HEIGHT = 240
IMG_WIDTH = 320
CONF_THRESHOLD = 0.3
IOU_THRESHOLD_NMS = 0.3
CLASS_NAMES = ['go', 'goLeft', 'stop', 'stopLeft', 'warning', 'warningLeft']

# SSD configuration
FEATURE_MAP_SIZES = [(30, 40), (15, 20), (8, 10)]
ASPECT_RATIOS = [1.0, 2.0, 0.5, 3.0]
MIN_SCALE = 0.1
MAX_SCALE = 0.9

# ============================================================================
# SSD DEFAULT BOXES (must match training)
# ============================================================================
def generate_ssd_default_boxes():
    """Generate SSD default boxes - MUST match training exactly"""
    default_boxes = []
    num_feature_maps = len(FEATURE_MAP_SIZES)
    
    for k, (fmap_h, fmap_w) in enumerate(FEATURE_MAP_SIZES):
        scale = MIN_SCALE + (MAX_SCALE - MIN_SCALE) * k / (num_feature_maps - 1)
        
        for i in range(fmap_h):
            for j in range(fmap_w):
                cx = (j + 0.5) / fmap_w
                cy = (i + 0.5) / fmap_h
                
                for ratio in ASPECT_RATIOS:
                    w = scale * np.sqrt(ratio)
                    h = scale / np.sqrt(ratio)
                    
                    default_boxes.append({
                        'cx': cx, 'cy': cy, 'w': w, 'h': h
                    })
    
    return default_boxes

DEFAULT_BOXES = generate_ssd_default_boxes()
print(f"✓ Generated {len(DEFAULT_BOXES)} SSD default boxes")

# ============================================================================
# DATA LOADING
# ============================================================================
def normalize_class_name(raw_class):
    """Normalize class names"""
    class_mapping = {
        'go': 'go', 'goLeft': 'goLeft', 'go_forward': 'go',
        'go_traffic_light': 'go', 'goLeft_traffic_light': 'goLeft',
        'stop': 'stop', 'stopLeft': 'stopLeft',
        'stop_traffic_light': 'stop', 'stopLeft_traffic_light': 'stopLeft',
        'warning': 'warning', 'warningLeft': 'warningLeft',
        'warning_traffic_light': 'warning', 'warningLeft_traffic_light': 'warningLeft',
    }
    
    clean = str(raw_class).strip().lower().replace(' ', '').replace('-', '')
    
    for original, mapped in class_mapping.items():
        if clean == original.lower().replace('_', ''):
            return mapped
    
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
    
    return None

def load_test_images(num_samples=30):
    """Load test images from LISA dataset"""
    test_data = []
    
    test_sequences = ['daySequence1', 'daySequence2', 'nightSequence1', 'nightSequence2',
                      'sample-dayClip6', 'sample-nightClip1']
    
    for seq in test_sequences:
        seq_path = os.path.join(ANNOTATIONS_ROOT, seq)
        if not os.path.exists(seq_path):
            continue
        
        csv_path = os.path.join(seq_path, "frameAnnotationsBOX.csv")
        if not os.path.exists(csv_path):
            continue
        
        df = pd.read_csv(csv_path, delimiter=';')
        
        grouped = {}
        for _, row in df.iterrows():
            filename = str(row['Filename']).split('/')[-1].split('\\')[-1]
            
            if filename not in grouped:
                grouped[filename] = []
            
            raw_class = str(row['Annotation tag']).strip()
            normalized_class = normalize_class_name(raw_class)
            
            if normalized_class and normalized_class in CLASS_NAMES:
                grouped[filename].append({
                    'x1': int(row['Upper left corner X']),
                    'y1': int(row['Upper left corner Y']),
                    'x2': int(row['Lower right corner X']),
                    'y2': int(row['Lower right corner Y']),
                    'class': normalized_class
                })
        
        img_dir = os.path.join(DATASET_ROOT, seq, seq, "frames")
        
        for filename, boxes in grouped.items():
            img_path = os.path.join(img_dir, filename)
            if os.path.exists(img_path):
                img = cv2.imread(img_path)
                if img is not None:
                    orig_h, orig_w = img.shape[:2]
                    test_data.append({
                        'img_path': img_path,
                        'filename': filename,
                        'boxes': boxes,
                        'orig_w': orig_w,
                        'orig_h': orig_h,
                        'sequence': seq
                    })
    
    print(f"✓ Found {len(test_data)} test images")
    return random.sample(test_data, min(num_samples, len(test_data)))

# ============================================================================
# SSD DECODING
# ============================================================================
def decode_ssd_predictions(predictions, conf_threshold=CONF_THRESHOLD):
    """
    Decode SSD predictions to bounding boxes
    
    Args:
        predictions: [num_boxes, 4 + 1 + num_classes]
                     [Δcx, Δcy, Δw, Δh, objectness, class_0...class_5]
    
    Returns:
        List of (x1, y1, x2, y2, confidence, class_id)
    """
    boxes = []
    
    for idx, pred in enumerate(predictions):
        # Objectness
        obj_conf = 1 / (1 + np.exp(-np.clip(pred[4], -10, 10)))
        
        if obj_conf < conf_threshold:
            continue
        
        # Get default box
        dbox = DEFAULT_BOXES[idx]
        
        # Decode location with SSD variance
        var_xy, var_wh = 0.1, 0.2
        
        cx = dbox['cx'] + pred[0] * dbox['w'] * var_xy
        cy = dbox['cy'] + pred[1] * dbox['h'] * var_xy
        w = dbox['w'] * np.exp(np.clip(pred[2] * var_wh, -3, 3))
        h = dbox['h'] * np.exp(np.clip(pred[3] * var_wh, -3, 3))
        
        # Convert to pixel coordinates
        x1 = int(np.clip((cx - w/2) * IMG_WIDTH, 0, IMG_WIDTH))
        y1 = int(np.clip((cy - h/2) * IMG_HEIGHT, 0, IMG_HEIGHT))
        x2 = int(np.clip((cx + w/2) * IMG_WIDTH, 0, IMG_WIDTH))
        y2 = int(np.clip((cy + h/2) * IMG_HEIGHT, 0, IMG_HEIGHT))
        
        if x2 <= x1 or y2 <= y1:
            continue
        
        # Classification (softmax)
        class_logits = np.clip(pred[5:], -10, 10)
        class_logits = class_logits - np.max(class_logits)
        class_probs = np.exp(class_logits) / np.sum(np.exp(class_logits))
        class_id = np.argmax(class_probs)
        class_conf = class_probs[class_id]
        
        confidence = obj_conf * class_conf
        
        boxes.append((x1, y1, x2, y2, confidence, int(class_id)))
    
    return boxes

def non_max_suppression(boxes, iou_threshold=IOU_THRESHOLD_NMS):
    """NMS with class-aware suppression"""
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
            
            # Same class: suppress if IoU high
            if box[5] == current[5]:
                if iou < iou_threshold:
                    filtered.append(box)
            # Different class: keep unless very high overlap
            else:
                if iou < 0.7:
                    filtered.append(box)
        
        boxes = filtered
    
    return keep

def compute_iou(box1, box2):
    """IoU calculation"""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    
    inter = max(0, x2-x1) * max(0, y2-y1)
    area1 = (box1[2]-box1[0]) * (box1[3]-box1[1])
    area2 = (box2[2]-box2[0]) * (box2[3]-box2[1])
    
    return inter / (area1 + area2 - inter) if (area1 + area2 - inter) > 0 else 0

# ============================================================================
# MODEL TESTING
# ============================================================================
def test_keras_model(test_data):
    """Test Keras SSD model"""
    print("\n" + "="*80)
    print("TESTING KERAS SSD MODEL")
    print("="*80)
    
    if not os.path.exists(KERAS_MODEL):
        print(f"❌ Keras model not found: {KERAS_MODEL}")
        return None
    
    try:
        model = keras.models.load_model(KERAS_MODEL, compile=False)
        print(f"✅ Loaded Keras model from {KERAS_MODEL}")
        print(f"   Input shape: {model.input_shape}")
        print(f"   Output shape: {model.output_shape}")
        print()
    except Exception as e:
        print(f"❌ Error loading Keras model: {e}")
        return None
    
    results = []
    
    for idx, item in enumerate(test_data):
        img = cv2.imread(item['img_path'])
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (IMG_WIDTH, IMG_HEIGHT))
        
        # Predict
        preds = model.predict(np.expand_dims(img/255.0, axis=0), verbose=0)[0]
        
        # Decode
        boxes = decode_ssd_predictions(preds, conf_threshold=CONF_THRESHOLD)
        boxes = non_max_suppression(boxes)
        
        # Count detections by class
        detections = {}
        for b in boxes:
            cls = CLASS_NAMES[b[5]]
            detections[cls] = detections.get(cls, 0) + 1
        
        # Visual output
        det_str = ', '.join([f"{k}:{v}" for k,v in detections.items()]) or "❌ NONE"
        match_icon = "✅" if len(boxes) > 0 else "⚠️"
        print(f"{match_icon} {idx+1:2d}. {item['filename']:35s} │ GT:{len(item['boxes']):2d} │ Pred:{len(boxes):2d} │ {det_str}")
        
        results.append({
            'filename': item['filename'],
            'boxes': boxes,
            'gt_boxes': item['boxes'],
            'orig_w': item['orig_w'],
            'orig_h': item['orig_h'],
            'img_path': item['img_path'],
            'sequence': item['sequence']
        })
    
    return results

def test_tflite_model(test_data):
    """Test TFLite SSD model"""
    print("\n" + "="*80)
    print("TESTING TFLITE SSD MODEL")
    print("="*80)
    
    if not os.path.exists(TFLITE_MODEL):
        print(f"❌ TFLite model not found: {TFLITE_MODEL}")
        return None
    
    try:
        interpreter = tf.lite.Interpreter(model_path=TFLITE_MODEL)
        interpreter.allocate_tensors()
        
        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()
        
        is_quantized = input_details[0]['dtype'] == np.uint8
        
        if is_quantized:
            input_scale, input_zero_point = input_details[0]['quantization']
            output_scale, output_zero_point = output_details[0]['quantization']
            print(f"✅ Loaded INT8 TFLite model from {TFLITE_MODEL}")
        else:
            print(f"✅ Loaded FLOAT32 TFLite model from {TFLITE_MODEL}")
        
        print(f"   Input shape: {input_details[0]['shape']}")
        print(f"   Output shape: {output_details[0]['shape']}")
        print()
    except Exception as e:
        print(f"❌ Error loading TFLite model: {e}")
        return None
    
    results = []
    
    for idx, item in enumerate(test_data):
        img = cv2.imread(item['img_path'])
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (IMG_WIDTH, IMG_HEIGHT))
        
        # Prepare input
        if is_quantized:
            input_data = (img.astype(np.float32) / input_scale + input_zero_point).astype(np.uint8)
            input_data = np.expand_dims(input_data, axis=0)
        else:
            input_data = np.expand_dims(img/255.0, axis=0).astype(np.float32)
        
        # Inference
        interpreter.set_tensor(input_details[0]['index'], input_data)
        interpreter.invoke()
        preds = interpreter.get_tensor(output_details[0]['index'])[0]
        
        # Dequantize
        if is_quantized:
            preds = (preds.astype(np.float32) - output_zero_point) * output_scale
        
        # Decode
        boxes = decode_ssd_predictions(preds, conf_threshold=CONF_THRESHOLD)
        boxes = non_max_suppression(boxes)
        
        # Count detections
        detections = {}
        for b in boxes:
            cls = CLASS_NAMES[b[5]]
            detections[cls] = detections.get(cls, 0) + 1
        
        det_str = ', '.join([f"{k}:{v}" for k,v in detections.items()]) or "❌ NONE"
        match_icon = "✅" if len(boxes) > 0 else "⚠️"
        print(f"{match_icon} {idx+1:2d}. {item['filename']:35s} │ GT:{len(item['boxes']):2d} │ Pred:{len(boxes):2d} │ {det_str}")
        
        results.append({
            'filename': item['filename'],
            'boxes': boxes,
            'gt_boxes': item['boxes'],
            'orig_w': item['orig_w'],
            'orig_h': item['orig_h'],
            'img_path': item['img_path'],
            'sequence': item['sequence']
        })
    
    return results

# ============================================================================
# METRICS
# ============================================================================
def calculate_metrics(results, model_name="Model"):
    """Calculate precision, recall, mAP"""
    if not results:
        return
    
    print(f"\n{'='*80}")
    print(f"{model_name} METRICS")
    print(f"{'='*80}")
    
    total_gt = sum(len(r['gt_boxes']) for r in results)
    total_pred = sum(len(r['boxes']) for r in results)
    
    # Match predictions to GT
    matches = 0
    class_matches = {cls: {'tp': 0, 'fp': 0, 'fn': 0} for cls in CLASS_NAMES}
    class_to_idx = {name: idx for idx, name in enumerate(CLASS_NAMES)}
    
    for r in results:
        matched_gt = set()
        
        for pred in r['boxes']:
            x1_p, y1_p, x2_p, y2_p, conf, cls_id_p = pred
            pred_class = CLASS_NAMES[cls_id_p]
            
            best_iou = 0
            best_gt_idx = -1
            
            for gt_idx, gt in enumerate(r['gt_boxes']):
                if gt_idx in matched_gt:
                    continue
                
                # Scale GT to model space
                x1_g = int(gt['x1'] * IMG_WIDTH / r['orig_w'])
                y1_g = int(gt['y1'] * IMG_HEIGHT / r['orig_h'])
                x2_g = int(gt['x2'] * IMG_WIDTH / r['orig_w'])
                y2_g = int(gt['y2'] * IMG_HEIGHT / r['orig_h'])
                
                gt_box = (x1_g, y1_g, x2_g, y2_g, 1.0, 0)
                iou = compute_iou(pred, gt_box)
                
                if iou > best_iou and gt['class'] == pred_class:
                    best_iou = iou
                    best_gt_idx = gt_idx
            
            if best_iou > 0.5:
                matches += 1
                matched_gt.add(best_gt_idx)
                class_matches[pred_class]['tp'] += 1
            else:
                class_matches[pred_class]['fp'] += 1
        
        # Count false negatives
        for gt_idx, gt in enumerate(r['gt_boxes']):
            if gt_idx not in matched_gt:
                class_matches[gt['class']]['fn'] += 1
    
    # Overall metrics
    recall = matches / total_gt if total_gt > 0 else 0
    precision = matches / total_pred if total_pred > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    
    print(f"\nOverall:")
    print(f"  Total GT boxes: {total_gt}")
    print(f"  Total predictions: {total_pred}")
    print(f"  Matches (IoU>0.5): {matches}")
    print(f"  Precision: {precision:.1%}")
    print(f"  Recall: {recall:.1%}")
    print(f"  F1-Score: {f1:.1%}")
    
    # Per-class metrics
    print(f"\nPer-class metrics:")
    print(f"{'Class':<12} {'TP':<5} {'FP':<5} {'FN':<5} {'Precision':<10} {'Recall':<10}")
    print("-" * 60)
    
    for cls in CLASS_NAMES:
        stats = class_matches[cls]
        tp, fp, fn = stats['tp'], stats['fp'], stats['fn']
        
        cls_precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        cls_recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        
        print(f"{cls:<12} {tp:<5} {fp:<5} {fn:<5} {cls_precision:<10.3f} {cls_recall:<10.3f}")
    
    print(f"{'='*80}\n")

# ============================================================================
# VISUALIZATION
# ============================================================================
def visualize_comparison(keras_results, tflite_results, num_samples=6):
    """Create side-by-side comparison"""
    if not keras_results or not tflite_results:
        return
    
    samples = random.sample(range(len(keras_results)), min(num_samples, len(keras_results)))
    
    fig, axes = plt.subplots(num_samples, 2, figsize=(16, 4*num_samples))
    if num_samples == 1:
        axes = axes.reshape(1, -1)
    
    for idx, sample_idx in enumerate(samples):
        keras_res = keras_results[sample_idx]
        tflite_res = tflite_results[sample_idx]
        
        # Load image
        img = cv2.imread(keras_res['img_path'])
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (IMG_WIDTH, IMG_HEIGHT))
        
        # Keras results
        ax = axes[idx, 0]
        ax.imshow(img)
        ax.set_title(f"KERAS - {keras_res['filename']}\nGT:{len(keras_res['gt_boxes'])} | Pred:{len(keras_res['boxes'])}", fontsize=10)
        
        # GT boxes (green)
        for gt in keras_res['gt_boxes']:
            x1 = int(gt['x1'] * IMG_WIDTH / keras_res['orig_w'])
            y1 = int(gt['y1'] * IMG_HEIGHT / keras_res['orig_h'])
            x2 = int(gt['x2'] * IMG_WIDTH / keras_res['orig_w'])
            y2 = int(gt['y2'] * IMG_HEIGHT / keras_res['orig_h'])
            rect = patches.Rectangle((x1, y1), x2-x1, y2-y1, linewidth=2, edgecolor='lime', facecolor='none')
            ax.add_patch(rect)
        
        # Predictions (red)
        for box in keras_res['boxes']:
            x1, y1, x2, y2, conf, cls_id = box
            rect = patches.Rectangle((x1, y1), x2-x1, y2-y1, linewidth=2, edgecolor='red', facecolor='none')
            ax.add_patch(rect)
            label = f"{CLASS_NAMES[cls_id]}:{conf:.2f}"
            ax.text(x1, y1-2, label, color='red', fontsize=8, bbox=dict(boxstyle='round', facecolor='white', alpha=0.9))
        ax.axis('off')
        
        # TFLite results
        ax = axes[idx, 1]
        ax.imshow(img)
        ax.set_title(f"TFLITE - {tflite_res['filename']}\nGT:{len(tflite_res['gt_boxes'])} | Pred:{len(tflite_res['boxes'])}", fontsize=10)
        
        # GT boxes (green)
        for gt in tflite_res['gt_boxes']:
            x1 = int(gt['x1'] * IMG_WIDTH / tflite_res['orig_w'])
            y1 = int(gt['y1'] * IMG_HEIGHT / tflite_res['orig_h'])
            x2 = int(gt['x2'] * IMG_WIDTH / tflite_res['orig_w'])
            y2 = int(gt['y2'] * IMG_HEIGHT / tflite_res['orig_h'])
            rect = patches.Rectangle((x1, y1), x2-x1, y2-y1, linewidth=2, edgecolor='lime', facecolor='none')
            ax.add_patch(rect)
        
        # Predictions (red)
        for box in tflite_res['boxes']:
            x1, y1, x2, y2, conf, cls_id = box
            rect = patches.Rectangle((x1, y1), x2-x1, y2-y1, linewidth=2, edgecolor='red', facecolor='none')
            ax.add_patch(rect)
            label = f"{CLASS_NAMES[cls_id]}:{conf:.2f}"
            ax.text(x1, y1-2, label, color='red', fontsize=8, bbox=dict(boxstyle='round', facecolor='white', alpha=0.9))
        ax.axis('off')
    
    plt.tight_layout()
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    filename = f'ssd_comparison-{timestamp}.png'
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    print(f"\n✓ Visualization saved: {filename}")
    plt.close()

# ============================================================================
# MAIN
# ============================================================================
def main():
    print("="*80)
    print("SSD MODEL TESTING SCRIPT")
    print("="*80)
    
    # Load test data
    print("\n[Loading test images...]")
    test_data = load_test_images(num_samples=50)
    
    if len(test_data) == 0:
        print("❌ No test data found!")
        return
    
    print(f"✓ Loaded {len(test_data)} test images")
    
    # Test Keras
    keras_results = test_keras_model(test_data)
    if keras_results:
        calculate_metrics(keras_results, "KERAS SSD")
    
    # Test TFLite
    tflite_results = test_tflite_model(test_data)
    if tflite_results:
        calculate_metrics(tflite_results, "TFLITE SSD")
    
    # Visualize
    if keras_results and tflite_results:
        print("\n[Creating comparison visualization...]")
        visualize_comparison(keras_results, tflite_results, num_samples=6)
    
    print("\n" + "="*80)
    print("✅ TESTING COMPLETE")
    print("="*80)

if __name__ == "__main__":
    main()
