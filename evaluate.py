import numpy as np
import cv2
import os
import time
from sklearn.metrics import accuracy_score, precision_score, recall_score, jaccard_score
from dataset import Dataset
from segmentation import PixelRGBSVM, PixelRGBXYSVM, RegionSVM

RESULTS_DIR = 'results'

def compute_metrics(y_true, y_pred):
    """Computes Accuracy, Precision, Recall, IoU."""
    y_true = y_true.flatten()
    y_pred = y_pred.flatten()
    
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    iou = jaccard_score(y_true, y_pred, zero_division=0)
    
    return acc, prec, rec, iou

def evaluate_model(model_name, model, X_train, y_train, test_data, is_region=False):
    print(f"\n--- Evaluating {model_name} ---")
    
    # Train
    model.train(X_train, y_train)
    
    total_acc, total_prec, total_rec, total_iou = 0, 0, 0, 0
    total_inference_time = 0
    
    if not os.path.exists(RESULTS_DIR):
        os.makedirs(RESULTS_DIR)

    for i, test_item in enumerate(test_data):
        if is_region:
            img = test_item['image']
            mask = test_item['mask']
            # We didn't store filename in region dict, so use index
            basename = f"test_{i}.png"
        else:
            img, mask, basename = test_item # Unpack tuple

        # Inference
        start = time.time()
        if is_region:
            pred_mask = model.segment_image(img, n_segments=100)
        else:
            pred_mask = model.segment_image(img)
        end = time.time()
        
        inference_time = end - start
        total_inference_time += inference_time
        
        # Metrics
        acc, prec, rec, iou = compute_metrics(mask, pred_mask)
        total_acc += acc
        total_prec += prec
        total_rec += rec
        total_iou += iou

        # Save visual result (Green overlay for prediction)
        vis_img = img.copy()
        # Create green overlay where prediction is 1
        overlay = np.zeros_like(img)
        overlay[pred_mask == 1] = [0, 255, 0]
        
        # Blend
        cv2.addWeighted(overlay, 0.5, vis_img, 0.5, 0, vis_img)
        
        # Save
        save_path = os.path.join(RESULTS_DIR, f"{model_name}_{basename}")
        cv2.imwrite(save_path, vis_img)

    n_test = len(test_data)
    avg_acc = total_acc / n_test
    avg_prec = total_prec / n_test
    avg_rec = total_rec / n_test
    avg_iou = total_iou / n_test
    avg_time = total_inference_time / n_test

    print(f"Results for {model_name}:")
    print(f"  Accuracy:  {avg_acc:.4f}")
    print(f"  Precision: {avg_prec:.4f}")
    print(f"  Recall:    {avg_rec:.4f}")
    print(f"  IoU:       {avg_iou:.4f}")
    print(f"  Avg Inference Time: {avg_time:.4f}s")
    print(f"  Total Training Time: {model.training_time:.4f}s")
    
    return {
        'model': model_name,
        'accuracy': avg_acc,
        'precision': avg_prec,
        'recall': avg_rec,
        'iou': avg_iou,
        'train_time': model.training_time,
        'inference_time': avg_time
    }

def main():
    dataset = Dataset(target_size=(320, 240))
    print("Loading data...")
    dataset.load_data()
    
    if len(dataset.data) == 0:
        print("No data found. Exiting.")
        return

    results = []

    # 1. Pixel RGB (Baseline)
    print("\nPreparing Pixel RGB data...")
    X_train_rgb, y_train_rgb, test_data_rgb = dataset.get_pixel_features_rgb(train_split=0.7)
    
    # C Experiment
    print("\n--- Experiment: Effect of C (Pixel RGB) ---")
    for c_val in [0.1, 1.0, 10.0]:
        model_name = f"RGB_C_{c_val}"
        model = PixelRGBSVM(C=c_val, kernel='rbf')
        res = evaluate_model(model_name, model, X_train_rgb, y_train_rgb, test_data_rgb)
        res['param'] = f"C={c_val}"
        results.append(res)

    # Kernel Experiment
    print("\n--- Experiment: Effect of Kernel (Pixel RGB, C=1.0) ---")
    for kernel in ['linear', 'rbf']: # poly is often too slow
        if kernel == 'rbf': continue # Already run above with C=1.0
        model_name = f"RGB_Kernel_{kernel}"
        model = PixelRGBSVM(C=1.0, kernel=kernel)
        res = evaluate_model(model_name, model, X_train_rgb, y_train_rgb, test_data_rgb)
        res['param'] = f"K={kernel}"
        results.append(res)

    # 2. Pixel RGB + XY
    print("\n\n--- Comparison: RGB vs RGB+XY vs Region ---")
    print("Preparing Pixel RGB+XY data...")
    X_train_xy, y_train_xy, test_data_xy = dataset.get_pixel_features_rgbxy(train_split=0.7)
    model_xy = PixelRGBXYSVM(C=1.0, kernel='rbf')
    res_xy = evaluate_model("Pixel_RGBXY", model_xy, X_train_xy, y_train_xy, test_data_xy)
    res_xy['param'] = "Method=RGBXY"
    results.append(res_xy)
    
    # 3. Region Based
    print("\nPreparing Region-based data...")
    X_train_reg, y_train_reg, test_data_reg = dataset.get_superpixel_features(train_split=0.7, n_segments=100)
    model_reg = RegionSVM(C=1.0, kernel='rbf')
    res_reg = evaluate_model("Region_Based", model_reg, X_train_reg, y_train_reg, test_data_reg, is_region=True)
    res_reg['param'] = "Method=Region"
    results.append(res_reg)

    # Summary
    print("\n\n=== Final Results Summary ===")
    print(f"{'Model':<20} {'Param':<15} {'IoU':<10} {'Acc':<10} {'Prec':<10} {'Rec':<10} {'Time(Tr/Inf)'}")
    print("-" * 90)
    for res in results:
        param = res.get('param', '')
        print(f"{res['model']:<20} {param:<15} {res['iou']:.3f}      {res['accuracy']:.3f}      {res['precision']:.3f}      {res['recall']:.3f}      {res['train_time']:.2f}s / {res['inference_time']:.2f}s")

if __name__ == "__main__":
    main()
