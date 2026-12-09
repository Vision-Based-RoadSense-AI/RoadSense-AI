# training/evaluate.py
"""
Evaluation Script
=================
1. Model metrics  : mAP50, mAP50-95, Precision, Recall, F1
2. FPS benchmark  : measures inference speed
3. Scenario tests : rule-based decision engine validation

Usage:
    python training/evaluate.py --model models/best.pt --data training/dataset.yaml
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse, time, json
import numpy as np
from ultralytics import YOLO
from modules.decision_engine import DecisionEngine
from utils.logger import info

# ── Scenario definitions ──────────────────────────────────────
SCENARIOS = [
    {
        "name": "No hazard",
        "detections": [],
        "expected": "Proceed",
    },
    {
        "name": "Pedestrian very close center approaching",
        "detections": [{"class_name":"Pedestrian","track_id":1,
                         "risk_score":88,"risk_level":"Critical",
                         "distance":"Very Close","motion":"Approaching",
                         "position":"Center","severity":"-",
                         "confidence":0.92,"x1":300,"y1":100,"x2":500,"y2":600}],
        "expected": "Brake Immediately",
    },
    {
        "name": "Pothole at medium distance",
        "detections": [{"class_name":"Pothole","track_id":3,
                         "risk_score":65,"risk_level":"High",
                         "distance":"Medium","motion":"Stationary",
                         "position":"Center","severity":"Medium",
                         "confidence":0.80,"x1":200,"y1":400,"x2":450,"y2":550}],
        "expected": "Slow Down",
    },
    {
        "name": "Vehicle in center lane safe left",
        "detections": [{"class_name":"Vehicle","track_id":4,
                         "risk_score":62,"risk_level":"High",
                         "distance":"Close","motion":"Stationary",
                         "position":"Center","severity":"-",
                         "confidence":0.85,"x1":250,"y1":200,"x2":600,"y2":500}],
        "expected": "Change Lane",
    },
    {
        "name": "Low-risk vehicle far away",
        "detections": [{"class_name":"Vehicle","track_id":5,
                         "risk_score":25,"risk_level":"Low",
                         "distance":"Far","motion":"Moving Away",
                         "position":"Right","severity":"-",
                         "confidence":0.70,"x1":500,"y1":300,"x2":650,"y2":380}],
        "expected": "Maintain Lane",
    },
]

def run_scenario_tests():
    engine = DecisionEngine()
    print("\n" + "="*60)
    print("  Decision Engine — Scenario Tests")
    print("="*60)
    passed = 0
    for sc in SCENARIOS:
        result = engine.decide(sc["detections"])
        action = result["action"]
        ok     = action == sc["expected"]
        status = "✅ PASS" if ok else "❌ FAIL"
        if ok:
            passed += 1
        print(f"  {status}  [{sc['name']}]")
        if not ok:
            print(f"         Expected: {sc['expected']}")
            print(f"         Got     : {action}")
    print(f"\n  Result: {passed}/{len(SCENARIOS)} passed")
    print("="*60)
    return passed, len(SCENARIOS)

def run_model_eval(model_path, data_yaml):
    print(f"\n{'='*60}")
    print("  YOLOv11 Model Evaluation")
    print(f"{'='*60}")
    if not os.path.exists(model_path):
        print(f"  ⚠️  Model not found: {model_path}")
        print("  Train the model first: python training/train.py")
        return

    model   = YOLO(model_path)
    metrics = model.val(data=data_yaml, verbose=True)

    print(f"\n  mAP50      : {metrics.box.map50:.4f}")
    print(f"  mAP50-95   : {metrics.box.map:.4f}")
    print(f"  Precision  : {metrics.box.mp:.4f}")
    print(f"  Recall     : {metrics.box.mr:.4f}")
    p  = metrics.box.mp
    r  = metrics.box.mr
    f1 = 2*p*r/(p+r+1e-9)
    print(f"  F1 Score   : {f1:.4f}")

    # FPS benchmark
    import cv2
    dummy = np.zeros((640,640,3), dtype=np.uint8)
    N = 50
    t0 = time.perf_counter()
    for _ in range(N):
        model.predict(dummy, verbose=False)
    elapsed = time.perf_counter() - t0
    fps = N / elapsed
    print(f"  FPS (CPU/GPU benchmark, {N} frames): {fps:.1f}")
    print("="*60)

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="models/best.pt")
    p.add_argument("--data",  default="training/dataset.yaml")
    p.add_argument("--skip-model", action="store_true",
                   help="Only run scenario tests, skip model eval")
    return p.parse_args()

if __name__ == "__main__":
    args = parse_args()
    run_scenario_tests()
    if not args.skip_model:
        run_model_eval(args.model, args.data)
