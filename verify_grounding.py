import sys
import os
from PIL import Image
import numpy as np

# Ensure current dir is in path
sys.path.append(os.getcwd())

from reid_level2_hierarchical import HierarchicalReID

def verify():
    print("Initializing ReID with Grounding DINO...")
    reid = HierarchicalReID(device="cpu") 
    
    img_path = "data/照片5.jpg"
    if not os.path.exists(img_path):
        print(f"Image {img_path} not found.")
        return

    print(f"Loading image {img_path}...")
    img = Image.open(img_path).convert("RGB")
    
    print("Running detection...")
    boxes, scores = reid.detect_boxes(img)
    
    print(f"Found {len(boxes)} boxes.")
    if len(boxes) > 0:
        print(f"Top 5 scores: {scores[:5]}")
        print(f"Top 5 boxes: {boxes[:5]}")
    else:
        print("No boxes found. Check threshold or model.")

if __name__ == "__main__":
    verify()
