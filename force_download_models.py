import os
import torch
from ultralytics import YOLO
from transformers import AutoImageProcessor, AutoModel

def force_download():
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Force downloading models on {device}...")

    yolo_id = "yolov8s.pt"
    print(f"\n[1/2] Downloading YOLO ({yolo_id})...")
    try:
        YOLO(yolo_id)
        print("  > YOLO Download Success.")
    except Exception as e:
        print(f"  > YOLO Download FAILED: {e}")

    feat_id = "facebook/dinov2-small"
    print(f"\n[2/2] Downloading DINOv2 ({feat_id})...")
    try:
        AutoImageProcessor.from_pretrained(feat_id, force_download=True)
        AutoModel.from_pretrained(feat_id, force_download=True).to(device)
        print("  > DINOv2 Download Success.")
    except Exception as e:
        print(f"  > DINOv2 Download FAILED: {e}")

    gd_id = "IDEA-Research/grounding-dino-tiny"
    print(f"\n[3/3] Downloading Grounding DINO ({gd_id})...")
    try:
        from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
        AutoProcessor.from_pretrained(gd_id)
        AutoModelForZeroShotObjectDetection.from_pretrained(gd_id).to(device)
        print("  > Grounding DINO Download Success.")
    except Exception as e:
        print(f"  > Grounding DINO Download FAILED: {e}")

    print("\nForce download complete.")

if __name__ == "__main__":
    force_download()
