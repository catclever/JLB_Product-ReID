
import os
import argparse
import torch
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

def filter_contained_boxes(boxes, scores):
    """
    Remove boxes that contain another box (intersection/inner_area > 0.9).
    Keep the contained (smaller) box.
    """
    n = len(boxes)
    if n == 0: return []
    
    # boxes format: [[x1, y1, x2, y2], ...]
    keep = np.ones(n, dtype=bool)
    
    # Calculate Area of each box
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    
    for i in range(n):
        for j in range(n):
            if i == j: continue
            
            # Calculate Intersection
            xx1 = max(boxes[i,0], boxes[j,0])
            yy1 = max(boxes[i,1], boxes[j,1])
            xx2 = min(boxes[i,2], boxes[j,2])
            yy2 = min(boxes[i,3], boxes[j,3])
            
            w = max(0, xx2 - xx1)
            h = max(0, yy2 - yy1)
            inter = w * h
            
            # Check if Box i contains Box j
            # Condition: Intersection covers > 90% of Box j
            if areas[j] > 0 and (inter / areas[j] > 0.9):
                # Box j is inside Box i.
                # User wants to "Keep smallest" -> Remove Box i (the container).
                
                # Exception: If they are nearly identical (mutual containment), keep key based on score
                if areas[i] > 0 and (inter / areas[i] > 0.9):
                    # Box i is also inside Box j (roughly same size)
                    # Tie-break: Keep higher score, remove lower score
                    if scores[i] < scores[j]:
                        keep[i] = False
                else:
                    # Strict containment: i contains j, but j does not contain i
                    keep[i] = False

    return np.where(keep)[0]

def draw_boxes(image, boxes, scores, color, font):
    draw = ImageDraw.Draw(image)
    for box, score in zip(boxes, scores):
        x1, y1, x2, y2 = box.tolist()
        draw.rectangle([x1, y1, x2, y2], outline=color, width=5)
        label = f"{score:.2f}"
        if hasattr(font, "getbbox"):
            bbox = font.getbbox(label)
            w = bbox[2] - bbox[0]
            h = bbox[3] - bbox[1]
        else:
            w, h = 50, 20
        draw.rectangle([x1, y1, x1 + w + 10, y1 + h + 10], fill=color)
        draw.text((x1 + 5, y1), label, fill="white", font=font)

def main():
    parser = argparse.ArgumentParser(description="Detection Only with YOLO")
    parser.add_argument("--img_path", default="data/照片5.jpg")
    parser.add_argument("--out_dir", default="results_detection")
    parser.add_argument("--yolo_model", default="yolov8s.pt")
    parser.add_argument("--yolo_conf", type=float, default=0.10)
    parser.add_argument("--yolo_iou", type=float, default=0.80)
    parser.add_argument("--yolo_classes", default="")
    parser.add_argument("--yolo_world", action="store_true")
    parser.add_argument(
        "--yolo_world_classes",
        default="yogurt, yogurt cup, yogurt multipack, dairy product, cup, bottle, carton, pack",
    )
    args = parser.parse_args()
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Running Detection Only on {device}...")

    if not os.path.exists(args.img_path):
        print(f"File not found: {args.img_path}")
        return
        
    image = Image.open(args.img_path).convert("RGB")

    os.makedirs(args.out_dir, exist_ok=True)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/PingFang.ttc", 40)
    except:
        font = ImageFont.load_default()
    stem = os.path.splitext(os.path.basename(args.img_path))[0]

    yolo_model = YOLO(args.yolo_model)
    use_world = args.yolo_world or ("world" in args.yolo_model.lower())
    if use_world and hasattr(yolo_model, "set_classes"):
        world_classes = [c.strip() for c in args.yolo_world_classes.split(",") if c.strip()]
        if world_classes:
            yolo_model.set_classes(world_classes)
    class_ids = None
    if not use_world and args.yolo_classes:
        requested = [c.strip().lower() for c in args.yolo_classes.split(",") if c.strip()]
        name_map = {str(v).lower(): k for k, v in yolo_model.names.items()}
        class_ids = [name_map[c] for c in requested if c in name_map]
    yolo_results = yolo_model.predict(
        image,
        conf=args.yolo_conf,
        iou=args.yolo_iou,
        verbose=False,
        device=device,
        classes=None if use_world else class_ids,
    )
    yolo_boxes = np.empty((0, 4), dtype=np.float32)
    yolo_scores = np.empty((0,), dtype=np.float32)
    if yolo_results and yolo_results[0].boxes is not None and len(yolo_results[0].boxes) > 0:
        yolo_boxes = yolo_results[0].boxes.xyxy.cpu().numpy()
        yolo_scores = yolo_results[0].boxes.conf.cpu().numpy()
    print(f"YOLO candidates before filter: {len(yolo_boxes)}")
    if len(yolo_boxes) > 0:
        keep_indices = filter_contained_boxes(yolo_boxes, yolo_scores)
        yolo_boxes = yolo_boxes[keep_indices]
        yolo_scores = yolo_scores[keep_indices]
    print(f"YOLO candidates after filter: {len(yolo_boxes)}")
    yolo_image = image.copy()
    draw_boxes(yolo_image, yolo_boxes, yolo_scores, "red", font)
    yolo_out = os.path.join(args.out_dir, f"{stem}_YOLO.jpg")
    yolo_image.save(yolo_out)
    print(f"Saved YOLO visualization to {yolo_out}")

if __name__ == "__main__":
    main()
