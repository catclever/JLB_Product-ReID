
import os
import argparse
import torch
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection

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
    parser = argparse.ArgumentParser(description="Detection Only with Grounding DINO")
    parser.add_argument("--img_path", default="data/照片5.jpg")
    parser.add_argument("--out_dir", default="results_detection")
    parser.add_argument("--gd_model", default="IDEA-Research/grounding-dino-tiny")
    parser.add_argument("--box_threshold", type=float, default=0.25)
    parser.add_argument("--text_threshold", type=float, default=0.25)
    parser.add_argument("--text_prompt", default="bottle. bag. product. bowl. packaging. milk carton. milk bottle. yogurt.")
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

    print(f"Loading Grounding DINO ({args.gd_model})...")
    processor = AutoProcessor.from_pretrained(args.gd_model)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(args.gd_model).to(device)

    text_queries = [args.text_prompt]
    inputs = processor(images=image, text=text_queries, return_tensors="pt").to(device)
    
    with torch.no_grad():
        outputs = model(**inputs)

    results = processor.post_process_grounded_object_detection(
        outputs,
        inputs.input_ids,
        threshold=args.box_threshold,
        text_threshold=args.text_threshold,
        target_sizes=[image.size[::-1]]
    )

    boxes = np.empty((0, 4), dtype=np.float32)
    scores = np.empty((0,), dtype=np.float32)

    if len(results) > 0 and len(results[0]["boxes"]) > 0:
        boxes = results[0]["boxes"].cpu().numpy()
        scores = results[0]["scores"].cpu().numpy()

    print(f"Candidates before filter: {len(boxes)}")
    # Filtering RESTORED as per user request (keep small boxes, remove containers)
    if len(boxes) > 0:
        keep_indices = filter_contained_boxes(boxes, scores)
        boxes = boxes[keep_indices]
        scores = scores[keep_indices]
    print(f"Candidates after filter: {len(boxes)}")

    out_image = image.copy()
    draw_boxes(out_image, boxes, scores, "red", font)
    out_path = os.path.join(args.out_dir, f"{stem}_GD.jpg")
    out_image.save(out_path)
    print(f"Saved visualization to {out_path}")

if __name__ == "__main__":
    main()
