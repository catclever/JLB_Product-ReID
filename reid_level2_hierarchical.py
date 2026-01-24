import argparse
import os
import torch
import json
from PIL import Image, ImageDraw, ImageFont
from transformers import AutoImageProcessor, AutoModel, AutoProcessor, AutoModelForZeroShotObjectDetection
import torch.nn.functional as F
from sklearn.cluster import DBSCAN
import numpy as np

class HierarchicalReID:
    def __init__(self, device="cpu", box_threshold=0.25, text_threshold=0.25):
        if device == "cuda":
            device = "mps" if torch.backends.mps.is_available() else "cpu"
        if device == "mps" and not torch.backends.mps.is_available():
            device = "cpu"
        self.device = device
        print(f"Initializing Hierarchical ReID on {self.device}...")
        
        print("Loading Grounding DINO...")
        self.gd_id = "IDEA-Research/grounding-dino-tiny"
        self.gd_processor = AutoProcessor.from_pretrained(self.gd_id)
        self.gd_model = AutoModelForZeroShotObjectDetection.from_pretrained(self.gd_id).to(self.device)
        self.box_thr = box_threshold
        self.text_thr = text_threshold
        
        # 2. DINOv2 (Feature Extraction)
        print("Loading DINOv2...")
        self.feat_id = "facebook/dinov2-small"
        try:
            self.feat_processor = AutoImageProcessor.from_pretrained(self.feat_id, local_files_only=True)
            self.feat_model = AutoModel.from_pretrained(self.feat_id, local_files_only=True).to(self.device)
        except:
             self.feat_processor = AutoImageProcessor.from_pretrained(self.feat_id)
             self.feat_model = AutoModel.from_pretrained(self.feat_id).to(self.device)
        
        # Gallery Structure:
        # {
        #   "Name": {
        #       "type": "leaf" | "series",
        #       "center": Tensor,
        #       "skus": { "SKUName": Tensor } (Only if type='series')
        #   }
        # }
        self.gallery = {}

    def extract_feature(self, image):
        inputs = self.feat_processor(images=image, return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self.feat_model(**inputs)
            emb = outputs.last_hidden_state[:, 0, :]
            emb = F.normalize(emb, p=2, dim=-1)
        return emb

    def detect_boxes(self, image):
        text_queries = ["bottle. bag. product. bowl. packaging. milk carton. milk bottle. yogurt."]
        
        inputs = self.gd_processor(images=image, text=text_queries, return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self.gd_model(**inputs)
            
        results = self.gd_processor.post_process_grounded_object_detection(
            outputs,
            inputs.input_ids,
            threshold=self.box_thr,
            text_threshold=self.text_thr,
            target_sizes=[image.size[::-1]]
        )
        
        boxes = np.empty((0, 4), dtype=np.float32)
        scores = np.empty((0,), dtype=np.float32)
        
        if len(results) > 0 and len(results[0]["boxes"]) > 0:
            boxes = results[0]["boxes"].cpu().numpy()
            scores = results[0]["scores"].cpu().numpy()

        return boxes, scores

    def build_gallery(self, root_dir):
        print(f"Building Gallery from {root_dir}...")
        
        for entry_name in os.listdir(root_dir):
            entry_path = os.path.join(root_dir, entry_name)
            if not os.path.isdir(entry_path) or entry_name.startswith("."): continue
            
            # Check if this is a Leaf (contains images directly) or Series (contains subfolders)
            # Heuristic: verify if it contains any image files directly
            has_images = any(f.lower().endswith(('.jpg', '.png', '.jpeg')) for f in os.listdir(entry_path))
            
            if has_images:
                # Treated as LEAF Class (Single Level)
                embs = []
                for fname in os.listdir(entry_path):
                    if not fname.lower().endswith(('.jpg', '.png', '.jpeg')): continue
                    try:
                        img = Image.open(os.path.join(entry_path, fname)).convert("RGB")
                        embs.append(self.extract_feature(img))
                    except: pass
                
                if embs:
                    center = F.normalize(torch.mean(torch.cat(embs, dim=0), dim=0, keepdim=True), p=2, dim=-1)
                    self.gallery[entry_name] = {
                        "type": "leaf",
                        "center": center
                    }
                    print(f"  [Leaf] '{entry_name}': {len(embs)} samples")
            else:
                # Treated as SERIES (Two Level)
                series_embs = []
                sku_centers = {}
                
                for sku_name in os.listdir(entry_path):
                    sku_path = os.path.join(entry_path, sku_name)
                    if not os.path.isdir(sku_path) or sku_name.startswith("."): continue
                    
                    sub_embs = []
                    for fname in os.listdir(sku_path):
                        if not fname.lower().endswith(('.jpg', '.png', '.jpeg')): continue
                        try:
                            img = Image.open(os.path.join(sku_path, fname)).convert("RGB")
                            auth_emb = self.extract_feature(img)
                            sub_embs.append(auth_emb)
                            series_embs.append(auth_emb)
                        except: pass
                    
                    if sub_embs:
                        s_center = F.normalize(torch.mean(torch.cat(sub_embs, dim=0), dim=0, keepdim=True), p=2, dim=-1)
                        sku_centers[sku_name] = s_center
                        print(f"    SKU '{sku_name}': {len(sub_embs)} samples")

                if series_embs:
                    series_center = F.normalize(torch.mean(torch.cat(series_embs, dim=0), dim=0, keepdim=True), p=2, dim=-1)
                    self.gallery[entry_name] = {
                        "type": "series",
                        "center": series_center,
                        "skus": sku_centers
                    }
                    print(f"  [Series] '{entry_name}': {len(sku_centers)} SKUs")

    def filter_boxes(self, boxes):
        n = len(boxes)
        if n == 0: return np.array([])
        
        # Calculate Areas
        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        keep = np.ones(n, dtype=bool)
        
        # 0. Deduplicate exact matches (Keep first)
        for i in range(n):
            for j in range(i + 1, n):
                if np.allclose(boxes[i], boxes[j], atol=1.0):
                    keep[j] = False

        # 1. Containment Filter: If A fully contains B, remove A (Keep B - the specific item)
        # Only process items that are currently kept
        active_indices = np.where(keep)[0]
        for i in active_indices:
            for j in active_indices:
                if i == j: continue
                # Check if i contains j
                if (boxes[i, 0] <= boxes[j, 0] and boxes[i, 1] <= boxes[j, 1] and 
                    boxes[i, 2] >= boxes[j, 2] and boxes[i, 3] >= boxes[j, 3]):
                    keep[i] = False # Remove container
        
        # 2. Overlap Consolidator: If IoU > 0.7, keep the LARGER box
        # Only iterate over boxes surviving previous steps
        active_indices = np.where(keep)[0]
        remove_in_iou = set()
        
        for i in active_indices:
            for j in active_indices:
                if i >= j: continue
                if i in remove_in_iou or j in remove_in_iou: continue
                
                # Compute IoU
                xx1 = max(boxes[i, 0], boxes[j, 0])
                yy1 = max(boxes[i, 1], boxes[j, 1])
                xx2 = min(boxes[i, 2], boxes[j, 2])
                yy2 = min(boxes[i, 3], boxes[j, 3])
                
                w = max(0, xx2 - xx1)
                h = max(0, yy2 - yy1)
                inter = w * h
                union = areas[i] + areas[j] - inter
                iou = inter / union if union > 0 else 0
                
                if iou > 0.7:
                    # Overlap > 70%, keep the larger one
                    if areas[i] >= areas[j]:
                        remove_in_iou.add(j)
                    else:
                        remove_in_iou.add(i)
        
        # Final indices
        final_indices = [i for i in active_indices if i not in remove_in_iou]
        return np.array(final_indices)

    def get_tiles(self, W, H, tile_size=2000, overlap=0.2):
        tiles = []
        stride = int(tile_size * (1 - overlap))
        
        y_steps = range(0, H, stride)
        x_steps = range(0, W, stride)
        
        for y in y_steps:
            for x in x_steps:
                # Calculate coordinates
                x2 = min(x + tile_size, W)
                y2 = min(y + tile_size, H)
                x1 = max(0, x2 - tile_size) # Adjust back if at edge
                y1 = max(0, y2 - tile_size)
                
                tiles.append((x1, y1, x2, y2))
                
        # Deduplicate tiles (just in case logic produces duplicates at edges)
        return list(set(tiles))

    def run(self, target_path, output_path, series_thr=0.4, sku_thr=0.4):
        print(f"Processing {target_path}...")
        try:
            target_img = Image.open(target_path).convert("RGB")
        except:
            return
        
        W, H = target_img.size
        
        # Tiling Logic
        TILE_SIZE = 2000
        OVERLAP = 0.20
        
        all_boxes = []
        all_scores = []
        
        if W > TILE_SIZE or H > TILE_SIZE:
            print(f"  Image size {W}x{H} exceeds limit. Running tiled inference...")
            tiles = self.get_tiles(W, H, TILE_SIZE, OVERLAP)
            print(f"  > Split into {len(tiles)} tiles.")
            
            for i, (tx1, ty1, tx2, ty2) in enumerate(tiles):
                tile_img = target_img.crop((tx1, ty1, tx2, ty2))
                t_boxes, t_scores = self.detect_boxes(tile_img)
                
                if len(t_boxes) > 0:
                    # Filter huge boxes locally first
                    valid_mask = []
                    tile_area = (tx2-tx1) * (ty2-ty1)
                    for b in t_boxes:
                        bw = b[2] - b[0]
                        bh = b[3] - b[1]
                        if (bw * bh) > 0.95 * tile_area:
                            valid_mask.append(False)
                        else:
                            valid_mask.append(True)
                    t_boxes = t_boxes[np.array(valid_mask)]
                    t_scores = t_scores[np.array(valid_mask)]
                
                if len(t_boxes) > 0:
                    # Offset back to global coordinates
                    t_boxes[:, 0] += tx1
                    t_boxes[:, 1] += ty1
                    t_boxes[:, 2] += tx1
                    t_boxes[:, 3] += ty1
                    
                    all_boxes.append(t_boxes)
                    all_scores.append(t_scores)
        else:
            # Standard single pass
            boxes, scores = self.detect_boxes(target_img)
            all_boxes.append(boxes)
            all_scores.append(scores)
            
        if not all_boxes:
            boxes = np.empty((0, 4), dtype=np.float32)
            scores = np.empty((0,), dtype=np.float32)
        else:
            boxes = np.concatenate(all_boxes, axis=0)
            scores = np.concatenate(all_scores, axis=0)
        
        # Filter huge boxes (Global check)
        img_area = W * H
        valid_mask = []
        for b in boxes:
            bw = b[2] - b[0]
            bh = b[3] - b[1]
            if (bw * bh) > 0.95 * img_area:
                valid_mask.append(False)
            else:
                valid_mask.append(True)
        
        if len(boxes) > 0:
            boxes = boxes[np.array(valid_mask)]
            scores = scores[np.array(valid_mask)]

        # Global Merge (Handles overlap between tiles)
        if len(boxes) > 0:
            # User Request: Do NOT discard any boxes in Grounding Stage (Pre-ReID)
            # keep_idxs = self.filter_boxes(boxes)
            # boxes = boxes[keep_idxs]
            # scores = scores[keep_idxs]
            pass
        
        print(f"  > Found {len(boxes)} objects after merge.")
        
        final_results = []
        w, h = target_img.size
        
        for box in boxes:
            x1, y1, x2, y2 = box
            if x2-x1 < 10 or y2-y1 < 10: continue
            
            crop = target_img.crop((max(0,x1), max(0,y1), min(w,x2), min(h,y2)))
            emb = self.extract_feature(crop)
            
            # --- Stage 1: Level 1 Matching (Series or Leaf Class) ---
            best_l1 = "Unknown"
            best_l1_score = -1.0
            best_l1_data = None
            
            for name, data in self.gallery.items():
                sim = (emb @ data['center'].T).item()
                if sim > best_l1_score:
                    best_l1_score = sim
                    best_l1 = name
                    best_l1_data = data
            
            # Allow low threshold items to pass for later filtering?
            if best_l1_score < series_thr:
                continue # Threshold filter
            
            is_uncertain = False
            # Check Dual Threshold
            if hasattr(self, 'series_thr_high'):
                if best_l1_score < self.series_thr_high:
                    is_uncertain = True

            result_entry = {
                "box": [x1, y1, x2, y2],
                "score": best_l1_score,
                "l1": best_l1,
                "l2": None,
                "display_label": best_l1,
                "is_leaf": True,
                "is_uncertain": is_uncertain
            }

            # --- Stage 2: Level 2 Matching (If Series) ---
            if best_l1_data['type'] == 'series':
                result_entry['is_leaf'] = False
                sku_centers = best_l1_data['skus']
                best_sku = "Unknown"
                best_sku_score = -1.0
                
                for sku_name, sku_center in sku_centers.items():
                    sim = (emb @ sku_center.T).item()
                    if sim > best_sku_score:
                        best_sku_score = sim
                        best_sku = sku_name
                
                result_entry['l2'] = best_sku
                # User requested: "Must choose highest score SKU, no threshold"
                result_entry['display_label'] = f"{best_l1}-{best_sku}"
                # Update score to use SKU score for sorting/NMS if available
                # result_entry['score'] = best_sku_score 

            final_results.append(result_entry)

        # Merge Adjacent -> REMOVED. Replaced by Post-ReID NMS
        # final_results = self.merge_adjacent_results(final_results)
        final_results = self.post_reid_nms(final_results)
            
        # Visualize
        self.visualize(target_img, final_results, output_path)

    def post_reid_nms(self, results):
        """
        New Strategy:
        If Intersection / min(Area1, Area2) > 0.5:
            Keep the one with HIGHER SKU Confidence (ReID Score).
        """
        n = len(results)
        if n == 0: return []
        
        boxes = np.array([r['box'] for r in results])
        scores = np.array([r['score'] for r in results])
        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        
        keep = np.ones(n, dtype=bool)
        
        # O(N^2) loop but N is small (hundreds)
        # Sort by score descending? Or just iterate all pairs?
        # Iterating all pairs is safer to ensure strict condition
        
        # Strategy: Iterate all pairs. If conflict, mark lower score as False.
        # Problem with simple iteration: Chain reactions.
        # Better: Sort by score descending. Keep highest. For subsequent ones, check against kept ones.
        
        indices = np.argsort(scores)[::-1]
        keep_indices = []
        
        for i in indices:
            # Check if this box overlaps with any already kept box
            is_valid = True
            box_i = boxes[i]
            area_i = areas[i]
            
            for j in keep_indices:
                box_j = boxes[j]
                area_j = areas[j]
                
                # Compute Intersection
                xx1 = max(box_i[0], box_j[0])
                yy1 = max(box_i[1], box_j[1])
                xx2 = min(box_i[2], box_j[2])
                yy2 = min(box_i[3], box_j[3])
                
                w = max(0, xx2 - xx1)
                h = max(0, yy2 - yy1)
                inter = w * h
                
                if inter > 0:
                    # IoM (Intersection over Minimum)
                    min_area = min(area_i, area_j)
                    overlap = inter / min_area
                    
                    # Strict Containment check (allow tiny 1% margin for rounding)
                    if overlap > 0.99:
                        # Conflict! Since we iterate by score descending, j has higher score.
                        # Discard i.
                        is_valid = False
                        break
            
            if is_valid:
                keep_indices.append(i)
                
        return [results[i] for i in keep_indices]

    def merge_adjacent_results(self, results):
        # Deprecated / unused
        return results

    def get_color(self, label):
        # Simple hash to color
        import hashlib
        hash_object = hashlib.md5(label.encode())
        hex_hash = hash_object.hexdigest()
        r = int(hex_hash[0:2], 16)
        g = int(hex_hash[2:4], 16)
        b = int(hex_hash[4:6], 16)
        # Verify contrast/brightness? Just ensuring it's not too dark
        if r+g+b < 200:
            r = min(255, r+100)
            g = min(255, g+100)
            b = min(255, b+100)
        return (r, g, b)

    def visualize(self, img, results, output_path):
        draw = ImageDraw.Draw(img)
        
        # Try multiple Chinese-supporting fonts
        font_candidates = [
            "/System/Library/Fonts/STHeiti Medium.ttc",
            "/System/Library/Fonts/Hiragino Sans GB.ttc",
            "/System/Library/Fonts/PingFang.ttc",
            "/System/Library/Fonts/Supplemental/Arial Unicode.ttf" 
        ]
        
        font = None
        for font_path in font_candidates:
            if os.path.exists(font_path):
                try:
                    font = ImageFont.truetype(font_path, 25)
                    print(f"Loaded font: {font_path}")
                    break
                except:
                    continue
        
        if font is None:
            print("Warning: No Chinese font found. Labels may be missing or garbled.")
            font = ImageFont.load_default()
            
        for res in results:
            box = res['box']
            label = res['display_label']
            is_uncertain = res.get('is_uncertain', False)
            
            if is_uncertain:
                color = (128, 128, 128) # Grey
                if "?" not in label:
                    label += "?"
            else:
                color = self.get_color(label.split('-')[0]) # Color by Series/L1
            
            draw.rectangle(box, outline=color, width=3)
            
            # Clamp text position
            text_y = max(0, box[1]-30)
            
            # Draw text background for better visibility
            text_bbox = draw.textbbox((box[0], text_y), label, font=font)
            draw.rectangle(text_bbox, fill="black") # Keep black background for text readability
            draw.text((box[0], text_y), label, fill=color, font=font)
            
        img.save(output_path)
        print(f"Saved result at {output_path}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gallery_root", default="data/gallery_hierarchical")
    parser.add_argument("--test_path", required=True)
    parser.add_argument("--output_dir", default="results_hierarchical")
    parser.add_argument("--series_thr", type=float, default=0.25)
    parser.add_argument("--series_thr_high", type=float, default=0.40)
    parser.add_argument("--sku_thr", type=float, default=-1.0)
    parser.add_argument("--box_threshold", type=float, default=0.1)
    parser.add_argument("--text_threshold", type=float, default=0.15)
    parser.add_argument("--device", default="cpu", help="Device to run on (cpu, mps, cuda)")
    parser.add_argument("--filename_pattern", default=None, help="Regex pattern to filter filenames (e.g. '照片[1-9]\.')")
    args = parser.parse_args()
    
    reid = HierarchicalReID(device=args.device, box_threshold=args.box_threshold, text_threshold=args.text_threshold)
    reid.build_gallery(args.gallery_root)
    
    # Pass high threshold to run? Or modify run signature?
    # Modifying run signature below to accept high threshold logic
    # Actually, simpler to assign attributes to reid object or pass in run
    reid.series_thr_high = args.series_thr_high # Quick hack to attach it
    
    # Support comma-separated paths
    test_paths = [p.strip() for p in args.test_path.split(',')]
    
    # Check if multiple paths or single
    for tp in test_paths:
        if os.path.isfile(tp):
            # For single file, just put it in output dir
            if not os.path.exists(args.output_dir):
                 os.makedirs(args.output_dir, exist_ok=True)
            out_name = os.path.basename(tp)
            reid.run(tp, os.path.join(args.output_dir, out_name), args.series_thr, args.sku_thr)
        elif os.path.isdir(tp):
            import re
            pattern = re.compile(args.filename_pattern) if args.filename_pattern else None
            
            out_dir = args.output_dir
            if os.path.exists(out_dir):
                import shutil
                shutil.rmtree(out_dir)
            os.makedirs(out_dir, exist_ok=True)
            
            print(f"Scanning {tp} for images...")
            count = 0
            for root, dirs, files in os.walk(tp):
                files = sorted(files)
                for fname in files:
                    if fname.lower().endswith(('.jpg', '.png', '.jpeg')):
                        if pattern and not pattern.search(fname):
                            continue
                            
                        parent_name = os.path.basename(root)
                        if parent_name == os.path.basename(tp):
                            save_name = fname
                        else:
                            save_name = f"{parent_name}_{fname}"
                        
                        input_path = os.path.join(root, fname)
                        output_path = os.path.join(out_dir, save_name)
                        
                        reid.run(input_path, output_path, args.series_thr, args.sku_thr)
                        count += 1
            print(f"Processed {count} images in {tp}.")

if __name__ == "__main__":
    main()
