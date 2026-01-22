import argparse
import os
import torch
import json
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO
from transformers import AutoImageProcessor, AutoModel
import torch.nn.functional as F
from sklearn.cluster import DBSCAN
import numpy as np

class HierarchicalReID:
    def __init__(self, device="cpu"): # Default to CPU due to MPS instability
        if device == "cuda":
            device = "mps" if torch.backends.mps.is_available() else "cpu"
        if device == "mps" and not torch.backends.mps.is_available():
            device = "cpu"
        self.device = device
        print(f"Initializing Hierarchical ReID on {self.device}...")
        
        print("Loading YOLO...")
        self.yolo_id = "yolov8s.pt"
        self.yolo_model = YOLO(self.yolo_id)
        self.box_thr = 0.15
        
        # 2. DINOv2 (Feature Extraction)
        print("Loading DINOv2...")
        self.feat_id = "facebook/dinov2-small"
        try:
            self.feat_processor = AutoImageProcessor.from_pretrained(self.feat_id, local_files_only=True)
            self.feat_model = AutoModel.from_pretrained(self.feat_id, local_files_only=True).to(self.device)
        except:
             self.feat_processor = AutoImageProcessor.from_pretrained(self.feat_id)
             self.feat_model = AutoModel.from_pretrained(self.feat_id).to(self.device)
        
        # Hierarchical Features
        # { 
        #   "SeriesName": {
        #       "center": Tensor(D),       # The 'prototype' of the series
        #       "skus": { "SKUName": Tensor(D), ... } 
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
        yolo_results = self.yolo_model.predict(
            image,
            conf=self.box_thr,
            iou=0.50,
            verbose=False,
            device=self.device,
        )
        yolo_boxes = np.empty((0, 4), dtype=np.float32)
        yolo_scores = np.empty((0,), dtype=np.float32)
        if yolo_results and yolo_results[0].boxes is not None and len(yolo_results[0].boxes) > 0:
            yolo_boxes = yolo_results[0].boxes.xyxy.cpu().numpy()
            yolo_scores = yolo_results[0].boxes.conf.cpu().numpy()

        return yolo_boxes, yolo_scores

    def build_gallery(self, root_dir):
        """
        Structure:
        root_dir/
          SeriesA/
            SKU1/
              img1.jpg
            SKU2/
              img2.jpg
        """
        print(f"Building Gallery from {root_dir}...")
        
        for series_name in os.listdir(root_dir):
            series_path = os.path.join(root_dir, series_name)
            if not os.path.isdir(series_path) or series_name.startswith("."): continue
            
            series_embs = []
            sku_centers = {}
            
            print(f"  Processing Series: {series_name}")
            
            for sku_name in os.listdir(series_path):
                sku_path = os.path.join(series_path, sku_name)
                if not os.path.isdir(sku_path) or sku_name.startswith("."): continue
                
                sku_embs = []
                for fname in os.listdir(sku_path):
                    if not fname.lower().endswith(('.jpg', '.png', '.jpeg')): continue
                    try:
                        img = Image.open(os.path.join(sku_path, fname)).convert("RGB")
                        emb = self.extract_feature(img)
                        sku_embs.append(emb)
                        series_embs.append(emb) # Add to series pool
                    except Exception as e:
                        pass
                
                if sku_embs:
                    # Compute SKU Center
                    sku_tensor = torch.cat(sku_embs, dim=0)
                    sku_center = torch.mean(sku_tensor, dim=0, keepdim=True)
                    sku_center = F.normalize(sku_center, p=2, dim=-1)
                    sku_centers[sku_name] = sku_center
                    print(f"    SKU '{sku_name}': {len(sku_embs)} samples")
            
            if series_embs:
                # Compute Series Center
                series_tensor = torch.cat(series_embs, dim=0)
                series_center = torch.mean(series_tensor, dim=0, keepdim=True)
                series_center = F.normalize(series_center, p=2, dim=-1)
                
                self.gallery[series_name] = {
                    "center": series_center,
                    "skus": sku_centers
                }
                print(f"  > Series '{series_name}' Center computed from {len(series_embs)} total samples.")

    def run(self, target_path, output_path, series_thr=0.4, sku_thr=0.4):
        print(f"Processing {target_path}...")
        try:
            target_img = Image.open(target_path).convert("RGB")
        except:
            return
        
        W, H = target_img.size
            
        boxes, scores = self.detect_boxes(target_img)
        
        # Manual Scaling REMOVED
        # boxes = boxes_norm * np.array([W, H, W, H])
        
        # Filter huge boxes (artifacts > 95% image area)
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

        # NMS & Containment Filter (Ported from Level 1)
        def filter_boxes(boxes, scores):
            n = len(boxes)
            keep = np.ones(n, dtype=bool)
            # 1. Deduplicate exact matches
            for i in range(n):
                for j in range(i + 1, n):
                    if np.allclose(boxes[i], boxes[j], atol=1.0):
                        keep[j] = False
            
            # 2. Containment: If box A contains box B, remove A (keep smaller)
            # We want individual items, not the whole shelf.
            idxs = np.where(keep)[0]
            for i in idxs:
                for j in idxs:
                    if i == j: continue
                    # if not keep[j]: continue  <-- BUG: Removed to match Level 1 logic
                    bi, bj = boxes[i], boxes[j]
                    # Check if i contains j
                    if bi[0] <= bj[0] and bi[1] <= bj[1] and bi[2] >= bj[2] and bi[3] >= bj[3]:
                        # Remove i (container)
                        keep[i] = False
            return np.where(keep)[0]

        if len(boxes) > 0:
            keep_idxs = filter_boxes(boxes, scores)
            boxes = boxes[keep_idxs]
            scores = scores[keep_idxs]
        # keep_idxs = np.arange(len(boxes)) # DEBUG: Keep All
        
        final_results = []
        w, h = target_img.size
        
        for box in boxes:
            x1, y1, x2, y2 = box
            # Margin check
            if x2-x1 < 10 or y2-y1 < 10: continue
            
            crop = target_img.crop((max(0,x1), max(0,y1), min(w,x2), min(h,y2)))
            emb = self.extract_feature(crop)
            

            # --- Stage 1: Series Matching ---
            best_series = None
            best_series_score = -1.0
            
            for s_name, s_data in self.gallery.items():
                s_center = s_data['center']
                # Cosine sim
                sim = (emb @ s_center.T).item()
                if sim > best_series_score:
                    best_series_score = sim
                    best_series = s_name
            
            if best_series_score < series_thr:
                # Not a known series
                continue
                
            # --- Stage 2: SKU Matching ---
            sku_centers = self.gallery[best_series]['skus']
            best_sku = "Unknown"
            best_sku_score = -1.0
            
            for sku_name, sku_center in sku_centers.items():
                sim = (emb @ sku_center.T).item()
                if sim > best_sku_score:
                    best_sku_score = sim
                    best_sku = sku_name
            
            is_uncertain = False
            if best_sku_score < sku_thr:
                is_uncertain = True
                display_sku = f"{best_series} (Unknown SKU)"
            else:
                display_sku = best_sku
                
            final_results.append({
                "box": [x1, y1, x2, y2],
                "series": best_series,
                "sku": best_sku,
                "score": best_sku_score,
                "series_score": best_series_score,
                "is_uncertain": is_uncertain
            })

        # Visualize Raw (Pre-Merge)
        raw_output_path = output_path.replace(".jpg", "_raw.jpg")
        print(f"Saving pre-merge results to {raw_output_path}...")
        self.visualize(target_img.copy(), final_results, raw_output_path)

        # 3. Merge Adjacent Results
        final_results = self.merge_adjacent_results(final_results)
            
        # Visualize Final (Merged)
        self.visualize(target_img, final_results, output_path)

    def merge_adjacent_results(self, results):
        """
        Merge adjacent boxes of the same SKU to reduce fragmentation.
        """
        if not results: return []
        print(f"Merging {len(results)} raw results...")
        
        merged_output = []
        # Group by unique (series, sku, is_uncertain)
        groups = {} 
        for i, r in enumerate(results):
            key = (r['series'], r['sku'], r.get('is_uncertain', False))
            if key not in groups: groups[key] = []
            groups[key].append(i)
            
        for key, indices in groups.items():
            if len(indices) == 1:
                merged_output.append(results[indices[0]])
                continue
                
            subset_boxes = [results[i]['box'] for i in indices]
            boxes_tensor = torch.tensor(subset_boxes).float()
            m = len(subset_boxes)
            x1 = boxes_tensor[:, 0].unsqueeze(1)
            y1 = boxes_tensor[:, 1].unsqueeze(1)
            x2 = boxes_tensor[:, 2].unsqueeze(1)
            y2 = boxes_tensor[:, 3].unsqueeze(1)
            
            # Simple distance between corners/centers or IoU-like gap
            gap_x = torch.max(torch.zeros(m, m), x1 - x2.T) + torch.max(torch.zeros(m, m), x1.T - x2)
            gap_y = torch.max(torch.zeros(m, m), y1 - y2.T) + torch.max(torch.zeros(m, m), y1.T - y2)
            dist_mat = torch.sqrt(gap_x**2 + gap_y**2).numpy()
            
            # DBSCAN 
            clusterer = DBSCAN(eps=15, min_samples=1, metric='precomputed')
            labels = clusterer.fit_predict(dist_mat)
            
            unique_lbls = set(labels)
            for lbl in unique_lbls:
                cluster_idxs = [indices[k] for k, x in enumerate(labels) if x == lbl]
                
                c_boxes = np.array([results[jx]['box'] for jx in cluster_idxs])
                ux1 = float(c_boxes[:, 0].min())
                uy1 = float(c_boxes[:, 1].min())
                ux2 = float(c_boxes[:, 2].max())
                uy2 = float(c_boxes[:, 3].max())
                
                # Take max score
                max_score = max([results[jx]['score'] for jx in cluster_idxs])
                max_series_score = max([results[jx]['series_score'] for jx in cluster_idxs])
                
                merged_output.append({
                    'box': [ux1, uy1, ux2, uy2],
                    'series': key[0],
                    'sku': key[1],
                    'score': max_score,
                    'series_score': max_series_score,
                    'is_uncertain': key[2]
                })
        
        print(f"Merged into {len(merged_output)} final zones.")
        return merged_output

    def visualize(self, img, results, output_path):
        print(f"Visualizing {len(results)} boxes to {output_path}...")
        draw = ImageDraw.Draw(img)
        try:
            font = ImageFont.truetype("/System/Library/Fonts/PingFang.ttc", 25)
        except:
            font = ImageFont.load_default()
            
        for res in results:
            box = res['box']
            color = (0, 255, 0) if not res['is_uncertain'] else (255, 165, 0)
            
            draw.rectangle(box, outline=color, width=3)
            
            label = f"{res['sku']} ({res['score']:.2f})"
            if res['is_uncertain']:
                label = f"{res['series']}?" 
            
            draw.text((box[0], box[1]-25), label, fill=color, font=font)
            
        img.save(output_path)
        print(f"Saved result at {output_path}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gallery_root", default="data/gallery_hierarchical")
    parser.add_argument("--test_path", required=True)
    parser.add_argument("--series_thr", type=float, default=0.25)
    parser.add_argument("--sku_thr", type=float, default=0.4)
    args = parser.parse_args()
    
    reid = HierarchicalReID()
    reid.build_gallery(args.gallery_root)
    
    if os.path.isfile(args.test_path):
        reid.run(args.test_path, "result_hierarchical.jpg", args.series_thr, args.sku_thr)
    # Support dir...

if __name__ == "__main__":
    main()
