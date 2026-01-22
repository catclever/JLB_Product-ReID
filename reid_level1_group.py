import argparse
import os
import re
import torch
import numpy as np
import json # Added import
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO
from transformers import AutoImageProcessor, AutoModel
import torch.nn.functional as F
from sklearn.cluster import DBSCAN

class Level1GroupReID:
    def __init__(self, device="mps"):
        if device == "cuda":
            device = "mps" if torch.backends.mps.is_available() else "cpu"
        if device == "mps" and not torch.backends.mps.is_available():
            device = "cpu"
        self.device = device
        print(f"Initializing 2-Stage Group ReID on {self.device}...")

        print("Loading YOLO...")
        self.yolo_id = "yolov8s.pt"
        self.yolo_model = YOLO(self.yolo_id)
        
        # 2. DINOv2 (Feature Extraction)
        print("Loading DINOv2...")
        self.feat_id = "facebook/dinov2-small" 
        self.feat_processor = AutoImageProcessor.from_pretrained(self.feat_id)
        self.feat_model = AutoModel.from_pretrained(self.feat_id).to(self.device)
        
        # Structure: 
        # { 
        #   "SeriesName": {
        #       "all": Tensor(N_total, D), 
        #       "skus": { "SKU_Name": Tensor(N_sku, D), ... }
        #   }
        # }
        self.series_data = {} 
        self.negative_groups = {} # { "Name": Tensor(N, D) }

    def extract_feature(self, image):
        inputs = self.feat_processor(images=image, return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self.feat_model(**inputs)
            emb = outputs.last_hidden_state[:, 0, :]
            emb = F.normalize(emb, p=2, dim=-1)
        return emb

    def detect_boxes(self, image, box_thr):
        yolo_results = self.yolo_model.predict(
            image,
            conf=box_thr,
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

    def load_series_structure(self, root_dir, max_samples=None):
        """
        Load data based on user's specific directory structure:
        - 冰柜酸奶 (Fridge): Contains Series (e.g. 简醇) -> SKUs.
        - 常温酸奶 (Ambient): Contains SKUs directly -> Treat as Single Series "常温酸奶".
        - 君乐宝其他 (JLB Other): Contains images -> Treat as Single Series "君乐宝其他" (Single SKU).
        - 其他品牌 (Other Brands): Contains images -> Treat as Single Series "其他品牌" (Single SKU).
        """
        if not os.path.exists(root_dir):
            print(f"Error: {root_dir} not found.")
            return

        print(f"Loading Structure from {root_dir} (Scheme 6 New Logic)...")
        if max_samples:
            print(f"  [Balancing] Limiting to max {max_samples} images per series.")
            
        # Helper to load images from a dir
        def load_images_from_dir(path):
            embs = []
            for fname in os.listdir(path):
                if fname.lower().endswith(('.png', '.jpg', '.jpeg', '.webp')):
                    try:
                        img = Image.open(os.path.join(path, fname)).convert("RGB")
                        embs.append(self.extract_feature(img))
                    except: pass
            return torch.cat(embs, dim=0) if embs else None

        # 1. 冰柜酸奶 (Fridge) -> Load as multiple Series
        fridge_root = os.path.join(root_dir, "冰柜酸奶")
        if os.path.isdir(fridge_root):
            for series_name in os.listdir(fridge_root):
                series_path = os.path.join(fridge_root, series_name)
                if not os.path.isdir(series_path) or series_name.startswith("."): continue
                
                sku_dict = {}
                d_embs = []
                # SKUs inside Series
                for sku_name in os.listdir(series_path):
                    sku_path = os.path.join(series_path, sku_name)
                    if not os.path.isdir(sku_path) or sku_name.startswith("."): continue
                    
                    # Assume SKU folder contains images or sub-folders (like output of Augment)
                    # Use walk to be safe given augmentation adds subfolders? 
                    # Actually augmentation adds files to the SKU folder.
                    # Just standard load.
                    t = load_images_from_dir(sku_path)
                    if t is not None:
                        sku_dict[sku_name] = t
                        d_embs.append(t)
                
                if d_embs:
                    all_t = torch.cat(d_embs, dim=0)
                    self._add_series(series_name, all_t, sku_dict, max_samples)

        # 2. 常温酸奶 (Ambient) -> Single Series "常温酸奶" containing SKUs
        ambient_root = os.path.join(root_dir, "常温酸奶")
        if os.path.isdir(ambient_root):
            sku_dict = {}
            d_embs = []
            for sku_name in os.listdir(ambient_root):
                sku_path = os.path.join(ambient_root, sku_name)
                if not os.path.isdir(sku_path) or sku_name.startswith("."): continue
                
                t = load_images_from_dir(sku_path)
                if t is not None:
                    sku_dict[sku_name] = t
                    d_embs.append(t)
            
            if d_embs:
                all_t = torch.cat(d_embs, dim=0)
                self._add_series("常温酸奶", all_t, sku_dict, max_samples)

        # 3. 君乐宝其他 (JLB Other) -> Single Series, Single SKU
        jlb_root = os.path.join(root_dir, "君乐宝其他")
        if os.path.isdir(jlb_root):
            t = load_images_from_dir(jlb_root)
            if t is not None:
                 self._add_series("君乐宝其他", t, {"君乐宝其他": t}, max_samples)

        # 4. 其他品牌 (Other Brands) -> Single Series, Single SKU
        other_root = os.path.join(root_dir, "其他品牌")
        if os.path.isdir(other_root):
            t = load_images_from_dir(other_root)
            if t is not None:
                self._add_series("其他品牌", t, {"其他品牌": t}, max_samples)

    def _add_series(self, name, all_embs, sku_dict, max_samples):
        # Balancing
        if max_samples and all_embs.shape[0] > max_samples:
            perm = torch.randperm(all_embs.shape[0])[:max_samples]
            balanced = all_embs[perm]
            print(f"  Loaded Series '{name}': {len(sku_dict)} SKUs, {all_embs.shape[0]} -> {max_samples} images (Balanced).")
        else:
            balanced = all_embs
            print(f"  Loaded Series '{name}': {len(sku_dict)} SKUs, {all_embs.shape[0]} images.")
            
        self.series_data[name] = {
            "all": balanced,
            "skus": sku_dict
        }

    def load_negatives(self, neg_roots):
        if not neg_roots: return
        print("Loading Negatives...")
        for path in neg_roots:
            name = os.path.basename(os.path.normpath(path))
            embs = []
            for root, _, files in os.walk(path):
                for f in files:
                    if f.lower().endswith(('.png', '.jpg', '.jpeg')):
                        try:
                            img = Image.open(os.path.join(root, f)).convert("RGB")
                            embs.append(self.extract_feature(img))
                        except: pass
            if embs:
                self.negative_groups[name] = torch.cat(embs, dim=0)
                print(f"  Loaded Negative '{name}': {len(embs)} images.")

    def filter_contained_boxes(self, boxes, scores):
        n = len(boxes)
        keep = np.ones(n, dtype=bool)
        for i in range(n):
            for j in range(n):
                if i == j: continue
                bi, bj = boxes[i], boxes[j]
                # If i contains j, discard i
                if bi[0] <= bj[0] and bi[1] <= bj[1] and bi[2] >= bj[2] and bi[3] >= bj[3]:
                    keep[i] = False
        return np.where(keep)[0]

    def _clean_label(self, text):
        # Remove leading numbers (IDs)
        # e.g. "6922... Jianchun" -> "Jianchun"
        return re.sub(r'^\d+\s*', '', text).strip()

    def merge_adjacent_results(self, results):
        """
        Merge merging logic to respect Uncertain status.
        Group by (series, sku, is_uncertain)
        """
        print(f"Merging {len(results)} raw results...")
        if not results: return []
        
        merged_output = []
        
        # Group by unique (series, sku, is_uncertain)
        groups = {} 
        for i, r in enumerate(results):
            # Tuples are hashable
            key = (r['series'], r['sku'], r.get('is_uncertain', False))
            if key not in groups: groups[key] = []
            groups[key].append(i)
            
        for key, indices in groups.items():
            if len(indices) == 1:
                merged_output.append(results[indices[0]])
                continue
                
            subset_boxes = [results[i]['box'] for i in indices]
            
            # DBSCAN Comp
            boxes_tensor = torch.tensor(subset_boxes).float()
            m = len(subset_boxes)
            x1 = boxes_tensor[:, 0].unsqueeze(1)
            y1 = boxes_tensor[:, 1].unsqueeze(1)
            x2 = boxes_tensor[:, 2].unsqueeze(1)
            y2 = boxes_tensor[:, 3].unsqueeze(1)
            
            gap_x = torch.max(torch.zeros(m, m), x1 - x2.T) + torch.max(torch.zeros(m, m), x1.T - x2)
            gap_y = torch.max(torch.zeros(m, m), y1 - y2.T) + torch.max(torch.zeros(m, m), y1.T - y2)
            dist_mat = torch.sqrt(gap_x**2 + gap_y**2).numpy()
            
            clusterer = DBSCAN(eps=10, min_samples=1, metric='precomputed')
            labels = clusterer.fit_predict(dist_mat)
            
            unique_lbls = set(labels)
            for lbl in unique_lbls:
                cluster_idxs = [indices[k] for k, x in enumerate(labels) if x == lbl]
                
                c_boxes = np.array([results[jx]['box'] for jx in cluster_idxs])
                ux1 = float(c_boxes[:, 0].min())
                uy1 = float(c_boxes[:, 1].min())
                ux2 = float(c_boxes[:, 2].max())
                uy2 = float(c_boxes[:, 3].max())
                
                max_score = max([results[jx]['score'] for jx in cluster_idxs])
                
                merged_output.append({
                    'box': [ux1, uy1, ux2, uy2],
                    'series': key[0],
                    'sku': key[1],
                    'score': max_score,
                    'is_uncertain': key[2]
                })
        
        print(f"Merged into {len(merged_output)} final zones.")
        return merged_output

    def run(self, target_path, output_path, series_thr=0.2, sku_thr=0.35, box_thr=0.15):
        print(f"Processing {target_path}...")
        try:
            target_img = Image.open(target_path).convert("RGB")
        except:
            Image.MAX_IMAGE_PIXELS = None
            target_img = Image.open(target_path).convert("RGB")
            
        w, h = target_img.size
        
        boxes, scores = self.detect_boxes(target_img, box_thr)
        if len(boxes) > 0:
            keep = self.filter_contained_boxes(boxes, scores)
            boxes = boxes[keep]
        print(f"Valid Candidates: {len(boxes)}")
        
        raw_results = []
        
        for box in boxes:
            x1, y1, x2, y2 = box.tolist()
            if x2-x1 < 5 or y2-y1 < 5: continue
            
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            
            crop = target_img.crop((x1, y1, x2, y2))
            emb = self.extract_feature(crop)
            
            # Stage 1: Series
            best_series = None
            best_series_score = -1.0
            
            for s_name, s_data in self.series_data.items():
                s_embs = s_data['all']
                sims = (emb @ s_embs.T).view(-1)
                k = min(3, len(sims))
                score = torch.topk(sims, k).values.mean().item()
                if score > best_series_score:
                    best_series_score = score
                    best_series = s_name
            
            # Negatives check
            best_neg_score = -1.0
            for n_name, n_embs in self.negative_groups.items():
                sims = (emb @ n_embs.T).view(-1)
                k = min(3, len(sims))
                score = torch.topk(sims, k).values.mean().item()
                if score > best_neg_score:
                    best_neg_score = score
            
            if best_series_score > best_neg_score and best_series_score > series_thr:
                # Stage 2: SKU
                skus = self.series_data[best_series]['skus']
                best_sku = "Unknown"
                best_sku_score = -1.0
                
                for sku_name, sku_embs in skus.items():
                    sims = (emb @ sku_embs.T).view(-1)
                    k = min(3, len(sims))
                    score = torch.topk(sims, k).values.mean().item()
                    if score > best_sku_score:
                        best_sku_score = score
                        best_sku = sku_name
                
                # Uncertain Logic
                is_uncertain = False
                if best_sku_score < sku_thr:
                    is_uncertain = True
                
                if best_series == "其他品牌":
                    # Policy: Do not show Other Brands
                    continue
                    
                raw_results.append({
                    'box': [x1, y1, x2, y2],
                    'series': best_series,
                    'sku': best_sku,
                    'score': best_sku_score,
                    'is_uncertain': is_uncertain
                })

        # 3. Merge
        final_results = self.merge_adjacent_results(raw_results)
        
        # 4. JSON Output
        json_path = os.path.splitext(output_path)[0] + ".json"
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(final_results, f, ensure_ascii=False, indent=2)
        print(f"Saved JSON to {json_path}")

        # 5. Visualize
        # Convert to RGBA for transparency support
        target_img = target_img.convert("RGBA")
        overlay = Image.new("RGBA", target_img.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay) 
        # Note: We draw on 'overlay' for semi-transparent fills, but can draw outlines on target?
        # Actually easiest to draw everything on overlay then composite, or mixed.
        # Let's draw outlines on overlay ensuring alpha=255 for solid lines.
        
        # Font Loading
        font_paths = ["/System/Library/Fonts/PingFang.ttc", "/System/Library/Fonts/STHeiti Light.ttc"]
        font = None
        for fp in font_paths:
            if os.path.exists(fp):
                try:
                    font = ImageFont.truetype(fp, 30)
                    break
                except: continue
        if not font: font = ImageFont.load_default()

        # Palette
        palette = [
            (255, 0, 0), (0, 0, 255), (0, 128, 0), (128, 0, 128), 
            (255, 165, 0), (165, 42, 42), (255, 192, 203), 
            (128, 128, 128), (128, 128, 0), (0, 255, 255)
        ]
        series_list = sorted(list(self.series_data.keys()))
        
        # Legend
        print("Series Legend:")
        for idx, name in enumerate(series_list):
            print(f"  Color {palette[idx%len(palette)]}: {name}")
        print("  Uncertain: High-Transparency Gray Fill")
        print("-" * 20)
        
        for res in final_results:
            box = res['box']
            s_name = res['series']
            sku_name = res['sku']
            is_unc = res['is_uncertain']
            
            # 1. Base Color
            try: 
                c_idx = series_list.index(s_name)
                base_color = palette[c_idx%len(palette)]
            except: base_color = (255, 0, 0)

            if is_unc:
                # Heavy Gray Blend (20% Base, 80% Gray)
                r, g, b = base_color
                gray_val = 160
                r = int(0.2 * r + 0.8 * gray_val)
                g = int(0.2 * g + 0.8 * gray_val)
                b = int(0.2 * b + 0.8 * gray_val)
                color = (r, g, b, 255) # Solid Outline Color
                
                # Fill Color: Same grayish color but with Alpha=100 (~40% opacity)
                # This creates a "fog" effect over uncertain items
                fill_color = (r, g, b, 100)
                
                display_text = self._clean_label(sku_name) + "?"
                
                # Draw Filled Transparent Box
                draw.rectangle(box, fill=fill_color, outline=color, width=3)
            else:
                color = (*base_color, 255)
                display_text = self._clean_label(sku_name)
                # Solid Box (Outline only)
                draw.rectangle(box, outline=color, width=4)
            
            # Draw Text
            try:
                bbox = draw.textbbox((box[0], box[1]), display_text, font=font)
                # Text bg matches outline color
                draw.rectangle(bbox, fill=color) 
                draw.text((box[0], box[1]), display_text, font=font, fill=(255,255,255,255))
            except:
                draw.text((box[0], box[1]), display_text, font=font, fill=color)

        # Composite and Convert back to RGB
        target_img = Image.alpha_composite(target_img, overlay)
        target_img = target_img.convert("RGB")
        target_img.save(output_path)
        print(f"Saved to {output_path}")

def main():
    parser = argparse.ArgumentParser(description="Run 2-Stage Product ReID Inference")
    
    # Paths
    parser.add_argument("--series_root", default="data/gallery_full_source", help="Root containing Category subfolders")
    parser.add_argument("--neg_roots", nargs="+", default=[], help="List of Negative roots (Optional)")
    parser.add_argument("--test_path", default="data/测试材料", help="File or Directory to test")
    
    # Thresholds
    parser.add_argument("--series_thr", type=float, default=0.20, help="Stage 1: Series Classification Threshold")
    parser.add_argument("--sku_thr", type=float, default=0.35, help="Stage 2: SKU Identification Threshold")
    
    # Other
    parser.add_argument("--output_dir", default="output_results", help="Directory to save results")
    parser.add_argument("--eps", type=int, default=10, help="Merging gap threshold")
    parser.add_argument("--max_samples", type=int, default=None, help="Max reference images per series for balancing")
    
    args = parser.parse_args()
    
    # Initialize Pipeline
    pipeline = Level1GroupReID()
    pipeline.load_series_structure(args.series_root, max_samples=args.max_samples)
    pipeline.load_negatives(args.neg_roots)
    
    # Determine input images
    images_to_process = []
    if os.path.isfile(args.test_path):
        images_to_process.append(args.test_path)
    elif os.path.isdir(args.test_path):
        for f in sorted(os.listdir(args.test_path)):
            if f.lower().endswith(('.png', '.jpg', '.jpeg', '.webp')):
                images_to_process.append(os.path.join(args.test_path, f))
    else:
        print(f"Error: {args.test_path} not found.")
        return

    # Create Output Dir
    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir)
        
    print(f"\nModel Configuration:")
    print(f"  Series Threshold: {args.series_thr}")
    print(f"  SKU Threshold:    {args.sku_thr}")
    print(f"  Test Images:      {len(images_to_process)}")
    print("-" * 30)

    for img_path in images_to_process:
        if not os.path.exists(img_path):
            print(f"Skipping missing file: {img_path}")
            continue
        # Generate Output Filename
        # Format: {OriginalName}_S{SeriesThr}_I{SkuThr}.jpg
        basename = os.path.splitext(os.path.basename(img_path))[0]
        out_name = f"{basename}_S{args.series_thr}_I{args.sku_thr}.jpg"
        out_path = os.path.join(args.output_dir, out_name)
        
        print(f"\n[Processing] {os.path.basename(img_path)} ...")
        pipeline.run(img_path, out_path, series_thr=args.series_thr, sku_thr=args.sku_thr, box_thr=0.15)
        
    print(f"\nAll done. Results saved to {args.output_dir}")

if __name__ == "__main__":
    main()
