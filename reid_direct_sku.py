import argparse
import os
import re
import json
import torch
import numpy as np
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO
from transformers import AutoImageProcessor, AutoModel
from sklearn.cluster import DBSCAN

class DirectSkuReID:
    def __init__(self, device="mps"):
        if device == "cuda":
            device = "mps" if torch.backends.mps.is_available() else "cpu"
        if device == "mps" and not torch.backends.mps.is_available():
            device = "cpu"
        self.device = device
        print(f"Initializing Direct SKU ReID (Scheme 7) on {self.device}...")
        
        print("Loading YOLO...")
        self.yolo_id = "yolov8s.pt"
        self.yolo_model = YOLO(self.yolo_id)
        
        self.feat_id = "facebook/dinov2-small"
        self.feat_processor = AutoImageProcessor.from_pretrained(self.feat_id)
        self.feat_model = AutoModel.from_pretrained(self.feat_id).to(self.device)
        
        # Prototypes: { "SkuName": Tensor(N, D) }
        self.prototypes = {}
        # Metadata map: "SkuName" -> "SeriesName" (for coloring)
        self.sku_to_series = {}
        # Set of names that are actually Negatives
        self.negative_names = set()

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

    def load_prototypes(self, root_dir, neg_roots):
        print("Loading Prototypes (Direct Flattened Mode) from {}...".format(root_dir))
        
        def load_images_from_dir(path):
            embs = []
            for fname in os.listdir(path):
                if fname.lower().endswith(('.png', '.jpg', '.jpeg', '.webp')):
                    try:
                        img = Image.open(os.path.join(path, fname)).convert("RGB")
                        embs.append(self.extract_feature(img))
                    except: pass
            return torch.cat(embs, dim=0) if embs else None

        # 1. 冰柜酸奶 (Fridge) -> SKUs inside Series
        fridge_root = os.path.join(root_dir, "冰柜酸奶")
        if os.path.isdir(fridge_root):
            for series_name in os.listdir(fridge_root):
                series_path = os.path.join(fridge_root, series_name)
                if not os.path.isdir(series_path) or series_name.startswith("."): continue
                
                for sku_name in os.listdir(series_path):
                    sku_path = os.path.join(series_path, sku_name)
                    if not os.path.isdir(sku_path) or sku_name.startswith("."): continue
                    
                    t = load_images_from_dir(sku_path)
                    if t is not None:
                        self.prototypes[sku_name] = t
                        self.sku_to_series[sku_name] = series_name
                        print(f"  Loaded SKU '{sku_name}' (Series: {series_name})")

        # 2. 常温酸奶 (Ambient) -> SKUs directly
        ambient_root = os.path.join(root_dir, "常温酸奶")
        if os.path.isdir(ambient_root):
            for sku_name in os.listdir(ambient_root):
                sku_path = os.path.join(ambient_root, sku_name)
                if not os.path.isdir(sku_path) or sku_name.startswith("."): continue
                
                t = load_images_from_dir(sku_path)
                if t is not None:
                    self.prototypes[sku_name] = t
                    self.sku_to_series[sku_name] = "常温酸奶"
                    print(f"  Loaded SKU '{sku_name}' (Series: 常温酸奶)")

        # 3. 君乐宝其他 (JLB Other) -> Single SKU
        jlb_root = os.path.join(root_dir, "君乐宝其他")
        if os.path.isdir(jlb_root):
            t = load_images_from_dir(jlb_root)
            if t is not None:
                self.prototypes["君乐宝其他"] = t
                self.sku_to_series["君乐宝其他"] = "君乐宝其他"
                print(f"  Loaded SKU '君乐宝其他'")

        # 4. 其他品牌 (Other Brands) -> Single SKU
        other_root = os.path.join(root_dir, "其他品牌")
        if os.path.isdir(other_root):
            t = load_images_from_dir(other_root)
            if t is not None:
                self.prototypes["其他品牌"] = t
                self.sku_to_series["其他品牌"] = "其他品牌"
                print(f"  Loaded SKU '其他品牌'")

        # 2. Load Negatives
        if neg_roots:
            for n_path in neg_roots:
                n_name = os.path.basename(os.path.normpath(n_path))
                # Load recursively or flattened? Let's just load all images in n_path as one "Negative" class
                embs = []
                for root, _, files in os.walk(n_path):
                    for f in files:
                        if f.lower().endswith(('.jpg', '.png', '.jpeg')):
                            try:
                                img = Image.open(os.path.join(root, f)).convert("RGB")
                                embs.append(self.extract_feature(img))
                            except: pass
                
                if embs:
                    self.prototypes[n_name] = torch.cat(embs, dim=0)
                    self.negative_names.add(n_name)
                    print(f"  Loaded Negative '{n_name}': {len(embs)} images.")

    def filter_contained_boxes(self, boxes, scores):
        n = len(boxes)
        keep = np.ones(n, dtype=bool)
        for i in range(n):
            for j in range(n):
                if i == j: continue
                bi, bj = boxes[i], boxes[j]
                if bi[0] <= bj[0] and bi[1] <= bj[1] and bi[2] >= bj[2] and bi[3] >= bj[3]:
                    keep[i] = False
        return np.where(keep)[0]

    def _clean_label(self, text):
        return re.sub(r'^\d+\s*', '', text).strip()

    def merge_adjacent_results(self, results):
        if not results: return []
        # Group by (series, sku, is_uncertain) -> Though in Scheme 7 we might not have 'Series' if we rely purely on SKU logic?
        # We DO have series metadata.
        
        merged = []
        groups = {}
        for i, r in enumerate(results):
            key = (r['series'], r['sku'], r.get('is_uncertain', False))
            if key not in groups: groups[key] = []
            groups[key].append(i)
            
        for key, indices in groups.items():
            if len(indices) == 1:
                merged.append(results[indices[0]])
                continue
            
            subset_boxes = [results[i]['box'] for i in indices]
            boxes_tensor = torch.tensor(subset_boxes).float()
            m = len(subset_boxes)
            x1, y1, x2, y2 = boxes_tensor[:,0:1], boxes_tensor[:,1:2], boxes_tensor[:,2:3], boxes_tensor[:,3:4]
            
            gap_x = torch.max(torch.zeros(m,m), x1 - x2.T) + torch.max(torch.zeros(m,m), x1.T - x2)
            gap_y = torch.max(torch.zeros(m,m), y1 - y2.T) + torch.max(torch.zeros(m,m), y1.T - y2)
            dist = torch.sqrt(gap_x**2 + gap_y**2).numpy()
            
            clusterer = DBSCAN(eps=10, min_samples=1, metric='precomputed')
            labels = clusterer.fit_predict(dist)
            
            for lbl in set(labels):
                idxs = [indices[k] for k, x in enumerate(labels) if x == lbl]
                c_boxes = np.array([results[jx]['box'] for jx in idxs])
                ux1, uy1 = c_boxes[:,0].min(), c_boxes[:,1].min()
                ux2, uy2 = c_boxes[:,2].max(), c_boxes[:,3].max()
                max_score = max([results[jx]['score'] for jx in idxs])
                merged.append({
                    'box': [float(ux1), float(uy1), float(ux2), float(uy2)],
                    'series': key[0],
                    'sku': key[1],
                    'score': max_score,
                    'is_uncertain': key[2]
                })
        return merged

    def run(self, target_path, output_path, sku_thr=0.4, box_thr=0.15):
        print(f"Processing {target_path} (Direct SKU Mode)...")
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
        
        raw_results = []
        for box in boxes:
            x1, y1, x2, y2 = box.tolist()
            if x2-x1 < 5 or y2-y1 < 5: continue
            x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
            
            crop = target_img.crop((x1, y1, x2, y2))
            emb = self.extract_feature(crop)
            
            # 2. Competitive Classification (1-vs-All)
            best_name = None
            best_score = -1.0
            
            for name, proto_embs in self.prototypes.items():
                sims = (emb @ proto_embs.T).view(-1)
                score = torch.topk(sims, min(3, len(sims))).values.mean().item()
                if score > best_score:
                    best_score = score
                    best_name = name
            
            # Decision
            if best_name == "其他品牌":
                # Policy: Do not show Other Brands
                continue

            if best_name in self.negative_names:
                # Best match is a Negative class -> Discard
                continue
                
            is_uncertain = False
            if best_score < sku_thr:
                is_uncertain = True
                
            # Retrieve Parent Series for coloring
            parent_series = self.sku_to_series.get(best_name, "Unknown")
            
            raw_results.append({
                'box': [x1, y1, x2, y2],
                'series': parent_series,
                'sku': best_name,
                'score': best_score,
                'is_uncertain': is_uncertain
            })
            
        final_results = self.merge_adjacent_results(raw_results)
        
        # JSON
        json_path = os.path.splitext(output_path)[0] + ".json"
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(final_results, f, ensure_ascii=False, indent=2)
            
        # Visualization
        target_img = target_img.convert("RGBA")
        overlay = Image.new("RGBA", target_img.size, (0,0,0,0))
        draw = ImageDraw.Draw(overlay)
        
        # Fonts & Palette
        font = ImageFont.load_default() # Simplification for brevity, assume loaded
        # Try to load logic again 
        font_paths = ["/System/Library/Fonts/PingFang.ttc", "/System/Library/Fonts/STHeiti Light.ttc"]
        for fp in font_paths:
            if os.path.exists(fp):
                try: 
                    font = ImageFont.truetype(fp, 30)
                    break 
                except: pass

        palette = [
            (255, 0, 0), (0, 0, 255), (0, 128, 0), (128, 0, 128), 
            (255, 165, 0), (165, 42, 42), (255, 192, 203), 
            (128, 128, 128), (128, 128, 0), (0, 255, 255)
        ]
        
        # To keep colors consistent with Scheme 6, we need a consistent list of Series
        # Extract unique series from loaded SKUs
        all_series = sorted(list(set(self.sku_to_series.values())))
        
        # Print Legend
        print("Series Legend (Direct SKU Mode):")
        for idx, s in enumerate(all_series):
            print(f"  {s}: {palette[idx%len(palette)]}")
            
        for res in final_results:
            box = res['box']
            s_name = res['series']
            sku_name = res['sku']
            is_unc = res['is_uncertain']
            
            try: 
                c_idx = all_series.index(s_name)
                base_color = palette[c_idx%len(palette)]
            except: base_color = (255, 0, 0)
            
            if is_unc:
                # Transparent Grey Overlay
                r, g, b = base_color
                gray_val = 160
                r = int(0.2*r + 0.8*gray_val)
                g = int(0.2*g + 0.8*gray_val)
                b = int(0.2*b + 0.8*gray_val)
                color = (r,g,b, 255)
                fill_color = (r,g,b, 100)
                
                disp = self._clean_label(sku_name) + "?"
                draw.rectangle(box, fill=fill_color, outline=color, width=3)
            else:
                color = (*base_color, 255)
                disp = self._clean_label(sku_name)
                draw.rectangle(box, outline=color, width=4)
                
            try:
                bbox = draw.textbbox((box[0], box[1]), disp, font=font)
                draw.rectangle(bbox, fill=color)
                draw.text((box[0], box[1]), disp, font=font, fill="white")
            except:
                draw.text((box[0], box[1]), disp, font=font, fill=color)
                
        final = Image.alpha_composite(target_img, overlay).convert("RGB")
        final.save(output_path)
        print(f"Saved to {output_path}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--series_root", default="data/gallery_full_source")
    parser.add_argument("--neg_roots", nargs="+", default=[])
    parser.add_argument("--test_path", default="data/测试材料")
    parser.add_argument("--sku_thr", type=float, default=0.4)
    parser.add_argument("--output_dir", default="output_direct_sku")
    
    args = parser.parse_args()
    
    pipeline = DirectSkuReID()
    pipeline.load_prototypes(args.series_root, args.neg_roots)
    
    if not os.path.exists(args.output_dir): os.makedirs(args.output_dir)
    
    inputs = []
    if os.path.isfile(args.test_path): inputs.append(args.test_path)
    elif os.path.isdir(args.test_path):
        for f in sorted(os.listdir(args.test_path)):
            if f.lower().endswith(('.jpg','.png','.jpeg')):
                inputs.append(os.path.join(args.test_path, f))
                
    for img in inputs:
        if not os.path.exists(img):
            print(f"Skipping missing file: {img}")
            continue
        name = os.path.splitext(os.path.basename(img))[0]
        out = os.path.join(args.output_dir, f"{name}_Direct_I{args.sku_thr}.jpg")
        pipeline.run(img, out, sku_thr=args.sku_thr)

if __name__ == "__main__":
    main()
