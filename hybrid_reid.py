import os
import argparse
import torch
import numpy as np
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
from transformers import OwlViTProcessor, OwlViTForObjectDetection
from transformers import AutoImageProcessor, AutoModel
import time

class HybridReID:
    def __init__(self, device="mps", owl_model="google/owlvit-base-patch32", dino_model="facebook/dinov2-small"):
        if device == "cuda":
            device = "mps" if torch.backends.mps.is_available() else "cpu"
        if device == "mps" and not torch.backends.mps.is_available():
            device = "cpu"
        self.device = device
        print(f"Initializing Hybrid ReID on {self.device}...")

        # 1. Load Owl-ViT (Detector)
        # Check local path first
        if os.path.exists("local_models/owlvit"):
            print(f"Loading Owl-ViT from local_models/owlvit...")
            owl_model = "local_models/owlvit"
        
        print(f"Loading Owl-ViT ({owl_model})...")
        try:
            self.owl_processor = OwlViTProcessor.from_pretrained(owl_model)
            self.owl_model = OwlViTForObjectDetection.from_pretrained(owl_model).to(self.device)
        except OSError:
            print("Download failed/corrupted. Retrying with force_download=True...")
            self.owl_processor = OwlViTProcessor.from_pretrained(owl_model, force_download=True)
            self.owl_model = OwlViTForObjectDetection.from_pretrained(owl_model, force_download=True).to(self.device)
        self.owl_model.eval()

        # 2. Load DINOv2 (Classifier)
        print(f"Loading DINOv2 ({dino_model})...")
        self.dino_processor = AutoImageProcessor.from_pretrained(dino_model)
        self.dino_model = AutoModel.from_pretrained(dino_model).to(self.device)
        self.dino_model.eval()

        # Data Stores
        self.gallery_prompts = [] # List of (Image, SkuName) for OwlViT
        self.gallery_features = {} # { SkuName: Tensor(D) } -> Prototypes for DINO
        self.sku_list = [] # Just names

    def extract_dino_feature(self, image):
        inputs = self.dino_processor(images=image, return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self.dino_model(**inputs)
            emb = outputs.last_hidden_state[:, 0, :] # CLS token
            emb = F.normalize(emb, p=2, dim=-1)
        return emb

    def build_gallery(self, root_dir, max_prompts_per_sku=5):
        print(f"Building Gallery from {root_dir}...")
        
        for entry_name in os.listdir(root_dir):
            entry_path = os.path.join(root_dir, entry_name)
            if not os.path.isdir(entry_path) or entry_name.startswith("."): continue
            
            # Check if Leaf (contains images directly)
            has_images = any(f.lower().endswith(('.jpg', '.png')) for f in os.listdir(entry_path))
            
            if has_images:
                # Treated as LEAF Class (Single Level)
                # entry_name is the SKU name
                self._load_sku(entry_path, entry_name, max_prompts_per_sku)
            else:
                # Treated as SERIES (Two Level)
                # entry_name is Series, subfolders are SKUs
                for sku_name in os.listdir(entry_path):
                    sku_path = os.path.join(entry_path, sku_name)
                    if not os.path.isdir(sku_path) or sku_name.startswith("."): continue
                    self._load_sku(sku_path, sku_name, max_prompts_per_sku)

        print(f"Gallery Built. Total Visual Prompts (Owl-ViT): {len(self.gallery_prompts)}")
        print(f"Total SKU Prototypes (DINOv2): {len(self.gallery_features)}")

    def _load_sku(self, sku_path, sku_name, max_prompts):
        sku_embs = []
        files = sorted([f for f in os.listdir(sku_path) if f.lower().endswith(('.jpg', '.png'))])
        
        for i, fname in enumerate(files):
            fpath = os.path.join(sku_path, fname)
            try:
                img = Image.open(fpath).convert("RGB")
                # For Owl-ViT Prompts
                if i < max_prompts:
                    self.gallery_prompts.append(img)
                
                # For DINOv2 Prototype
                emb = self.extract_dino_feature(img)
                sku_embs.append(emb)
            except: pass
            
        if sku_embs:
            proto = torch.mean(torch.cat(sku_embs, dim=0), dim=0, keepdim=True)
            proto = F.normalize(proto, p=2, dim=-1)
            self.gallery_features[sku_name] = proto
            self.sku_list.append(sku_name)
            print(f"  Loaded SKU '{sku_name}': {len(sku_embs)} samples (Using {min(len(files), max_prompts)} as prompts)")

    def detect_owl(self, target_img, box_threshold=0.1):
        """
        Uses All Gallery Prompts to find objects in Target Image.
        Returns: list of [x1, y1, x2, y2, score]
        """
        # Owl-ViT inputs: keys specific to visual prompting
        # inputs = processor(images=target_img, query_images=query_img, return_tensors="pt")
        # Batching: We might have 20 prompts. We can pass them all at once?
        # OwlViT supports: images=input_image (1), query_images=queries (N)
        
        # Prepare inputs
        target_img_tensor = target_img # Processor handles it
        queries = self.gallery_prompts 
        
        # Batch processing for queries if too many (to avoid OOM on GPU)
        batch_size = 5 # Process 5 prompts at a time
        all_boxes = []
        all_scores = []
        
        W, H = target_img.size
        
        print(f"Running Owl-ViT Detection with {len(queries)} prompts (Batch Size: {batch_size})...")
        
        for i in range(0, len(queries), batch_size):
            batch_queries = queries[i : i+batch_size]
            
            # Note: For one-shot detection, OwlViT expects:
            # images: [Batch, C, H, W] - Here we just repeat target image? 
            # Actually processor can handle 1 target + N queries. 
            # But the output shape is [Batch, NumQueries, NumBoxes, 4].
            # Let's try passing 1 target and N queries directly.
            
            # Tip: To detect *any* of the queries in the *single* target image:
            # Pass image=target, query_images=batch_queries
            
            inputs = self.owl_processor(images=target_img, query_images=batch_queries, return_tensors="pt").to(self.device)
            
            with torch.no_grad():
                outputs = self.owl_model.image_guided_detection(**inputs)
            
            # Target image size for scaling boxes
            # Logits shape might be [Batch, NumQueries, ...] or [NumQueries, ...] depending on broadcasting
            # We match the first dimension of logits
            num_preds = outputs.logits.shape[0]
            target_sizes = torch.tensor([[H, W]]).to(self.device).repeat(num_preds, 1)
            
            # Post-process
            results = self.owl_processor.post_process_image_guided_detection(
                outputs=outputs, 
                threshold=box_threshold, 
                nms_threshold=0.3, # Internal NMS?
                target_sizes=target_sizes
            )
            
            # Results is a list of dicts, one per TARGET image. We only have 1 target image.
            # But wait, if we passed multiple query images, typically it processes them independently?
            # Actually `image_guided_detection` matches each query against the image.
            
            if results and len(results) > 0:
                res = results[0] # For the single target image
                boxes = res["boxes"].cpu().numpy()
                scores = res["scores"].cpu().numpy()
                
                if len(boxes) > 0:
                    all_boxes.append(boxes)
                    all_scores.append(scores)
        
        if not all_boxes:
            return np.empty((0, 4)), np.empty((0,))
            
        all_boxes = np.concatenate(all_boxes, axis=0)
        all_scores = np.concatenate(all_scores, axis=0)
        
        return all_boxes, all_scores

    def get_tiles(self, W, H, tile_size=800, overlap=0.2):
        tiles = []
        stride = int(tile_size * (1 - overlap))
        
        y_steps = range(0, H, stride)
        x_steps = range(0, W, stride)
        
        for y in y_steps:
            for x in x_steps:
                x2 = min(x + tile_size, W)
                y2 = min(y + tile_size, H)
                x1 = max(0, x2 - tile_size)
                y1 = max(0, y2 - tile_size)
                tiles.append((x1, y1, x2, y2))
        return list(set(tiles))

    def filter_boxes(self, boxes):
        n = len(boxes)
        if n == 0: return np.array([])
        
        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        keep = np.ones(n, dtype=bool)
        
        # 0. Deduplicate
        for i in range(n):
            for j in range(i + 1, n):
                if np.allclose(boxes[i], boxes[j], atol=1.0):
                    keep[j] = False

        # 1. Containment Filter
        active_indices = np.where(keep)[0]
        for i in active_indices:
            for j in active_indices:
                if i == j: continue
                if (boxes[i, 0] <= boxes[j, 0] and boxes[i, 1] <= boxes[j, 1] and 
                    boxes[i, 2] >= boxes[j, 2] and boxes[i, 3] >= boxes[j, 3]):
                    keep[i] = False 
        
        # 2. IoU > 0.7 Filter (Keep Larger)
        active_indices = np.where(keep)[0]
        remove_in_iou = set()
        for i in active_indices:
            for j in active_indices:
                if i >= j: continue
                if i in remove_in_iou or j in remove_in_iou: continue
                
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
                    if areas[i] >= areas[j]:
                        remove_in_iou.add(j)
                    else:
                        remove_in_iou.add(i)
        
        final_indices = [i for i in active_indices if i not in remove_in_iou]
        return np.array(final_indices)

    def nms_global(self, boxes, scores, iou_threshold=0.5):
        if len(boxes) == 0: return boxes, scores
        
        # Simple NMS
        # Convert to torch for torchvision NMS if available, else manual
        try:
            from torchvision.ops import nms
            t_boxes = torch.tensor(boxes).float()
            t_scores = torch.tensor(scores).float()
            keep_indices = nms(t_boxes, t_scores, iou_threshold)
            return boxes[keep_indices.numpy()], scores[keep_indices.numpy()]
        except:
            # Fallback manual NMS (Slow but works)
            pass 
            # Implementation omitted for brevity, assuming torchvision is present via `torch`
            # or we can use a simple greedy loop.
            return boxes, scores 

    def run(self, target_path, output_path, box_thr=0.1, series_thr=0.4, sku_thr=0.4, tile_size=800):
        print(f"Processing {target_path}...")
        try:
            target_img = Image.open(target_path).convert("RGB")
        except: return
        
        # 1. Detection (Owl-ViT)
        t0 = time.time()
        W, H = target_img.size
        
        all_boxes = []
        all_scores = []
        
        if W > tile_size or H > tile_size:
            print(f"  Large image ({W}x{H}). Running tiled inference (Tile: {tile_size})...")
            tiles = self.get_tiles(W, H, tile_size, overlap=0.2)
            
            for (tx1, ty1, tx2, ty2) in tiles:
                tile_img = target_img.crop((tx1, ty1, tx2, ty2))
                t_boxes, t_scores = self.detect_owl(tile_img, box_threshold=box_thr)
                
                if len(t_boxes) > 0:
                     t_boxes[:, [0, 2]] += tx1
                     t_boxes[:, [1, 3]] += ty1
                     all_boxes.append(t_boxes)
                     all_scores.append(t_scores)
        else:
            boxes, scores = self.detect_owl(target_img, box_threshold=box_thr)
            all_boxes.append(boxes)
            all_scores.append(scores)
            
        if not all_boxes:
            boxes = np.empty((0, 4))
            scores = np.empty((0,))
        else:
            boxes = np.concatenate(all_boxes, axis=0)
            scores = np.concatenate(all_scores, axis=0)

        print(f"  Owl-ViT detected {len(boxes)} candidates in {time.time()-t0:.2f}s")
        
        # Global Filter (Containment + IoU) instead of basic NMS
        if len(boxes) > 0:
            keep = self.filter_boxes(boxes)
            boxes = boxes[keep]
            scores = scores[keep]

        print(f"  After Filter: {len(boxes)} candidates")
        
        final_results = []
        W, H = target_img.size
        
        # 2. Classification (DINOv2)
        for i, box in enumerate(boxes):
            x1, y1, x2, y2 = box.tolist()
            # Clip
            
            # Margin check
            if (x2-x1) < 10 or (y2-y1) < 10: continue
            
            crop = target_img.crop((x1, y1, x2, y2))
            feat = self.extract_dino_feature(crop)
            
            # Compare with prototypes
            best_sku = "Unknown"
            best_score = -1.0
            
            for sku_name, proto in self.gallery_features.items():
                sim = (feat @ proto.T).item()
                if sim > best_score:
                    best_score = sim
                    best_sku = sku_name
            
            is_uncertain = (best_score < sku_thr)
            
            final_results.append({
                "box": [x1, y1, x2, y2],
                "sku": best_sku,
                "score": best_score,
                "is_uncertain": is_uncertain,
                "owl_score": scores[i]
            })
            
        # Visualize
        self.visualize(target_img, final_results, output_path)
    
    def get_color(self, label):
        import hashlib
        hash_object = hashlib.md5(label.encode())
        hex_hash = hash_object.hexdigest()
        r = int(hex_hash[0:2], 16)
        g = int(hex_hash[2:4], 16)
        b = int(hex_hash[4:6], 16)
        if r+g+b < 200:
            r = min(255, r+100)
            g = min(255, g+100)
            b = min(255, b+100)
        return (r, g, b)

    def visualize(self, img, results, output_path):
        draw = ImageDraw.Draw(img)
        
        # Font Search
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
                    break
                except: continue
        
        if font is None:
            font = ImageFont.load_default()
            
        for res in results:
            box = res['box']
            sku = res['sku']
            is_uncertain = res.get('is_uncertain', False)
            
            if is_uncertain:
                color = (128, 128, 128)
                label = f"{sku}?"
            else:
                color = self.get_color(sku)
                label = sku
            
            draw.rectangle(box, outline=color, width=3)
            
            text_y = max(0, box[1]-30)
            bbox = draw.textbbox((box[0], text_y), label, font=font)
            draw.rectangle(bbox, fill="black")
            draw.text((box[0], text_y), label, fill=color, font=font)
            
        img.save(output_path)
        print(f"Saved result to {output_path}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test_path", default="data/陈列图")
    parser.add_argument("--gallery_dir", default="data/gallery_hierarchical")
    parser.add_argument("--output_dir", default="results_owl")
    parser.add_argument("--box_thr", type=float, default=0.6)
    parser.add_argument("--max_prompts", type=int, default=20)
    parser.add_argument("--tile_size", type=int, default=800)
    
    args = parser.parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    reid = HybridReID()
    reid.build_gallery(args.gallery_dir, max_prompts_per_sku=args.max_prompts)
    
    if os.path.isfile(args.test_path):
        out_name = os.path.basename(args.test_path).replace(".jpg", "_owl.jpg")
        reid.run(args.test_path, os.path.join(args.output_dir, out_name), box_thr=args.box_thr, tile_size=args.tile_size)
    elif os.path.isdir(args.test_path):
        print(f"Scanning {args.test_path}...")
        for root, dirs, files in os.walk(args.test_path):
            for fname in files:
                if fname.lower().endswith(('.jpg', '.png', '.jpeg')):
                    input_path = os.path.join(root, fname)
                    
                    # Create Subfolder structure in output
                    rel_path = os.path.relpath(root, args.test_path)
                    if rel_path == ".":
                         save_name = fname
                    else:
                         save_name = f"{rel_path}_{fname}".replace("/", "_")
                    
                    out_path = os.path.join(args.output_dir, save_name)
                    reid.run(input_path, out_path, box_thr=args.box_thr, tile_size=args.tile_size)

if __name__ == "__main__":
    main()
