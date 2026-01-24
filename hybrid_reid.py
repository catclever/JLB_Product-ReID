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
        """
        Loads images from root_dir.
        Structure: root_dir/Series/SKU/*.jpg
        
        1. For Owl-ViT: Collects up to `max_prompts_per_sku` images per SKU as Visual Prompts.
        2. For DINOv2: Computes the MEAN feature (Prototype) for each SKU using ALL available images.
        """
        print(f"Building Gallery from {root_dir}...")
        
        total_prompts = 0
        
        for series_name in os.listdir(root_dir):
            series_path = os.path.join(root_dir, series_name)
            if not os.path.isdir(series_path) or series_name.startswith("."): continue
            
            for sku_name in os.listdir(series_path):
                sku_path = os.path.join(series_path, sku_name)
                if not os.path.isdir(sku_path) or sku_name.startswith("."): continue
                
                sku_embs = []
                sku_imgs = []
                
                # Load images
                files = sorted([f for f in os.listdir(sku_path) if f.lower().endswith(('.jpg', '.png'))])
                
                for i, fname in enumerate(files):
                    fpath = os.path.join(sku_path, fname)
                    try:
                        img = Image.open(fpath).convert("RGB")
                        # For Owl-ViT Prompts
                        if i < max_prompts_per_sku:
                            self.gallery_prompts.append(img)
                        
                        # For DINOv2 Prototype
                        emb = self.extract_dino_feature(img)
                        sku_embs.append(emb)
                        
                    except Exception as e:
                        print(f"Error loading {fpath}: {e}")
                
                if sku_embs:
                    # Compute DINO Prototype
                    proto = torch.mean(torch.cat(sku_embs, dim=0), dim=0, keepdim=True)
                    proto = F.normalize(proto, p=2, dim=-1)
                    self.gallery_features[sku_name] = proto
                    self.sku_list.append(sku_name)
                    print(f"  Loaded SKU '{sku_name}': {len(sku_embs)} samples (Using {min(len(files), max_prompts_per_sku)} as prompts)")

        print(f"Gallery Built. Total Visual Prompts (Owl-ViT): {len(self.gallery_prompts)}")
        print(f"Total SKU Prototypes (DINOv2): {len(self.gallery_features)}")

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

    def run(self, target_path, output_path, box_thr=0.1, series_thr=0.4, sku_thr=0.4):
        print(f"Processing {target_path}...")
        try:
            target_img = Image.open(target_path).convert("RGB")
        except: return
        
        # 1. Detection (Owl-ViT)
        t0 = time.time()
        boxes, scores = self.detect_owl(target_img, box_threshold=box_thr)
        print(f"  Owl-ViT detected {len(boxes)} candidates in {time.time()-t0:.2f}s")
        
        # Global NMS to merge overlapping detections from different prompts
        boxes, scores = self.nms_global(boxes, scores, iou_threshold=0.4)
        print(f"  After NMS: {len(boxes)} candidates")
        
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
    
    def visualize(self, img, results, output_path):
        draw = ImageDraw.Draw(img)
        try:
            font = ImageFont.truetype("/System/Library/Fonts/PingFang.ttc", 30)
        except:
            font = ImageFont.load_default()
            
        for res in results:
            box = res['box']
            color = (0, 255, 0) if not res['is_uncertain'] else (255, 165, 0)
            
            draw.rectangle(box, outline=color, width=4)
            
            label = f"{res['sku']} ({res['score']:.2f})"
            # Also show owl score?
            # label += f" | Owl:{res['owl_score']:.2f}"
            
            if res['is_uncertain']: label += "?"
            
            draw.text((box[0], box[1]-30), label, fill=color, font=font)
            
        img.save(output_path)
        print(f"Saved result to {output_path}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test_path", default="data/陈列图")
    parser.add_argument("--gallery_dir", default="data/gallery_hierarchical")
    parser.add_argument("--output_dir", default="results_owl")
    parser.add_argument("--box_thr", type=float, default=0.6)
    
    args = parser.parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    reid = HybridReID()
    reid.build_gallery(args.gallery_dir)
    
    if os.path.isfile(args.test_path):
        out_name = os.path.basename(args.test_path).replace(".jpg", "_owl.jpg")
        reid.run(args.test_path, os.path.join(args.output_dir, out_name), box_thr=args.box_thr)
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
                    reid.run(input_path, out_path, box_thr=args.box_thr)

if __name__ == "__main__":
    main()
