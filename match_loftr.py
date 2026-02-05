import os
import argparse
import json
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image, ImageDraw
import cv2
import sys
# Add root to sys.path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from reid_level2_hierarchical import HierarchicalReID
import pandas as pd

# Try importing kornia
try:
    import kornia
    from kornia.feature import LoFTR
except ImportError:
    print("Error: kornia not found. Please install with `uv pip install kornia`")
    exit(1)

def match_loftr():
    parser = argparse.ArgumentParser()
    parser.add_argument("--img_path", required=True, help="Original full image path")
    parser.add_argument("--sam_dir", required=True, help="Directory containing SAM results (instances/, instance_info.csv)")
    parser.add_argument("--gallery_dir", default="./data/gallery_sam", help="Path to gallery")
    parser.add_argument("--device", default="mps", help="Device (cuda/mps/cpu)")
    parser.add_argument("--top_k_retrieval", type=int, default=10, help="Number of candidates to retrieve with DINO before LoFTR")
    parser.add_argument("--dino_threshold", type=float, default=0.8, help="Minimum DINO score to consider a candidate")
    parser.add_argument("--loftr_conf", type=float, default=0.7, help="LoFTR confidence threshold for matches")
    parser.add_argument("--match_threshold", type=int, default=15, help="Minimum number of inliers to consider a match")
    args = parser.parse_args()

    device = torch.device(args.device)
    print(f"Loading LoFTR on {device}...")
    matcher = LoFTR(pretrained="outdoor").to(device).eval()

    print(f"Loading ReID model on {device}...")
    reid = HierarchicalReID(device=args.device)
    print(f"Building gallery from {args.gallery_dir}...")
    reid.build_gallery(args.gallery_dir)

    final_results = []
    
    # Load original image for visualization
    target_img = Image.open(args.img_path).convert("RGB")
    
    # Load instance info
    csv_path = os.path.join(args.sam_dir, 'instance_info.csv')
    if not os.path.exists(csv_path):
        print(f"CSV not found: {csv_path}")
        return

    df = pd.read_csv(csv_path, encoding='utf-8')
    file_box_dict = {}
    for index, row in df.iterrows():
        try:
            bbox_str = row["bbox"]
            if isinstance(bbox_str, str):
                bbox = [float(item) for item in bbox_str.strip("[]").split(", ")]
                # Convert XYWH to XYXY
                bbox = [bbox[0], bbox[1], bbox[0] + bbox[2], bbox[1] + bbox[3]]
            else:
                bbox = bbox_str
            file_box_dict[row["filename"]] = bbox
        except: pass

    instances_dir = os.path.join(args.sam_dir, "instances")
    all_files = [f for f in os.listdir(instances_dir) if f.lower().endswith(('.jpg', '.png'))]
    
    print(f"Processing {len(all_files)} instances...")
    
    for i, fname in enumerate(all_files):
        img_path = os.path.join(instances_dir, fname)
        try:
            query_pil = Image.open(img_path).convert("RGB")
            # Extract DINO Feature for Candidate Retrieval
            query_emb = reid.extract_feature(query_pil)
        except: continue

        # --- Stage 1: Candidate Retrieval (DINO) ---
        candidates = [] # List of (score, name, path, type)
        
        # Flatten the gallery iteration
        # This is slightly inefficient but fine for 1400 items
        for name, data in reid.gallery.items():
            # Check Leaf
            if data['type'] == 'leaf':
                if not isinstance(data['embs'], torch.Tensor):
                    print(f"DEBUG: {name} 'embs' is {type(data['embs'])}")
                    # Try to fix?
                    # valid_embs = torch.stack(data['embs']) if isinstance(data['embs'], list) else data['embs']
                    continue
                
                sims = torch.matmul(query_emb, data['embs'].T) # (1, N)
                # Max score in this leaf
                max_val, max_idx = torch.max(sims, dim=1)
                score = max_val.item()
                idx = max_idx.item()
                path = data['paths'][idx]
                candidates.append({
                    "score": score, 
                    "name": name, 
                    "path": path, 
                    "type": "leaf", 
                    "l1": name, 
                    "l2": None
                })
            elif data['type'] == 'series':
                # iterate SKUs
                 for sku_name, sku_embs in data['skus_embs'].items():
                     sims = torch.matmul(query_emb, sku_embs.T)
                     max_val, max_idx = torch.max(sims, dim=1)
                     score = max_val.item()
                     idx = max_idx.item()
                     # Need path
                     path = data['skus_paths'][sku_name][idx]
                     candidates.append({
                        "score": score,
                         "name": f"{name}-{sku_name}",
                         "path": path,
                         "type": "series",
                         "l1": name,
                         "l2": sku_name
                     })

        # Filter by DINO threshold
        candidates = [c for c in candidates if c['score'] >= args.dino_threshold]

        # Sort by DINO score
        candidates.sort(key=lambda x: x['score'], reverse=True)
        top_candidates = candidates[:args.top_k_retrieval]
        
        # --- Stage 2: Voting & Verification ---
        best_match = None
        best_loftr_score = 0
        final_method = "LoFTR" # or "Voting"
        
        # 2.1 Voting Logic
        if not top_candidates:
             print(f"[{i+1}/{len(all_files)}] {fname} -> No Match (DINO < {args.dino_threshold})")
             # Skip to save logic (best_match is None)
        else:
            # Count labels in top candidates
            label_counts = {}
            for c in top_candidates:
                lbl = c['name']
                label_counts[lbl] = label_counts.get(lbl, 0) + 1
                
            # Find max vote
            if label_counts:
                vote_label, vote_count = max(label_counts.items(), key=lambda x: x[1])
                
                # Dynamic Voting Threshold
                num_candidates = len(top_candidates)
                if num_candidates == args.top_k_retrieval:
                    required_ratio = 0.6
                else:
                    required_ratio = 0.8
                
                required_votes = int(np.ceil(num_candidates * required_ratio))

                # User Rule: Dynamic Threshold
                if vote_count >= required_votes:
                    # Find the candidate object that matches this label (pick best score one)
                    for c in top_candidates:
                        if c['name'] == vote_label:
                            best_match = c
                            break
                    best_loftr_score = -1 # Not used
                    final_method = "Voting"
                    print(f"[{i+1}/{len(all_files)}] {fname} -> {best_match['name']} (Voting: {vote_count}/{num_candidates}, Req: {required_votes})")

        # 2.2 LoFTR Logic (Fallback)
        if not best_match:
            # Run LoFTR
            # Convert query to Tensor for LoFTR
            q_tensor = load_torch_image(img_path, device)
            
            for cand in top_candidates:
                c_path = cand['path']
                c_tensor = load_torch_image(c_path, device)
                
                input_dict = {"image0": q_tensor, "image1": c_tensor}
                
                with torch.no_grad():
                    matches = matcher(input_dict)
                    
                # Filter by confidence
                conf_mask = matches['confidence'] > args.loftr_conf
                num_matches = conf_mask.sum().item()
                
                if num_matches > best_loftr_score:
                    best_loftr_score = num_matches
                    best_match = cand
            
            # Threshold Check (>10)
            if best_match and best_loftr_score > 10: # User asked for > 10 (so >= 11? or >= 10? "Over 10" strictly. Let's use > 10)
                 print(f"[{i+1}/{len(all_files)}] {fname} -> {best_match['name']} (Matches: {best_loftr_score}, DINO: {best_match['score']:.2f})")
            else:
                 best_match = None
                 print(f"[{i+1}/{len(all_files)}] {fname} -> No Match (Best: {best_loftr_score})")

        # Save Result
        if best_match:
            result_entry = {
                "instance": fname,
                "box": file_box_dict.get(fname, [0,0,0,0]),
                "score": float(best_loftr_score) if final_method == "LoFTR" else 999.0, # High score for voting
                "dino_score": best_match['score'],
                "method": final_method,
                "l1": best_match['l1'],
                "l2": best_match.get('l2'),
                "display_label": best_match['name']
            }
            final_results.append(result_entry)

    # Post Process NMS
    final_results = post_process_optimization(final_results)
    
    # Save
    out_json = os.path.join(args.sam_dir, "match_results_loftr.json")
    with open(out_json, 'w') as f:
        json.dump(final_results, f, indent=4, ensure_ascii=False)
        
    out_img = os.path.join(args.sam_dir, "result_loftr.jpg")
    reid.visualize(target_img, final_results, out_img)
    print(f"Done. Saved to {out_img}")

def load_torch_image(path, device, size=(640, 640)):
    # Load as grayscale, resize to fixed size for consistency?
    # Or keep aspect ratio? LoFTR works better with aspect ratio preserved but resizing to roughly same scale.
    # Let's simply resize to 640x640 for now, or 480x480 for speed.
    # 480 might be faster.
    import cv2
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None: return torch.zeros(1, 1, size[1], size[0], device=device)
    img = cv2.resize(img, size)
    tensor = torch.from_numpy(img).float()[None, None] / 255.0
    return tensor.to(device)

def post_process_optimization(results):
    # (Copied simple NMS logic from match_sam_results)
    if not results: return []
    try:
        from shapely.geometry import box
    except: return results
    
    # Sort by score (Match Count)
    results.sort(key=lambda x: x['score'], reverse=True)
    
    kept = []
    shapely_boxes = []
    
    for r in results:
        b = r['box']
        new_box = box(b[0], b[1], b[2], b[3])
        
        is_bad = False
        for k_idx, k_box in enumerate(shapely_boxes):
            inter = new_box.intersection(k_box).area
            min_area = min(new_box.area, k_box.area)
            if min_area > 0 and (inter / min_area) > 0.8:
                is_bad = True
                break
        
        if not is_bad:
            kept.append(r)
            shapely_boxes.append(new_box)
            
    return kept

if __name__ == "__main__":
    match_loftr()
