import os
import argparse
import sys
import torch
import numpy as np
from PIL import Image
from pathlib import Path
from sam2.build_sam import build_sam2
from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
import shutil

# Add current directory to path to import local modules
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)

def save_sam_crops(image, masks, output_dir, base_name):
    # Save each mask as a separate crop
    # Filter: Area > 5% of image?
    # Or just save all confidently?
    
    W, H = image.size
    count = 0
    
    # Sort by metrics?
    # Sort by area descending
    masks = sorted(masks, key=lambda x: x['area'], reverse=True)
    
    valid_masks = []
    for i, mask_data in enumerate(masks):
        # Filter small
        if mask_data['area'] >= (W * H * 0.20):
            valid_masks.append(mask_data)
            
    # Fallback: if no valid masks, take the largest one
    if not valid_masks and len(masks) > 0:
        valid_masks.append(masks[0]) # Masks are already sorted by area desc
        
    for i, mask_data in enumerate(valid_masks):
        # Get bbox
        x, y, w, h = mask_data['bbox']
        # Convert to int
        x1, y1 = int(x), int(y)
        x2, y2 = int(x+w), int(y+h)
        
        # Crop
        crop = image.crop((x1, y1, x2, y2))
        
        out_name = f"{base_name}_sam{i}.jpg"
        out_path = os.path.join(output_dir, out_name)
        crop.save(out_path)
        count += 1
        
    return count

def main():
    parser = argparse.ArgumentParser(description="Run SAM2 on a gallery directory recursively.")
    parser.add_argument("--input", required=True, help="Input gallery root")
    parser.add_argument("--output", required=True, help="Output gallery root")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", help="Device to use")
    parser.add_argument("--checkpoint", default="SAM/checkpoints/sam2.1_hiera_large.pt", help="Path to checkpoint")
    parser.add_argument("--shard_id", type=int, default=0, help="Shard ID (0-indexed)")
    parser.add_argument("--num_shards", type=int, default=1, help="Total number of shards")
    parser.add_argument("--config", default="sam2.1/sam2.1_hiera_l.yaml", help="Path to config")
    
    args = parser.parse_args()
    
    print(f"Loading SAM2 on {args.device} (Shard {args.shard_id}/{args.num_shards})...")
    sam2_model = build_sam2(args.config, args.checkpoint, device=args.device, apply_postprocessing=False)
    
    mask_generator = SAM2AutomaticMaskGenerator(
        model=sam2_model,
        points_per_side=32, 
        points_per_batch=64,
        pred_iou_thresh=0.7,
        stability_score_thresh=0.90,
        crop_n_layers=0,
        min_mask_region_area=100.0,
    )
    
    # Collect all tasks first
    all_tasks = []
    for root, dirs, files in os.walk(args.input):
        for file in files:
            if file.lower().endswith(('.jpg', '.png', '.jpeg')):
                all_tasks.append((root, file))
                
    # Sharding
    my_tasks = [t for i, t in enumerate(all_tasks) if i % args.num_shards == args.shard_id]
    print(f"Shard {args.shard_id}: Processing {len(my_tasks)} / {len(all_tasks)} images.")
    
    count_processed = 0
    
    for root, file in my_tasks:
        img_path = os.path.join(root, file)
        relative_path = os.path.relpath(root, args.input)
        
        # Skip hidden
        if relative_path.startswith("."): continue
        
        target_dir = os.path.join(args.output, relative_path)
        os.makedirs(target_dir, exist_ok=True)
        
        base_name = os.path.splitext(file)[0]
        
        # Check existence (Simple check: if any file starts with base_name_sam)
        # Or checking specific pattern.
        # Strict check: "base_name_sam0.jpg"
        # But maybe we want to re-run?
        # User asked to "re-cut". But if I restarting, I want to skip what I did in previous minutes.
        # Previous run I did ~100 images.
        if os.path.exists(os.path.join(target_dir, f"{base_name}_sam0.jpg")):
            # assume done
            continue
            
        try:
            image = Image.open(img_path).convert("RGB")
            w, h = image.size
            image_np = np.array(image)
        except:
            print(f"Error reading {img_path}")
            continue
            
        # Generate
        try:
            masks = mask_generator.generate(image_np)
        except Exception as e:
            print(f"SAM Error on {img_path}: {e}")
            continue
            
        # Save
        n_saved = save_sam_crops(image, masks, target_dir, base_name)
        count_processed += 1
        if count_processed % 10 == 0:
            print(f"Shard {args.shard_id}: Processed {count_processed} images.")
            
    print(f"Shard {args.shard_id} Done.")

if __name__ == "__main__":
    main()
