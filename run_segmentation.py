import os
import argparse
import sys
import torch
import numpy as np
from PIL import Image
from pathlib import Path
from sam2.build_sam import build_sam2
from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator

# Add current directory to path to import local modules
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)

from milk_split_target import save_segmented_instances

def main():
    parser = argparse.ArgumentParser(description="Run SAM2 segmentation on an image.")
    parser.add_argument("--input", required=True, help="Path to input image")
    parser.add_argument("--output", required=True, help="Path to output directory")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", help="Device to use")
    parser.add_argument("--checkpoint", default="SAM/checkpoints/sam2.1_hiera_large.pt", help="Path to checkpoint")
    parser.add_argument("--config", default="sam2.1/sam2.1_hiera_l.yaml", help="Path to config (relative to sam2_configs or absolute)")
    parser.add_argument("--points_per_batch", type=int, default=32, help="Points per batch for mask generation")
    parser.add_argument("--points_per_side", type=int, default=64, help="Points per side")
    parser.add_argument("--no_m2m", action="store_true", help="Disable M2M")
    
    args = parser.parse_args()
    
    # Fix config path handling
    # SAM2 expects config name or path. If relative, it searches in its own config dir.
    # We pass the absolute path if it exists, or the name.
    
    print(f"Loading SAM2 from {args.checkpoint}...")
    # build_sam2 expects config file path
    sam2_model = build_sam2(args.config, args.checkpoint, device=args.device, apply_postprocessing=False)
    
    mask_generator = SAM2AutomaticMaskGenerator(
        model=sam2_model,
        points_per_side=args.points_per_side,
        points_per_batch=args.points_per_batch,
        pred_iou_thresh=0.7,
        stability_score_thresh=0.92,
        stability_score_offset=0.7,
        crop_n_layers=1,
        box_nms_thresh=0.7,
        crop_n_points_downscale_factor=2,
        min_mask_region_area=25.0,
        use_m2m=not args.no_m2m,
    )
    
    # Process Input
    input_path = Path(args.input)
    if input_path.is_file():
        image_files = [input_path]
    elif input_path.is_dir():
        image_files = list(input_path.glob("*.jpg")) + list(input_path.glob("*.png")) + list(input_path.glob("*.jpeg"))
    else:
        print(f"Input {input_path} not found.")
        return

    for img_path in image_files:
        print(f"Processing {img_path}...")
        try:
            image = Image.open(img_path).convert("RGB")
            image_np = np.array(image)
        except Exception as e:
            print(f"Failed to load image {img_path}: {e}")
            continue
            
        masks = mask_generator.generate(image_np)
        print(f"  Found {len(masks)} masks.")
        
        # Output dir for this image
        if len(image_files) > 1:
            # If batch, create subdir for each image
            img_out_dir = Path(args.output) / img_path.stem
        else:
            img_out_dir = Path(args.output)
            
        save_segmented_instances(
            image_np, 
            masks, 
            output_dir=str(img_out_dir),
            save_original_with_masks=True
        )
        print(f"  Saved to {img_out_dir}")

if __name__ == "__main__":
    main()
