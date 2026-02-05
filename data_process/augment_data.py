import os
import argparse
import random
import shutil
from PIL import Image, ImageFilter
from tqdm import tqdm
import itertools

def clean_generated(root_dir):
    print(f"Cleaning generated files in {root_dir}...")
    removed = 0
    for root, dirs, files in os.walk(root_dir):
        for f in files:
            if "_aug_" in f:
                os.remove(os.path.join(root, f))
                removed += 1
    print(f"Removed {removed} generated files.")

def augment_data(root_dir, target_count=None, sigma_min=5, sigma_max=10, shrink_min=0.5, shrink_max=0.8, reset=False, multiplier=3):
    if reset:
        clean_generated(root_dir)
        
    print(f"Scanning {root_dir}...")
    
    # 1. Count images per SKU (Leaf Folders)
    sku_counts = {}
    sku_originals = {}
    
    for root, dirs, files in os.walk(root_dir):
        imgs = [f for f in files if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
        if not imgs: continue
        
        sku_name = os.path.basename(root)
        all_imgs = [os.path.join(root, f) for f in imgs]
        orig_imgs = [p for p in all_imgs if "_aug_" not in p]
        
        rel_path = os.path.relpath(root, root_dir)
        sku_key = rel_path
        
        sku_counts[sku_key] = len(all_imgs)
        sku_originals[sku_key] = orig_imgs

    if not sku_counts:
        print("No SKUs found.")
        return

    # 2. Determine Target Count
    # Logic: Even the max class should be augmented to avoid "Clear=ClassA" bias.
    # So Target = Max_Original_Count * Multiplier
    max_orig = max([len(v) for v in sku_originals.values()])
    
    # If target not specified, use Multiplier logic
    if target_count is None:
        target_count = max_orig * multiplier
    else:
        # If target specified, ensure at least that
        target_count = max(target_count, max_orig)
        
    print(f"Max Original Count: {max_orig}")
    print(f"Target Count (Balancing): {target_count} (Multiplier {multiplier}x)")
    print("-" * 30)
    
    # 3. Generate
    for sku_key, origs in sku_originals.items():
        if not origs:
            print(f"SKU '{sku_key}': Skipped (No originals)")
            continue
            
        current_total = sku_counts[sku_key]
        needed = target_count - current_total
        
        if needed <= 0:
            print(f"SKU '{sku_key}': {current_total} (Enough)")
            continue
            
        print(f"SKU '{sku_key}': {current_total} -> +{needed} copies...")
        
        sku_dir = os.path.join(root_dir, sku_key)
        
        # Source Iterator: Ensure we use every original equally
        src_iter = itertools.cycle(origs)
        
        for i in tqdm(range(needed), leave=False):
            src_path = next(src_iter)
            try:
                with Image.open(src_path) as img:
                    img = img.convert("RGB")
                    
                    # 1. Shrink (Downscale)
                    w, h = img.size
                    scale = random.uniform(shrink_min, shrink_max)
                    new_w = int(w * scale)
                    new_h = int(h * scale)
                    img = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
                    
                    # 2. Blur
                    sigma = random.uniform(sigma_min, sigma_max)
                    aug_img = img.filter(ImageFilter.GaussianBlur(radius=sigma))
                    
                    import uuid
                    suffix = str(uuid.uuid4())[:8]
                    
                    base_name = os.path.splitext(os.path.basename(src_path))[0]
                    out_name = f"{base_name}_aug_s{scale:.2f}_b{sigma:.1f}_{suffix}.jpg"
                    out_path = os.path.join(sku_dir, out_name)
                    
                    aug_img.save(out_path, quality=85)
            except Exception as e:
                print(f"Error processing {src_path}: {e}")

    print("\nAugmentation Complete.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="data/gallery_clean", help="Root directory containing Series subfolders")
    parser.add_argument("--target", type=int, default=None, help="Force specific count")
    parser.add_argument("--clean", action="store_true", help="Remove all augmented images")
    parser.add_argument("--reset", action="store_true", help="Clean first, then Re-Generate")
    parser.add_argument("--multiplier", type=int, default=3, help="Multiplier for Max Count")
    
    parser.add_argument("--sigma_min", type=float, default=2, help="Min Blur Sigma")
    parser.add_argument("--sigma_max", type=float, default=5, help="Max Blur Sigma")
    parser.add_argument("--shrink_min", type=float, default=0.5, help="Min Shrink Scale")
    parser.add_argument("--shrink_max", type=float, default=0.9, help="Max Shrink Scale")
    
    args = parser.parse_args()
    
    if args.clean:
        clean_generated(args.root)
    else:
        augment_data(args.root, args.target, args.sigma_min, args.sigma_max, 
                    args.shrink_min, args.shrink_max, args.reset, args.multiplier)
