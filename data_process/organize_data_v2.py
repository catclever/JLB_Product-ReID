import os
import shutil
import uuid
import re
from pathlib import Path

# Config
RAW_ROOT = "data/产品图/raw"
DEST_ROOT = "data/产品图/processed"

def get_product_name_from_filename(filename):
    """
    Heuristic to extract product name from filename.
    Format usually: {Name}-{Suffix}.ext or {Name}--{Suffix}.ext
    Suffix usually contains keywords like 左侧, 右侧, 正面, 斜上方, 度.
    """
    stem = Path(filename).stem
    
    # Common angle keywords
    angle_keywords = [
        "右侧", "左侧", "正面", "侧面", "斜上方", "正前方", 
        "右45", "左45", "45度", "背面", "顶视"
    ]
    
    # Strategy 1: Find the *last* occurrence of a separator that precedes an angle keyword.
    # Actually, simpler: split by - or --.
    # Look for the chunk that starts with an angle keyword.
    
    # Normalize separators
    stem = stem.replace("--", "-")
    parts = stem.split("-")
    
    # If no dash, return stem
    if len(parts) == 1:
        return stem
    
    # Find the split point
    # We Iterate from the end. If the part looks like a suffix (angle or just number), we drop it.
    
    # But wait, "150g" is a spec, "右侧1" is an angle.
    # We want to keep "150g" but drop "右侧1".
    
    # Re-assemble and use Regex to strip the tail strictly?
    # Regex: ([-_]?(右侧|左侧|正面|侧面|斜上方|正前方|右45|左45|45度|背面|顶视).*)$
    
    pattern = r"[-_]*(" + "|".join(angle_keywords) + r").*$"
    match = re.search(pattern, stem)
    
    if match:
        name = stem[:match.start()]
    else:
        # Fallback: if no angle keyword found, maybe it is just "Name-1.jpg"?
        name = stem
        
    # Strip (N) suffix which usually indicates duplicates
    name = re.sub(r"\s+\(\d+\)$", "", name).strip()
        
    return name.strip()

def main():
    if not os.path.exists(RAW_ROOT):
        print(f"Error: {RAW_ROOT} does not exist.")
        return

    if os.path.exists(DEST_ROOT):
        print(f"Warning: {DEST_ROOT} already exists. Merging/Overwriting...")
    else:
        os.makedirs(DEST_ROOT)
        
    count = 0
    
    # Walk
    for root, dirs, files in os.walk(RAW_ROOT):
        # Determine relative path components
        rel_path = os.path.relpath(root, RAW_ROOT)
        if rel_path == ".":
            # We are at raw root. Files here?
            # User said "Source" folders.
            pass
            
        parts = rel_path.split(os.sep)
        
        # Filter hidden
        if any(p.startswith(".") for p in parts):
            continue
            
        # Case 1: Source/Product/File (Folder Name based)
        # Depth mapping:
        # data/产品图/raw (depth 0)
        # data/产品图/raw/Source (depth 1) -> parts=['Source'] (Files here are Case 2)
        # data/产品图/raw/Source/Product (depth 2) -> parts=['Source', 'Product'] (Files here are Case 1)
        
        for f in files:
            if f.startswith("."): continue
            if not f.lower().endswith(('.jpg', '.jpeg', '.png', '.webp', '.bmp')): continue
            
            src_path = os.path.join(root, f)
            
            # Logic
            if len(parts) >= 2: 
                # e.g. ["河南大区", "奶皮子"]
                # Structure: Source -> Product -> Images
                product_name = parts[1] # The folder name
                
            elif len(parts) == 1:
                # e.g. ["中百仓储"]
                # Structure: Source -> Images
                # Need to parse filename
                product_name = get_product_name_from_filename(f)
            else:
                # At root? Skip or handle?
                continue
                
            # Clean product name (strip duplicates/suffixes)
            product_name = re.sub(r"\s*\(\d+\)$", "", product_name).strip()
            
            # Create dest folder
            dest_dir = os.path.join(DEST_ROOT, product_name)
            os.makedirs(dest_dir, exist_ok=True)
            
            # Generate UUID name
            ext = os.path.splitext(f)[1].lower()
            new_name = f"{uuid.uuid4().hex}{ext}"
            dest_path = os.path.join(dest_dir, new_name)
            
            # Copy
            shutil.copy2(src_path, dest_path)
            count += 1
            
            if count % 100 == 0:
                print(f"Processed {count} images...")

    print(f"Done. Total {count} images organized into {DEST_ROOT}")

if __name__ == "__main__":
    main()
