import os
import hashlib

RAW_ROOT = "data/产品图/raw"

def calculate_md5(filepath):
    hash_md5 = hashlib.md5()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(4096), b""):
            hash_md5.update(chunk)
    return hash_md5.hexdigest()

def analyze():
    print(f"Scanning {RAW_ROOT}...")
    
    seen_hashes = {}
    duplicates = []
    total_files = 0
    
    for root, _, files in os.walk(RAW_ROOT):
        # Determine relative path components
        rel_path = os.path.relpath(root, RAW_ROOT)
        parts = rel_path.split(os.sep)
        if any(p.startswith(".") for p in parts): continue

        for f in files:
            if f.startswith("."): continue
            if not f.lower().endswith(('.jpg', '.jpeg', '.png', '.webp', '.bmp')): continue
            
            total_files += 1
            path = os.path.join(root, f)
            file_hash = calculate_md5(path)
            
            if file_hash in seen_hashes:
                original = seen_hashes[file_hash]
                duplicates.append((original, path))
            else:
                seen_hashes[file_hash] = path
                
            if total_files % 500 == 0:
                print(f"Scanned {total_files} files...")

    unique_count = len(seen_hashes)
    duplicate_count = len(duplicates)
    
    print("\n" + "="*40)
    print(f"Total Images:     {total_files}")
    print(f"Unique Images:    {unique_count}")
    print(f"Duplicate Images: {duplicate_count}")
    print(f"Duplicate Rate:   {duplicate_count/total_files*100:.1f}%")
    print("="*40)

if __name__ == "__main__":
    analyze()
