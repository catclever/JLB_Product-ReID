
import os, json
import sys
from PIL import Image, ImageDraw, ImageFont
import pandas as pd

current_dir = os.path.dirname(os.path.abspath(__file__))
repo_root = os.path.dirname(current_dir)
sys.path.append(repo_root)

from reid_level2_hierarchical import HierarchicalReID
import torch


import argparse

def img_compare():
    parser = argparse.ArgumentParser()
    parser.add_argument("--img_path", required=True, help="Original full image path")
    parser.add_argument("--sam_dir", required=True, help="Directory containing SAM results (instances/, instance_info.csv)")
    parser.add_argument("--gallery_dir", default="./data/gallery_sam", help="Path to gallery")
    parser.add_argument("--device", default="mps", help="Device")
    parser.add_argument("--model", default="dino", choices=["dino", "siglip"], help="Model type: dino or siglip")
    args = parser.parse_args()

    reid = HierarchicalReID(device=args.device, model_type=args.model, load_detector=False)
    reid.build_gallery(args.gallery_dir)
    final_results = []
    select_final_results = []

    if not os.path.exists(args.img_path):
        print(f"Image not found: {args.img_path}")
        return
    target_img = Image.open(args.img_path).convert("RGB")

    csv_path = os.path.join(args.sam_dir, 'instance_info.csv')
    if not os.path.exists(csv_path):
        print(f"CSV not found: {csv_path}")
        return

    file_box_dict = {}
    df = pd.read_csv(csv_path, encoding='utf-8')
    # 遍历每一行数据
    for index, row in df.iterrows():
        try:
            # 处理每一行数据
            # print(row["filename"], row["bbox"])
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
    all_files = [f for f in os.listdir(instances_dir) if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
    print(f"Processing {len(all_files)} instances from {instances_dir}...")

    for fname in all_files:
        # print("begin parse:", fname)
        img_path = os.path.join(instances_dir, fname)
        try:
            img = Image.open(img_path).convert("RGB")
            emb = reid.extract_feature(img)
        except: continue

        # --- Stage 1: Level 1 Matching (Series or Leaf Class) ---
        best_l1 = "Unknown"
        best_l1_score = -1.0
        best_l1_data = None
        series_thr = 0.8
        series_thr_high = 0.4

        for name, data in reid.gallery.items():
            # Center Sim
            sim = (emb @ data['center'].T).item()
            # print("get sim, name", sim, name)
            if sim > best_l1_score:
                best_l1_score = sim
                best_l1 = name
                best_l1_data = data
                # print("Best get center sim, name", sim, name)

            # Child Embs Sim (Max)
            # Ensure data['embs'] is tensor
            if isinstance(data['embs'], torch.Tensor):
                sims = torch.matmul(emb, data['embs'].T)
                max_sim = sims.max().item()
                if max_sim > best_l1_score:
                    best_l1_score = max_sim
                    best_l1 = name
                    best_l1_data = data
                    # print("Best get child sim, name", max_sim, name)

        # Allow low threshold items to pass for later filtering?
        if best_l1_score < series_thr:
            # print("too low score, continue",)
            continue  # Threshold filter
            pass

        is_uncertain = False
        # Check Dual Threshold
        if fname not in file_box_dict:
            # print("error fname", fname)
            continue

        result_entry = {
            "instance": fname,
            "box": file_box_dict[fname],
            "score": best_l1_score,
            "l1": best_l1,
            "l2": None,
            "display_label": best_l1,
            "is_leaf": True,
            "is_uncertain": is_uncertain
        }

        # --- Stage 2: Level 2 Matching (If Series) ---
        if best_l1_data and best_l1_data['type'] == 'series':
            result_entry['is_leaf'] = False
            sku_centers = best_l1_data['skus']
            skus_embs = best_l1_data['skus_embs']
            best_sku = "Unknown"
            best_sku_score = -1.0
            # print("get best level2")
            for sku_name, sku_center in sku_centers.items():
                sim = (emb @ sku_center.T).item()
                # print("get series centor sim, name", sim, sku_name)

                if sim > best_sku_score:
                    best_sku_score = sim
                    best_sku = sku_name
                    # print("Best series sim, name", sim, sku_name)

                if sku_name in skus_embs:
                    child_embs = skus_embs[sku_name]
                    if isinstance(child_embs, torch.Tensor):
                        sims = torch.matmul(emb, child_embs.T)
                        max_sim = sims.max().item()
                        if max_sim > best_sku_score:
                            best_sku_score = max_sim
                            best_sku = sku_name
                            # print("Best series get child sim, name", max_sim, sku_name)


            result_entry['l2'] = best_sku
            # User requested: "Must choose highest score SKU, no threshold"
            result_entry['display_label'] = f"{best_l1}-{best_sku}"
            # Update score to use SKU score for sorting/NMS if available
            # result_entry['score'] = best_sku_score

        final_results.append(result_entry)
        if result_entry["score"] > 0.8:
            select_final_results.append(result_entry)
            print(f"{fname} -> {result_entry['display_label']} (Score: {result_entry['score']:.4f})")


    out_json = os.path.join(args.sam_dir, f"segments_tag_result_child_compare_{args.model}.json")
    with open(out_json, 'w', encoding='utf-8') as f:
        f.write(json.dumps(final_results, ensure_ascii=False, indent=4))

    out_img = os.path.join(args.sam_dir, f"sam_compare_result_{args.model}.jpg")
    reid.visualize(target_img, select_final_results, out_img)
    print(f"Done. Saved to {out_img}")


if __name__ == "__main__":
    img_compare()
