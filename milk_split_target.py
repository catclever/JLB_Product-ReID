import torch
import numpy as np
from PIL import Image
import cv2
import os
from pathlib import Path

# 假设你已经有了SAM2的相关导入
from sam2.build_sam import build_sam2
from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator


def extract_instance(original_image, mask, instance_id, padding_ratio=0.05, bg_color=(255, 255, 255),
                     min_area_threshold=100):
    """
    根据掩码从原图中提取商品实例

    参数:
        original_image: 原始图像 (numpy array, RGB格式)
        mask: 分割掩码 (字典，包含'segmentation'等字段)
        instance_id: 实例ID
        padding_ratio: 边界框填充比例
        bg_color: 背景颜色
        min_area_threshold: 最小面积阈值

    返回:
        提取的实例图像 (PIL Image) 或 None
    """
    try:
        # 1. 从mask字典中获取分割掩码
        if isinstance(mask, dict) and 'segmentation' in mask:
            binary_mask = mask['segmentation'].astype(np.uint8) * 255
        else:
            binary_mask = mask.astype(np.uint8) * 255

        # 2. 检查掩码面积是否过小
        mask_area = cv2.countNonZero(binary_mask)
        if mask_area < min_area_threshold:
            print(f"实例 {instance_id} 面积过小 ({mask_area} 像素), 跳过")
            return None

        # 3. 寻找掩码的轮廓和边界框
        contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if not contours:
            print(f"实例 {instance_id} 未找到有效轮廓")
            return None

        # 合并所有轮廓
        all_contours = np.vstack(contours)
        x, y, w, h = cv2.boundingRect(all_contours)

        # 4. 添加填充到边界框
        pad_x = int(w * padding_ratio)
        pad_y = int(h * padding_ratio)

        # 确保填充后不超出图像边界
        x_start = max(0, x - pad_x)
        y_start = max(0, y - pad_y)
        x_end = min(original_image.shape[1], x + w + pad_x)
        y_end = min(original_image.shape[0], y + h + pad_y)

        bbox_width = x_end - x_start
        bbox_height = y_end - y_start

        # 5. 裁剪掩码和原始图像
        cropped_mask = binary_mask[y_start:y_end, x_start:x_end]
        cropped_image = original_image[y_start:y_end, x_start:x_start + bbox_width]

        # 6. 确保裁剪的图像和掩码尺寸一致
        if cropped_image.shape[:2] != cropped_mask.shape:
            # 调整掩码尺寸以匹配图像
            cropped_mask = cv2.resize(cropped_mask, (cropped_image.shape[1], cropped_image.shape[0]))

        # 7. 创建背景图像
        if bg_color is None:
            # 创建透明背景 (RGBA)
            result_rgba = np.zeros((bbox_height, bbox_width, 4), dtype=np.uint8)
            result_rgba[:, :, :3] = cropped_image

            # 使用掩码作为Alpha通道
            mask_resized = cv2.resize(cropped_mask, (bbox_width, bbox_height))
            result_rgba[:, :, 3] = mask_resized

            # 转换为PIL Image
            result_image = Image.fromarray(result_rgba, 'RGBA')
        else:
            # 创建指定颜色背景
            result_bg = np.ones((bbox_height, bbox_width, 3), dtype=np.uint8)
            result_bg[:, :] = bg_color

            # 将掩码转换为3通道并调整大小
            mask_3channel = np.stack([cropped_mask] * 3, axis=-1)
            if mask_3channel.shape != cropped_image.shape:
                mask_3channel = cv2.resize(mask_3channel, (cropped_image.shape[1], cropped_image.shape[0]))

            # 应用掩码
            mask_bool = mask_3channel > 128
            result_bg[:cropped_image.shape[0], :cropped_image.shape[1]][mask_bool] = cropped_image[mask_bool]

            # 转换为PIL Image
            result_image = Image.fromarray(result_bg.astype(np.uint8), 'RGB')

        return result_image

    except Exception as e:
        print(f"提取实例 {instance_id} 时出错: {str(e)}")
        import traceback
        traceback.print_exc()
        return None


def save_segmented_instances(original_image, masks, output_dir='./segmented_products',
                             padding_ratio=0.1, bg_color=(255, 255, 255),
                             min_area_threshold=500, save_original_with_masks=False):
    """
    保存所有分割出的实例到文件夹

    参数:
        original_image: 原始图像 (numpy array)
        masks: SAM2生成的分割掩码列表
        output_dir: 输出目录
        padding_ratio: 填充比例
        bg_color: 背景颜色 (None表示透明背景)
        min_area_threshold: 最小面积阈值
        save_original_with_masks: 是否保存带掩码标注的原始图像
    """
    # 创建输出目录
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True, parents=True)

    # 创建子目录
    instances_dir = output_path / "instances"
    instances_dir.mkdir(exist_ok=True)

    print(f"开始处理，检测到 {len(masks)} 个分割区域...")

    # 保存每个实例
    saved_count = 0
    instance_info = []

    for i, mask in enumerate(masks):
        # 提取实例
        instance_img = extract_instance(
            original_image,
            mask,
            instance_id=i,
            padding_ratio=padding_ratio,
            bg_color=bg_color,
            min_area_threshold=min_area_threshold
        )

        if instance_img is not None:
            # 保存实例图像
            if bg_color is None:
                filename = f"instance_{i:03d}_transparent.png"
            else:
                filename = f"instance_{i:03d}.png"

            filepath = instances_dir / filename
            instance_img.save(filepath)

            # 记录实例信息
            if isinstance(mask, dict):
                area = mask.get('area', 0)
                bbox = mask.get('bbox', [0, 0, 0, 0])
            else:
                area = cv2.countNonZero(mask)
                bbox = [0, 0, 0, 0]

            instance_info.append({
                'id': i,
                'filename': filename,
                'area': area,
                'bbox': bbox,
                'image_size': instance_img.size
            })

            saved_count += 1

    # 保存带掩码标注的原始图像（可选）
    if save_original_with_masks:
        mask_overlay = create_mask_overlay(original_image, masks)
        overlay_path = output_path / "original_with_masks.png"
        cv2.imwrite(str(overlay_path), cv2.cvtColor(mask_overlay, cv2.COLOR_RGB2BGR))
        print(f"已保存带掩码标注的原始图像到: {overlay_path}")

    # 保存实例信息到CSV文件
    save_instance_info(instance_info, output_path)

    print(f"\n处理完成!")
    print(f"成功保存 {saved_count}/{len(masks)} 个商品实例到目录: {instances_dir}")
    print(f"实例信息已保存到: {output_path / 'instance_info.csv'}")

    return instance_info


def create_mask_overlay(image, masks, alpha=0.5):
    """
    创建带掩码标注的原始图像
    """
    overlay = image.copy()

    # 为每个掩码生成随机颜色
    for i, mask in enumerate(masks):
        if isinstance(mask, dict) and 'segmentation' in mask:
            binary_mask = mask['segmentation']
        else:
            binary_mask = mask

        # 生成随机颜色
        color = np.random.randint(0, 255, 3).tolist()

        # 创建颜色掩码
        color_mask = np.zeros_like(image)
        color_mask[binary_mask] = color

        # 叠加到原图
        overlay = cv2.addWeighted(overlay, 1, color_mask, alpha, 0)

    return overlay


def save_instance_info(instance_info, output_path):
    """保存实例信息到CSV文件"""
    import csv

    csv_path = output_path / "instance_info.csv"
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['id', 'filename', 'area', 'bbox', 'image_size'])
        writer.writeheader()
        writer.writerows(instance_info)


def visualize_results(image, masks, instance_info, output_path='./segmented_products'):
    """
    可视化分割结果
    """
    import matplotlib.pyplot as plt

    # 创建可视化图像
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    # 1. 原始图像
    axes[0, 0].imshow(image)
    axes[0, 0].set_title(f"原始图像\n检测到 {len(masks)} 个区域")
    axes[0, 0].axis('off')

    # 2. 所有掩码叠加
    mask_overlay = create_mask_overlay(image, masks)
    axes[0, 1].imshow(mask_overlay)
    axes[0, 1].set_title("所有分割掩码")
    axes[0, 1].axis('off')

    # 3-5. 显示前3个提取的实例
    for i in range(min(3, len(instance_info))):
        info = instance_info[i]
        instance_path = Path(output_path) / "instances" / info['filename']

        if instance_path.exists():
            instance_img = Image.open(instance_path)
            axes[0, 2 + i].imshow(instance_img)
            axes[0, 2 + i].set_title(f"实例 {info['id']}\n面积: {info['area']} 像素")
            axes[0, 2 + i].axis('off')

    # 6. 显示面积分布（如果实例数量足够）
    if len(instance_info) > 1:
        areas = [info['area'] for info in instance_info]
        axes[1, 0].hist(areas, bins=20, edgecolor='black', alpha=0.7)
        axes[1, 0].set_xlabel('面积 (像素)')
        axes[1, 0].set_ylabel('数量')
        axes[1, 0].set_title('实例面积分布')
        axes[1, 0].grid(True, alpha=0.3)

    # 7. 显示实例数量统计
    axes[1, 1].bar(['检测区域', '有效实例'], [len(masks), len(instance_info)],
                   color=['lightcoral', 'lightgreen'])
    axes[1, 1].set_ylabel('数量')
    axes[1, 1].set_title('检测统计')
    for i, v in enumerate([len(masks), len(instance_info)]):
        axes[1, 1].text(i, v + 0.5, str(v), ha='center')

    # 8. 显示实例尺寸分布
    if instance_info:
        widths = [info['image_size'][0] for info in instance_info]
        heights = [info['image_size'][1] for info in instance_info]
        axes[1, 2].scatter(widths, heights, alpha=0.6)
        axes[1, 2].set_xlabel('宽度 (像素)')
        axes[1, 2].set_ylabel('高度 (像素)')
        axes[1, 2].set_title('实例尺寸分布')
        axes[1, 2].grid(True, alpha=0.3)

    plt.tight_layout()

    # 保存可视化结果
    vis_path = Path(output_path) / "segmentation_visualization.png"
    plt.savefig(vis_path, dpi=150, bbox_inches='tight')
    plt.show()

    print(f"可视化结果已保存到: {vis_path}")


# 主程序
if __name__ == "__main__":
    # 设置设备
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"使用设备: {device}")

    # 加载SAM2模型
    sam2_checkpoint = "checkpoints/sam2.1_hiera_large.pt"
    model_cfg = "configs/sam2.1/sam2.1_hiera_l.yaml"

    torch.cuda.empty_cache()
    sam2 = build_sam2(model_cfg, sam2_checkpoint, device=device, apply_postprocessing=False)
    mask_generator = SAM2AutomaticMaskGenerator(sam2)

    # 加载图像
    # image_path = 'images/微信图片_20260125124434_1_11.png'
    image_path = 'images/中百仓储/全景照片 (1).jpg'
    image = Image.open(image_path)
    image_np = np.array(image.convert("RGB"))
    print(f"图像加载成功: {image_path}")
    print(f"图像尺寸: {image_np.shape}")

    print("开始分割...")
    masks = mask_generator.generate(image_np)
    print(f"分割完成，检测到 {len(masks)} 个区域")

    # 保存分割结果
    output_dir = './segmented_results'
    instance_info = save_segmented_instances(
        image_np,
        masks,
        output_dir=output_dir,
        padding_ratio=0.1,  # 10%的填充
        bg_color=(255, 255, 255),  # 白色背景，设置为None则为透明背景
        min_area_threshold=500,  # 最小面积阈值
        save_original_with_masks=True  # 保存带掩码的原始图像
    )

    # 可视化结果
    if instance_info:
        visualize_results(image_np, masks, instance_info, output_dir)

    print("\n=== 分割结果统计 ===")
    print(f"原始图像: {image_path}")
    print(f"图像尺寸: {image_np.shape[1]}x{image_np.shape[0]}")
    print(f"检测到的区域数量: {len(masks)}")
    print(f"成功提取的实例数量: {len(instance_info)}")
    print(f"输出目录: {output_dir}")

    # 显示前5个实例的信息
    if instance_info:
        print("\n前5个实例的信息:")
        for i, info in enumerate(instance_info[:5]):
            print(f"  实例 {info['id']}: 文件={info['filename']}, 面积={info['area']}像素, 尺寸={info['image_size']}")