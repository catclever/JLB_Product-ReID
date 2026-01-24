# JLB Product ReID (Grounding DINO + DINOv2)

本项目基于 Grounding DINO (用于检测与粗分类) 和 DINOv2 (用于细粒度 SKU 识别) 实现商品的自动识别与 ReID。

## 1. 环境准备

本项目使用 `uv` 进行依赖管理。

```bash
# 安装依赖
uv sync

# 如果需要手动下载模型 (通常会自动下载)
uv run force_download_models.py
```

## 2. 数据准备

### 底库 (Gallery)
底库目录默认位于 `data/gallery_hierarchical`。支持两种结构混合：
1.  **单级目录 (叶子节点)**: 直接包含该 SKU 的所有图片。
    *   例如: `data/gallery_hierarchical/红枣联杯/*.jpg`
2.  **两级目录 (系列-SKU)**: 第一级为系列名，第二级为 SKU 名。
    *   例如: `data/gallery_hierarchical/简醇230瓶/黄桃/*.jpg`

### 测试数据
将待测试图片放入任意文件夹，例如 `data/测试材料` 或 `data/陈列图`。

## 3. 运行推理 (Inference)

核心脚本为 `reid_level2_hierarchical.py`。

### 常用参数说明
| 参数 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `--test_path` | (必填) | 测试图片路径 (文件) 或 文件夹路径。支持逗号分隔多个路径。 |
| `--output_dir` | `results_hierarchical` | 结果输出目录 (会自动创建)。 |
| `--device` | `cpu` | 运行设备，推荐 mac 使用 `mps`，服务器使用 `cuda`。 |
| `--box_threshold` | `0.1` | 检测框置信度阈值 (建议 0.05 以召回更多小物体)。 |
| `--text_threshold` | `0.2` | 文本/类别置信度阈值 (建议 0.15)。 |
| `--series_thr` | `0.25` | ReID 系列/类别匹配阈值。 |
| `--filename_pattern`| `None` | 正则表达式，只处理文件夹中匹配该模式的文件 (如 `"照片[1-9]\."`)。 |

### 运行示例

#### 1. 基础运行 (Mac MPS 加速)
处理单个文件或文件夹：
```bash
# 开启 MPS Fallback 以支持部分算子
PYTORCH_ENABLE_MPS_FALLBACK=1 uv run reid_level2_hierarchical.py \
    --test_path "data/陈列图" \
    --output_dir results_demo \
    --device mps
```

#### 2. 高精度模式 (推荐)
适用于密集陈列场景，使用较低的检测阈值配合严格的 NMS 策略：
```bash
PYTORCH_ENABLE_MPS_FALLBACK=1 uv run reid_level2_hierarchical.py \
    --test_path "data/测试材料" \
    --output_dir results_optimized \
    --box_threshold 0.05 \
    --text_threshold 0.15 \
    --series_thr 0.25 \
    --device mps
```

#### 3. 批量处理特定文件
只处理文件夹中文件名符合正则规则的图片 (例如只跑 `照片1.jpg` 到 `照片9.png`)：
```bash
PYTORCH_ENABLE_MPS_FALLBACK=1 uv run reid_level2_hierarchical.py \
    --test_path "data/测试材料" \
    --output_dir results_batch \
    --device mps \
    --filename_pattern "照片[1-9]\."
```

## 4. 核心逻辑说明

1.  **大图切片 (Tiling)**:
    *   程序会自动检测图片尺寸，若大于 2000px 则自动进行滑动窗口切片 (Overlap 20%)，防止在大图中漏检小物体。
2.  **特征融合**:
    *   底库构建时，会自动对每个 SKU 的多张样本图片提取特征并计算**中心特征 (Prototype)**，提高匹配准确率。
3.  **Strict NMS (后处理)**:
    *   检测阶段不做 NMS (甚至保留重叠框)。
    *   ReID 识别后，若两个框的重叠度 (IoM) 超过 **99%** (即一个完全包含另一个)，则保留 **SKU 置信度更高** 的那个框。

## 5. 结果查看
运行完成后，可在输出目录 (如 `results_optimized`) 查看带有标注的可视化图片。
*   **框颜色**: 根据商品类别 (Series) 自动着色。
*   **标签**: 显示匹配到的 SKU 名称。
*   **灰色框**: 表示不确定 (Uncertain) 或低于高阈值的识别结果。
