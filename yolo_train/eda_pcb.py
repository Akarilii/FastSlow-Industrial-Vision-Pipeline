import os
from pathlib import Path
from collections import Counter, defaultdict
import yaml
from PIL import Image
import matplotlib
matplotlib.use("Agg")  # 服务器无图形界面，必须用 Agg 后端保存图片
import matplotlib.pyplot as plt

# ================= 配置区 =================
DATASET_DIR = Path("/data/jinhao/datasets/PCB-DET")
DATA_YAML = DATASET_DIR / "data.yaml"
TARGET_IMGSZ = 640  # YOLO 默认训练输入尺寸
OUT_FIG = Path("/data/jinhao/projects/project2_fast_slow_pipeline/yolo_train/eda_summary.png")
# =========================================

def load_class_names(yaml_path: Path):
    with open(yaml_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    names = cfg.get("names", {})
    if isinstance(names, list):
        return {i: name for i, name in enumerate(names)}
    return {int(k): v for k, v in names.items()}

def analyze_split(split: str, class_names: dict):
    img_dir = DATASET_DIR / "images" / split
    lbl_dir = DATASET_DIR / "labels" / split
    if not img_dir.exists():
        print(f"[警告] 找不到目录: {img_dir}")
        return None

    img_exts = {".jpg", ".jpeg", ".png", ".bmp"}
    img_files = [p for p in img_dir.iterdir() if p.suffix.lower() in img_exts]

    resolutions = Counter()
    class_counts = Counter()
    empty_label_imgs = 0
    missing_label_imgs = 0

    # 记录映射到 640x640 (等比 LetterBox) 后的框面积分类
    size_buckets = Counter()  # ultra_small(<16^2), small(<32^2), medium(32^2~96^2), large(>=96^2)
    per_class_small = Counter()  # 每一类的小目标(<32x32)数量
    total_boxes = 0

    for img_path in img_files:
        # 用 PIL 只读图片头获取宽高，不解码整图，遍历一万张图只需 1~2 秒
        with Image.open(img_path) as im:
            w_orig, h_orig = im.size
        resolutions[(w_orig, h_orig)] += 1

        # 计算等比缩放(LetterBox)到 640x640 的缩放系数
        scale = TARGET_IMGSZ / max(w_orig, h_orig)
        w_scaled = w_orig * scale
        h_scaled = h_orig * scale

        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        if not lbl_path.exists():
            missing_label_imgs += 1
            continue

        lines = [line.strip() for line in lbl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if not lines:
            empty_label_imgs += 1
            continue

        for line in lines:
            parts = line.split()
            if len(parts) < 5:
                continue
            cls_id = int(float(parts[0]))
            bw_norm, bh_norm = float(parts[3]), float(parts[4])

            # 换算为 640x640 输入尺度下的实际像素宽高和面积
            bw_px = bw_norm * w_scaled
            bh_px = bh_norm * h_scaled
            area_px = bw_px * bh_px

            class_counts[cls_id] += 1
            total_boxes += 1

            if area_px < 16 * 16:
                size_buckets["ultra_small (<16x16)"] += 1
                size_buckets["small (<32x32)"] += 1
                per_class_small[cls_id] += 1
            elif area_px < 32 * 32:
                size_buckets["small (<32x32)"] += 1
                per_class_small[cls_id] += 1
            elif area_px < 96 * 96:
                size_buckets["medium (32~96)"] += 1
            else:
                size_buckets["large (>=96x96)"] += 1

    return {
        "num_imgs": len(img_files),
        "missing_labels": missing_label_imgs,
        "empty_labels": empty_label_imgs,
        "total_boxes": total_boxes,
        "resolutions": resolutions,
        "class_counts": class_counts,
        "size_buckets": size_buckets,
        "per_class_small": per_class_small,
    }

def main():
    class_names = load_class_names(DATA_YAML)
    print(f"类别总数: {len(class_names)} | 类别映射: {class_names}\n")

    all_stats = {}
    for split in ["train", "val", "test"]:
        stats = analyze_split(split, class_names)
        if stats is None:
            continue
        all_stats[split] = stats
        tb = max(stats["total_boxes"], 1)
        print(f"================ [{split.upper()}] ================")
        print(f"图片数: {stats['num_imgs']} | 缺失标签图: {stats['missing_labels']} | 空标签(纯背景)图: {stats['empty_labels']}")
        print(f"缺陷框总数: {stats['total_boxes']} | 平均每图框数: {stats['total_boxes']/max(stats['num_imgs'],1):.2f}")
        print(f"Top-3 原图分辨率 (W, H): {stats['resolutions'].most_common(3)}")
        print(f"640x640 尺度目标大小分布:")
        print(f"  - 极小目标 (<16x16 px): {stats['size_buckets']['ultra_small (<16x16)']:5d} ({stats['size_buckets']['ultra_small (<16x16)']/tb*100:5.1f}%)")
        print(f"  - 小目标   (<32x32 px): {stats['size_buckets']['small (<32x32)']:5d} ({stats['size_buckets']['small (<32x32)']/tb*100:5.1f}%)")
        print(f"  - 中目标   (32~96 px) : {stats['size_buckets']['medium (32~96)']:5d} ({stats['size_buckets']['medium (32~96)']/tb*100:5.1f}%)")
        print(f"  - 大目标   (>=96x96)  : {stats['size_buckets']['large (>=96x96)']:5d} ({stats['size_buckets']['large (>=96x96)']/tb*100:5.1f}%)")
        print("各类别框数量及小目标(<32x32)占比:")
        for cid, cname in sorted(class_names.items()):
            cnt = stats["class_counts"][cid]
            scnt = stats["per_class_small"][cid]
            ratio = (scnt / cnt * 100) if cnt > 0 else 0.0
            print(f"  [{cid}] {cname:14s}: {cnt:5d} 个 (其中小目标占比 {ratio:5.1f}%)")
        print()

    # 绘制训练集类别分布与尺寸分布双图
    if "train" in all_stats:
        tr = all_stats["train"]
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # 左图：各类别实例数
        cids = sorted(class_names.keys())
        labels = [class_names[i] for i in cids]
        counts = [tr["class_counts"][i] for i in cids]
        small_counts = [tr["per_class_small"][i] for i in cids]

        x = range(len(labels))
        axes[0].bar(x, counts, label="Total Boxes", color="#4C78A8")
        axes[0].bar(x, small_counts, label="Small (<32x32 @640)", color="#F58518")
        axes[0].set_xticks(list(x))
        axes[0].set_xticklabels(labels, rotation=30, ha="right")
        axes[0].set_title("PCB-DET Train: Class & Small Object Distribution")
        axes[0].set_ylabel("Box Count")
        axes[0].legend()

        # 右图：COCO 尺度占比饼图
        sizes = [
            tr["size_buckets"]["small (<32x32)"],
            tr["size_buckets"]["medium (32~96)"],
            tr["size_buckets"]["large (>=96x96)"],
        ]
        axes[1].pie(
            sizes,
            labels=["Small (<32x32)", "Medium (32~96)", "Large (>=96x96)"],
            autopct="%1.1f%%",
            colors=["#F58518", "#54A24B", "#4C78A8"],
            startangle=140,
        )
        axes[1].set_title(f"Box Scale @ {TARGET_IMGSZ}x{TARGET_IMGSZ} (Train)")

        plt.tight_layout()
        plt.savefig(OUT_FIG, dpi=150)
        print(f"可视化统计图已保存至: {OUT_FIG}")

if __name__ == "__main__":
    main()
