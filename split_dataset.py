import os
import shutil
import random
from pathlib import Path

# ================== 【已为你修改为绝对路径】 ==================
RAW_IMAGES_DIR = r"D:\File\Python课程\yolo\wind_blade_crack_yolov8\dataset\images"
RAW_LABELS_DIR = r"D:\File\Python课程\yolo\wind_blade_crack_yolov8\dataset\labels"
OUTPUT_DIR     = r"D:\File\Python课程\yolo\wind_blade_crack_yolov8\dataset"

TRAIN_RATIO = 0.8
VAL_RATIO   = 0.1
TEST_RATIO  = 0.1
# ============================================================

random.seed(42)

def split_dataset():
    images_dir = Path(RAW_IMAGES_DIR)
    labels_dir = Path(RAW_LABELS_DIR)
    
    all_images = list(images_dir.glob("*.png")) + list(images_dir.glob("*.jpg"))
    print(f"✅ 共找到 {len(all_images)} 张图片")
    
    if len(all_images) == 0:
        print("❌ 还是没找到图片！请确认 images 文件夹里确实有 DJI_ 开头的 .png 文件")
        return
    
    random.shuffle(all_images)
    
    n_total = len(all_images)
    n_train = int(n_total * TRAIN_RATIO)
    n_val   = int(n_total * VAL_RATIO)
    
    splits = {
        "train": all_images[:n_train],
        "val":   all_images[n_train:n_train+n_val],
        "test":  all_images[n_train+n_val:]
    }
    
    for split_name, img_list in splits.items():
        split_img_dir = Path(OUTPUT_DIR) / split_name / "images"
        split_lbl_dir = Path(OUTPUT_DIR) / split_name / "labels"
        split_img_dir.mkdir(parents=True, exist_ok=True)
        split_lbl_dir.mkdir(parents=True, exist_ok=True)
        
        for img_path in img_list:
            shutil.copy(img_path, split_img_dir / img_path.name)
            
            label_name = img_path.stem + ".txt"
            if (labels_dir / label_name).exists():
                shutil.copy(labels_dir / label_name, split_lbl_dir / label_name)
            else:
                (split_lbl_dir / label_name).touch()
    
    print(f"✅ 分割完成！")
    print(f"   train: {len(splits['train'])} 张")
    print(f"   val:   {len(splits['val'])} 张")
    print(f"   test:  {len(splits['test'])} 张")
    print(f"\n现在 dataset 结构已经变成标准 YOLO 格式，可以直接训练了！")

if __name__ == "__main__":
    split_dataset()