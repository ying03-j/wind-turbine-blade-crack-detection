import torch
from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction
from sahi.utils.cv import read_image
from pathlib import Path
import cv2

detection_model = AutoDetectionModel.from_pretrained(
    model_type='yolov8',
    model_path='runs/train/wind_blade_crack_yolov8n_1280/weights/best.pt',
    confidence_threshold=0.15,   # 小目标用低阈值抓细微裂纹
    device='cuda:0' if torch.cuda.is_available() else 'cpu'
)

def detect_crack_sahi(image_path, output_dir="results", slice_size=512, overlap=0.2):
    image = read_image(image_path)
    result = get_sliced_prediction(
        image=image,
        detection_model=detection_model,
        slice_height=slice_size,
        slice_width=slice_size,
        overlap_height_ratio=overlap,
        overlap_width_ratio=overlap,
        verbose=1
    )
    result.export_visuals(export_dir=output_dir, file_name=Path(image_path).stem + "_sahi")
    
    cracks = [obj for obj in result.object_prediction_list 
              if 'Damage' in obj.category.name or 'crack' in obj.category.name.lower()]
    print(f"检测到 {len(cracks)} 个裂纹/损伤")
    for obj in cracks:
        print(f"  {obj.category.name}: conf={obj.score.value:.2f}, bbox={obj.bbox}")
    return result

if __name__ == "__main__":
    test_img = "dataset/test/images/你的叶片图.jpg"
    detect_crack_sahi(test_img, slice_size=512)   # 根据图像大小调 slice_size