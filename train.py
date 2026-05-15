from ultralytics import YOLO
import torch

if __name__ == '__main__':
    print(f"✅ GPU: {torch.cuda.is_available()} - {torch.cuda.get_device_name(0)}")

    model = YOLO(r'D:\File\Python课程\yolo\wind_blade_crack_yolov8\yolov8n.pt')   # 使用相对路径，确保该文件在脚本同目录下

    results = model.train(
        data='data.yaml',
        epochs=100,
        imgsz=640,
        batch=4,
        device=0,
        amp=True,
        project='runs/train',
        name='wind_blade_crack_yolov8n_640',
        patience=20,
        save=True,
        plots=True,
        augment=True,
        mosaic=1.0,
        mixup=0.15,
        copy_paste=0.1,
        hsv_h=0.015, hsv_s=0.7, hsv_v=0.4,
        degrees=10, translate=0.1, scale=0.5,
        fliplr=0.5,
        workers=0,              # 关键！禁用多进程，避免 spawn 错误
    )

    print("✅ 训练完成！best.pt 在 runs/train/wind_blade_crack_yolov8n_640/weights/best.pt")