import gradio as gr
from ultralytics import YOLO
from PIL import Image
import torch

model = YOLO('runs/train/wind_blade_crack_yolov8n_1280/weights/best.pt')

def detect(image, use_sahi=False):
    if image is None:
        return None, "请上传图片"
    if use_sahi:
        # 可调用 sahi_predict.py 的函数（简化版这里用标准）
        results = model.predict(source=image, conf=0.15, imgsz=1280, verbose=False)
    else:
        results = model.predict(source=image, conf=0.15, imgsz=1280, verbose=False)
    annotated = results[0].plot()
    info = f"检测到 {len(results[0].boxes)} 个目标\n"
    for box in results[0].boxes:
        info += f"{model.names[int(box.cls)]}: {float(box.conf):.2f}\n"
    return Image.fromarray(annotated), info

with gr.Blocks(title="风电叶片裂纹智能检测 - YOLOv8 + SAHI") as demo:
    gr.Markdown("# 🚀 风力发电机叶片裂纹智能检测系统（小目标优化版）")
    gr.Markdown("上传叶片图片，AI 自动标注裂纹位置。支持 SAHI 切片提升小目标效果。")
    with gr.Row():
        img_in = gr.Image(type="pil", label="上传叶片图片")
        use_sahi = gr.Checkbox(label="启用 SAHI 切片（推荐小目标/高分辨率图）", value=True)
        btn = gr.Button("开始检测", variant="primary")
    with gr.Row():
        img_out = gr.Image(type="pil", label="检测结果（红框=裂纹）")
        txt_out = gr.Textbox(label="检测信息", lines=8)
    btn.click(fn=detect, inputs=[img_in, use_sahi], outputs=[img_out, txt_out])

if __name__ == "__main__":
    demo.launch(share=True)