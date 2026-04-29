import os
import torch
import torch.nn as nn
import torchvision.transforms as transforms
import numpy as np
from PIL import Image

import gradio_client.utils as _gcu
_orig_get_type = _gcu.get_type
def _patched_get_type(schema):
    if not isinstance(schema, dict):
        return {}
    return _orig_get_type(schema)
_gcu.get_type = _patched_get_type

_orig_json_schema = _gcu._json_schema_to_python_type
def _patched_json_schema(schema, defs):
    if not isinstance(schema, dict):
        return "Any"
    return _orig_json_schema(schema, defs)
_gcu._json_schema_to_python_type = _patched_json_schema

import gradio as gr

BASE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE, 'best_model.pth')

class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout2d(0.25),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout2d(0.25),
        )
        self.classifier = nn.Sequential(
            nn.Linear(64 * 7 * 7, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, 10),
        )

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = CNN().to(device)

if os.path.exists(MODEL_PATH):
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=True))
    print(f'Model loaded from {MODEL_PATH}')
else:
    print(f'WARNING: Model file not found at {MODEL_PATH}')

model.eval()

transform = transforms.Compose([
    transforms.Normalize((0.1307,), (0.3081,)),
])

def predict_digit(image):
    if image is None:
        return {str(i): 0.0 for i in range(10)}

    if isinstance(image, dict):
        image = image.get('composite', image.get('image', None))
    if image is None:
        return {str(i): 0.0 for i in range(10)}

    if isinstance(image, np.ndarray):
        if len(image.shape) == 3 and image.shape[2] == 4:
            image = image[:, :, 3]
        elif len(image.shape) == 3:
            image = np.mean(image[:, :, :3], axis=2)

    pil_image = Image.fromarray(image.astype(np.uint8)).convert('L')
    pil_image = pil_image.resize((28, 28), Image.LANCZOS)

    img_array = np.array(pil_image, dtype=np.float32) / 255.0

    if img_array.mean() > 0.5:
        img_array = 1.0 - img_array

    img_tensor = torch.tensor(img_array).unsqueeze(0).unsqueeze(0)
    img_tensor = transform(img_tensor)

    with torch.no_grad():
        output = model(img_tensor)
        probabilities = torch.nn.functional.softmax(output, dim=1)
        probs = probabilities[0].cpu().numpy()

    result = {str(i): float(probs[i]) for i in range(10)}
    return result

def predict_upload(image):
    return predict_digit(image)

def predict_sketch(image):
    if image is None:
        return {str(i): 0.0 for i in range(10)}
    return predict_digit(image)

with gr.Blocks(title="CNN手写数字识别", theme=gr.themes.Soft()) as demo:
    gr.Markdown("# CNN手写数字识别系统")
    gr.Markdown("基于卷积神经网络(CNN)的MNIST手写数字识别，Kaggle Score: **0.99532**")

    with gr.Tab("上传图片识别"):
        gr.Markdown("上传一张手写数字图片（黑底白字或白底黑字均可）")
        with gr.Row():
            upload_input = gr.Image(type="numpy", label="上传图片")
            upload_output = gr.Label(num_top_classes=3, label="预测结果")
        upload_btn = gr.Button("识别", variant="primary")
        upload_btn.click(fn=predict_upload, inputs=upload_input, outputs=upload_output)

    with gr.Tab("手写画板识别"):
        gr.Markdown("在下方画板上手写一个数字（0-9），然后点击识别")
        sketch_input = gr.Sketchpad(label="手写输入", type="numpy")
        sketch_output = gr.Label(num_top_classes=3, label="预测结果")
        with gr.Row():
            sketch_btn = gr.Button("识别", variant="primary")
            clear_btn = gr.Button("清空画板")
        sketch_btn.click(fn=predict_sketch, inputs=sketch_input, outputs=sketch_output)
        clear_btn.click(fn=lambda: None, inputs=None, outputs=sketch_input)

    gr.Markdown("""
    ### 模型信息
    - **架构**: 4层CNN (Conv2d x 4 + FC x 2)
    - **参数量**: 421,834
    - **训练数据**: MNIST (42,000 samples)
    - **数据增强**: RandomAffine, RandomPerspective, GaussianNoise, Contrast, RandomErasing
    - **优化器**: Adam (lr=0.001, ReduceLROnPlateau)
    - **Kaggle Score**: 0.99532
    """)

if __name__ == '__main__':
    demo.launch(server_name="0.0.0.0", server_port=7860)
