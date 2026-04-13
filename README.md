使用YOLOv8架构进行天空红外小目标检测任务，深度学习目标检测Yolov8训练天空红外小目标检测数据集，包括数据准备、模型训练、评估和等 识别飞机，鸟等
@[toc]
以下文字及代码仅供参考。

首先准备以下数据集，准备训练，同学。

天空红外小目标检测数据集 8362张 4类



![图片数量和标注框数量：
Plane: 图片数【2163】，标注框数【2163】
Drone: 图片数【2492】，标注框数【3120】
Helicopter: 图片数【2205】，标注框数【2277】
Bird: 图片数【1502】，标注框数【1958】](https://i-blog.csdnimg.cn/direct/d0eaf81c1bd84392b3c6749924362f33.png)

使用YOLOv8架构进行天空红外小目标检测任务，我们将按照以下步骤来构建整个项目，包括数据准备、模型训练、评估和推理。

以下是详细的指南和代码示例。以下文字及代码仅供参考。
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/7491c7c61c474d3e8683b326a17ed6d2.png)


### 1. 数据集目录结构

首先，确保你的数据集按照YOLO格式组织。假设你的数据集结构如下：

```
dataset/
├── images/
│   ├── train/
│   └── val/
├── labels/
│   ├── train/
│   └── val/
└── data.yaml
```

`data.yaml` 文件定义了数据集的路径和类别信息：

```yaml
train: ./dataset/images/train/
val: ./dataset/images/val/

nc: 4  # 类别数量
names: ['Plane', 'Drone', 'Helicopter', 'Bird']  # 类别名
```

### 2. 安装依赖项
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/8b26c40c62cd4966a4b87d4c1cec6a7f.png)

确保安装了YOLOv8及其相关依赖项：

```bash
pip install ultralytics
```
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/16fb8ffa0bab4ee789e51be007c9a85a.png)

### 3. 数据准备

确保每个图像都有一个对应的`.txt`文件，该文件包含边界框信息。每行代表一个对象，格式如下：

```
class_id center_x center_y width height
```

所有值都是相对于图像尺寸归一化后的浮点数。

### 4. 训练脚本

创建一个Python脚本来开始训练过程：

```python
from ultralytics import YOLO

def main_train():
    # 加载YOLOv8模型，'yolov8n.yaml'表示使用nano版本，你可以选择其他尺寸如's', 'm', 'l', 'x'
    model = YOLO('yolov8n.yaml')  # 或者直接加载预训练权重，例如'ultralytics/yolov8n.pt'
    
    results = model.train(
        data='./path/to/data.yaml',  # 替换为你的data.yaml路径
        epochs=200,  # 根据需要调整训练周期数
        imgsz=640,  # 图像尺寸
        batch=16,  # 批大小，根据你的硬件条件调整
        project='./runs/detect',
        name='sky_infrared_target_detection',
        optimizer='SGD',
        device='0',  # 使用GPU编号，'0'表示第一个GPU
        save=True,
        cache=True,
    )

if __name__ == '__main__':
    main_train()
```

### 5. 评估脚本

训练完成后，可以使用验证集对模型进行评估：

```python
from ultralytics import YOLO

model = YOLO('./runs/detect/sky_infrared_target_detection/weights/best.pt')
metrics = model.val(data='./path/to/data.yaml')
print(metrics.box.map)  # 输出mAP值等指标
```

### 6. 推理与可视化脚本

加载训练好的模型进行推理，并可视化结果：

```python
import cv2
from PIL import Image
from ultralytics import YOLO

model = YOLO('./runs/detect/sky_infrared_target_detection/weights/best.pt')

def detect_sky_objects(image_path):
    results = model.predict(source=image_path)
    img = cv2.imread(image_path)
    for result in results:
        boxes = result.boxes.numpy()
        for box in boxes:
            r = box.xyxy
            x1, y1, x2, y2 = int(r[0]), int(r[1]), int(r[2]), int(r[3])
            label = result.names[int(box.cls)]
            confidence = box.conf
            if confidence > 0.5:  # 设置置信度阈值
                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)  # 绘制矩形框
                cv2.putText(img, f'{label} {confidence:.2f}', (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
    return img

# 示例调用
result_image = detect_sky_objects('your_test_image.jpg')
Image.fromarray(cv2.cvtColor(result_image, cv2.COLOR_BGR2RGB)).show()  # 使用PIL显示图像
```

### 7. 运行步骤总结

#### 步骤 1: 准备数据集

- 确保数据集按照上述目录结构组织。
- 创建并配置`data.yaml`文件。

#### 步骤 2: 安装依赖

```bash
pip install ultralytics
```

#### 步骤 3: 训练模型

运行训练脚本：

```bash
python train.py
```

#### 步骤 4: 模型评估

在验证集上评估模型性能：

```bash
python evaluate.py
```

#### 步骤 5: 推理与可视化

对新图像进行预测并可视化结果：

```bash
python inference_visualize.py --image_path your_test_image.jpg
```

### 注意事项

- **超参数调整**：根据你的具体需求和资源情况（如GPU内存），可能需要调整训练的超参数，比如批次大小(batch size)、学习率(learning rate)等。
- **数据增强**：对于小数据集或希望提高模型泛化能力的情况，考虑使用数据增强技术（如随机裁剪、旋转、翻转等）。
- **迁移学习**：如果你的数据集较小，可以尝试从预训练权重开始训练，这样通常能获得更好的初始化效果。

通过上步骤，你能够成功地使用YOLOv8进行天空红外小目标检测任务。

