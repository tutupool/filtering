# Filtering - 数字图像处理实验

图像空域增强处理工具，包含直方图处理、滤波、锐化等功能。

## 功能

### show_images_and_hist.py - 图像处理交互界面
- 直方图均衡化
- 灰度拉伸
- 均值滤波 (3×3)
- 高斯滤波 (5×5 固定模板)
- 椒盐噪声添加与中值滤波去噪
- Sobel 边缘检测
- Laplacian 锐化
- 高通滤波锐化

### peach_processor.py - 桃子图像分割处理器
10步处理流程：
1. 高斯预处理
2. 直方图均衡化
3. 直方图拉伸
4. 形态学开运算
5. Sobel边缘检测
6. Laplacian增强
7. 多特征融合
8. Otsu二值化
9. 自适应阈值
10. 形态学后处理

## 使用方法

```bash
# 激活虚拟环境
.\.venv\Scripts\Activate.ps1

# 运行图像处理界面
python show_images_and_hist.py

# 运行桃子处理器
python peach_processor.py
```

## 依赖

- Python 3.13+
- OpenCV
- NumPy
- Matplotlib
