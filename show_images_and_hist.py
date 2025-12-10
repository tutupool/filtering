import cv2
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.widgets import Button
import os

matplotlib.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'Arial Unicode MS']
matplotlib.rcParams['axes.unicode_minus'] = False

# ==================== 图像处理函数 ====================

def mean_filter(img, ksize=3):
    """均值滤波"""
    return cv2.blur(img, (ksize, ksize))

def gaussian_filter(img):
    """5x5 高斯滤波 (固定模板, sigma≈1.0)"""
    gaussian_kernel = np.array([
        [1,  4,  7,  4, 1],
        [4, 16, 26, 16, 4],
        [7, 26, 41, 26, 7],
        [4, 16, 26, 16, 4],
        [1,  4,  7,  4, 1]
    ], dtype=np.float32) / 273.0
    return cv2.filter2D(img, -1, gaussian_kernel)

def add_salt_pepper_noise(img, noise_ratio=0.05):
    """添加椒盐噪声"""
    noisy = img.copy()
    h, w = img.shape
    num_pepper = int(np.ceil(noise_ratio * h * w * 0.5))
    coords = [np.random.randint(0, i-1, num_pepper) for i in img.shape]
    noisy[coords[0], coords[1]] = 0
    num_salt = int(np.ceil(noise_ratio * h * w * 0.5))
    coords = [np.random.randint(0, i-1, num_salt) for i in img.shape]
    noisy[coords[0], coords[1]] = 255
    return noisy

def median_filter(img, ksize=3):
    """中值滤波"""
    return cv2.medianBlur(img, ksize)

def sobel_sharpen(img):
    """Sobel边缘检测"""
    sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32)
    sobel_y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float32)
    grad_x = cv2.filter2D(img, -1, sobel_x)
    grad_y = cv2.filter2D(img, -1, sobel_y)
    gradient = np.sqrt(grad_x**2 + grad_y**2)
    return np.clip(gradient, 0, 255).astype(np.uint8)

def laplacian_sharpen(img):
    """Laplacian锐化"""
    laplacian = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32)
    sharpened = cv2.filter2D(img, -1, laplacian)
    return np.clip(sharpened, 0, 255).astype(np.uint8)

def highpass_sharpen(img):
    """高通滤波锐化"""
    highpass = np.array([[0, -2, 0], [-2, 9, -2], [0, -2, 0]], dtype=np.float32)
    img_f32 = img.astype(np.float32)
    filtered = cv2.filter2D(img_f32, -1, highpass)
    filtered = np.clip(filtered, 0, 255).astype(np.uint8)
    return cv2.addWeighted(img, 0.5, filtered, 0.5, 0)

def stretch_image(img):
    """灰度拉伸"""
    min_val, max_val = img.min(), img.max()
    if max_val > min_val:
        return ((img - min_val) / (max_val - min_val) * 255).astype(np.uint8)
    return img.copy()

# ==================== 加载图像 ====================

img_dir = os.path.dirname(__file__)
img_list = [f"g0{i}.tif" for i in range(1, 7)] + ["g11.tif", "g13.tif", "g14.tif", "aa.jpg"]

# 存储所有处理结果
processed = {
    "原图": [], "均衡化": [], "拉伸": [], "均值滤波": [], "高斯滤波": [],
    "椒盐噪声": [], "中值滤波": [], "Sobel锐化": [], "Laplacian锐化": [], "高通滤波锐化": []
}
titles = []

for img_name in img_list:
    img = cv2.imread(os.path.join(img_dir, img_name), cv2.IMREAD_GRAYSCALE)
    if img is not None:
        titles.append(img_name)
        noisy = add_salt_pepper_noise(img)
        processed["原图"].append(img)
        processed["均衡化"].append(cv2.equalizeHist(img))
        processed["拉伸"].append(stretch_image(img))
        processed["均值滤波"].append(mean_filter(img))
        processed["高斯滤波"].append(gaussian_filter(img))
        processed["椒盐噪声"].append(noisy)
        processed["中值滤波"].append(median_filter(noisy))
        processed["Sobel锐化"].append(sobel_sharpen(img))
        processed["Laplacian锐化"].append(laplacian_sharpen(img))
        processed["高通滤波锐化"].append(highpass_sharpen(img))
    else:
        print(f"无法读取图片: {img_name}")

# ==================== GUI界面 ====================

index = [0]
mode = ["原图"]

def update_figure():
    ax_img.clear()
    ax_hist.clear()
    
    current_img = processed[mode[0]][index[0]]
    title = f"{titles[index[0]]} {mode[0]}" if mode[0] != "原图" else titles[index[0]]
    
    ax_img.imshow(current_img, cmap='gray')
    ax_img.set_title(title)
    ax_img.axis('off')
    
    ax_hist.hist(current_img.ravel(), bins=256, range=[0, 256], color='black')
    ax_hist.set_title(f"{title} 直方图")
    ax_hist.set_xlabel('灰度值')
    ax_hist.set_ylabel('像素数')
    plt.draw()

def make_mode_callback(m):
    """生成模式切换回调函数"""
    def callback(event):
        mode[0] = m
        update_figure()
    return callback

def prev(event):
    index[0] = (index[0] - 1) % len(titles)
    update_figure()

def next_img(event):
    index[0] = (index[0] + 1) % len(titles)
    update_figure()

# 创建图形界面
fig = plt.figure(figsize=(14, 6))
ax_img = fig.add_axes([0.18, 0.15, 0.38, 0.75])
ax_hist = fig.add_axes([0.60, 0.15, 0.38, 0.75])

# 按钮配置
btn_config = [
    ('上一张', prev), ('下一张', next_img),
    ('原图', make_mode_callback('原图')), ('均衡化', make_mode_callback('均衡化')),
    ('拉伸', make_mode_callback('拉伸')), ('均值滤波', make_mode_callback('均值滤波')),
    ('高斯滤波', make_mode_callback('高斯滤波')), ('椒盐噪声', make_mode_callback('椒盐噪声')),
    ('中值滤波', make_mode_callback('中值滤波')), ('Sobel锐化', make_mode_callback('Sobel锐化')),
    ('Laplacian锐化', make_mode_callback('Laplacian锐化')), ('高通锐化', make_mode_callback('高通滤波锐化'))
]

buttons = []
for i, (label, callback) in enumerate(btn_config):
    ax_btn = plt.axes([0.02, 0.88 - i * 0.07, 0.12, 0.06])
    btn = Button(ax_btn, label)
    btn.on_clicked(callback)
    buttons.append(btn)

update_figure()
plt.show()




