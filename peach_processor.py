import cv2
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.widgets import Button
import os
matplotlib.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'Arial Unicode MS']
matplotlib.rcParams['axes.unicode_minus'] = False

# 读取aa.png图像
img_path = "aa.png"
if not os.path.exists(img_path):
    img_path = "aa.jpg"  # 备选文件名

original_img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
if original_img is None:
    print(f"无法读取图片: {img_path}")
    exit()

# 全局变量存储处理结果
current_img = original_img.copy()
step_results = {}

# 处理函数定义
def gaussian_preprocess(img):
    """高斯滤波预处理 - 去除树枝噪声"""
    return cv2.GaussianBlur(img, (5, 5), 1.0)

def histogram_equalization(img):
    """直方图均衡化 - 增强对比度"""
    return cv2.equalizeHist(img)

def histogram_stretch(img):
    """直方图拉伸 - 扩展动态范围"""
    min_val = img.min()
    max_val = img.max()
    if max_val > min_val:
        stretched = ((img - min_val) / (max_val - min_val) * 255).astype('uint8')
    else:
        stretched = img.copy()
    return stretched

def morphology_opening(img):
    """形态学开运算 - 去除细长树枝，保留圆形桃子"""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    return cv2.morphologyEx(img, cv2.MORPH_OPEN, kernel)

def sobel_edges(img):
    """Sobel边缘检测 - 提取桃子轮廓"""
    sobel_x = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)
    gradient = np.sqrt(sobel_x**2 + sobel_y**2)
    gradient = np.clip(gradient, 0, 255).astype(np.uint8)
    return gradient

def laplacian_enhance(img):
    """Laplacian增强 - 突出纹理细节"""
    laplacian = cv2.Laplacian(img, cv2.CV_64F, ksize=3)
    laplacian = np.clip(np.abs(laplacian), 0, 255).astype(np.uint8)
    # 与原图结合
    enhanced = cv2.addWeighted(img, 0.7, laplacian, 0.3, 0)
    return enhanced

def multi_feature_fusion(img):
    """多特征融合 - 组合形态学、边缘、纹理特征"""
    # 获取各个处理结果
    morph_result = step_results.get('morphology', img)
    edge_result = step_results.get('sobel', img)
    texture_result = step_results.get('laplacian', img)
    
    # 加权融合 (形状40% + 边缘30% + 纹理30%)
    fusion = cv2.addWeighted(morph_result, 0.4, edge_result, 0.3, 0)
    fusion = cv2.addWeighted(fusion, 1.0, texture_result, 0.3, 0)
    return fusion

def otsu_threshold(img):
    """Otsu自动阈值二值化"""
    _, binary = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binary

def adaptive_threshold(img):
    """自适应阈值二值化"""
    binary = cv2.adaptiveThreshold(img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                  cv2.THRESH_BINARY, 11, 2)
    return binary

def morphology_postprocess(img):
    """形态学后处理 - 填充孔洞，去除小噪声"""
    # 闭运算填充桃子内部孔洞
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    closed = cv2.morphologyEx(img, cv2.MORPH_CLOSE, kernel_close)
    
    # 开运算去除小噪声
    kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    cleaned = cv2.morphologyEx(closed, cv2.MORPH_OPEN, kernel_open)
    
    # 连通域分析，保留最大区域
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(cleaned, connectivity=8)
    if num_labels > 1:
        # 找到最大连通域（排除背景）
        largest_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        result = np.zeros_like(cleaned)
        result[labels == largest_label] = 255
        return result
    return cleaned

# 创建图形界面
fig, (ax_img, ax_hist) = plt.subplots(1, 2, figsize=(14, 6))
plt.subplots_adjust(bottom=0.35, top=0.9)

def update_display():
    """更新图像和直方图显示"""
    ax_img.clear()
    ax_hist.clear()
    
    ax_img.imshow(current_img, cmap='gray')
    ax_img.set_title('桃子图像处理 - 当前结果')
    ax_img.axis('off')
    
    ax_hist.hist(current_img.ravel(), bins=256, range=[0,256], color='blue', alpha=0.7)
    ax_hist.set_title('灰度直方图')
    ax_hist.set_xlabel('灰度值')
    ax_hist.set_ylabel('像素数')
    
    plt.draw()

# 按钮回调函数
def step1_gaussian(event):
    global current_img
    current_img = gaussian_preprocess(original_img)
    step_results['gaussian'] = current_img.copy()
    update_display()

def step2_hist_eq(event):
    global current_img
    current_img = histogram_equalization(current_img)
    step_results['hist_eq'] = current_img.copy()
    update_display()

def step3_hist_stretch(event):
    global current_img
    current_img = histogram_stretch(current_img)
    step_results['hist_stretch'] = current_img.copy()
    update_display()

def step4_morphology(event):
    global current_img
    current_img = morphology_opening(current_img)
    step_results['morphology'] = current_img.copy()
    update_display()

def step5_sobel(event):
    global current_img
    current_img = sobel_edges(current_img)
    step_results['sobel'] = current_img.copy()
    update_display()

def step6_laplacian(event):
    global current_img
    current_img = laplacian_enhance(current_img)
    step_results['laplacian'] = current_img.copy()
    update_display()

def step7_fusion(event):
    global current_img
    current_img = multi_feature_fusion(current_img)
    step_results['fusion'] = current_img.copy()
    update_display()

def step8_otsu(event):
    global current_img
    current_img = otsu_threshold(current_img)
    step_results['otsu'] = current_img.copy()
    update_display()

def step9_adaptive(event):
    global current_img
    # 使用融合结果或当前图像进行自适应阈值
    base_img = step_results.get('fusion', step_results.get('hist_stretch', current_img))
    current_img = adaptive_threshold(base_img)
    step_results['adaptive'] = current_img.copy()
    update_display()

def step10_postprocess(event):
    global current_img
    current_img = morphology_postprocess(current_img)
    step_results['postprocess'] = current_img.copy()
    update_display()

def reset_image(event):
    global current_img
    current_img = original_img.copy()
    step_results.clear()
    update_display()

def auto_process(event):
    """自动执行完整流程"""
    global current_img
    
    # 执行完整的处理流程
    current_img = original_img.copy()
    
    # Step 1-3: 预处理
    current_img = gaussian_preprocess(current_img)
    current_img = histogram_equalization(current_img)
    current_img = histogram_stretch(current_img)
    step_results['preprocessed'] = current_img.copy()
    
    # Step 4-6: 特征提取
    morph_result = morphology_opening(current_img)
    edge_result = sobel_edges(current_img)
    texture_result = laplacian_enhance(current_img)
    
    step_results['morphology'] = morph_result
    step_results['sobel'] = edge_result  
    step_results['laplacian'] = texture_result
    
    # Step 7: 特征融合
    current_img = multi_feature_fusion(current_img)
    
    # Step 8-9: 二值化 (使用Otsu)
    current_img = otsu_threshold(current_img)
    
    # Step 10: 后处理
    current_img = morphology_postprocess(current_img)
    
    update_display()

# 创建按钮
button_height = 0.04
button_width = 0.08
start_x = 0.02
start_y = 0.25

# 第一行按钮 - 预处理步骤
buttons = []
ax_step1 = plt.axes([start_x, start_y, button_width, button_height])
btn_step1 = Button(ax_step1, 'Step1\n高斯滤波')
btn_step1.on_clicked(step1_gaussian)

ax_step2 = plt.axes([start_x + 0.09, start_y, button_width, button_height])
btn_step2 = Button(ax_step2, 'Step2\n直方图均衡')
btn_step2.on_clicked(step2_hist_eq)

ax_step3 = plt.axes([start_x + 0.18, start_y, button_width, button_height])
btn_step3 = Button(ax_step3, 'Step3\n直方图拉伸')
btn_step3.on_clicked(step3_hist_stretch)

ax_step4 = plt.axes([start_x + 0.27, start_y, button_width, button_height])
btn_step4 = Button(ax_step4, 'Step4\n形态学开运算')
btn_step4.on_clicked(step4_morphology)

ax_step5 = plt.axes([start_x + 0.36, start_y, button_width, button_height])
btn_step5 = Button(ax_step5, 'Step5\nSobel边缘')
btn_step5.on_clicked(step5_sobel)

# 第二行按钮 - 特征处理
start_y2 = start_y - 0.06

ax_step6 = plt.axes([start_x, start_y2, button_width, button_height])
btn_step6 = Button(ax_step6, 'Step6\nLaplacian增强')
btn_step6.on_clicked(step6_laplacian)

ax_step7 = plt.axes([start_x + 0.09, start_y2, button_width, button_height])
btn_step7 = Button(ax_step7, 'Step7\n多特征融合')
btn_step7.on_clicked(step7_fusion)

ax_step8 = plt.axes([start_x + 0.18, start_y2, button_width, button_height])
btn_step8 = Button(ax_step8, 'Step8\nOtsu二值化')
btn_step8.on_clicked(step8_otsu)

ax_step9 = plt.axes([start_x + 0.27, start_y2, button_width, button_height])
btn_step9 = Button(ax_step9, 'Step9\n自适应阈值')
btn_step9.on_clicked(step9_adaptive)

ax_step10 = plt.axes([start_x + 0.36, start_y2, button_width, button_height])
btn_step10 = Button(ax_step10, 'Step10\n形态学后处理')
btn_step10.on_clicked(step10_postprocess)

# 第三行按钮 - 控制按钮
start_y3 = start_y2 - 0.06

ax_reset = plt.axes([start_x + 0.45, start_y, button_width, button_height])
btn_reset = Button(ax_reset, '重置')
btn_reset.on_clicked(reset_image)

ax_auto = plt.axes([start_x + 0.45, start_y2, button_width, button_height])
btn_auto = Button(ax_auto, '自动处理')
btn_auto.on_clicked(auto_process)

# 添加说明文本
fig.text(0.02, 0.12, '处理流程说明:', fontsize=10, weight='bold')
fig.text(0.02, 0.09, '1-3: 预处理(去噪、增强对比度)', fontsize=9)
fig.text(0.02, 0.06, '4-6: 特征提取(形状、边缘、纹理)', fontsize=9)
fig.text(0.02, 0.03, '7-10: 融合与二值化(突出桃子抑制背景)', fontsize=9)

fig.text(0.55, 0.12, '使用说明:', fontsize=10, weight='bold')
fig.text(0.55, 0.09, '• 按顺序点击Step1-10逐步处理', fontsize=9)
fig.text(0.55, 0.06, '• "自动处理"可一次完成全部步骤', fontsize=9)
fig.text(0.55, 0.03, '• "重置"恢复到原始图像', fontsize=9)

# 初始显示
update_display()
plt.show()