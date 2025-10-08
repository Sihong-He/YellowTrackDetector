import cv2
import numpy as np

def detect_track(image_path):
    """
    检测图像中的黄色赛道区域
    
    参数:
        image_path: 输入图像路径
        
    返回:
        处理后的图像和赛道掩码
    """
    # 读取图像
    image = cv2.imread(image_path)
    if image is None:
        print("无法读取图像，请检查路径是否正确")
        return None, None
    
    # 创建原图的副本用于后续处理
    original = image.copy()
    
    # 将图像从BGR转换为HSV颜色空间
    # HSV颜色空间更适合基于颜色进行分割
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    
    # 定义黄色的HSV范围
    lower_yellow = np.array([15, 100, 100])
    upper_yellow = np.array([45, 255, 255])
    
    # 根据阈值创建掩码，只保留黄色区域
    mask = cv2.inRange(hsv, lower_yellow, upper_yellow)
    
    # 定义形态学操作的内核
    kernel = np.ones((5, 5), np.uint8)
    
    # 执行闭运算以填充小的空洞
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    
    # 执行开运算以去除小的噪声点
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    
    # 查找掩码中的轮廓
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # 如果没有找到轮廓，直接返回
    if not contours:
        print("未检测到黄色赛道区域")
        return original, mask
    
    # 找到最大的轮廓
    largest_contour = max(contours, key=cv2.contourArea)
    
    # 在原图上绘制轮廓
    cv2.drawContours(image, [largest_contour], -1, (0, 255, 0), 3)
    
    # 创建一个只包含赛道的掩码
    track_mask = np.zeros_like(mask)
    cv2.drawContours(track_mask, [largest_contour], -1, 255, -1)  # -1表示填充轮廓内部
    
    return image, track_mask

def main():
    # 输入图像路径
    image_path = "D:/kaohe2t/saidao.jpeg"
    
    # 检测赛道
    result_image, track_mask = detect_track(image_path)
    
    if result_image is not None:
        # 显示结果
        cv2.imshow("Original with Track Boundary", result_image)
        cv2.imshow("Track Mask", track_mask)
        
        # 保存结果
        cv2.imwrite("D:/kaohe2t/track_detection_result.jpg", result_image)
        cv2.imwrite("D:/kaohe2t/track_mask.jpg", track_mask)
        
        # 等待按键后关闭窗口
        cv2.waitKey(0)
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()