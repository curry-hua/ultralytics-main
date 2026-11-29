from ultralytics import YOLO
import cv2

print("1. 开始加载模型...")
model = YOLO("D:\ultralytics_main\model\yolo26n.pt")
print("2. 模型加载成功！开始调用摄像头...")

results = model(source=0, stream=True)

print("3. 开始推理循环...")

for result in results:
    # 将结果转换为图像（带检测框）
    img = result.plot()  # 自动画上框和标签
    
    # 显示图像窗口
    cv2.imshow('YOLO Detection', img)
    
    # 按 'q' 键退出
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# 清理资源
cv2.destroyAllWindows()
print("程序结束。")