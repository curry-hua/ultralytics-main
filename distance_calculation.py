import cv2
from ultralytics import solutions

# 【修改点】将文件名 "test.mp4" 改为摄像头索引 0
# 如果 0 不可用，尝试改为 1, 2 等
cap = cv2.VideoCapture(0) 

assert cap.isOpened(), "Error: Cannot open camera. Please check connection or index number."

# 获取摄像头参数 (宽, 高, 帧率)
w, h, fps = (int(cap.get(x)) for x in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT, cv2.CAP_PROP_FPS))

# 注意：某些摄像头可能返回 fps=0，如果是这样，建议手动设置一个默认值（如 30）
if fps == 0:
    fps = 30
    print("Warning: Camera FPS detected as 0. Setting default to 30.")

video_writer = cv2.VideoWriter("distance_output_camera.avi", cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

# Initialize distance calculation object
# 注意：确保你的环境中确实有 "yolo26n.pt" 这个文件，否则请改为你实际拥有的模型 (如 "yolo11n-pose.pt")
distancecalculator = solutions.DistanceCalculation(
    model="yolo26n.pt",  
    show=True,  # 这里设为 True 会弹出窗口实时显示，按 'q' 键可退出
)

print("Starting camera processing... Press 'q' in the video window to stop.")

# Process video
while cap.isOpened():
    success, im0 = cap.read()

    if not success:
        print("Failed to grab frame from camera.")
        break

    results = distancecalculator(im0)

    # results 对象通常包含处理后的图像
    # 如果 show=True，Ultralytics 会自动显示窗口，但为了保存视频，我们仍需写入
    if hasattr(results, 'plot_im'):
        video_writer.write(results.plot_im)
    else:
        # 兼容旧版本或不同返回结构，直接写 im0 (虽然没画框，但防止报错)
        video_writer.write(im0)

    # 检测按键 'q' 以提前退出循环 (配合 show=True 时的窗口)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        print("User pressed 'q', stopping...")
        break

cap.release()
video_writer.release()
cv2.destroyAllWindows()
print("Processing complete. Video saved as 'distance_output_camera.avi'")