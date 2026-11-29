import cv2
import numpy as np
from ultralytics import YOLO
from collections import defaultdict

model = YOLO("handkeypoints.pt")
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

# 手指关键点索引映射 (COCO Hand format: 0=手腕, 1-4=拇指, 5-8=食指, 9-12=中指, 13-16=无名指, 17-20=小指)
# 指尖索引: 拇指(4), 食指(8), 中指(12), 无名指(16), 小指(20)
# 指根索引: 拇指(2), 食指(5), 中指(9), 无名指(13), 小指(17)
FINGER_TIPS = [4, 8, 12, 16, 20]
FINGER_PIPS = [2, 5, 9, 13, 17] # 用于判断是否弯曲

def calculate_distance(p1, p2):
    return np.sqrt((p1[0]-p2[0])**2 + (p1[1]-p2[1])**2)

def recognize_gesture(kpts):
    """
    简单的规则识别逻辑
    kpts: shape (21, 3) -> x, y, conf
    """
    if kpts.shape[0] != 21:
        return "Unknown"
    
    # 获取关键点坐标 (x, y)
    points = kpts[:, :2]
    
    # 1. 计算指尖到手腕的距离 (大致判断手指是否伸展)
    wrist = points[0]
    extended_fingers = 0
    
    # 检查除拇指外的4根手指 (食指到小指)
    for i in range(1, 5):
        tip_idx = FINGER_TIPS[i]
        pip_idx = FINGER_PIPS[i]
        
        # 如果 指尖到手腕距离 > 指根到手腕距离 (简化版：指尖高于指根)
        # 更严谨的做法是计算指尖到指根的距离与指根到手腕距离的比值
        dist_tip_wrist = calculate_distance(points[tip_idx], wrist)
        dist_pip_wrist = calculate_distance(points[pip_idx], wrist)
        
        if dist_tip_wrist > dist_pip_wrist * 1.2: # 阈值可调整
            extended_fingers += 1
            
    # 特殊判断拇指 (拇指逻辑不同，通常看拇指尖和食指根的距离)
    thumb_tip = points[4]
    index_pip = points[5]
    thumb_extended = calculate_distance(thumb_tip, wrist) > calculate_distance(index_pip, wrist) * 0.8

    # --- 简单规则库 ---
    
    # 检测 "OK" 手势 (拇指尖和食指尖很近)
    dist_thumb_index = calculate_distance(points[4], points[8])
    hand_width = calculate_distance(points[5], points[17]) # 手掌大致宽度
    
    if dist_thumb_index < 20 and extended_fingers >= 3: # 距离近且其他手指张开
        return "OK / 0"
    
    # 检测 "拳头" (所有手指都没伸直)
    if extended_fingers == 0 and not thumb_extended:
        return "Fist"
        
    # 检测数字 1-5
    if extended_fingers == 1 and not thumb_extended:
        # 需要进一步判断是哪根手指，这里简化假设是食指
        return "1"
    elif extended_fingers == 2:
        return "2"
    elif extended_fingers == 3:
        return "3"
    elif extended_fingers == 4:
        return "4"
    elif extended_fingers == 4 and thumb_extended: # 5根都伸直
        return "5"
        
    return "Unknown"

track_history = defaultdict(lambda: [])

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break

    results = model.track(frame, persist=True, show=False)
    result = results[0]

    if result.boxes and result.boxes.id is not None:
        boxes = result.boxes.xywh.cpu()
        track_ids = result.boxes.id.int().cpu().tolist()
        
        # 获取关键点 (注意： keypoints 形状通常是 [N, 21, 3])
        if result.keypoints is not None:
            kpts_list = result.keypoints.cpu().numpy()
            
            for i, (box, track_id) in enumerate(zip(boxes, track_ids)):
                x, y, w, h = box
                kpts = kpts_list[i] # 当前这只手的21个点
                
                # 【核心步骤】识别手势
                gesture = recognize_gesture(kpts)
                
                # 绘制框和ID
                frame = result.plot() 
                
                # 在框上方绘制识别出的数字
                label = f"ID:{track_id} {gesture}"
                cv2.putText(frame, label, (int(x - w/2), int(y - h/2 - 10)), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                
                # 可选：绘制轨迹
                track = track_history[track_id]
                track.append((float(x), float(y)))
                if len(track) > 30: track.pop(0)
                points = np.hstack(track).astype(np.int32).reshape((-1, 1, 2))
                cv2.polylines(frame, [points], False, (230, 230, 230), 2)

    cv2.imshow("Gesture Recognition", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()