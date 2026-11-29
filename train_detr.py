from ultralytics import RTDETR

def train():
    # 加载模型
    model = RTDETR("rtdetr-l.pt")
    
    # 开始训练
    # 关键修改：设置 workers=0 (Windows下常设为0以避免多进程问题)
    # 关键修改：设置 batch=4 或更小 (适应 6GB 显存)
    results = model.train(
        data="coco8.yaml", 
        epochs=100, 
        imgsz=640,
        batch=4,       # 减小 batch size，防止显存溢出 (原默认可能是16)
        workers=0,     # Windows下建议设为0，禁用多进程数据加载
        device=0,      # 强制指定 GPU 0
        amp=True       # 保持混合精度以节省显存
    )

if __name__ == '__main__':
    train()