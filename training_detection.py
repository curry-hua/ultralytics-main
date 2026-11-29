import cv2
import sys
from pathlib import Path
from ultralytics import solutions
from tqdm import tqdm  # 用于显示进度条

def main():
    # 1. 路径处理：自动获取脚本所在目录，防止相对路径错误
    script_dir = Path(__file__).parent.resolve()
    video_path = script_dir / "test2.mp4"
    output_path = script_dir / "workouts_output.mp4" # 改为 .mp4 扩展名
    
    # 检查输入文件是否存在
    if not video_path.exists():
        print(f"❌ 错误：找不到视频文件！\n路径：{video_path}")
        print("💡 请确保 'test2.mp4' 与脚本在同一目录下，或使用绝对路径。")
        return

    print(f"🎬 正在加载视频：{video_path.name}")
    
    cap = cv2.VideoCapture(str(video_path))
    
    if not cap.isOpened():
        print("❌ 错误：无法打开视频文件。可能是文件损坏或编码不支持。")
        return

    # 2. 获取视频属性
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if fps == 0 or total_frames == 0:
        print("⚠️ 警告：无法获取有效的帧率或总帧数，可能导致输出文件异常。")
        fps = 30  # 默认 fallback

    # 3. 初始化视频写入器
    # 使用 'avc1' (H.264) 通常兼容性更好，如果失败可改回 'mp4v'
    fourcc = cv2.VideoWriter_fourcc(*'mp4v') 
    video_writer = cv2.VideoWriter(str(output_path), fourcc, fps, (w, h))

    if not video_writer.isOpened():
        print("❌ 错误：无法创建输出视频文件。检查路径权限或编码器。")
        cap.release()
        return

    print(f"📊 视频信息：{w}x{h}, {fps} FPS, 共 {total_frames} 帧")
    print(f"💾 输出文件：{output_path.name}")

    # 4. 初始化 AIGym
    # 修正模型名称为存在的版本 (yolo11n-pose 或 yolov8n-pose)
    # show=False 可以显著提升处理速度，如果需要实时看，再改为 True
    try:
        gym = solutions.AIGym(
            show=False,  # ⚡ 优化：关闭实时显示以加速处理
            kpts=[6, 8, 10],
            model="yolo26n-pose.pt", 
            line_width=2,
        )
        print("✅ 模型加载成功，开始处理...")
    except Exception as e:
        print(f"❌ 模型加载失败：{e}")
        print("💡 请检查网络连接（需下载模型）或模型名称是否正确。")
        cap.release()
        video_writer.release()
        return

    # 5. 处理循环 (带进度条)
    frame_count = 0
    try:
        with tqdm(total=total_frames, desc="Processing", unit="frame") as pbar:
            while cap.isOpened():
                success, im0 = cap.read()
                if not success:
                    break

                # 执行姿态估计
                results = gym(im0)
                
                # 写入结果 (注意：results.plot_im 是处理后的图像)
                if hasattr(results, 'plot_im') and results.plot_im is not None:
                    video_writer.write(results.plot_im)
                else:
                    # 兼容旧版本或异常情况，如果 plot_im 为空，写原图或跳过
                    video_writer.write(im0)

                frame_count += 1
                pbar.update(1)
                
                # 可选：按 'q' 键提前退出 (仅在 show=True 时有效，这里 show=False 所以注释掉)
                # if cv2.waitKey(1) & 0xFF == ord('q'):
                #     print("\n⚠️ 用户中断处理。")
                #     break

    except KeyboardInterrupt:
        print("\n⚠️ 用户手动中断 (Ctrl+C)。")
    except Exception as e:
        print(f"\n❌ 处理过程中发生错误：{e}")
    finally:
        # 6. 资源清理 (无论是否出错都执行)
        cap.release()
        video_writer.release()
        cv2.destroyAllWindows()
        print(f"\n🎉 处理完成！共处理 {frame_count} 帧。")
        print(f"📁 输出文件已保存至：{output_path}")

if __name__ == "__main__":
    main()