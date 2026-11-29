print("🚀 脚本已启动！")
import os

# ================= 配置区域 =================
label_folder = r'D:\ultralytics-main\label'  # ✅ 确认这是你真实的文件夹名
old_id = '0'
new_id = '14'
# ===========================================

count_files = 0
count_lines = 0

print(f"开始扫描文件夹：{label_folder}")
print(f"任务：将类别 ID 从 {old_id} 修正为 {new_id}")

# 遍历文件夹下所有文件
for filename in os.listdir(label_folder):
    if filename.endswith('.txt'):
        file_path = os.path.join(label_folder, filename)
        
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                lines = f.readlines()
            
            new_lines = []
            modified_in_this_file = False
            
            for line in lines:
                parts = line.strip().split()
                
                # 确保格式正确 (至少5个数据: id x y w h)
                if len(parts) >= 5:
                    current_id = parts[0]
                    
                    # 核心逻辑：如果第一个数是 '0'，则改为 '14'
                    if current_id == old_id:
                        parts[0] = new_id
                        modified_in_this_file = True
                        count_lines += 1
                    
                    # 重新组合行
                    new_line = ' '.join(parts) + '\n'
                    new_lines.append(new_line)
                else:
                    # 格式不对的行原样保留
                    new_lines.append(line)
            
            # 只有当文件内容被修改过才写入，避免不必要的IO操作
            if modified_in_this_file:
                with open(file_path, 'w', encoding='utf-8') as f:
                    f.writelines(new_lines)
                count_files += 1
                
        except Exception as e:
            print(f"处理文件 {filename} 时出错: {e}")

print("-" * 30)
print(f"✅ 处理完成！")
print(f"共检查了包含 .txt 的文件，其中 {count_files} 个文件被修改。")
print(f"总共修正了 {count_lines} 行标注数据 (将 0 改为了 14)。")