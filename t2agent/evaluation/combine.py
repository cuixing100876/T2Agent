import os
import json
from glob import glob

def merge_json_files(directory, output_file="merged_filtered_result.json"):
    """
    合并目录下所有以 MMFakeBench_val 开头的 JSON 文件，并过滤掉 fake_type 为 "X" 的样本。
    
    Args:
        directory (str): 包含 JSON 文件的目录路径。
        output_file (str): 输出合并后文件的路径。
    """
    # 构建搜索模式：目录下所有 MMFakeBench_val开头的 .json 文件
    search_pattern = os.path.join(directory, "MMFakeBench_val*.json")
    files = glob(search_pattern)
    
    if not files:
        print(" 未找到匹配的文件 (MMFakeBench_val*.json)")
        return

    print(f"🔍 找到 {len(files)} 个文件，开始处理...")
    
    merged_data = []
    skipped_count = 0

    for file_path in files:
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                # 假设文件内容是一个 JSON 数组 (List)
                data = json.load(f)
                
                # 遍历数组中的每一个样本
                for item in data:
                    # 核心逻辑：检查 fake_type
                    if item.get("fake_type") == "X":
                        skipped_count += 1
                        continue # 跳过该样本
                    
                    # 如果不是 "X"，则加入合并列表
                    merged_data.append(item)
                    
        except json.JSONDecodeError as e:
            print(f"❌ 文件 {file_path} 解析 JSON 失败: {e}")
        except Exception as e:
            print(f"❌ 读取文件 {file_path} 时发生错误: {e}")

    # 写入结果
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(merged_data, f, ensure_ascii=False, indent=2)

    print(f"🎉 处理完成！")
    print(f"   - 保留样本数: {len(merged_data)}")
    print(f"   - 跳过样本数 (fake_type='X'): {skipped_count}")
    print(f"   - 结果已保存至: {output_file}")

# --- 使用示例 ---
if __name__ == "__main__":
    # 请将这里的路径替换为你实际存放文件的目录
    target_directory = "./answers_qwen3-vl-8b-instruct/Untitled Folder" 
    
    merge_json_files(target_directory)