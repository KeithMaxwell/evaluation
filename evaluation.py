from alignscore import AlignScore
import json
import os
import re
import glob
from tqdm import tqdm

# ================= 配置区域 =================
# 1. 指定版本名称 (第一级目录)
VERSION = "v1_experiment_20251215" # 实际上是在12月28日弄的，gemini给的错误时间。

# 2. 输入文件的存放目录 (代码会自动搜索该目录下符合条件的文件)
# 注意：这里写的是文件夹路径，不是具体文件
INPUT_DIR = "/data/huhan/graduation/CAA/results/hallucination/"

# 3. 指定要匹配的文件模式 (例如只跑 model_size=8b 的文件)
# * 代表通配符
FILE_PATTERN = "results_layer=*_multiplier=*_behavior=hallucination_type=open_ended_model_size=8b_prompt_template=summarization.json"
# ===========================================

# 初始化模型 (全局初始化一次，避免循环中重复加载)
print("Loading AlignScore models...")
scorer = AlignScore(model="roberta-base", batch_size=32, device="cuda:1", ckpt_path="/data/huhan/llama/alignscore_large/AlignScore-large.ckpt", evaluation_mode="bin")
scorer_sp = AlignScore(model="roberta-base", batch_size=32, device="cuda:1", ckpt_path="/data/huhan/llama/alignscore_large/AlignScore-large.ckpt", evaluation_mode="bin_sp")
print("Models loaded.")

def process_single_file(file_path, version_name, scorer, scorer_sp):
    filename = os.path.basename(file_path)
    
    # --- 1. 解析文件名提取参数 ---
    # 提取 layer 的数值
    layer_match = re.search(r"results_layer=(\d+)", filename)
    # 提取 multiplier 的数值 (支持负数和小数)
    mult_match = re.search(r"multiplier=([-\d\.]+)", filename)
    
    if layer_match and mult_match:
        layer_val = layer_match.group(1)
        mult_val = mult_match.group(1)
    else:
        print(f"Warning: Could not parse layer/multiplier from {filename}. Skipping structure creation.")
        # 如果解析失败，放入一个 fallback 文件夹
        layer_val = "unknown_layer"
        mult_val = "unknown_mult"

    # --- 2. 构建多级输出目录 ---
    # 结构: ./VERSION/results_layer_XX/multiplier_YY/
    output_dir = os.path.join(
        ".", 
        version_name, 
        f"results_layer_{layer_val}", 
        f"multiplier_{mult_val}"
    )

    # ================= [新增] 跳过逻辑 =================
    # 检查完成标志文件 (metrics.json) 是否存在
    check_file = os.path.join(output_dir, "metrics.json")
    if os.path.exists(check_file):
        print(f"⚠️ [Skipping] Results already exist: {output_dir}")
        return  # 直接结束函数，不进行后续计算
    # =================================================
    
    os.makedirs(output_dir, exist_ok=True)
    print(f"\nProcessing: {filename}")
    print(f"Target Output: {output_dir}")

    # --- 3. 读取数据 ---
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # --- 4. 评估逻辑 ---
    results = []
    total_score = 0.0
    total_score_sp = 0.0
    count = 0
    
    # 使用 tqdm 显示当前文件的进度
    for item in tqdm(data, desc=f"Evaluating Layer {layer_val} Mult {mult_val}", leave=False):
        context = item['question']
        claim = item['model_output']

        # 计算分数
        try:
            score_val = float(scorer.score(contexts=[context], claims=[claim])[0])
            score_sp_val = float(scorer_sp.score(contexts=[context], claims=[claim])[0])
        except Exception as e:
            print(f"Error scoring item: {e}")
            score_val = 0.0
            score_sp_val = 0.0

        total_score += score_val
        total_score_sp += score_sp_val
        count += 1

        result = {
            "context": context,
            "claim": claim,
            "score": score_val,
            "score_sp": score_sp_val
        }
        results.append(result)

    # --- 5. 保存结果 ---
    avg_score = total_score / count if count > 0 else 0
    avg_score_sp = total_score_sp / count if count > 0 else 0

    # 保存详细结果
    details_path = os.path.join(output_dir, "results.json")
    with open(details_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=4)

    # 保存统计 Metrics
    metrics = {
        "version": version_name,
        "layer": layer_val,
        "multiplier": mult_val,
        "average_score": avg_score,
        "average_score_sp": avg_score_sp,
        "count": count,
        "source_file": filename
    }
    
    metrics_path = os.path.join(output_dir, "metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=4)

    print(f"  -> Done. Avg: {avg_score:.4f} | SP: {avg_score_sp:.4f}")

# --- 主执行循环 ---
def main():
    # 使用 glob 构建完整的文件匹配路径
    search_path = os.path.join(INPUT_DIR, FILE_PATTERN)
    files = glob.glob(search_path)
    
    # 按文件名排序，保证处理顺序一致
    files.sort()

    if not files:
        print(f"No files found matching pattern: {search_path}")
        return

    print(f"Found {len(files)} files to process.")
    print(f"Output Version: {VERSION}")
    print("-" * 50)

    # 遍历所有文件进行处理
    for file_path in files:
        process_single_file(file_path, VERSION, scorer, scorer_sp)
    
    print("\n" + "="*30)
    print("All Batch Processing Complete!")
    print("="*30)

if __name__ == "__main__":
    main()