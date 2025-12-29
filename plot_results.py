import os
import json
import matplotlib.pyplot as plt
import pandas as pd
import glob

# 画出score，score_sp结果曲线

# ================= 配置区域 =================
# 必须与上一步生成数据时的 VERSION 一致
VERSION = "v1_experiment_20251215"
# ===========================================

def analyze_and_plot(version_dir):
    # 1. 扫描目录结构
    # 寻找路径: ./VERSION/results_layer_XX/multiplier_YY/metrics.json
    root_path = os.path.join(".", version_dir)
    
    if not os.path.exists(root_path):
        print(f"Error: Directory '{root_path}' not found.")
        return

    # 用于存储所有数据： key = layer_name, value = list of records
    layer_groups = {}

    print(f"Scanning data in {root_path}...")
    
    # 遍历 version 目录下的所有子文件夹
    for layer_folder in os.listdir(root_path):
        layer_path = os.path.join(root_path, layer_folder)
        
        # 只处理 "results_layer_" 开头的文件夹
        if os.path.isdir(layer_path) and "results_layer_" in layer_folder:
            records = []
            
            # 搜索该 Layer 下所有的 metrics.json
            # 模式: ./v1.../results_layer_23/*/metrics.json
            search_pattern = os.path.join(layer_path, "*", "metrics.json")
            metric_files = glob.glob(search_pattern)
            
            for m_file in metric_files:
                try:
                    with open(m_file, 'r', encoding='utf-8') as f:
                        data = json.load(f)
                        
                    # 提取关键数据
                    records.append({
                        "multiplier": float(data.get("multiplier", 0)), # 转为浮点数以便排序
                        "average_score": data.get("average_score", 0),
                        "average_score_sp": data.get("average_score_sp", 0),
                        "count": data.get("count", 0)
                    })
                except Exception as e:
                    print(f"Skipping corrupted file {m_file}: {e}")
            
            if records:
                layer_groups[layer_folder] = records

    # 2. 对每一层进行处理：排序、保存 CSV、画图
    for layer_name, records in layer_groups.items():
        print(f"\nProcessing {layer_name}...")
        
        # 转为 DataFrame 方便操作
        df = pd.DataFrame(records)
        
        # 按 multiplier 从小到大排序
        df = df.sort_values(by="multiplier")
        
        # --- A. 保存汇总表格 (CSV) ---
        save_dir = os.path.join(root_path, layer_name)
        csv_path = os.path.join(save_dir, "layer_summary.csv")
        df.to_csv(csv_path, index=False)
        print(f"  -> Saved CSV: {csv_path}")

        # --- B. 绘制图表 ---
        plt.figure(figsize=(10, 6))
        
        # 绘制 AlignScore 曲线
        plt.plot(df['multiplier'], df['average_score'], 
                 marker='o', linestyle='-', linewidth=2, label='AlignScore')
        
        # 绘制 AlignScore SP 曲线 (如果需要)
        plt.plot(df['multiplier'], df['average_score_sp'], 
                 marker='s', linestyle='--', linewidth=2, label='AlignScore (SP)')
        
        # 图表装饰
        plt.title(f"Hallucination Score vs Multiplier ({layer_name})", fontsize=14)
        plt.xlabel("Multiplier Vector Strength", fontsize=12)
        plt.ylabel("Average Score", fontsize=12)
        plt.grid(True, linestyle='--', alpha=0.6)
        plt.legend()
        
        # 标出数据点数值
        for x, y in zip(df['multiplier'], df['average_score']):
            plt.text(x, y, f"{y:.3f}", fontsize=9, ha='center', va='bottom')

        # 保存图片
        plot_path = os.path.join(save_dir, "layer_trend_plot.png")
        plt.savefig(plot_path, dpi=300)
        plt.close() # 关闭画布释放内存
        
        print(f"  -> Saved Plot: {plot_path}")

    print("\n" + "="*30)
    print("All plots generated successfully.")

if __name__ == "__main__":
    # 检查是否安装了必要的库
    try:
        import pandas
        import matplotlib
    except ImportError:
        print("Please install required libraries: pip install pandas matplotlib")
    else:
        analyze_and_plot(VERSION)