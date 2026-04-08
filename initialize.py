from pathlib import Path

def initialize(runs_dir):
    """
    在指定的 runs_dir 中创建一个新的 runX 目录，并包含 imgs、mids、results 子目录。
    
    参数:
        runs_dir (str | Path): 运行结果根目录，如 /data3/yc/pdf2excel/runs

    返回:
        Path: 创建的 runX 目录路径
    """
    runs_path = Path(runs_dir)
    runs_path.mkdir(parents=True, exist_ok=True)

    # 获取已有 runX 文件夹
    existing = [p for p in runs_path.iterdir() if p.is_dir() and p.name.startswith("run") and p.name[3:].isdigit()]
    existing_indices = [int(p.name[3:]) for p in existing]
    next_index = max(existing_indices, default=0) + 1

    new_run_path = runs_path / f"run{next_index}"
    for sub in ["imgs", "mids", "results"]:
        (new_run_path / sub).mkdir(parents=True)

    print(f"[initialize] Created new run directory: {new_run_path}")
    return new_run_path
