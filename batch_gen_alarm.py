"""
批量生成“告警小类”图片（DashScope）
- 读取 Excel：告警小类提示词.xlsx
  * 第1列: category（告警大类）
  * 第2列: subtype（告警小类）
  * 第3列: prompt（中文提示词）
- 对每行调用 DashScope ImageSynthesis，按 subtype 生成图片
- 输出：out_images/<category>/<subtype>_<idx>.<ext>

用法：
- python batch_gen_alarm.py
"""

from http import HTTPStatus
from urllib.parse import urlparse, unquote
from pathlib import PurePosixPath, Path
import os
import time
import re
import requests
import pandas as pd
from dashscope import ImageSynthesis
import dashscope

# ------------------- 可按需调整的参数 -------------------
EXCEL_PATH = ".\告警小类提示词.xlsx"
SHEET_NAME = 0  # 可用表名或索引
MODEL = "wan2.5-t2i-preview"
SIZE = "1440*615"
N_PER_PROMPT = 1         # 每个小类生成几张
OUT_DIR = Path("out_images")
REGION = "cn"            # "cn"=北京; "intl"=新加坡
DELAY_BETWEEN_TASKS = 0.3  # 轻微节流，避免触发QPS限制
# -------------------------------------------------------


def set_region(region: str = "cn") -> None:
    """根据地域设置 API Base。"""
    if region == "intl":
        dashscope.base_http_api_url = "https://dashscope-intl.aliyuncs.com/api/v1"
    else:
        dashscope.base_http_api_url = "https://dashscope.aliyuncs.com/api/v1"


def safe_name(s: str) -> str:
    """文件/目录名清洗：只保留中英文、数字、下划线和短横线，空白替换为 '_'。"""
    s = str(s).strip()
    s = re.sub(r"\s+", "_", s)
    s = re.sub(r"[^0-9A-Za-z\u4e00-\u9fa5_\-]", "_", s)
    return s or "unknown"


def ensure_api_key() -> str:
    api_key = os.getenv("DASHSCOPE_API_KEY")
    if not api_key:
        raise RuntimeError("未检测到 DASHSCOPE_API_KEY 环境变量，请先配置百炼 API Key。")
    return api_key


def create_task(api_key: str, prompt: str, n: int, size: str):
    """提交异步生成任务。"""
    rsp = ImageSynthesis.async_call(
        api_key=api_key,
        model=MODEL,
        prompt=prompt,
        n=n,
        size=size,
    )
    if rsp.status_code != HTTPStatus.OK:
        raise RuntimeError(
            f"提交失败 status={rsp.status_code}, code={getattr(rsp, 'code', None)}, msg={getattr(rsp, 'message', None)}")
    return rsp


def wait_and_download(task_rsp, save_dir: Path, base_filename: str) -> int:
    """等待任务完成并下载图片；返回成功下载的张数。"""
    done = ImageSynthesis.wait(task_rsp)
    if done.status_code != HTTPStatus.OK:
        raise RuntimeError(
            f"任务失败 status={done.status_code}, code={getattr(done, 'code', None)}, msg={getattr(done, 'message', None)}")

    success = 0
    results = getattr(done.output, "results", []) or []
    save_dir.mkdir(parents=True, exist_ok=True)

    for i, result in enumerate(results, start=1):
        # 取返回 URL 的原始扩展名
        raw_name = PurePosixPath(unquote(urlparse(result.url).path)).parts[-1]
        ext = os.path.splitext(raw_name)[1] or ".png"
        out_path = save_dir / f"{base_filename}_{i}{ext}"
        r = requests.get(result.url, timeout=60)
        r.raise_for_status()
        with open(out_path, "wb") as f:
            f.write(r.content)
        success += 1
        print(f"[保存] {out_path}")
    return success


def main():
    set_region(REGION)
    api_key = ensure_api_key()

    # 读取 Excel（前三列：category, subtype, prompt）
    df = pd.read_excel(EXCEL_PATH, sheet_name=SHEET_NAME, header=0)
    if df.shape[1] < 3:
        raise RuntimeError("Excel 至少需要三列：category、subtype、prompt（按此顺序或含这些列名）。")

    # 尝试优先按列名抓取；若不存在则按位置 0/1/2
    colmap = {c.lower(): c for c in df.columns}
    cat_col = colmap.get("category", df.columns[0])
    sub_col = colmap.get("subtype", df.columns[1])
    prt_col = colmap.get("prompt", df.columns[2])

    total = len(df)
    print(f"[开始] 共 {total} 条小类记录，将逐条生成图片（模型={MODEL}，每类 {N_PER_PROMPT} 张）。")

    generated = 0
    skipped = 0
    failed = 0

    for idx, row in df.iterrows():
        category = str(row.get(cat_col, "")).strip()
        subtype = str(row.get(sub_col, "")).strip()
        prompt = row.get(prt_col, "")

        # 跳过空 prompt
        if pd.isna(prompt) or str(prompt).strip() == "":
            skipped += 1
            print(
                f"[跳过] 第 {idx+1}/{total} 行：prompt 为空。category='{category}' subtype='{subtype}'")
            continue

        category_safe = safe_name(category) or "未分组"
        subtype_safe = safe_name(subtype) or f"row_{idx+1}"
        save_dir = OUT_DIR / category_safe
        base_name = f"{subtype_safe}"

        print(
            f"[生成] 第 {idx+1}/{total} 行：{category}/{subtype}  | n={N_PER_PROMPT}")
        try:
            task = create_task(api_key, str(prompt), N_PER_PROMPT, SIZE)
            cnt = wait_and_download(task, save_dir, base_name)
            generated += cnt
        except Exception as e:
            failed += 1
            print(f"[失败] {category}/{subtype} -> {e}")

        # 轻微节流，减少频繁请求
        time.sleep(DELAY_BETWEEN_TASKS)

    print(
        f"[完成] 成功下载 {generated} 张；跳过 {skipped} 行；失败 {failed} 行。输出目录：{OUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
