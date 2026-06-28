import argparse
import glob
import json
import os
import sys

# 让本文件能作为 CLI 入口运行：
# ``python -m t2agent.evaluation.runner --answer_path ...``
_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from t2agent.evaluation.metrics import calculate_multiclass_metrics, label_regular


def parse_args():
    """解析评测 CLI 参数。"""
    parser = argparse.ArgumentParser(description="Eval")

    # datasets
    parser.add_argument("--dataset_name", type=str, default="MMFakeBench_val")

    # result_path
    parser.add_argument("--answer_path", type=str, default="answers_qwen3-vl-32b-instruct/")
    parser.add_argument(
        "--max_misclassified",
        type=int,
        default=1000000000000,
        help="Maximum number of misclassified examples to include in DETECTOR_EVAL_OUTPUT.",
    )

    args = parser.parse_args()
    return args


multiclass_label_map = {
    "original": 0,
    "textual_veracity_distortion": 1,
    "visual_veracity_distortion": 2,
    "mismatch": 3,
}
multiclass_label_rev = {v: k for k, v in multiclass_label_map.items()}


def _unwrap_scalar(x):
    """若 x 是列表/元组，取第一个元素；否则原样返回。"""
    if isinstance(x, (list, tuple)) and len(x) > 0:
        return x[0]
    return x


def _normalize_multiclass_label(x):
    """将各种格式的标签归一化为整数类别编号（0-3）。

    支持的输入：int、float、数字字符串、类别名字符串（大小写不敏感）。
    无法识别时返回 None。
    """
    x = _unwrap_scalar(x)
    if x is None:
        return None
    if isinstance(x, int):
        return x
    if isinstance(x, float):
        return int(x)
    if isinstance(x, str):
        xs = x.strip()
        if xs.isdigit():
            return int(xs)
        if xs in multiclass_label_map:
            return multiclass_label_map[xs]
        xl = xs.lower()
        if xl in multiclass_label_map:
            return multiclass_label_map[xl]
    return None


def _get_predictions(dict_item):
    """从单条 answer 记录中提取多分类预测标签与推理轨迹。

    优先读取 ``fake_type`` 字段；若为空或为 "X"，则尝试用
    ``label_regular`` 从 ``answer`` 文本中反推标签。

    参数:
        dict_item: 单条预测结果字典。

    返回:
        tuple: (multiclass_pred: int|None, reasoning: list[str])。
    """
    output = dict_item.get("answer", "")
    if isinstance(output, list) and len(output) > 0:
        reasoning = output
        last = output[-1]
    else:
        reasoning = [output] if isinstance(output, str) and output else []
        last = output

    ft = dict_item.get("fake_type")
    if isinstance(ft, str) and ft.strip().upper() == "X":
        return None, reasoning

    multiclass_pred = _normalize_multiclass_label(dict_item.get("fake_type"))
    if multiclass_pred is None:
        try:
            _, multiclass_predict_label = label_regular(last)
            multiclass_pred = multiclass_predict_label
        except Exception:
            pass

    return multiclass_pred, reasoning


def _try_load_sharded_records(answer_dir: str, dataset_name: str):
    """自动发现并合并 shard 分片结果（如 shard0_of_4.json）。

    流程：
      1. 扫描目录下所有 ``{dataset_name}.shard*_of_*.json``；
      2. 按 total 分组，取文件数最多的那组；
      3. 校验 shard id 范围，缺失时打印警告；
      4. 按 shard id 排序后合并为完整记录列表。

    返回:
        tuple(list, list[str]) | None: (合并后的记录, 使用的文件路径列表)。
        若未找到 shard 文件则返回 None。
    """
    answer_dir = answer_dir or "answers/"
    shard_paths = sorted(
        glob.glob(os.path.join(answer_dir, f"{dataset_name}.shard*_of_*.json"))
    )
    if not shard_paths:
        return None

    groups: dict[int, dict[int, str]] = {}
    bad_files: list[str] = []
    for p in shard_paths:
        base = os.path.basename(p)
        prefix = f"{dataset_name}.shard"
        if not (base.startswith(prefix) and base.endswith(".json")):
            bad_files.append(p)
            continue
        mid = base[len(prefix): -len(".json")]
        parts = mid.split("_of_")
        if len(parts) != 2:
            bad_files.append(p)
            continue
        try:
            sid = int(parts[0])
            total = int(parts[1])
        except ValueError:
            bad_files.append(p)
            continue

        g = groups.setdefault(total, {})
        if sid in g:
            print(f"Warning: duplicate shard id {sid}: {g[sid]} and {p}")
            continue
        g[sid] = p

    if bad_files:
        print(f"Warning: unrecognized shard filename(s): {bad_files}")
    if not groups:
        return None

    chosen_total = max(groups.keys(), key=lambda t: len(groups[t]))
    shard_map: dict[int, str] = groups[chosen_total]
    if len(groups) > 1:
        others = [t for t in sorted(groups.keys()) if t != chosen_total]
        print(f"Warning: inconsistent shard totals {sorted(groups.keys())}; using total={chosen_total}, ignoring totals={others}")

    extra = sorted([sid for sid in shard_map.keys() if sid < 0 or sid >= chosen_total])
    if extra:
        print(f"Warning: shard id out of range [0, {chosen_total - 1}]: {extra}")
        for sid in extra:
            shard_map.pop(sid, None)

    missing = [sid for sid in range(chosen_total) if sid not in shard_map]
    if missing and len(shard_map) > 0:
        print(f"Warning: missing shard files for ids: {missing} (total={chosen_total}); proceeding with {len(shard_map)} present shards")

    records = []
    ordered_paths = [shard_map[sid] for sid in sorted(shard_map.keys())]
    for p in ordered_paths:
        with open(p, "r", encoding="utf-8") as f:
            part = json.load(f)
        if isinstance(part, list):
            records.extend(part)
    return records, ordered_paths


def _load_records(answer_dir: str, dataset_name: str):
    """加载预测结果：优先尝试 shard 合并，否则读取单个 JSON 文件。"""
    answer_dir = answer_dir or "answers/"
    sharded = _try_load_sharded_records(answer_dir, dataset_name)
    if sharded is not None:
        return sharded

    final_path = os.path.join(answer_dir, f"{dataset_name}.json")
    if os.path.isfile(final_path):
        with open(final_path, "r", encoding="utf-8") as f:
            return json.load(f), [final_path]

    raise FileNotFoundError(f"Answer file not found: {final_path}")


def main(args):
    """评测主函数：加载预测结果、计算多分类指标、输出混淆矩阵与错分样例。

    结果写入：
      - ``{answer_path}/result.json``：指标摘要（当未设置 DETECTOR_EVAL_OUTPUT 时）；
      - ``DETECTOR_EVAL_OUTPUT`` 环境变量指向的文件：完整评测报告
       （含 metrics、misclassified、confusion_matrix、max_confusion_pair）。
    """
    dataset_name = (getattr(args, "dataset_name", None) or "").strip()
    if not dataset_name:
        raise ValueError("dataset name is required (use --dataset_name)")

    records, input_files = _load_records(args.answer_path, dataset_name)
    answer_path = os.path.join(args.answer_path, f"{dataset_name}.json")

    multiclass_predict_label_all = []
    multiclass_gt_label_all = []

    X_num = 0
    result = {}
    result_path = os.path.join(args.answer_path, "result.json")
    misclassified = []
    used_count = 0
    skipped_missing_gt = 0

    max_misclassified = int(args.max_misclassified)
    for i, record in enumerate(records):
        multiclass_predict_label, reasoning = _get_predictions(record)
        if multiclass_predict_label is None:
            X_num += 1
        multiclass_gt_label = _normalize_multiclass_label(record.get("multiple_gt_answers"))
        if multiclass_gt_label is None or multiclass_predict_label is None:
            if multiclass_gt_label is None:
                skipped_missing_gt += 1
            continue

        used_count += 1
        multiclass_predict_label_all.append(multiclass_predict_label)
        multiclass_gt_label_all.append(multiclass_gt_label)

        if multiclass_predict_label != multiclass_gt_label:
            if len(misclassified) >= max_misclassified:
                continue
            q = record.get("question")
            a = record.get("answer")
            if isinstance(q, list) and isinstance(a, list):
                qa_pairs = [{"reasoning": qq, "answer": aa} for qq, aa in zip(q, a)]
            else:
                qa_pairs = [{"reasoning": q, "answer": a}]
            err = ["multiclass"]
            misclassified.append(
                {
                    "idx": i,
                    # "error_type": "multiclass",
                    # "image_path": record.get("image_path"),
                    "qa_pairs": qa_pairs,
                    # "multiple_gt_answers": record.get("multiple_gt_answers"),
                    # "fake_type": record.get("fake_type"),
                    # "multiclass_gt": multiclass_gt_label,
                    # "multiclass_pred": multiclass_predict_label,
                    "multiclass_gt_name": multiclass_label_rev.get(multiclass_gt_label),
                    "multiclass_pred_name": multiclass_label_rev.get(multiclass_predict_label),
                    # "reasoning": reasoning,
                }
            )

    mulple_class_metrisc = calculate_multiclass_metrics(
        multiclass_gt_label_all, multiclass_predict_label_all, 4
    )

    # multiple_class
    accuracy_multiple_class = mulple_class_metrisc['accuracy']
    recall_multiple_class = mulple_class_metrisc['recall']
    f1_multiple_class = mulple_class_metrisc['f1_score']
    precision_multiple_class = mulple_class_metrisc['precision']

    result['mlc_ACC'] = accuracy_multiple_class
    result['mlc_RECALL'] = recall_multiple_class
    result['mcl_F1'] = f1_multiple_class
    result['mcl_precision'] = precision_multiple_class

    cm_labels = [multiclass_label_rev.get(i) for i in range(4)]
    cm = [[0 for _ in range(4)] for __ in range(4)]
    for gt, pred in zip(multiclass_gt_label_all, multiclass_predict_label_all):
        if gt is None or pred is None:
            continue
        if 0 <= gt < 4 and 0 <= pred < 4:
            cm[gt][pred] += 1
    # 计算最大混淆对（非对角最大计数）
    total = sum(sum(row) for row in cm)
    offdiag = sum(cm[i][j] for i in range(4) for j in range(4) if i != j)
    max_pair = (None, None)
    max_count = 0
    for i in range(4):
        for j in range(4):
            if i == j:
                continue
            if cm[i][j] > max_count:
                max_count = cm[i][j]
                max_pair = (i, j)
    max_pair_fraction = (float(max_count) / float(offdiag)) if offdiag > 0 else 0.0
    # 从 misclassified 里抽取该最大混淆对的样例摘要
    max_pair_examples = []
    if max_pair[0] is not None and max_pair[1] is not None:
        gt_name = cm_labels[max_pair[0]]
        pred_name = cm_labels[max_pair[1]]
        for item in misclassified:
            if item.get("multiclass_gt_name") == gt_name and item.get("multiclass_pred_name") == pred_name:
                max_pair_examples.append(
                    {
                        "idx": item.get("idx"),
                        "qa_pairs": item.get("qa_pairs"),
                    }
                )
            if len(max_pair_examples) >= 8:
                break
    detector_eval_output = os.environ.get("DETECTOR_EVAL_OUTPUT", "").strip()
    if detector_eval_output:
        payload = {
            "metrics": result,
            "misclassified": misclassified,
            "confusion_matrix": {
                "labels_name": cm_labels,
                "labels_id": [0, 1, 2, 3],
                "matrix": cm,
                "row_gt_col_pred": True,
            },
            "max_confusion_pair": {
                "gt_id": max_pair[0] if max_pair[0] is not None else None,
                "pred_id": max_pair[1] if max_pair[1] is not None else None,
                "gt_name": cm_labels[max_pair[0]] if max_pair[0] is not None else None,
                "pred_name": cm_labels[max_pair[1]] if max_pair[1] is not None else None,
                "count": int(max_count),
                "fraction_of_total_errors": float(max_pair_fraction),
                "examples_count": len(max_pair_examples),
                "examples": max_pair_examples,
            },
            "meta": {
                "answer_path": answer_path,
                "input_files": input_files,
                "dataset_name": dataset_name,
                "unparsed_count": X_num,
                "used_count": used_count,
                "skipped_missing_gt_count": skipped_missing_gt,
                "total_count": len(records) if isinstance(records, list) else None,
            },
        }
        with open(detector_eval_output, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
    else:
        with open(result_path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=4)

    # print
    print(f"X_label_num:{X_num}")

    print(f"multiclass_accuracy:{accuracy_multiple_class:.3f}")
    print(f"multiclass_Recall:{recall_multiple_class:.3f}")
    print(f"multiclass_F1:{f1_multiple_class:.3f}")
    print(f"multiclass_Precision:{precision_multiple_class:.3f}")


if __name__ == "__main__":
    args = parse_args()
    main(args)
