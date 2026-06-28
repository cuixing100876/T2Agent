import os


def _load_dotenv(path=None, override=False):
    """加载本地 .env 文件。"""
    if path is None:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
    if not os.path.isfile(path):
        return
    with open(path, "r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and (override or key not in os.environ):
                os.environ[key] = value


_PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
_load_dotenv(os.path.join(_PROJECT_ROOT, ".env"))
_load_dotenv(os.path.join(_PROJECT_ROOT, ".env.local"), override=True)
os.environ.setdefault("OPENAI_API_BASE", "https://dashscope.aliyuncs.com/compatible-mode/v1")
import json
import argparse
import logging
import traceback
import re
import sys
import subprocess
import time
import contextlib
from datetime import datetime


fake_type = {"finish[text refute]":'textual_veracity_distortion', "finish[image refute]":'visual_veracity_distortion', "finish[mismatch]":'mismatch',"finish[original]":'original'}

ROLE_NAMES = ("actor", "judge", "vqa", "reflection")


def parse_args():
    args = argparse.ArgumentParser()
    args.add_argument('--backend', type=str, default=os.getenv("T2AGENT_BACKEND", "qwen3-vl-flash"),
                      help="default model for all roles unless a role-specific backend is set")
    args.add_argument('--api_base', type=str, default=os.getenv("T2AGENT_API_BASE"),
                      help="default OpenAI-compatible API base for all roles")
    args.add_argument('--api_key_env', type=str, default=os.getenv("T2AGENT_API_KEY_ENV", "OPENAI_API_KEY"),
                      help="environment variable that stores the default API key")
    for role in ROLE_NAMES:
        args.add_argument(f'--{role}_backend', type=str, default=None,
                          help=f"model for {role}; defaults to --backend")
        args.add_argument(f'--{role}_api_base', type=str, default=None,
                          help=f"OpenAI-compatible API base for {role}; defaults to --api_base/OPENAI_API_BASE")
        args.add_argument(f'--{role}_api_key_env', type=str, default=None,
                          help=f"environment variable storing the {role} API key; defaults to --api_key_env")
    args.add_argument('--temperature',type=float, default=1.0)
    args.add_argument('--prompt_sample', type=str, choices=['standard', 'cot'],default="cot")
    args.add_argument('--n_generate_sample', type=int, default=2)
    args.add_argument('--n_evaluate_sample', type=int, default=1)
    args.add_argument('--iterations', type=int, default=6)
    args.add_argument('--depth', type=int, default=5)
    args.add_argument('--reward_thred', type=int, default=5, help="[0,10]")
    args.add_argument('--answer_path', type=str, default="answers")
    args.add_argument('--log_path', type=str, default="logs")
    args.add_argument('--dataset_root', type=str, default=os.getenv("MMFAKE_DATASET_ROOT", ""),
                      help="path to the MMFakeBench dataset root")
    args.add_argument('--dataset_name', type=str, default="MMFakeBench_val")
    args.add_argument('--dataset_json', type=str, default="MMFakeBench_val.json")
    args.add_argument('--image_veracity', type=str, default='mmfakebench_image_veracity_llava34/MMFakeBench_val_local.json')
    args.add_argument('--image_entity', type=str, default='mmfakebench_identity_baidu/clear_clear_translate_clear_identity.json')
    args.add_argument('--task_start_index', type=int, default=0, help="inclusive dataset start index")
    args.add_argument('--task_end_index', type=int, default=None, help="inclusive dataset end index")
    args.add_argument('--label_filter', type=str, default=None,
                      help="comma-separated fake_cls labels to run, e.g. original,mismatch")
    args.add_argument('--label_start_index', type=int, default=0,
                      help="inclusive start offset inside each selected label")
    args.add_argument('--label_end_index', type=int, default=None,
                      help="inclusive end offset inside each selected label")
    args.add_argument('--label_ranges', type=str, default=None,
                      help="per-label ranges, e.g. original:0-9,mismatch:0-9,textual_veracity_distortion:10-19")
    args.add_argument('--num_shards', type=int, default=1)
    args.add_argument('--shard_id', type=int, default=None)
    args.add_argument('--quiet', type=int, default=1)
    args.add_argument('--progress', type=int, default=1)

    args = args.parse_args()
    return _resolve_role_args(args)


def _resolve_role_args(args):
    """将角色专属 CLI 参数与环境变量做回退填充。

    若某角色未显式指定 backend / api_base / api_key_env，则依次回退到：
    ``T2AGENT_<ROLE>_BACKEND`` 环境变量 → 全局 ``--backend`` / ``--api_base``。
    """
    for role in ROLE_NAMES:
        if getattr(args, f"{role}_backend") is None:
            env_backend = os.getenv(f"T2AGENT_{role.upper()}_BACKEND")
            setattr(args, f"{role}_backend", env_backend or args.backend)
        if getattr(args, f"{role}_api_base") is None:
            env_api_base = os.getenv(f"T2AGENT_{role.upper()}_API_BASE")
            setattr(args, f"{role}_api_base", env_api_base or args.api_base)
        if getattr(args, f"{role}_api_key_env") is None:
            env_key_name = os.getenv(f"T2AGENT_{role.upper()}_API_KEY_ENV")
            setattr(args, f"{role}_api_key_env", env_key_name or args.api_key_env)
    return args


def _backend_tag(args):
    """生成用于文件路径命名的后端标签字符串。

    若所有角色使用同一模型，返回简洁模型名；否则返回多角色组合名。
    结果会经正则清洗，只保留合法文件名字符。
    """
    role_backends = {role: getattr(args, f"{role}_backend") for role in ROLE_NAMES}
    if len(set(role_backends.values())) == 1:
        raw = args.backend
    else:
        raw = "_".join(f"{role}-{backend}" for role, backend in role_backends.items())
    return re.sub(r"[^0-9A-Za-z._-]+", "_", str(raw))


def _role_summary(args):
    """生成角色配置摘要，用于日志记录当前各角色使用的模型与 endpoint。"""
    parts = []
    for role in ROLE_NAMES:
        backend = getattr(args, f"{role}_backend")
        api_base = getattr(args, f"{role}_api_base") or os.getenv("OPENAI_API_BASE", "")
        key_env = getattr(args, f"{role}_api_key_env")
        parts.append(f"{role}={backend},api_base={api_base or '<env/default>'},key_env={key_env}")
    return "; ".join(parts)


class _Progress:
    """终端进度条（单行刷新，适配 shard 并行与静默模式）。"""
    def __init__(self, total: int, label: str, stream):
        self.total = max(int(total), 0)
        self.label = label
        self.stream = stream
        self.start = time.time()
        self._last_len = 0

    def _render(self, done: int, ok: int, x: int, skipped: int) -> str:
        done = max(int(done), 0)
        total = self.total if self.total > 0 else 1
        frac = min(max(done / total, 0.0), 1.0)
        width = 28
        filled = int(round(frac * width))
        bar = "=" * filled + "-" * (width - filled)
        pct = int(round(frac * 100))
        elapsed = int(time.time() - self.start)
        return f"{self.label} [{bar}] {pct:3d}% {done}/{self.total} ok={ok} x={x} skip={skipped} {elapsed}s"

    def update(self, done: int, ok: int, x: int, skipped: int):
        line = self._render(done, ok, x, skipped)
        pad = max(self._last_len - len(line), 0)
        self.stream.write("\r" + line + (" " * pad))
        self.stream.flush()
        self._last_len = len(line)

    def finish(self, done: int, ok: int, x: int, skipped: int):
        self.update(done, ok, x, skipped)
        self.stream.write("\n")
        self.stream.flush()


def _normalize_label(label):
    """将用户输入的 label 别名归一化为标准名称。

    例如："text" → "textual_veracity_distortion"；
          "real" / "true" → "original"。
    """
    label = str(label or "").strip()
    if not label:
        return ""
    alias = {
        "true": "original",
        "real": "original",
        "false": "fake",
        "text": "textual_veracity_distortion",
        "textual": "textual_veracity_distortion",
        "image": "visual_veracity_distortion",
        "visual": "visual_veracity_distortion",
        "match": "mismatch",
    }
    key = label.lower()
    return alias.get(key, key)


def _parse_label_ranges(spec):
    """解析 ``--label_ranges`` 参数，如 ``original:0-9,mismatch:10-19``。

    返回:
        dict: {label: (start, end)}，其中 end 可为 None（表示到末尾）。
    """
    ranges = {}
    if not spec:
        return ranges
    for raw_part in str(spec).split(","):
        part = raw_part.strip()
        if not part:
            continue
        if ":" not in part:
            raise ValueError(f"invalid label range '{part}', expected label:start-end")
        raw_label, raw_range = part.split(":", 1)
        label = _normalize_label(raw_label)
        raw_range = raw_range.strip()
        if not label or not raw_range:
            raise ValueError(f"invalid label range '{part}', expected label:start-end")
        if "-" in raw_range:
            start_text, end_text = raw_range.split("-", 1)
        elif ":" in raw_range:
            start_text, end_text = raw_range.split(":", 1)
        else:
            start_text, end_text = raw_range, raw_range
        start = int(start_text) if start_text.strip() else 0
        end = int(end_text) if end_text.strip() else None
        if start < 0:
            raise ValueError(f"invalid negative start in label range '{part}'")
        if end is not None and end < start:
            raise ValueError(f"label range end before start in '{part}'")
        ranges[label] = (start, end)
    return ranges


def _build_selected_indices(args, data, total_count):
    """根据 ``--label_filter`` / ``--label_ranges`` / ``--task_start_index``
    等参数，构建实际要处理的样本索引列表。

    优先级：
      1. 若指定了 label 筛选，按标签分组后取对应区间；
      2. 否则按 ``task_start_index`` / ``task_end_index`` 取连续区间。

    返回:
        tuple(list[int], str): (索引列表, 人类可读的区间描述)。
    """
    label_ranges = _parse_label_ranges(getattr(args, "label_ranges", None))
    label_filter = getattr(args, "label_filter", None)
    has_label_selection = bool(label_ranges or label_filter)

    if has_label_selection:
        label_to_indices = {}
        for idx, item in enumerate(data):
            label = _normalize_label(item[1] if len(item) > 1 else "")
            label_to_indices.setdefault(label, []).append(idx)
            if label and label != "original":
                label_to_indices.setdefault("fake", []).append(idx)

        selected = []
        label_summaries = []
        if label_ranges:
            requested = label_ranges
        else:
            labels = [_normalize_label(x) for x in str(label_filter).split(",") if x.strip()]
            start = max(0, int(getattr(args, "label_start_index", 0) or 0))
            end = getattr(args, "label_end_index", None)
            end = int(end) if end is not None else None
            requested = {label: (start, end) for label in labels}

        for label, (start, end) in requested.items():
            indices = label_to_indices.get(label, [])
            if not indices:
                label_summaries.append(f"{label}:missing")
                continue
            start = min(max(start, 0), len(indices))
            end_exclusive = len(indices) if end is None else min(len(indices), int(end) + 1)
            end_exclusive = max(start, end_exclusive)
            chosen = indices[start:end_exclusive]
            selected.extend(chosen)
            if chosen:
                label_summaries.append(f"{label}:{start}-{end_exclusive - 1}({len(chosen)})")
            else:
                label_summaries.append(f"{label}:{start}-{end_exclusive - 1}(0)")

        selected = list(dict.fromkeys(selected))
        return selected, ", ".join(label_summaries) or "label selection empty"

    start_index = max(0, int(getattr(args, "task_start_index", 0) or 0))
    raw_end_index = getattr(args, "task_end_index", None)
    if raw_end_index is None:
        end_exclusive = total_count
    else:
        end_exclusive = min(total_count, int(raw_end_index) + 1)
    start_index = min(start_index, total_count)
    end_exclusive = max(start_index, end_exclusive)
    return list(range(start_index, end_exclusive)), f"indices {start_index}-{end_exclusive - 1}"


def run(args):
    """主运行函数：初始化环境、筛选样本、循环调用 LATS 搜索、写入结果。

    流程：
      1. 创建 answer / log 目录，配置日志；
      2. 初始化 TaskPrompt + DetEnv + MMFakeWrapper；
      3. 加载 ``merged_filtered_result.json`` 做增量续跑过滤；
      4. 按 label / shard 筛选样本；
      5. 遍历样本，调用 ``lats_search``，异常时记录 fallback；
      6. 循环结束后统一写入 JSON，避免 O(n²) 磁盘 I/O。

    参数:
        args: argparse.Namespace，含模型配置、路径、筛选参数等。
    """
    if not str(getattr(args, "dataset_root", "") or "").strip():
        raise ValueError("--dataset_root is required. Pass it explicitly or set MMFAKE_DATASET_ROOT.")

    backend_tag = _backend_tag(args)
    answer_dir = f"{(args.answer_path or 'answers')}_{backend_tag}"
    log_dir = f"{(args.log_path or 'logs')}_{backend_tag}"
    os.makedirs(answer_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    current_time_str = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
    if int(getattr(args, "num_shards", 1) or 1) > 1:
        log_file = f"{args.dataset_name}.shard{int(args.shard_id)}_of_{int(args.num_shards)}_{backend_tag}_{current_time_str}.log"
    else:
        log_file = f"{args.dataset_name}_{backend_tag}_{current_time_str}.log"
    args.log = os.path.join(log_dir, log_file)
    logging.basicConfig(filename=args.log, level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s', filemode='a')
    logging.info("role_backends: %s", _role_summary(args))

    quiet = int(getattr(args, "quiet", 1) or 0) != 0
    progress_enabled = int(getattr(args, "progress", 1) or 0) != 0
    out_stream = getattr(sys, "__stdout__", sys.stdout)
    devnull = open(os.devnull, "w", encoding="utf-8")

    def _run_body():
        from t2agent.env.det_env import DetEnv
        from t2agent.env.wrapper import MMFakeWrapper
        from t2agent.search.lats import lats_search
        from t2agent.tasks.mmfake.task import TaskPrompt

        task = TaskPrompt()

        env = DetEnv(args)
        env = MMFakeWrapper(env, args)

        merged_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "merged_filtered_result.json")
        processed_paths = None
        if os.path.isfile(merged_path):
            try:
                with open(merged_path, "r", encoding="utf-8") as f:
                    merged = json.load(f)
                if isinstance(merged, list):
                    processed_paths = set()
                    for item in merged:
                        if not isinstance(item, dict):
                            continue
                        p = item.get("image_path")
                        if not isinstance(p, str) or not p.strip():
                            continue
                        norm = p.replace("\\", "/").strip()
                        while "//" in norm:
                            norm = norm.replace("//", "/")
                        processed_paths.add(norm)
            except Exception:
                logging.exception("failed_to_load_merged_filtered_result")
                processed_paths = None

        total_count = 0
        try:
            total_count = len(getattr(env, "data", []))
        except Exception:
            total_count = 0
        if total_count <= 0:
            try:
                total_count = len(getattr(env, "dataset", []))
            except Exception:
                total_count = 0

        selected_indices, selection_label = _build_selected_indices(
            args, getattr(env, "data", []), total_count
        )
        logging.info("selected_indices=%s selection=%s", len(selected_indices), selection_label)
        if not quiet:
            print(f"selected length: {len(selected_indices)} ({selection_label})")

        predictions = []
        num_shards = int(getattr(args, "num_shards", 1) or 1)
        shard_id = int(getattr(args, "shard_id", 0) or 0)
        if num_shards > 1:
            stable_answer_path = os.path.join(
                answer_dir, f"{args.dataset_name}.shard{shard_id}_of_{num_shards}.json"
            )
            shard_total = sum(1 for i in selected_indices if (int(i) % num_shards) == shard_id)
            label = f"shard {shard_id}/{num_shards}"
        else:
            stable_answer_path = os.path.join(answer_dir, f"{args.dataset_name}.json")
            shard_total = len(selected_indices)
            label = "progress"

        prog = _Progress(shard_total, label, out_stream) if progress_enabled else None
        done = 0
        ok = 0
        x = 0
        skipped = 0
        if prog:
            prog.update(done, ok, x, skipped)

        for i in selected_indices:
            if num_shards > 1 and (int(i) % num_shards) != shard_id:
                continue
            if processed_paths is not None:
                try:
                    p = env.data[i][3]
                    if isinstance(p, str) and p.strip():
                        norm = p.replace("\\", "/").strip()
                        while "//" in norm:
                            norm = norm.replace("//", "/")
                        norm=args.dataset_root+norm
                        if norm in processed_paths:
                            skipped += 1
                            done += 1
                            if prog:
                                prog.update(done, ok, x, skipped)
                            continue
                except Exception:
                    pass
            try:
                state, value, all_nodes, reward, em, answer_dict = lats_search(args, task, env, i, args.iterations)

                if not (isinstance(state.get("action"), str) and state["action"].lower() in fake_type.keys()):
                    raise ValueError(f"invalid final action: {state.get('action')}")

                predict = state["action"].lower()
                answer_dict['binary_fake_type'] = 'True' if fake_type[predict] == "original" else 'Fake'
                answer_dict['fake_type'] = fake_type[predict]
                if "question" not in answer_dict:
                    answer_dict["question"] = answer_dict.get("image_text", "")
                if "answer" not in answer_dict:
                    answer_dict["answer"] = answer_dict.get("trajectory", "")
                predictions.append(answer_dict)
                ok += 1
            except Exception:
                err_text = traceback.format_exc()
                fallback = {"fake_type": "X", "binary_fake_type": "X", "error": err_text}
                try:
                    image_text, fake_cls, multiple_gt_answers, image_path = env.reset(idx=i)
                    fallback["image_text"] = image_text
                    fallback["question"] = image_text
                    fallback["multiple_gt_answers"] = multiple_gt_answers
                    fallback["image_path"] = image_path
                except Exception:
                    pass
                fallback["answer"] = err_text
                fallback["trajectory"] = err_text
                predictions.append(fallback)
                x += 1
                logging.exception("sample_failed idx=%s", i)

            done += 1
            if prog:
                prog.update(done, ok, x, skipped)

        with open(stable_answer_path, "w", encoding="utf-8") as f:
            f.write(json.dumps(predictions, indent=4, ensure_ascii=False))
        if prog:
            prog.finish(done, ok, x, skipped)
        try:
            from t2agent.models.openai_client import gpt_usage
            usage = gpt_usage(args.backend)
            logging.info("usage_so_far=%s", usage)
        except Exception:
            pass

    try:
        if quiet:
            with contextlib.redirect_stdout(devnull), contextlib.redirect_stderr(devnull):
                _run_body()
        else:
            _run_body()
    finally:
        try:
            devnull.close()
        except Exception:
            pass

        # except  Exception as e:
        #     print("Error：", e)


if __name__ == '__main__':
    args = parse_args()
    if int(getattr(args, "quiet", 1) or 0) == 0:
        print(args)

    def _strip_flag_args(argv, flag):
        cleaned = []
        i = 0
        while i < len(argv):
            a = argv[i]
            if a == flag:
                i += 2
                continue
            if a.startswith(flag + "="):
                i += 1
                continue
            cleaned.append(a)
            i += 1
        return cleaned

    num_shards = int(getattr(args, "num_shards", 1) or 1)
    shard_id = getattr(args, "shard_id", None)
    if num_shards > 1 and shard_id is None:
        base_argv = _strip_flag_args(sys.argv[1:], "--shard_id")
        procs = []
        for sid in range(num_shards):
            cmd = [
                sys.executable,
                os.path.abspath(__file__),
                *base_argv,
                "--shard_id",
                str(sid),
                "--quiet",
                "1",
                "--progress",
                "0",
            ]
            procs.append(subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))

        out_stream = getattr(sys, "__stdout__", sys.stdout)
        prog = _Progress(num_shards, "shards", out_stream) if int(getattr(args, "progress", 1) or 0) != 0 else None
        exit_codes = [None] * len(procs)
        done = 0
        if prog:
            prog.update(done, done, 0, 0)
        while done < len(procs):
            done = 0
            for idx, p in enumerate(procs):
                code = p.poll()
                if code is not None:
                    exit_codes[idx] = code
                    done += 1
            if prog:
                prog.update(done, done, 0, 0)
            if done < len(procs):
                time.sleep(0.5)
        if prog:
            prog.finish(done, done, 0, 0)
        if any(code not in (0, None) for code in exit_codes):
            raise SystemExit(f"Shard processes failed: {exit_codes}")
    else:
        args.num_shards = num_shards
        args.shard_id = int(shard_id or 0)
        run(args)
