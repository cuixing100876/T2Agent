# T2Agent

T2Agent runs MMFakeBench-style multimodal misinformation detection.

## 1. Install

Use Python 3.10.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -e .
python -m playwright install chromium
```

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -U pip
pip install -e .
python -m playwright install chromium
```

## 2. Edit `.env`

Keep `.env` as the tracked template:

```env
OPENAI_API_KEY=
OPENAI_API_BASE=https://dashscope.aliyuncs.com/compatible-mode/v1
```

Put your real key in `.env.local`:

```env
OPENAI_API_KEY=your_key
```

## 3. Prepare Data

You need:

- one MMFakeBench dataset directory
- `mmfakebench_image_veracity_llava34/MMFakeBench_val_local.json`
- `mmfakebench_identity_baidu/clear_clear_translate_clear_identity.json`

Example dataset structure:

```text
MMFakeBench_val/
  source/MMFakeBench_val.json
  real/
  fake/
```

## 4. Run

Direct command:

```bash
python run.py \
  --backend qwen3-vl-flash \
  --dataset_root /path/to/MMFakeBench_val \
  --dataset_json MMFakeBench_val.json \
  --task_start_index 0 \
  --task_end_index 1 \
  --answer_path outputs/answers/smoke \
  --log_path outputs/logs/smoke
```

Or use the script:

```bash
MMFAKE_DATASET_ROOT=/path/to/MMFakeBench_val bash scripts/run_mmfake_samples.sh
```

## 5. Output

Results are written to:

- `outputs/answers/`
- `outputs/logs/`

## 6. Evaluate

```bash
python -m t2agent.evaluation.runner \
  --answer_path outputs/answers/smoke_qwen3-vl-flash \
  --dataset_name MMFakeBench_val
```

## Notes

- `run.py` loads `.env` and then `.env.local`.
- If you see `AuthenticationError`, check `OPENAI_API_KEY` in `.env.local`.
- If you see missing-module errors, activate the virtual environment first.

## Acknowledgment

This project references ideas and implementation details from [LanguageAgentTreeSearch](https://github.com/lapisrocks/LanguageAgentTreeSearch). We sincerely thank the authors for open-sourcing their excellent work.

## Citation

If you find this project useful, please cite our paper:

```bibtex
@inproceedings{cui2026t2agent,
  author = {Cui, X. and Zou, Y. and Li, Z. and Li, P. and Xu, X. and Liu, X. and Huang, H.},
  title = {T2Agent: A Tool-augmented Multimodal Misinformation Detection Agent with Monte Carlo Tree Search},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  volume = {40},
  number = {1},
  pages = {175--183},
  year = {2026},
  doi = {10.1609/aaai.v40i1.36977},
  url = {https://doi.org/10.1609/aaai.v40i1.36977}
}
```
