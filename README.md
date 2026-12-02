# SAETrace 多特征因果追踪

本仓库包含 SAETrace 的模型、推理代码和测试数据，用于在伦理敏感度、文化忠实度、任务关联度和语义稀缺度四类特征上定位关键语言片段。

## 目录结构

```text
SAETrace_open_source/
├── SAETrace_infer.py        # 核心推理与评测代码
├── run_infer.sh             # 一键运行脚本
├── task_config.json         # 7项任务配置
├── requirements.txt         # Python依赖
├── model/                   # 7个任务对应的SAE模型
│   └── <task_id>/
│       ├── cfg.json
│       ├── sae_weights.safetensors
│       └── sparsity.safetensors
└── data/
    ├── corpus/              # 推理输入语料
    └── gold/                # 专家标注片段
```

数据共包含 2234 条语料和 5234 个专家标注片段，构成以下 7 项任务：

- 伦理敏感度：中文、英文；
- 文化忠实度：中文、英文；
- 任务关联度：中文、英文；
- 语义稀缺度：中文。

## 环境安装

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

SAE 模型基于 Llama-2-7B 的中间层表征训练。基础模型本身不在本仓库重复分发，默认从 `meta-llama/Llama-2-7b-hf` 加载；使用者需要自行取得访问权限，也可以通过 `--model_path` 指定本地模型目录。

## 运行

运行全部 7 项任务：

```bash
bash run_infer.sh
```

只运行指定任务：

```bash
bash run_infer.sh --task ethics_zh
```

指定本地基础模型：

```bash
bash run_infer.sh --model_path /path/to/Llama-2-7b-hf
```

结果默认写入 `outputs/result.json` 和 `outputs/results/`。

## Git LFS

SAE 权重文件需要使用 Git LFS 上传：

```bash
git lfs install
git add .
git commit -m "Release SAETrace model, inference code and data"
```
