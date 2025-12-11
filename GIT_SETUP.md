# Git 设置说明

## 快速设置

运行以下命令来初始化 git 并添加所有文件：

```bash
./setup_git.sh
```

或者手动执行：

```bash
# 1. 初始化 git 仓库
git init

# 2. 添加所有文件
git add .

# 3. 查看状态
git status

# 4. 创建初始提交
git commit -m "Initial commit: NLP course project with LoRA fine-tuning"
```

## .gitignore 说明

已创建的 `.gitignore` 文件会排除以下内容：

- Python 缓存文件 (`__pycache__/`)
- 虚拟环境 (`myenv/`, `venv/`)
- 模型文件 (`.safetensors`, `.bin`, `.pt` 等，文件太大)
- 输出目录 (`outputs/`)
- 日志文件 (`.log`)
- 数据集缓存文件 (`.arrow`)
- IDE 配置文件

## 提交建议

建议的提交信息：

```bash
git commit -m "Initial commit: NLP course project with LoRA fine-tuning

- Phase 0: Setup and device checking
- Phase 1: Custom dataset creation from profile
- Phase 2: Baseline evaluation (SST-2, WikiText-2, Probing)
- Phase 3: LoRA fine-tuning implementation
- Phase 4: Post-finetuning evaluation
- Phase 5: Visualization and comparison"
```

## 连接到远程仓库（可选）

如果你想推送到 GitHub 或其他远程仓库：

```bash
# 添加远程仓库
git remote add origin <your-repo-url>

# 推送代码
git branch -M main
git push -u origin main
```

