# trajectory_data_engineering

把浏览器任务执行转成可追溯的 Agent 训练和评估数据。管线从任务库抽样，执行搜索、站点访问和播放验证，保存原始证据（P1），再按批次配置生成训练数据、评估记录和抽检报告。Python 包名是 `trajectory_pipeline`。

## 本地启动

项目声明支持 Python 3.11 及以上。以下命令在仓库根目录的 PowerShell 中执行，使用 [uv](https://docs.astral.sh/uv/) 按仓库锁文件安装依赖。

```powershell
uv sync --locked
.\.venv\Scripts\python.exe -m trajectory_pipeline.orchestration.cli list-stages
.\.venv\Scripts\python.exe -m trajectory_pipeline.orchestration.cli validate -c collect_build
.\.venv\Scripts\python.exe -m trajectory_pipeline.orchestration.cli run --dry-run -c collect_delivery
```

安装完成后，后三条命令可离线执行。`list-stages` 列出已注册阶段，`validate` 校验配置与依赖，最后一条应输出 `scope: native_delivery` 的 8 阶段计划。预演不启动浏览器、不调用模型，也不创建批次目录。

## 选择批次配置

`-c` 接受 [内置配置](trajectory_pipeline/orchestration/configs/) 的名称（省略 `.yaml`）或 YAML 文件路径。

| 配置 | 用途 |
| --- | --- |
| [collect](trajectory_pipeline/orchestration/configs/collect.yaml) | Hermes 采集与 P1 存档检查 |
| [collect_build](trajectory_pipeline/orchestration/configs/collect_build.yaml) | 采集、证据复核、原生数据导出和 P1 报告 |
| [collect_delivery](trajectory_pipeline/orchestration/configs/collect_delivery.yaml) | 在上述流程后校验导出文件、评估节点证据并生成抽检清单 |
| [collect_eval_scout](trajectory_pipeline/orchestration/configs/collect_eval_scout.yaml) | 与 `collect_delivery` 使用同一套阶段，内置批次 ID 不同 |
| [scripted_delivery](trajectory_pipeline/orchestration/configs/scripted_delivery.yaml) | 显式脚本模式：脚本采集，生成 P2/P3/T，执行 Rubric 评分与 Scout 抽检 |

跑任务固定使用 agent 模式（Hermes），模板取 `collect_delivery` 或 `collect_eval_scout`；`scripted_delivery` 只在需要显式对比或回退脚本链路时使用，两种模式不能混在同一份配置里。

## 运行真实采集

真实采集会访问外部站点并使用模型额度。运行 Hermes 配置前准备以下依赖。

- **模型服务**。在进程环境中设置 `TRAJECTORY_LLM_BASE_URL`、`TRAJECTORY_LLM_MODEL` 和 `TRAJECTORY_LLM_API_KEY`。将密钥保留在环境变量中。
- **Camofox**。启动浏览器服务，按需通过 `CAMOFOX_BASE_URL` 覆盖默认本地地址。预检还需要 MCP 适配器：将 `camofox-browser-mcp` 加入 PATH，或通过 `CAMOFOX_MCP_EXE` 指定其绝对路径。
- **Hermes**。设置 `TRAJECTORY_HERMES_REPO`、`TRAJECTORY_HERMES_PYTHON`、`TRAJECTORY_HERMES_CAMOFOX_PLUGIN`，并通过逗号分隔的 `TRAJECTORY_HERMES_TARGET_HOSTS` 或采集阶段的 `params.hermes_target_hosts` 声明授权主机。预检会核验 Hermes 提交和 Camofox 插件指纹。见 [Hermes 接入方案](trajectory_pipeline/docs/Hermes接入方案.md)和[系统变量](trajectory_pipeline/docs/系统变量.md)。

复制配置，在副本中设置新的 `run.batch_id`，按需调整抽样阶段的 `n` 和 `seed`，再执行校验和采集。

```powershell
Copy-Item trajectory_pipeline/orchestration/configs/collect_delivery.yaml outputs/my_batch.yaml
```

```powershell
.\.venv\Scripts\python.exe -m trajectory_pipeline.orchestration.cli validate -c outputs/my_batch.yaml
.\.venv\Scripts\python.exe -m trajectory_pipeline.orchestration.cli run -c outputs/my_batch.yaml
```

## 查看产物和恢复批次

在源码工作区运行时，批次默认写入 `trajectory_pipeline/output/pipeline/<batch_id>/`。

| 路径 | 内容 |
| --- | --- |
| `plan.json`、`<task>__<run>.json` | 抽样计划与 P1 原始存档 |
| `orchestration/run.json`、`orchestration/collection.json` | 阶段台账与采集台账 |
| `orchestration/review.json` | 证据复核单。待复核时，阶段状态为 `paused` |
| `events/<task>__<run>.jsonl`、`native/records.jsonl` | 任务事件流与每轮一条的完整回放，OpenAI 消息见 `openai` 字段 |
| `native/nodes.jsonl`、`native/training.jsonl`、`native/supervision.jsonl` | Hermes 节点评估记录、原生训练消息与监督索引 |
| `native/preview.jsonl`、`native/quality.json` | 合格的测试样例与节点导出检查结果 |
| `orchestration/p1_report.json`、`orchestration/native_audit.json` | P1 批次汇总与原生交付审计 |
| `refined/`、`samples/`、`views/`、`task_views/`、`scout/` | 脚本交付的精炼结果、P2/P3/T 与 Scout 产物 |

Hermes 新批次使用[任务级事件流](trajectory_pipeline/docs/任务级事件流与OpenAI全动作轨迹方案.md)。完整回放包含固定编排和独立感知动作。训练只使用筛选后的原生节点。启用 `build_native_views` 后，按任务 ID 对应的轨迹读取 `views/<trajectory_id>_openai.json`。缺少事件清单的旧归档无法重新导出。

先从 `orchestration/run.json` 找最早未通过的阶段。证据复核暂停时，按 P1 填写复核单，再使用同一份配置恢复。验收已有 Hermes 批次时，将下面的 `my_batch` 替换为实际批次目录名。

```powershell
.\.venv\Scripts\python.exe -m trajectory_pipeline.orchestration.cli resume -c outputs/my_batch.yaml
.\.venv\Scripts\python.exe -m trajectory_pipeline.orchestration.cli check-batch --root trajectory_pipeline/output/pipeline/my_batch
```

`check-batch` 只读本地证据。退出码 0 表示 `execution_acceptance` 通过，训练数据质量看单独的 `quality_decision` 字段。

## 开发与测试

在仓库根目录串行运行测试。测试目录与依赖组定义见 [pyproject.toml](pyproject.toml)。

```powershell
.\.venv\Scripts\python.exe -m pytest -q trajectory_pipeline/tests/contract/test_hermes_cutover.py
.\.venv\Scripts\python.exe -m pytest -q
```

模块边界、批次状态和数据来源见[架构总览](trajectory_pipeline/docs/架构总览.md)。抽样、执行、复核、上传 Label Studio 与恢复步骤见[运行手册](trajectory_pipeline/docs/运行手册.md)。评估口径见[在线视频场景 Rubric](trajectory_pipeline/evaluation/scorers/在线视频场景rubric.md)。
