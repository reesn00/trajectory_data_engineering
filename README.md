# trajectory_data_engineering

本项目采集 Agent 在浏览器中完成任务的操作轨迹，将原始证据组装成训练样本和评审视图，并通过自动评分、黄金集和人工标注检查质量。Python 包名为 `trajectory_pipeline`。

## 快速开始

使用 Python 3.12 或更高版本。以下 PowerShell 命令在仓库根目录执行。建议使用可编辑安装，便于修改配置和查看批次输出。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e .
python -m trajectory_pipeline.orchestration.cli list-stages
python -m trajectory_pipeline.orchestration.cli validate -c collect_build
python -m trajectory_pipeline.orchestration.cli run --dry-run -c collect_eval_scout
```

安装完成后，以上三条 CLI 命令可离线执行。`list-stages` 按插件列出阶段，`validate` 检查配置和依赖，最后一条命令应输出 `scope` 为 `native_delivery` 的 8 阶段计划。预演不会启动浏览器、调用模型或创建该批次的输出目录。

## 架构与数据流

编排器读取 YAML，按注册表校验每个阶段的参数和输入，生成计划，再顺序调用插件。Agent 决定如何探索页面，执行器控制步数、模型调用次数、超时和终止条件。证据不足时，执行器按规则拦截或记录失败。

```text
任务抽样 → 环境预检 → 浏览器执行 → P1 原始存档
                                  ├─ Hermes → 人工复核 → 原生训练与评估视图 → 证据审计
                                  └─ scripted → 精炼 → 旧样本和视图 → 旧评分与 Scout
```

| 模块 | 职责 |
| --- | --- |
| [orchestration](trajectory_pipeline/orchestration/) | `config.py` 解析配置，`registry.py` 注册阶段，`planner.py` 检查依赖，`runner.py` 调度插件并记录执行状态 |
| [taskgen](trajectory_pipeline/taskgen/) | 从任务库和 persona 画像库抽样，生成可执行计划 |
| [collection.py](trajectory_pipeline/collection.py)、[executor](trajectory_pipeline/executor/) | 组织采集批次，通过浏览器驱动执行动作，保存观察、回执和终止原因 |
| [perception](trajectory_pipeline/perception/)、[rationale](trajectory_pipeline/rationale/) | 提供规则和模型判定、终局验收及动作理由一致性检查 |
| [refine](trajectory_pipeline/refine/)、[assembler](trajectory_pipeline/assembler/)、[synthesis.py](trajectory_pipeline/synthesis.py) | 模型选择正文行，代码从原文重建内容、切分样本并生成视图 |
| [storage](trajectory_pipeline/storage/)、[projection.py](trajectory_pipeline/projection.py) | 读写交付视图和清单，统一样本与视图的字段投影 |
| [evaluation](trajectory_pipeline/evaluation/) | 自动评分、黄金集校准、Scout 抽检及 Label Studio 标注交换 |
| `common`、`llm`、`toolcatalog`、`outcomerules` | 共享文本处理、模型客户端、工具声明与结果判定规则 |

P1 保留原始证据。精炼结果单独存放，可用同一份 P1 和已有精炼结果重建交付物。执行器主动推送的回执属于观察，Agent 主动发起的读取才计入训练动作。

## 配置与运行

`-c` 接受[内置配置](trajectory_pipeline/orchestration/configs/)的文件名（省略扩展名）或 YAML 文件路径。

| 配置 | 用途 |
| --- | --- |
| [collect](trajectory_pipeline/orchestration/configs/collect.yaml) | 采集原始轨迹 |
| [collect_build](trajectory_pipeline/orchestration/configs/collect_build.yaml) | 复核后导出 Hermes 原生训练集、评估记录和批次报告 |
| [collect_eval_scout](trajectory_pipeline/orchestration/configs/collect_eval_scout.yaml) | 原生交付校验、节点证据评估和抽检清单，与 collect_delivery 同阶段 |
| [scripted_delivery](trajectory_pipeline/orchestration/configs/scripted_delivery.yaml) | 仅脚本采集，保留旧格式的评分与 Scout 流程 |

真实采集会访问外部站点并消耗模型额度。以 `collect_build` 为例，先准备以下服务。

- **模型**。在进程环境中设置 `TRAJECTORY_LLM_BASE_URL`、`TRAJECTORY_LLM_MODEL` 和 `TRAJECTORY_LLM_API_KEY`。配置解析器会拒绝疑似凭据，请将密钥保留在环境变量中。
- **Hermes**。Agent 批次使用独立 Hermes 仓库，要求 Git HEAD 为 `b692dd169daf51821ea42d57d12e4f5aa5402f41` 及已核验的官方 Camofox 插件 1.2.2。设置 `TRAJECTORY_HERMES_REPO`、`TRAJECTORY_HERMES_PYTHON`、`TRAJECTORY_HERMES_CAMOFOX_PLUGIN` 和逗号分隔的授权主机列表 `TRAJECTORY_HERMES_TARGET_HOSTS`。也可在 run 参数中用 `hermes_target_hosts` 指定列表。详见 [Hermes 接入方案](trajectory_pipeline/docs/Hermes接入方案.md)。
- **浏览器**。启动 Camofox 服务，默认地址为 `http://localhost:9377`，可通过 `CAMOFOX_BASE_URL` 修改。将 `camofox-browser-mcp` 加入 PATH，或用 `CAMOFOX_MCP_EXE` 指定可执行文件的绝对路径。Python 依赖中的 `mcp` 提供客户端，浏览器服务和适配器需单独准备。

复制示例后，为新批次设置独立的 `run.batch_id`，按需修改抽样阶段的 `n` 和 `seed`。阶段用 `needs` 声明上游，用 `${stages.plan.artifacts.plan}` 这样的引用读取上游产物。字段名和类型严格校验，布尔值使用 `true` 或 `false`。

```powershell
Copy-Item trajectory_pipeline/orchestration/configs/collect_build.yaml my_batch.yaml
# 编辑 my_batch.yaml 后检查计划，确认服务就绪再执行 run
python -m trajectory_pipeline.orchestration.cli validate -c my_batch.yaml
python -m trajectory_pipeline.orchestration.cli run -c my_batch.yaml
```

可编辑安装下，默认批次目录为 `trajectory_pipeline/output/pipeline/<batch_id>/`。排查中断时先看 `orchestration/run.json` 台账，再用 `resume -c my_batch.yaml` 恢复同一批次。新一轮独立采集应更换批次 ID。

只读检查已有 Hermes 批次，替换下方批次目录即可。命令不会启动浏览器或请求模型。退出码 0 仅表示执行验收通过，独立质量结论见 `quality_decision`。[P12 验收口径](trajectory_pipeline/docs/Hermes接入方案.md#19-p12-批次自动验收与失败归因)

```powershell
python -m trajectory_pipeline.orchestration.cli check-batch --root trajectory_pipeline/output/pipeline/parallel_001
```

| 批次内路径 | 内容 |
| --- | --- |
| `<task>__<run>.json` | P1 原始轨迹 |
| `orchestration/hermes/` | 未提交的节点检查点，恢复前按 trajectory_id 核对，禁止自动重放未确认的操作 |
| `native/` | Hermes 的 records、training、preview 和 quality 产物 |
| `orchestration/native_audit.json` | 节点评分、任务断言与抽检清单。离线证据不足时返回 insufficient，独立裁判复核见 [Hermes 接入方案第 14 节](trajectory_pipeline/docs/Hermes接入方案.md) |
| `refined/` | 从 P1 派生的精炼结果 |
| `samples/` | P2 训练样本 |
| `views/` | P3 交付视图 |
| `task_views/` | T 任务视图，每次运行一份 |

## 开发与验证

使用支持 `--group` 的 pip，在上述虚拟环境中安装开发依赖。测试共用临时目录，请串行运行。

```powershell
python -m pip install --group dev
python -m pytest -q trajectory_pipeline/tests/contract/test_orchestration.py
python -m pytest -q
python -m build --no-isolation
```

运行时依赖为 HTTPX、MCP、Pydantic 和 PyYAML。开发组包含 pytest、pytest-asyncio、build 和 Hatchling。发布包只包含运行代码、编排配置、任务和画像库、评分标准及标注模板。研究脚本、测试、黄金集数据和运行输出留在源码工作区。

包内统一使用 `trajectory_pipeline` 包路径，外部系统通过 MCP 或 HTTP 对接。扩展阶段时同步检查[阶段注册表](trajectory_pipeline/orchestration/registry.py)、[插件实现](trajectory_pipeline/orchestration/plugins/)和示例配置。详见[架构总览](trajectory_pipeline/docs/架构总览.md)和[系统变量](trajectory_pipeline/docs/系统变量.md)。
