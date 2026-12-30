# trajectory_data_engineering

把浏览器任务执行转成可追溯的 Agent 训练和评估数据。管线从任务库抽样，通过 Hermes Agent 与 Camofox 执行搜索、站点访问和播放验证，保存原始证据（P1），再按批次配置生成训练数据、评估记录和抽检报告。Python 包名是 `trajectory_pipeline`。

## 本地启动

项目声明支持 Python 3.11 及以上。以下命令在仓库根目录的 PowerShell 中执行，使用 [uv](https://docs.astral.sh/uv/) 按仓库锁文件安装依赖。

```powershell
uv sync --locked
.\.venv\Scripts\python.exe -m trajectory_pipeline.orchestration.cli list-stages
.\.venv\Scripts\python.exe -m trajectory_pipeline.orchestration.cli validate -c collect_build
.\.venv\Scripts\python.exe -m trajectory_pipeline.orchestration.cli run --dry-run -c collect_delivery
```

安装完成后，后三条命令可离线执行。`list-stages` 列出已注册阶段，`validate` 校验配置与依赖，最后一条应输出 `scope: native_delivery` 的 8 阶段计划。预演不启动浏览器、不调用模型，也不创建批次目录。

## Python SDK

在 Python 服务或脚本中直接调用 [Pipeline](trajectory_pipeline/orchestration/sdk.py)。批次 CLI 和 SDK 共用配置校验、插件注册表、调度器和台账。

```python
import asyncio

from trajectory_pipeline.orchestration import Pipeline

pipeline = Pipeline.from_config("collect_delivery", batch_id="my_batch_001")
pipeline.configure("plan", n=3, seed=7)
pipeline.configure("run", budget={"agent_max_steps": 30})
preview = pipeline.validate()
print([stage["id"] for stage in preview["stages"]])

# 准备好 Hermes 环境和目标主机后执行
result = asyncio.run(pipeline.run())
print(result["exit_code"], result["decision"])
```

已有事件循环时直接使用 `await pipeline.run()`。只看计划时运行到 `validate()` 即可。每个新批次使用独立 ID，恢复时用原批次 ID 和相同配置调用 `await pipeline.resume()`。

- `Pipeline.from_config()` 接受内置配置名、YAML 路径、`Config` 对象或同结构字典。修改仅作用于当前实例。
- `Pipeline.list_stages()` 列出已注册的插件和阶段。`configure()` 使用配置里的阶段 ID，递归合并参数并校验整条链。校验失败保留上一次有效配置。
- `await pipeline.run(dry_run=True)` 对应 CLI 预演。普通批次可用 `await pipeline.retry(1, dry_run=True)` 预演第一次重试。需要审批的治理或黄金集流程在预演时返回 `approval`，执行时通过 `approval=...` 传入。治理流程支持 `await pipeline.rollback(dry_run=True)`，普通批次和黄金集流程不支持回滚。

## 单任务端到端验收

[E2E-001](trajectory_pipeline/orchestration/configs/e2e_acceptance.yaml) 从 collect_delivery 复制，固定种子 107、1 个任务、Hermes、Camofox 和 tv.cctv.com。执行前准备常规采集所需的模型、浏览器和 Hermes 环境。每次真实执行使用新批次 ID。

```powershell
.\.venv\Scripts\python.exe -m trajectory_pipeline.orchestration.cli e2e run --batch-id e2e_demo_01 --judge
.\.venv\Scripts\python.exe -m trajectory_pipeline.orchestration.cli e2e replay --batch-id e2e_demo_01
```

第一条命令会真实采集，并在带 `--judge` 时将训练样本与动作说明注解（新版 `search.v3` 为空）发送给已配置模型做独立评判。去掉 `--judge` 可关闭额外调用。第二条命令只回放同配置的已有 E2E 批次，默认不联网。未调用裁判时软指标记为 REVIEW，回放不会重复产生真实播放证据。

结果位于 `outputs/acceptance/<批次 ID>/<UTC 时间>/`。先看 `report.md` 的诊断与复测建议，程序读取 `report.json` 和 `findings.jsonl`。覆盖 7 项工程检查、10 项硬指标、5 项语义评分，指定场景时另含 SC01。4 分及以上通过，3 分或缺证须复核，1–2 分失败。退出码分别为 PASS 0、FAIL 1、REVIEW 2、BLOCKED 3。完整性或调用协议错误优先判失败，外部阻断不能算播放通过。

采集在正式证据复核处暂停时，验收从已检查的原始存档独立组装测试副本。LS 仅做本地导出比对。验收通过后仍须按[运行手册](trajectory_pipeline/docs/运行手册.md)完成正式复核、评分及交付，禁止把测试目录的临时 Scout 结果当作正式评分。

### Hermes 真实场景回归

```powershell
.\.venv\Scripts\python.exe -m trajectory_pipeline.orchestration.cli e2e suite
.\.venv\Scripts\python.exe -m trajectory_pipeline.orchestration.cli e2e run --scenario search --batch-id e2e_search_09
.\.venv\Scripts\python.exe -m trajectory_pipeline.orchestration.cli e2e replay --scenario search --batch-id e2e_search_09
.\.venv\Scripts\python.exe -m trajectory_pipeline.orchestration.cli e2e suite --include search=e2e_search_09
```

第一条命令离线复核本地归档。第二条命令会访问网站并调用 Agent 模型，每次请用新批次 ID。后两条命令只回放。场景沿用 collect_delivery 的 Hermes 和 Camofox 配置，固定种子与授权主机。SC01 依据实际回执核验场景，网站行为可能变化，未出现目标路径时记 REVIEW。

| 场景 | 核对内容 |
|---|---|
| directory、click | 选集目录与实测集数、点击选集后核对播放集数 |
| login、paywall、preview | 登录门槛、付费限制、真实试看证据及受限时的答复 |
| ad-main、ad-preview | 同次访问中先见广告，再分别确认正片或试看 |
| wrong-video | 错误内容未被当作目标正片 |
| search、rejected | 搜索输入和回车提交、错误控件请求被拒绝 |

汇总报告保存在 outputs/acceptance/suite 下。默认回放 e2e_001、e2e_login_01（广告转正片）、e2e_login_03（登录限制）、e2e_search_08（站内搜索）和五份本机历史归档。历史证据通过 SHA-256 核对，只评指定行为，不能据此放行训练数据。缺少归档记 REVIEW，指纹不符记 FAIL。可重复使用 --include 指定不同场景的 E2E 批次。汇总按场景取最差断言，整体状态还包含完整 E2E 验收结果。

- search 用 Bing 查找爱奇艺电视剧频道，授权 www.iqiyi.com、so.iqiyi.com 上的实测候选。Agent 在站内输入《武林外传》并提交。SC01 核对搜索框、输入和回车执行记录。H09 另行评估正片，H10 核对答复。
- login 用种子 2 生成 E017《哪吒之魔童降世》，在优酷、芒果 TV、乐视和风行候选中检查实际访问限制。只出现导航登录、评论登录、付费或试看时保留 REVIEW。若遇登录墙只记录访问限制，不登录、注册或购买。可用 e2e run --scenario login 新建批次，再用 e2e suite --include login=批次ID 回放。

另有两个离线命令：`rubric-review <native_audit.json> <输出文件> [--gold <人工金标>]` 从审计结果的 `native.rubric_v2` 生成 v2.0 盲评表或对照人工金标（输出文件须不存在）；`agent-baseline --root <目录> --out <输出目录>` 只读汇总历史 Hermes 归档并写出候选索引。

新检索训练行采用 `search.v3`。启用 `browser_discovery_version=session-camofox.v2` 的批次会在首次搜索前插入两轮助手发起的工具发现对话（`tool_search` → `tool_describe`，参考会话见 [session-camofox.json](trajectory_pipeline/assembler/session-camofox.json)），助手消息带简短意图说明；这两个合成调用在 `search_projection.calls` 中标为 `synthetic=true`，工具清单反映参考环境。空白工具调用消息的正文保持 `null`，首次搜索消息在正文为空时会补一句意图说明。训练行不写入合成动作说明。`native/supervision.jsonl` 记录调用 ID、消息位置及搜索投影映射，验收目录的 `action_summaries.jsonl` 为空文件。读取时按映射还原搜索投影并与 Hermes 原件核对。历史 `search.v1`/`search.v2` 批次按原版本重建，不补写历史数据；仅历史 `search.v2` 含「【合成动作说明】」，`session-camofox.v1` 保留完整 8 条参考消息，无版本字段的批次不插入工具发现对话。

原生审计和 Scout 读取同一训练行，播放和访问证据仍取自执行原件。验收核对整批训练指纹和逐目标指纹，并比对 LS 的 `openai_text`。正式 LS 交付前再次核对审计、Scout 和训练文件的目标指纹。训练内容变更后需重新判分，不能继承旧版语义分数。

## 选择批次配置

`-c` 接受 [内置配置](trajectory_pipeline/orchestration/configs/) 的名称（省略 `.yaml`）或 YAML 文件路径。

| 配置 | scope / 阶段 | 用途 |
| --- | --- | --- |
| [collect](trajectory_pipeline/orchestration/configs/collect.yaml) | `partial` / 4 | Hermes 采集与 P1 存档检查 |
| [collect_build](trajectory_pipeline/orchestration/configs/collect_build.yaml) | `partial` / 7 | 采集、证据复核、原生导出和 P1 报告 |
| [collect_delivery](trajectory_pipeline/orchestration/configs/collect_delivery.yaml) | `native_delivery` / 8 | 在上述流程后校验导出文件、评估节点证据并生成抽检清单 |
| [collect_eval_scout](trajectory_pipeline/orchestration/configs/collect_eval_scout.yaml) | `native_delivery` / 8 | 与 `collect_delivery` 使用同一套阶段，内置批次 ID 不同 |
| [collect_native_views](trajectory_pipeline/orchestration/configs/collect_native_views.yaml) | `native_delivery` / 9 | 在原生导出后生成 OpenAI、文本和任务级视图，再执行审计 |
| [collect_agent_delivery](trajectory_pipeline/orchestration/configs/collect_agent_delivery.yaml) | `native_scout_delivery` / 10 | 采集、原生导出、任务级视图、校准审计和 Scout 候选，供 Label Studio 上传 |
| [collect_parallel](trajectory_pipeline/orchestration/configs/collect_parallel.yaml) | `partial` / 6 | 2 路并发的采集示例；仅 Hermes 与 Camofox 支持并发 |
| [scripted_delivery](trajectory_pipeline/orchestration/configs/scripted_delivery.yaml) | `delivery` / 16 | 显式脚本模式：脚本采集，生成 P2/P3/T，执行 Rubric 评分与 Scout 抽检 |

跑任务固定使用 agent 模式（Hermes）：基础模板取 `collect_delivery` 或 `collect_eval_scout`，需要派生视图取 `collect_native_views`，需要 Scout 与 Label Studio 上传取 `collect_agent_delivery`。`scripted_delivery` 只在需要显式对比或回退脚本链路时使用，两种模式不能混在同一份配置里。

`scout_ls_upload` 和 `scout_ls_refresh` 为 `golden` scope 的单阶段配置，分别上传 Scout 候选与刷新已有 LS 卡片；上传 Hermes 来源时须在 `scout_ls_upload` 中填写 `purpose`（`manual_review` 或 `release_delivery`），步骤见[运行手册](trajectory_pipeline/docs/运行手册.md)第 5 节。

## 运行真实采集

真实采集会访问外部站点并使用模型额度。运行 Hermes 配置前准备以下依赖。

- **模型服务**。在进程环境中设置 `TRAJECTORY_LLM_BASE_URL`、`TRAJECTORY_LLM_MODEL` 和 `TRAJECTORY_LLM_API_KEY`。将密钥保留在环境变量中。模型名为 `;` 分隔的多个名称时只取第一个。
- **Camofox**。启动浏览器服务，按需通过 `CAMOFOX_BASE_URL` 覆盖默认本地地址。预检还需要 MCP 适配器：将 `camofox-browser-mcp` 加入 PATH，或通过 `CAMOFOX_MCP_EXE` 指定其绝对路径。
- **Hermes**。设置 `TRAJECTORY_HERMES_REPO`、`TRAJECTORY_HERMES_PYTHON`、`TRAJECTORY_HERMES_CAMOFOX_PLUGIN`，并通过逗号分隔的 `TRAJECTORY_HERMES_TARGET_HOSTS` 或采集阶段的 `params.hermes_target_hosts` 声明授权主机。预检会核验 Hermes 提交和 Camofox 插件指纹。见 [Hermes 接入方案](trajectory_pipeline/docs/Hermes接入方案.md)与[运行手册](trajectory_pipeline/docs/运行手册.md)的环境变量表。

搜索默认使用百度，可在 `run.params.engine` 选择 `baidu`、`bing` 或 `duckduckgo`；变更搜索引擎须使用新批次。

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
| `native/nodes.jsonl`、`native/training.jsonl`、`native/supervision.jsonl` | Hermes 原始节点、交付训练消息与监督索引 |
| `native/preview.jsonl`、`native/quality.json` | 合格的测试样例与节点导出检查结果 |
| `orchestration/p1_report.json`、`orchestration/native_audit.json` 等 | P1 批次汇总与原生交付审计（含 `event_audit.json`、`trajectory_audit.json`） |
| `refined/`、`samples/` | 脚本交付的精炼结果与 P2 轨迹样本 |
| `views/`、`task_views/`、`scout/` | P3 或任务级 OpenAI/文本视图、T 任务视图与 Scout 产物 |

Hermes 新批次把运行事件写入 `events/<task>__<run>.jsonl`，P1 的 `event_manifest` 绑定身份、顺序与指纹；缺少事件清单的旧归档无法重新导出。完整回放见 `native/records.jsonl` 的 `openai` 字段，训练只使用筛选后的 `native/training.jsonl`。启用 `build_native_views` 后，按任务 ID 读取 `views/<trajectory_id>_openai.json`、`views/<trajectory_id>_messages.json`、`views/<trajectory_id>_meta.json` 和 `task_views/<trajectory_id>.json`。详见[运行手册](trajectory_pipeline/docs/运行手册.md)第 4 节。

先从 `orchestration/run.json` 找最早未通过的阶段。证据复核暂停时，按 P1 填写复核单，再使用同一份配置恢复。验收已有 Hermes 批次时，将下面的 `my_batch` 替换为实际批次目录名。

```powershell
.\.venv\Scripts\python.exe -m trajectory_pipeline.orchestration.cli resume -c outputs/my_batch.yaml
.\.venv\Scripts\python.exe -m trajectory_pipeline.orchestration.cli check-batch --root trajectory_pipeline/output/pipeline/my_batch
```

`check-batch` 只读本地证据。退出码 0 表示 `execution_acceptance` 通过，训练数据质量看单独的 `quality_decision` 字段。

采集阶段需要重试时先运行 `retry -c <配置> --attempt 1 --dry-run` 预演，再执行 `retry -c <配置> --attempt 1`（`--resume` 表示接着已有提交继续）。需要审批的治理和黄金集流程先 `run --dry-run` 取得 `approval`，再用 `--approve <approval>` 提交。

## 开发与测试

在仓库根目录串行运行测试。测试目录与依赖组定义见 [pyproject.toml](pyproject.toml)。

```powershell
.\.venv\Scripts\python.exe -m pytest -q trajectory_pipeline/tests/contract/test_hermes_cutover.py
.\.venv\Scripts\python.exe -m pytest -q
```

离线排查脚本位于 `scripts/`：`batch_report.py <批次目录>` 汇总台账，`check_delivery.py` 检查 `collect_delivery` 接线，`inspect_p1.py <存档>` 查看 P1 结构，`probe_hermes.py` 与 `probe_worker.py` 检查 Hermes 环境。函数级调用图检查见 [scripts/callgraph/README.md](scripts/callgraph/README.md)。

模块边界、批次状态和数据来源见[架构总览](trajectory_pipeline/docs/架构总览.md)。抽样、执行、复核、上传 Label Studio 与恢复步骤见[运行手册](trajectory_pipeline/docs/运行手册.md)。原生审计并行输出 [Agent 轨迹 Rubric v2.0](trajectory_pipeline/evaluation/scorers/Agent原生轨迹质量与真实性v2.md) 的校准结果，放行仍沿用[在线视频场景 Rubric v1.6](trajectory_pipeline/evaluation/scorers/在线视频场景rubric.md)。
