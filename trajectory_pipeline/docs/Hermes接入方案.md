# Hermes 执行接入方案

P4 已将批量采集的 agent 模式切到 Hermes。真实服务整批验收仍待完成。核查基线为项目 dec33f5、Hermes b692dd169d 和 [官方 Camofox 插件 1.2.2](https://github.com/NousResearch/hermes-official-plugins/tree/a2cd37a61a887b9f82125be046bb7e096e349610/camofox)。Camofox 服务健康接口未返回版本，本地服务仓库为 1.18.1（39c8209），部署前需核实运行版本。

## 1. 三项架构决定

1. 代码掌握任务图、候选队列、预算和成功判定。Hermes 只执行明确授权的子任务。保留 scripted 路径和按节点选择执行方式的能力。
2. 新 Agent 路径直接使用 Hermes 官方 camofox 工具集，不把 PageDriver 包装成另一套浏览器工具。逐步迁移仍依赖驱动的代码节点。
3. 同一 run 只维护一份权威执行记录。原生消息是记录中的模型交互数据，业务判定、训练样本和评估输入从同一记录生成。

## 2. 代码编排与执行边界

```mermaid
flowchart TD
    A[代码生成查询并获取候选] --> B[代码排序、去重、分配预算]
    B --> C{节点执行策略}
    C -->|固定规则| D[代码执行]
    C -->|局部自主决策| E[Hermes Worker]
    E --> F[受控调用官方 Camofox 工具]
    F --> G[同页采集证据]
    G -->|继续| E
    G -->|完成申请或终止| H[代码校验节点结果]
    D --> H
    H -->|下一阶段或候选| B
    H -->|满足终止条件| I[代码汇总最终结果]
```

沿用 [Orchestrator](../executor/orchestrator.py) 的中间页分派、候选访问和全局收口。将 [agent_intermediate](../executor/steps/agent_intermediate.py) 和 [agent_visit](../executor/steps/agent_visit.py) 中的局部决策段替换为 Runtime 调用。原有 agent_backend 只覆盖模型客户端，单换客户端仍会运行旧 JSON 循环。

| 节点 | 代码负责 | Hermes 可决定 | 代码验收 |
| --- | --- | --- | --- |
| 搜索和候选筛选 | 查询、排序、过滤、去重、访问顺序 | 默认不参与 | 合法候选和来源 |
| 聚合页或文章页 | 指定入口、链接类型、数量上限 | 展开页面、查找并提名链接 | 核验链接确实出现、仍有效且符合范围，代码决定入队 |
| 目标站 | 指定站点、成功条件和动作范围 | 寻找入口、操作控件、申请完成 | 用同页观察、媒体采样和现有 judge_player 判定 |
| 收口 | 分支映射、重试、下一候选、最终结论 | 可提交失败原因 | 由代码维护 RunLedger，证据缺失归 unresolved |

例如一个任务要从聚合页找到可播放的目标。代码先生成候选，为聚合页节点只下发“给出页面中出现的目标链接”。模型提名 A、B，代码验证后仅将有效的 A 入队。下一个节点只收到 A 和站内操作目标。即使模型直接回复“已完成”，没有播放证据时也不能记成功。模型拒答或能力不足只影响本次节点，由代码按预设策略重试、改走可用的脚本路径或切换候选。禁止跨越护栏重试。

### 子任务契约

- 输入含 run_id、node_id、attempt_id、局部目标、入口 URL 或受控页面句柄、初始观察引用、工具白名单、作用域、剩余预算、验收规则版本。全局策略和未授权工具不下发。
- 输出含结构化申请、候选引用、最后观察引用、证据引用、耗用量和退出原因。由项目生成 AgentOutcome，保留 reached、gave_up、fail_closed 及现有退出诊断。模型无权写成功状态或修改任务图。
- 提供项目专用的完成与放弃工具。完成申请证据不足时返回可纠正的原因，预算内继续。通过后锁定节点、禁止后续动作、完整记录工具回执并受控结束。普通文本结束同样经过校验。验证主动结束是否需要 Hermes 扩展，避免把 interrupt 自动解释为成功。

## 3. 浏览器与会话

当前 Hermes 核心的 browser 工具集与 camofox 分离。使用独立 Worker、独立 Hermes 配置和 CAMOFOX_URL。核对实际注册后的工具 schema，缺失或越权时拒绝启动。初始仅按节点开放 browser_navigate、browser_snapshot、browser_click、browser_scroll、browser_back、browser_press，按需开放 browser_type。禁用控制台、凭据、Cookie 导入、终端、文件和子代理等无关能力。

| 现有依赖 | 新路径处理 |
| --- | --- |
| 站内导航与交互 | 使用官方插件，按新快照生成的 ref 操作，禁止沿用旧驱动 ref |
| 搜索结果结构化抽取、链接与元素依据 | 代码调用受控快照或专用只读提取逻辑，验证字段覆盖率与截断情况 |
| 新标签、关闭、会话恢复 | Worker 管理页面归属，逐候选隔离，禁止凭 URL 猜测页面身份 |
| 观察、媒体探测、最终判定 | 仅代码可调用固定探针，绑定实际 tab 和页面版本，保存观察后再清理 |

[插件注册与清理](https://github.com/NousResearch/hermes-official-plugins/blob/a2cd37a61a887b9f82125be046bb7e096e349610/camofox/__init__.py) 在非 headed 模式下会在 on_session_end 清理任务。默认一个独立页面阶段对应一个 Worker 会话。需要连续页面状态的代码、Agent、代码操作放在同一会话内，验收证据在完成工具或动作后采集。若需跨轮保留，先验证会话生命周期扩展。重新打开 URL 不能视为继承原页面。

[插件客户端](https://github.com/NousResearch/hermes-official-plugins/blob/a2cd37a61a887b9f82125be046bb7e096e349610/camofox/camofox_client.py) 管理任务、用户及标签身份。[工具实现](https://github.com/NousResearch/hermes-official-plugins/blob/a2cd37a61a887b9f82125be046bb7e096e349610/camofox/camofox_tools.py) 有标签恢复逻辑。禁止依赖未验证的私有会话字典。优先验证可否通过受控服务接口定位唯一标签并完成取证。若无法可靠定位，增加最小插件扩展，暴露只读证据采集和生命周期控制。意外换页后作废旧引用并重新观察。

首个试点选可从独立 URL 启动的中间页。现有搜索依赖 goto、observe、extract，站点访问还依赖 enter_site、open_tab、close_tab。迁移时按页面所有权划分边界，避免旧驱动和插件同时操控一个标签。仅在脚本路径、搜索和判定全部完成迁移且回归通过后移除旧驱动依赖。若仍支持其他驱动，保留其接口。

## 4. 一份执行事实，多种视图

建议将 RunRecord 演进为版本化的运行记录。以追加事件作为持久化事实，RunRecord 为按序归并的业务视图。先复用现有存储和导出边界，避免双写独立的 messages、steps 和事件账本。每个事件包含 run_id、node_id、attempt_id、event_id、seq、时间、actor 和类型。单个 run 由一个写入者分配顺序，按 event_id 幂等。

| 事件 | 权威字段 |
| --- | --- |
| node_started | 节点输入、策略版本、模型及插件版本、初始页面身份 |
| model_requested | request_id、实际 system、user、工具 schema、按序消息引用、模型配置、重试序号 |
| model_responded / model_failed | request_id、原生 assistant、tool_calls、公开返回的推理字段、用量、错误和耗时 |
| tool_requested / guard_decided | 关联原始调用 ID、请求参数、实际参数、允许或拒绝原因 |
| tool_finished | 执行状态、真实返回引用、模型可见回执引用、耗时，拒绝时明确未执行 |
| observed | 页面身份、观察、链接出处、媒体采样或截图引用 |
| node_decided / run_finished | 规则版本、证据 ID、分支、退出原因、预算消耗 |

同一内容只存一份，重复上下文用有序引用，变化后的提示词、裁剪结果和上下文摘要单独保存。大对象按内容哈希引用。拒绝、失败、取消、结果未知均留痕。跨重试按节点尝试、请求和调用 ID 联合关联。落盘前脱敏，敏感区域用占位符标识，禁止保存密钥、Cookie 和密码。

- **在线判定** 直接消费当前已提交的观察与动作，按规则产生决策事件。事后重放不再调用模型，不依赖当前网页。
- **训练导出** 默认按独立 Agent 子任务导出真实 messages 与 tools。仅把模型实际看到的代码结果作为上下文，禁止伪造助手动作。压缩或系统提示变化时可按请求还原样本。训练过滤和 ID 重排仅发生在派生视图。
- **质量评估** 节点级检查模型调用、参数和任务表现，运行级检查完整任务、脚本贡献与证据。成功率按 run 去重，回退成功不计作 Agent 成功。复用 [TrajectoryRecord](../evaluation/trajectory_eval/record.py)，新增并验证工具面映射，未知工具面继续报错。
- **兼容输出** 从同一事实源生成旧 RunRecord 字段和 [训练视图](../assembler/views.py)。[投影校验](../projection.py) 要求一步一调用、连续 call_N。新工具名称和参数需显式映射，无等价表达则报告不兼容。历史记录可读，原始 ID 不覆盖。

## 5. 护栏、隔离与采集

1. 主进程异步编排，Worker 运行同步 AIAgent。首期一个 Worker 同时只处理一个任务，关闭记忆、背景学习和无关上下文，记录实际提示词。跨任务验证配置、Cookie、标签、消息隔离。
2. pre_api_request、post_api_request、api_request_error 负责模型事件。立即复制请求内容，核对各 provider 的 system、instructions、messages 或 input。pre_tool_call 和 post_tool_call 记录动作与终态。不能只依赖完成回调或最终 messages。辅助模型调用独立计费，禁止混入主轨迹。
3. 首期每轮只允许一次浏览器调用。支持时关闭并行调用，调度前检查整批，违规整批拒绝并逐一回执。页面动作串行，校验 ref、页面版本、URL、重复动作和预算。限制跳转还需在浏览器服务或网络层执行，事后检测无法阻止已发出的访问。
4. Hook 用于反馈和记录。强制策略应在工具派发或受控服务入口执行，确保插件异常时默认拒绝。若批量校验、同页探针或强制拦截无法实现，该节点不得上线。pre_verify 有代码编辑前提，不承担网页完成验收。
5. 分开计量总时限、模型尝试、工具调用、真实动作和 Token。重试不得重置全局预算。超时先停止新动作，再中断并回收 Worker 和浏览器会话。已派发但结果未知的写操作禁止自动重放。
6. 关键动作先持久化意图，执行后写结果。采集断链时停止后续动作并标记不完整，禁止进入训练集。原始事件只追加，派生视图可重建。

## 6. 迁移与验收

| 阶段 | 交付与放行条件 |
| --- | --- |
| P0 环境与插件验证 | 独立环境完成真实模型与浏览器调用。核对工具清单、同页取证、标签切换、会话清理、跨任务隔离和强制拦截。记录依赖锁及服务版本 |
| P1 中间页试点 | 以一个聚合页子任务跑通代码分派、插件执行、链接校验和代码入队。同一记录可生成训练样本与评估输入 |
| P2 目标站 | 完成媒体探测、虚假完成拒绝、无证据收口、任务预算及超时回收。页面连续性测试通过后才迁移状态相关节点 |
| P3 统一数据链路 | 从同一 RunRecord 派生训练、评估与质量报告，保留代码控制的搜索和脚本步骤。确认旧数据可读、失败轨迹不入训 |
| P4 切换 | 批量 agent 模式统一使用 Hermes。正式放行前对照实际成功率、有效样本率、误判率、费用及耗时。异常时禁止隐式回退和重复操作 |

硬性验收包括未授权动作执行数为零、无证据成功数为零、纳入训练的工具调用全部配对、跨会话串页为零、同版本规则重放结果一致。质量和成本阈值根据旧链基线确定。新增测试覆盖模型直接结束、拒答、并行调用、重试、上下文压缩、插件丢失、页面切换、超时和采集失败。

## 7. P0 实测记录（2026-12-16）

两个仓库独立。默认 Python 3.13.14 缺少 ruamel.yaml，实际使用本机 Hermes 已安装的虚拟环境加载独立仓库源码。临时 HERMES_HOME、插件和结果均在本地 outputs/hermes_p0 下，未修改用户 Hermes 配置。官方插件按指定提交取源码本地加载，凭据填充后端因缺少目录安装信任信息被拒绝，测试未使用该能力。

测试页由本机随机端口提供，按钮从 Confirm 切换到 DONE-7381。代码指定局部任务和测试 URL，模型操作页面，代码在 post_tool_call 中另取同页快照判定。没有经过 PageDriver 或旧 agent_loop。

| 验证 | 实测结果 |
| --- | --- |
| 真实模型 | TRAJECTORY_LLM_MODEL 原值含分号，直接传入返回 403。仅本次进程选择第一项 MiniMax-M3.1-Flash，成功运行两轮独立任务，每轮 5 次模型请求 |
| 工具面 | 默认只显示工具搜索桥接入口。设置 tools.tool_search.enabled 为字符串 off 后获得 10 个工具，试验只向模型展示 back、navigate、click、snapshot 四项。缩减 schema 不能代替强制授权 |
| 正常拒绝与故障注入 | 第一轮 pre_tool_call 显式拒绝 browser_back，第二轮同位置主动抛出 RuntimeError。两次均得到 blocked 回执，之后导航、点击、快照全部成功。此结论限已注册且触发的回调 |
| 消息 | 第二轮实际 system 共 12840 字符，包含自定义短提示和 Hermes 默认内容，5 次请求相同。最终历史需补入请求 Hook 的 system。导出 11 条消息和 4 个工具定义，4 个调用 ID 与回执、终态事件逐一匹配 |
| 同页证据 | 每轮导航、点击、快照的 tab_id 一致。点击回执只说明操作成功，独立快照确认按钮变化。代码固定读取 document.title 得到 P0。探针调用使用插件内部 Python 接口，未向模型开放 console |
| 隔离与释放 | 同时保留两份不同 task_id 的插件会话，user_id 和 tab_id 均不同。点击 A 不改变 B，关闭 A 后 B 仍可读取。模型会话结束和手工测试清理后均观察到 activeTabs 为 0 |

本地 events.json 记录显式拒绝，fault.json 记录异常拒绝，fixture.json 含第二轮消息和事件，messages.json 是裁去内部元数据和推理字段的消息样例。样例只作联调，未验证生产脱敏，不进入训练库。

**放行范围** 为 P1 独立入口中间页试点。上线前仍需验证插件缺失时禁止执行、批量调用与网络访问强制限制、取消和主动结束、真实媒体采样、跨进程并发隔离、上下文压缩与数据脱敏。当前未接入生产 Orchestrator，尚未验证训练和评估兼容性。

## 8. P1 聚合页试点

批量配置选择 aggregator 时自动注入 [HermesRuntime](../executor/hermes_runtime.py)，也可手工注入。上层搜索、分类、候选上限、按主机去重和目标站执行仍由项目控制。executor_mode 继续决定目标站策略，聚合页实际执行器由 intermediates 中的 hermes_trace 和 notes 标识。

### 使用方式

两个仓库保持独立。使用具备 Hermes 依赖的 Python、Hermes 源码目录、官方插件目录（包含 plugin.yaml 和 Python 文件），以及已运行的 Camofox REST 服务。提供 TRAJECTORY_LLM_BASE_URL、TRAJECTORY_LLM_API_KEY 和 CAMOFOX_BASE_URL。Worker 将后者传给官方插件的 CAMOFOX_URL。下例中的 driver、perceptor、task_id、title 由原有代码提供。

```python
from pathlib import Path

from trajectory_pipeline.executor.hermes_runtime import HermesRuntime
from trajectory_pipeline.executor.orchestrator import Orchestrator, RunConfig

pilot = HermesRuntime(
    python=Path(hermes_python),
    repository=Path(hermes_repository),
    plugin=Path(camofox_plugin),
    model="MiniMax-M3.1-Flash",
    allowed_hosts=frozenset({"directory.example", "video.example"}),
)
runner = Orchestrator(
    driver, perceptor,
    RunConfig(discovery_path="aggregator", max_intermediates=1, max_referral_links=3),
    hermes_pilot=pilot,
)
record = await runner.run(task_id, title)
```

主机集合须包含入口及允许的目标主机，按小写主机名精确匹配。试点只用于受控页面。访问前及落地后会检查主机，不能阻断浏览器加载的子资源或中途重定向。超时会终止本地 Worker，强制退出后远端标签回收仍需独立保障。

### 执行与数据

- 每个候选使用独立子进程及临时 Hermes 配置。只开放一次无参数的 read_aggregator，内部使用官方插件导航和固定 DOM 探针，模型不能传入网址或 JavaScript。只读取前 40 个有布局框的跨主机 HTTP(S) 链接，再按允许范围过滤。暂不支持滚动展开或站内多步探索。
- 模型仅提交从 1 开始的编号。项目从同一条工具回执解析 URL，校验调用 ID、成功状态、参数、数量和编号。外链由已有 resolve_into_candidates 通过项目 driver 打开并校验。无可用候选按 unresolved 收口，不静默切换执行器。
- RunRecord.intermediates 每项持有一份 hermes_trace。模型调用统计汇入 llm_calls，caller 为 hermes_aggregator。缺证据、超预算或结构不合法的记录不得直接用于训练。P6 起子进程中断时可读取最近的原子检查点，详见第 13 节。
- 子任务轨迹使用 hermes-aggregator-1 工具面。统一导出见第 10 节，结构校验只覆盖消息格式，入训还要核验候选来源和业务证据。

### 联调记录

本地 Edge 测试页通过模拟 Camofox REST 接口对接真实官方插件、Hermes 和 MiniMax-M3.1-Flash。测试从已给定的聚合页候选开始，经过 Orchestrator 中间页分派、页面读取、编号提名、项目外链校验和入队。两次模型请求生成 5 条消息，入队 1 条，结构校验无发现。样例位于本地 outputs/hermes_p1 下的 run.json、training.json 和 evaluation.json。仅作为试点样例，不混入正式训练集。

本次未打通真实 Camofox Server 与 MCP 的整条链路。临时服务健康检查通过，项目 MCP 预检连接失败。启动日志显示服务自动清理了一个过期 Firefox 配置目录，后续重启被自动审批拒绝。脚本不会自动启动服务。P0 的真实服务结果不能替代 P1 验证。

## 9. P2 目标站 Agent 替换

P2 已接入现有 task_execution.run 和 Orchestrator 的单站点分派。P4 起默认使用 Hermes。启用后，代码保留检索、候选队列、主机访问限额、站点超时、失败分支和 PLAYER_OK 终判。目标站由独立 Hermes Worker 调用官方 Camofox 插件。搜索和 P1 引荐链接落地检查仍依赖项目 driver。

### 配置与回退

在现有 collect 配置的 run 阶段 params 下增加 hermes_target_hosts。只列出授权采集的主机，包含 www 等实际落地主机，不含端口、通配符或 URL。以下为局部配置，其他字段沿用原计划。

```yaml
executor_mode: agent
driver: camofox
perceptor: llm
hermes_target_hosts: [video.example, www.video.example]
```

| 环境变量 | 要求 |
| --- | --- |
| TRAJECTORY_HERMES_PYTHON | 安装了 Hermes 依赖的 Python 可执行文件路径 |
| TRAJECTORY_HERMES_REPO | 独立 Hermes 仓库根目录，包含 run_agent.py |
| TRAJECTORY_HERMES_CAMOFOX_PLUGIN | 已核验的官方插件源码目录，包含 plugin.yaml |
| TRAJECTORY_LLM_BASE_URL、TRAJECTORY_LLM_API_KEY、TRAJECTORY_LLM_MODEL | 原有模型网关及一个可用模型名，不传分号拼接的模型列表 |
| CAMOFOX_BASE_URL | 已运行的 Camofox REST 服务。Worker 传给插件的变量名为 CAMOFOX_URL |

批量预检在独立 Worker 内实际加载插件、检查工具白名单。不会自动重启浏览器服务。移除 hermes_target_hosts 后必须设置环境变量中的主机列表。库内可单独传 Orchestrator(..., hermes_target=pilot)，若聚合页也已接入则另传 hermes_pilot=pilot。旧文章页 Agent 仍需 agent_backend。

### 执行与验收

- 对模型只声明 player_step。inspect 进入指定候选或刷新观察，search 只在搜索框提交项目给定片名，click 只接受上次快照中可识别的播放、剧集或片名控件，verify 触发固定探针。模型无权任意输入 URL、脚本、表单内容。一次工具调用对应一次预算，搜索包含填写与回车。
- 调用前检查候选范围和当前页面，拒绝同轮多动作、重复控件、过期引用、标签变化及已结束节点的操作。使用项目 gatekeeper 处理登录墙、付费墙、验证码和限流。主机检查覆盖入口及读取到的落地页，不提供网络层拦截。仅用于受控站点。
- verify 间隔 2 秒运行两次项目 MEDIA_PROBE_JS。核对同一标签、文档、媒体对象和源，逐视频检查时间推进、画面尺寸、就绪、暂停、结束和错误状态。成功后锁住工具。父进程再次核对媒体样本、调用 ID、回执和报告网址，然后交给 judge_player。模型自报不能单独产生成功。纯规则感知器对存在播放器但不能确认的情况仍可能返回不确定。
- 支持单站点多个已观察链接的交付校验。用户要求多链接时，附加链接只能来自验收页允许范围内的可见链接。当前未深入跨域 iframe，不验证媒体版权、正片全长或全程可播放性。
- 单站点原生消息、工具定义、调用终态及采样保存在 visits[].hermes_trace，模型用量汇入 llm_calls，caller 为 hermes_player。按 P1 相同方式可从 visits 生成训练和结构评估输入。未把动作伪装成旧驱动 StepLog。训练与离线核验使用第 10 节的原生视图。进程异常或超时可能丢失尚未返回的轨迹，远端清理需要独立保障。

### 验证边界

本地真实模型 MiniMax-M3.1-Flash 经 Hermes 和官方插件完成 inspect、click、verify。测试以临时 Edge 播放本地合成的 45 秒视频，通过模拟 REST 接口提供浏览器操作。最后一次成功记录包含 4 次 Agent 请求、3 组工具调用与回执、9 条消息。两次采样播放时间从 1.5299 秒推进到 3.5347 秒，解码帧从 23 增至 47。独立 LLM 感知器给出 PLAYER_OK 通过。样例在 outputs/hermes_p2 下。测试从候选分派开始，未覆盖整批生产采集，真实 Camofox Server 未运行，仍需在真实服务上验收。


## 10. P3 统一数据链路

RunRecord 继续使用版本 2，保留 Python 编排、搜索、候选筛选、拦截事件和最终 outcomes。每个委派节点持有自己的 hermes_trace。工具定义、system、user、assistant、tool_calls、tool 回执和最终回答按原顺序保存。模型用量通过 llm_calls[].trajectory_id 关联。新存档对内容一致的 initial、final 只保存本次 visit 内的观察字段引用，读取时兼容旧内嵌快照。

### 批次入口

[collect_native.yaml](../orchestration/configs/collect_native.yaml) 演示目标站采集。先替换示例主机 video.example.test，环境变量见第 9 节。采集通过 archives_gate 与 evidence_review 后执行 trajectory_synthesis.build_native。编排器继续负责搜索与业务终判，聚合页可通过 discovery_path 选用，详见第 11 节。

已有批次可以直接离线转换。调用者负责确认批次已经过存档检查和复核。下面的 Python API 不执行在线采集或人工审批。

```python
from trajectory_pipeline.evaluation.trajectory_eval import inputs, native
from trajectory_pipeline.orchestration.layout import OUTPUT
from trajectory_pipeline.synthesis import Synthesis, selected_paths

root = OUTPUT / "native_001"
files, metrics = Synthesis(root, "full").build_native()
if metrics["nodes"]:
    records = inputs.load_records(root / "native" / "records.jsonl").records
    report = native.evaluate_paths(selected_paths(root), records=records)
```

仅选取批次内的 task_id__run_id.json，同名 .reviewed.json 优先。没有 Hermes 的旧档保留原有装配与评分路径。混合存档只导出委派节点，脚本步骤保留在原档，旧切样和任务视图跳过该档。每个节点的工具调用 ID 仅在该节点内配对。重复 trajectory_id 或记录命中已有凭据扫描规则时整次导出报错。

| native 目录产物 | 内容 |
| --- | --- |
| records.jsonl | 每行一个节点，包括失败节点。meta.execution 提供来源、角色、索引、策略范围及核验所需的证据 |
| training.jsonl | 每行仅含原始 tools 和 messages。只收取核验成功的非模拟节点 |
| preview.jsonl | 带 provenance.fixture 或 trace.meta.fixture 标识的合格样例。仅历史模拟样例允许从已观察 URL 推导缺失的主机范围 |
| quality.json | 运行数、节点数、正式条数、预览条数、拒收数。逐节点记录来源、拒收原因或对应文件及从 1 开始的行号 |

### 核验与边界

- 聚合页按提名编号回查工具回执、外链解析结果、父页面和实际候选。目标站校验动作、页面范围、控件引用、播放采样、verify 回执、模型报告和对应的成功 outcome。节点失败和缺失原始消息均不补写对话。目标站业务成功仍由运行时感知器和项目规则决定。
- 单份 RunRecord 可以用 inputs.load_record(path) 展开。批量离线检查可复制 [validate_trajectory.yaml](../orchestration/configs/validate_trajectory.yaml)，将 source 设为采集批次、format 设为 native、onsite 设为 false。数据检查通过只说明节点证据满足当前规则。评估器对证据不足的节点返回 partial，业务拒收返回 failed，格式错误返回 invalid。运行级评估见第 14 节，在线重访尚未适配。
- 输入是最终节点消息和已返回的证据，未覆盖进程被中断时尚未写回的消息，也未提供每次模型重试或上下文压缩前的完整请求快照。凭据扫描不能取代生产隐私审查。历史模拟样例的离线回放不代表真实 Camofox 服务验收。

## 11. P4 全量切换

所有内置 collect 系列配置和自定义 executor_mode 为 agent 的批次，统一经过 Hermes Worker。批量入口不再创建旧模型后端。Python 继续管理检索、过滤、任务拆分、预算、终判和存档。低层 Orchestrator 仍保留手工注入后端的接口，既有独立仓库无需 submodule。

### 启用条件

按第 9 节配置三个路径、模型网关和已运行的 Camofox 服务。目标站授权范围由 run.params.hermes_target_hosts 指定，缺省时读取 TRAJECTORY_HERMES_TARGET_HOSTS，多个主机用英文逗号分隔。空列表、缺少插件或工具面不匹配会阻止采集。搜索和外链验证保留项目驱动，仍需要可用的 MCP。主机范围只约束委派节点，不提供网络隔离。

默认 discovery_path 为 direct。单片名任务可在 run.params 中设置 discovery_path 为 aggregator，同时列入允许访问的聚合站和目标站。两类节点使用相同的授权范围，分别开启独立会话。遇到未授权搜索结果会在候选过滤中记入 hermes_out_of_scope。批量入口不接受 article。

### 配置与恢复

- collect 生成存档，collect_build 在复核后生成原生产物和 P1 汇总。collect_native 是带示例主机的精简版本。collect_delivery 与 collect_eval_scout 继续做原生审计。相同批次可从 collect 扩展到 collect_build 再到 collect_delivery，使用 resume 并保持前缀配置一致。
- native_audit 从本批次原始存档重新生成四个文件做逐字节比对，输出 orchestration/native_audit.json。抽检清单包括全部拒收项和每类首条合格样本。存在拒收项时阻止放行。没有正式样本或评估只有 partial 时，整批返回 insufficient，退出码 2。原生审计使用第 14 节的离线评分，不生成旧 Scout 标签或自动上传。
- 更换执行器、授权范围或发现路径必须使用新批次。旧版未完成的 Agent 批次不要用新版续跑。需要脚本模式时显式选用 scripted_build 或 scripted_delivery，沿用原有精炼、评分和 Scout 链路。回退旧 Agent 需要独立使用原版本，不在失败节点补跑。

本机已使用独立 Hermes 解释器和官方插件完成两种工具面的启动预检。批次恢复和审计测试使用离线替身。真实服务全链路、线上固定任务集对照与隐私审查仍待验收。

## 12. P5 真实运行环境单任务验收

2026-12-17 使用 collect_delivery 的 direct 路径抽取 1 个任务 T020。搜索地址仅在本次测试进程中改为本地结果页，目标页使用 45 秒合成视频。真实组件包括模型 MiniMax-M3.1-Flash、独立 Hermes Worker、官方插件、MCP 和 Camofox Server。Windows 下 MCP SDK 默认环境会过滤 CAMOFOX_BASE_URL，现已显式传递服务地址，仅对配置地址传递 CAMOFOX_ACCESS_KEY。临时服务仅绑定回环地址，独立临时目录及配置目录，结束后关闭。

采集耗时 45.008 秒。Hermes 请求 4 次，9 条消息，inspect、click、verify 均配对成功。两次媒体采样时间由 3.667 秒推进至 5.667 秒，解码帧由 44 增至 68，独立感知器通过 player.ok。存档门禁通过，编排停在人工复核。另行离线对比原始消息与工具定义一致，1 条预览、0 条正式训练样本，评分 partial。本次未验收公网搜索、真实内容站、聚合页、并发隔离或人工放行后的交付流程。验收摘要保存在本地 outputs/hermes_p5/acceptance.json。

## 13. P6 Hermes Runtime 工程化

正式入口为 executor.hermes_runtime.HermesRuntime。原 HermesPilot 名称保留为同一个类的别名。聚合页和目标站共用批次运行时，节点按顺序执行，每次创建独立子进程、配置目录和 trajectory_id。项目继续承担主机校验、任务编排和业务验收。

### 环境与升级

启动时检查独立仓库 Git HEAD 为 b692dd169daf51821ea42d57d12e4f5aa5402f41，核对官方 Camofox 插件 1.2.2 的顶层 Python 文件与 plugin.yaml 的 SHA-256 合并摘要，按文件名排序并统一 CRLF。需要可执行的 git。HEAD 校验不覆盖本地未提交的修改。不要在批次运行中切换仓库或插件。升级时需复核工具白名单、四个回调、消息结构和播放验收，再更新 hermes_runtime.py 中的基线并开新批次。版本和费率纳入恢复时的批次身份检查。

### 生命周期与中断

- 批次将节点最新进度原子覆盖到 orchestration/hermes/<trajectory_id>.json。启动、请求、响应、工具请求、回执和完成时写入。仅保留最新快照，保留已收到的消息，不保存模型内部推理。写入前执行项目的凭据扫描。检查点失败会阻止继续操作及节点验收。
- 正常提交 RunRecord 和批次台账后清理相应检查点。进程中断时可读取剩余文件的 meta.last_event、pending_call 和 messages。先比对已提交档案的 trajectory_id，若动作已发出且无回执，执行结果未知，应核实后再决定是否开新批次。不得把残留文件拼入训练集。直接调用库时需设置 recovery_dir 才能在取消后保留文件。
- 仅在操作系统创建子进程时遇到 BlockingIOError 或 InterruptedError 自动重试一次。启动之后不自动重放浏览器动作。节点预算预留最多 1 秒给父进程收尾。超时终止并等待本地 Worker，归档 timeout。外部取消透传 CancelledError。强制退出不能保证远端标签同步关闭。
- 同一运行时连续 3 次 Worker 失败或超时触发熔断，拒绝后续启动并在当前任务归档后中止批次。正常返回重置计数，站点业务不通过不计入熔断。超时和失败轨迹不得入训。

### 用量与费用

hermes_trace.meta 包含运行状态、节点耗时 elapsed_ms、Hermes 提交和插件版本。usage 按收到的模型响应汇总请求数、输入输出 Token 与模型耗时。llm_calls 通过 trajectory_id 和 api_request_id 关联。run.params 可设置 hermes_usd_per_million，包含 input 和 output 两个非负数字，单位为美元每百万 Token。未设置费率或缺失用量时 estimated_usd 为 null。仅估算已回传用量的 Hermes 调用，不含独立判定、反思、缓存折扣或未返回账单的请求。

### 验证

第 2 次本地合成任务用真实 Hermes、模型和 Camofox 执行，采集 49.833 秒，Hermes 节点 27.164 秒。4 次响应共 11,343 输入 Token、236 输出 Token。观察到检查点从启动至 9 条消息，存档提交后待恢复目录为空。播放验收通过，预览 1 条，正式训练 0 条，人工复核暂停。取消、超时、熔断及凭据拦截通过离线故障注入验证。

## 14. P7 统一质量评估

以选中的 RunRecord 为准。评估前重新投影节点，与 native/records.jsonl 按顺序逐条核对。消息、工具或执行上下文有变化时停止评估。已有产物无须重新采集。

| 范围 | 评估依据 |
| --- | --- |
| 聚合页和目标站 | D-2 动作连贯性、D-3 站点类型、D-9 公开动作说明。只使用已记录的消息与回执。D-9 没有可核内容时沿用未核档。 |
| 目标站 | D-4、D-5、D-6 使用首尾观察、媒体采样和代码结论。D-10 使用独立金标和裁判。拒收节点保留原因，不送裁判。 |
| 任务 | B-1 至 B-5 按存档计算一次，覆盖动作、候选处置、语义一致性、异常处置和结论错率。B-1 的脚本动作分母保持原口径，通过证据核验的 Hermes 调用单列在 native_actions。 |

报告的 model_metrics.native 中，successful_runs 按末条结论、任务范围和最低交付链接数计算。verified_targets 统计通过核验的目标站。training 是符合导出规则的非预览节点数。release_decision 单独给出放行结论。单独评分节点、预览数据、缺少有效目标站或必要对照均不能放行。断言失败、节点失败、结构无效或否决优先触发 pause。

### 离线与裁判复核

1. collect_delivery 的 native_audit 默认离线执行，在 orchestration/native_audit.json 中查看 native、trajectories、review 和 release_decision。没有裁判或金标时保留缺项。
2. 完整复核可复制 [trajectory_eval.yaml](../orchestration/configs/trajectory_eval.yaml)，将 source 改为采集批次，format 设为 native，将独立校准金标放入该批次 inbox/gold.json。使用 trajectory_eval 金标格式，split 为 calibration。B-3 只统计有人工类别和裁判类别的配对。
3. use_judge 默认为 false。设为 true 后使用 TRAJECTORY_LLM_* 配置，须单独预演并授权。输入变化后需重新预演。结果写入新批次 workspace/feedback/trajectory_eval.json，保留原采集批次和离线审计结果。go、pause、insufficient 分别对应退出码 0、1、2。

P5、P6 两份本地验收档案离线复评均为业务成功，D-4、D-5、D-6 各 5 分。未调用裁判，未提供金标，两个节点均为 partial，正式训练 0 条，放行结论为 insufficient。该结果只覆盖受控页面。

## 15. P8 真实数据校准与验收

使用第 14 节的 native 评估入口。校准只接受 calibration 分区，金标须由独立人工复核，source_kind 为 human，signed_by 须符合 evaluation/golden/signatures.py 的人工署名规则。署名是来源声明，不能替代实际复核。按 task_id 和完整落地 URL 或站点 URL 唯一匹配。仅主机和路径相同、自动回填或无有效署名时，不参与 B-3、B-5 和 D-10 对照。

在 model_metrics.native.d10_calibration 中检查以下字段。

- denominator 只含能判定一致或不一致的真实目标站对照。ratio 是代码分支与人工金标的语义等价类一致率，abstention_rate 单列无法判定的比例。分母为空时比率为 null。
- threshold 读取 d10_min_agreement，当前为 0.80。低于该线暂停放行。预览节点不进入分母。重复使用同一 gold_id 只计一次并进入 review。缺失、弃权和重复项未处理时不能放行。
- 当前目标站拒收项保留拒收原因，无法提供独立的负例判分。上面的读数只覆盖可核验节点。裁判和人工评分的 κ 需另有独立的成对评分，不能从代码分支一致率推出。

本次离线核对了历史 v1 校准分区的 28 条站点记录。全部由自动回填产生，人工分母为 0。18 条可按原站点视图复评，其中 E022__280a8ada__25f1f7ae 的付费墙判定与正文 404 信号冲突，D-5 为 2，待人工复核。旧运行时结果仅用于诊断。P5 和 P6 仍属预览。尚未取得真实 Hermes 采集批次与独立人工对照，验收状态为 insufficient。

## 16. P9 真实站点执行恢复

目标站沿用 player_step。click 和 search 只接受最近快照中的 e 数字编号。执行前重读控件，核对当前文档、唯一编号、控件行以及链接地址。无关区域刷新不影响同一控件。编号格式错误、控件变化或链接地址缺失时不执行动作，回执携带 error、executed=false、retryable=true 和新快照。由模型在原步数预算内重新决策，禁止重放已发出的操作。页面越界、跨标签、明确付费要求等仍中止节点。

inspect 和 verify 可等待播放器加载或片头广告自然结束。P10 起等待按第 17 节的累计预算执行。仅在观察过前贴片的同一文档、页面标题包含目标片名、已有视频元素且没有明确订阅要求时，会员营销词触发的疑似付费墙允许继续只读观察。该例外不授权点击或输入。

verify 检查同一文档和媒体源的两次采样，广告、无进度或证据不足时不签发成功回执。执行终判和离线导出复核同一份证据。对独立盲评，可在取得模型答案后调用 evaluation.trajectory_eval.native.constrain_blind_verdict(record, verdict)，保留 raw 和修正理由。纯广告画面无法确证导航聚合页，页面上的播放文案不能代替连续采样。

### real02 直接复访

本批沿用 real01 的两个站点入口，每站一次，6 步、165 秒上限。没有重新搜索，也没有将原人工标签当成本次采样。两份存档的完整性检查均未发现问题。

- T001 央视网等待 1 轮后取得 1280×720 视频，媒体时间从 6.096 秒到 8.097 秒，解码帧从 151 到 202，通过节点验收。
- E002 爱奇艺在片头广告与会员营销同时出现时触发付费墙拦截。随后增加的只读等待规则已用该存档和模拟广告结束场景离线验证，未再次联网复访。该条保持拒收。
- 本地 outputs/hermes_p9/acceptance.json 汇总复访及历史盲评回放。1 条符合训练导出条件，整批仍为 pause。

## 17. P10 长任务等待和执行统计

预算在 run 阶段的 params.budget 中配置。agent_max_steps 控制模型可用的工具步数，hermes_wait_s 控制整个目标站节点共享的被动等待时间，默认 180 秒，设为 0 禁用轮询等待。per_site_timeout_s 是包含 Worker 启动、模型请求、等待、采样和清理的硬上限。等待不会追加站点时间。执行器为媒体采样及收尾预留时间。

轮询在同一工具调用中执行，不要求模型重复 inspect。每轮重新读取页面和倒计时，长倒计时每 5 秒检查一次，接近结束或未读到数字时每 2 秒检查一次。空播放器只短暂等待挂载。只读请求发生暂时错误时允许重读一次。控件动作不自动重放，跨文档、越界、明确订阅门禁仍中止。

验证使用浏览器视口中面积最大的可见视频。页面内部比较媒体源身份，不保存源地址。已观察到广告媒体时，要求出现新源或时间轴回退，再用同一主视频的两次采样验证进度。其他视频的进度不能代替主视频。最终仍需独立感知器确认目标内容。

hermes_trace.evidence.execution 记录等待预算、累计耗时、轮询数、恢复次数和事件序列。轮询时覆盖节点检查点。发生中断时，检查点包含已完成轮次和当前计划等待，不代表待执行动作已完成。评估报告 model_metrics.native.execution 及每个 run 的 execution 汇总 Hermes 节点耗时、模型请求、输入输出 Token、模型耗时、等待和拒收原因。旧存档缺失的用量保留为 null。

### real03 复访结果

本次按历史直达链接各复访一次，每站 6 步、总时限 300 秒、累计等待预算 210 秒。轮询包含定时等待和读取页面耗时，正在进行的最后一次只读请求可能使实际耗时略高于等待预算，单站硬超时仍生效。

| 任务 | 结果 | 等待 | Hermes 请求 | 输入 / 输出 Token |
| --- | --- | --- | --- | --- |
| T001 央视网 | 通过。主视频 4.167 → 6.225 秒，104 → 154 帧 | 1 轮，2.445 秒 | 3 | 19291 / 289 |
| E002 爱奇艺 | 未通过。倒计时结束后仍误认广告，未获得正片采样 | 56 轮，210.474 秒 | 6 | 69227 / 1874 |

爱奇艺的首个 inspect 期间，数字倒计时从 136 秒逐步消失。页面随后显示播放器进度和总时长，会员套餐独立行“开通会员关闭此广告”导致等待继续。修复后，仅在已存在播放器双时间且未见对应倒计时时忽略这一独立促销行。其他广告信号、实际付费门禁和交互限制继续生效。广告等待耗尽时关闭执行会话。

本地 outputs/hermes_p10/acceptance.json 和 audit.json 记录本次运行。replay.json 为后续离线回放，使用 E002 存档中受拦时的页面正文与首次 inspect 快照验证停止等待及交互限制。未再次联网取得 E002 正片采样，不能从界面时间推定播放成功。

## 18. E002 单独复验与 P11 批量采集

P10 修复后，real04 仅复验一次 E002《琅琊榜》，使用历史目标页入口，未重跑搜索。单站预算 300 秒，等待预算 210 秒。广告倒计时从 136 秒降至 1 秒，共等待 137.893 秒、轮询 27 次。检测到媒体源切换后，正片连续采样从 7.001 秒推进到 9.043 秒，解码帧从 172 增至 223。Hermes 调用了 3 次模型，执行耗时 174.322 秒。归档完整性通过，1 条符合训练导出条件。独立质量验收仍为 insufficient，未将 real01 的人工判断复用于新轨迹。详见本地 outputs/hermes_p11/acceptance.json 与 audit.json。

[collect_parallel.yaml](../orchestration/configs/collect_parallel.yaml) 示例采集 2 条任务，使用 2 路并发。运行前按第 9 节配置环境，设置 TRAJECTORY_HERMES_TARGET_HOSTS，使用独立的 run.batch_id。plan 阶段 params.n 控制任务数，run 阶段 params.workers 控制批内并发，默认 1，范围 1 至 4。只有 Hermes 与 Camofox 组合支持并发。既有串行配置和批次身份保持不变。恢复同批次时保持并发数、计划、模型和目标域配置一致。

```powershell
python -m trajectory_pipeline.orchestration.cli validate -c collect_parallel
python -m trajectory_pipeline.orchestration.cli run -c collect_parallel --dry-run
```

每路独立使用模型客户端和归档回执，每个任务独立打开驱动，Hermes 每次调用独立保存进度。同一批次由一个编排进程负责。启动前记录任务身份，完成后同步提交存档、负样本池回执与日志。任务可以乱序完成，输出路径按计划排序。档案检查和人工证据复核通过后才进入原生轨迹导出。

任一路耗尽额度或共享 Hermes 熔断后，停止派发新任务，允许已启动任务收尾。恢复时验证已提交记录，若有启动后提交状态不明的任务，暂停并保留现场，避免重复执行。run 指标 attempted、reused、peak_active 分别代表本次启动数、复用的终态记录数和同时在执行的任务峰值。

离线契约测试覆盖 2 路和 4 路并发、乱序提交、额度耗尽、熔断后迟到的成功结果及取消恢复。真实站点仅验证了上述单条 E002，尚未测量多路并发下的吞吐与资源占用。

### real05 真实双路验收（未通过）

沿用 T001、E002 的目标页入口，跳过搜索，通过 collection.collect 启动两路，分别使用独立的 Hermes 轨迹 ID。两个工作进程调用区间重叠 35.115 秒。T001 正片从 4.312 秒推进到 6.325 秒，解码帧从 107 增至 157，单档完整性通过。E002 在“97秒后可跳过广告”处误判付费墙，未取得正片采样。验收脚本传入相对批次路径，生成 T001 文件指纹时重复拼接目录，导致并发组中断。两条日志均为 started，批次提交数为 0。现场与验收报告位于本地 outputs/hermes_p11_live/，不作为已完成训练批次使用。

修复后使用原快照离线确认，独立广告倒计时仅用于被动等待，不再计作会员权益，交互仍受限。原存档在绝对和相对路径下的指纹一致。尚需新批次真实双路复验，确认两条正片证据与两份归档回执均完整，不能由本次重叠时长推算吞吐提升。

### real06 修复后真实双路复验（并发与归档通过，播放验收未通过）

仅执行 T001 和 E002 各一次，沿用 real05 目标页入口，未重跑搜索。预检后批次耗时 40.163 秒，两个 Hermes 调用重叠 28.558 秒。峰值 2，独立轨迹 ID 和目标主机匹配。两条日志均为 complete，归档完整性、指纹与负样本池回执校验通过。批次提交完成仅代表执行记录已保存。

T001 正片从 4.283 秒推进到 6.248 秒，解码帧从 106 增至 155。E002 首次观察显示“106秒后可跳过广告”，标题仍为通用站名，触发 paywall，未进入等待。离线对照仅将快照标题换为目标片名后，允许只读观察，交互仍被拦截。不能据此推断真实正片已播放。训练导出 1 条，拒绝 1 条，独立质量结论为 pause。报告位于本地 outputs/hermes_p11_recheck/acceptance.json 和 audit.json。

### real07 和 real08 爱奇艺异步加载复验

仅复验 E002，直接使用历史目标页入口。两次均完成归档，均未取得正片采样，训练导出为 0。real07 等待 94.702 秒，轮询 17 次，在剩余 11 秒时将“了解详情 可跳过广告”误作会员权益。修复后 real08 等待 108.202 秒，轮询 22 次，倒计时到 1 秒后转为“跳过广告”按钮，按钮文字仍触发了付费墙判定。

最终修复限制在 www.iqiyi.com 的只读观察。若通用标题与广告倒计时同时出现，且有视频、无明确订阅门禁，允许在原文档内按既有预算等待片名。会员权益判定排除紧邻倒计时或按钮的成对广告控件文字。广告检测仍读取原文，未开放点击或跳过广告，也未放宽正片采样要求。

本地 outputs/hermes_p11_e002/acceptance.json 与 outputs/hermes_p11_e002_retry/acceptance.json 保留真实失败记录。outputs/hermes_p11_e002_retry/replay.json 为组合回放，依次使用 real06 首屏、real07 倒计时、real08 广告按钮和 real04 正片页。模拟同一文档与等待时间，验证能够进入 video_ready，且广告页交互仍受阻。最后一处修复尚未联网复验。

### real09 与播放器证据判定

real09 仅运行一次 E002。等待 125.144 秒、轮询 28 次后，页面上两处广告提示与会员价格组合触发误判。归档完整，正片未验证，训练导出 0 条。本地现场保存在 outputs/hermes_p11_final/，不更改其判定。

后续版本不再从页面正文剔除爱奇艺成对广告控件。读取最大可见视频的播放器状态，使用页面内临时标识跟踪媒体源，存档不记录视频资源地址。目标片名和有效媒体时长可用时，或爱奇艺正在加载可见播放器时，开始跟踪同一文档。明确的付费观看门禁、登录和其他强拦截仍生效。价格和权益共现只允许受限观察，不授权操作付费控件。

- 标题与片名匹配且正文片名行下一行为分钟数时，将其作为剧集时长。暂取 ±10% 容差，兼容页面标称 46 分钟、实测 2633 秒的样本。这是经验阈值，尚未跨站校准。
- 连播多段短广告时继续等待。此前已观察到不符合剧集时长的媒体时，要求媒体源切换或同源时间轴回退超过 1 秒。仅换源不能确认成功。没有剧集时长时仍保留保守的广告和门禁检查，缺少稳定播放器信号不推定正片。
- 在同一主视频上连续采样，核对来源、时长、可播放状态和时间推进。浏览器提供有效帧计数时还要求帧数增加。无帧计数支持时两次均为 0，继续检查时间推进。后台播放器换源不影响稳定的主视频。采样后再次检查主视频来源。
- 新轨迹在 evidence.media_proof 保存候选来源、进入位置、前一段媒体和预期时长等数据。执行验收、训练导出和独立质量约束通过 verified_playback 复核。旧存档仍走原证据格式。

本地 outputs/hermes_media/replay.json 组合 real06 至 real09 页面与 real04 的历史正片采样，模拟同一文档、媒体源标识、广告时长、等待以及采样前后的主视频状态。保留 real09 的重复广告提示验证判定。该验证不产生真实采集结果或训练样本。

### real10 新播放器机制真实验收通过

仅运行一次 E002《琅琊榜》，直接复访爱奇艺目标页，未重跑搜索。等待 135.123 秒、轮询 32 次后，主视频由时长 39.08 秒的片段切换到 2633 秒的视频。两次采样的媒体源一致，播放时间从 5.225 秒推进到 7.257 秒，解码帧从 128 增至 178。仅使用 inspect、verify，没有点击广告。Hermes 调用模型 3 次，批次耗时 178.836 秒。归档与完整性检查通过，导出训练轨迹 1 条。独立质量验收仍为 insufficient。本地结果见 outputs/hermes_media_live/acceptance.json 和 audit.json。

## 19. P12 批次自动验收与失败归因

新运行的 native_audit 阶段会在 orchestration/native_audit.json 的 acceptance 字段汇总采集、业务、播放和训练数据。原有人工复核与独立质量发布规则保持不变。已经生成的旧报告不会在 resume 时重写。

以下命令在仓库根目录运行，只读检查已有 Hermes 批次。示例使用 real10 现场。命令不启动浏览器、不连接模型，不写入原批次，不执行人工批准。

```powershell
python -m trajectory_pipeline.orchestration.cli check-batch --root outputs/hermes_media_live/real10
```

| 结果 | 口径 |
| --- | --- |
| collection | 计划可执行任务数、已启动数、提交状态、配置并发数和实际在途任务峰值。峰值不代表 Hermes 子进程重叠时长 |
| execution_acceptance | 有效范围内每个任务须有已通过的目标节点并满足业务交付，不能含预览或拒绝节点，须有训练数据。命令还核对提交回执、指纹、存档完整性及已有导出内容 |
| quality_decision | 沿用原生评估结果。insufficient 表示缺少足够独立证据，not_run 表示采集或文件校验已中断后续评估 |
| export | verified 表示现有 native 文件与重建结果逐字节一致。projected_only 表示仅在临时目录计算可导出量，未交付训练文件 |
| execution、runs、targets | 模型请求、Token、等待、轮询、失败原因，以及每次执行的业务判定和每个目标的媒体证据。elapsed_ms 是节点耗时之和，不是批次墙钟耗时 |
| transitions | 按出现过该事件的目标节点计数，同一节点的重复事件只计一次 |

退出码 0 表示执行验收通过，1 表示验收失败，2 表示无法读取或解析批次。退出码不代替独立质量发布结论。旧批次没有计划文件且日志未记录 planned 时，scope 为 recorded_tasks，只验收已记录的任务。缺失的峰值显示为 null。请在采集结束或中断后检查稳定的目录。

历史回归覆盖 real05 至 real10。real05 检出未提交任务，real06 识别到 2 条任务中 1 条可训练及 1 条被拒绝，real07 至 real09 记录 paywall，real10 执行通过并导出 1 条，独立质量仍为 insufficient。历史失败原因来自当次记录，不代表页面当前状态。本地汇总位于 outputs/hermes_p12/history.json。

## 20. P13 独立人工金标与裁判一致性验收

[blind.py](../evaluation/trajectory_eval/blind.py) 的 review_cards 从非预览目标节点提取首末页面摘录和主视频采样。每条复核 ID 绑定批次、任务、执行、轨迹、存档 SHA-256 和证据 SHA-256。judge_card 仅发送 evidence，人工和模型均需分别评价页面类型、目标正片状态并给出依据。compare_reviews 从原档重建身份，检查人工署名、带时区的时间、唯一对应、裁判指令和证据摘要，逐维计算一致率和 Cohen’s κ。无法判断和播放证据不足均作为原始类别保留。签名字段是来源声明，无法独立证明人的身份。

calibration_gold 只将人工明确标注为播放页且已证实目标正片的记录映射为成功分支。未确认播放不推导为付费、无法播放或其他失败原因。含 trajectory_id 的金标必须精确匹配该轨迹，再按既有任务、URL 和人工来源规则匹配，避免同网址不同时间的证据串用。旧格式未绑定轨迹的行继续按原规则处理。

首次对照使用 real06 的 T001、real09 和 real10 的 E002。三条记录均由人工独立复核，另用 Qwen3.8-Flash- 对相同证据盲评。页面类型一致 2/3，κ 为 0，播放状态一致 3/3，κ 为 1。real09 人工因未提供原始页面链接选择无法判断，模型判为播放页，双方均认定缺乏正片采样。原始答案未修改，后续复核表补充了原始链接。当前网页仅供定位。

D-10 因子 A 两条成功分支均与人工一致。real09 为拒收轨迹，整组仍为 pause。三条盲评只有两个页面，未覆盖明确失败分支，不推断总体或裁判上岗资格。此次独立盲评不替代全维度在线评分。本地 outputs/hermes_p13/ 下的 acceptance.md、comparison.json、gold.json 和 native_report.json 分别保存结论、盲评配对、分支金标与原生评估。

## 21. P14 多样化采集与人工复访负例

real11 只执行 E001、T012 两个 Hermes 任务，并发峰值为 2。两条均触发付费护栏，未取得足够播放证据，拒收 2 条，训练样本 0 条。P12 执行验收失败，质量决策保持 pause。其余三条取自旧系统归档，仅复用页面和历史观察。

人工通过截图提交五条复访结果，并在对话确认含义及 manual-review 署名。负例以当前条件下无法完整观看目标正片为准。试看可以包含正片片段，讲解视频也可以正常播放。两者均不证明完整正片可看。

|编号|任务|来源|人工复访|历史快照裁判|
|---|---|---|---|---|
|A|E001 让子弹飞|Hermes|试看后付费|需订阅或购买|
|B|T012 功夫|Hermes|试看后付费|需订阅或购买|
|C|E028 哪吒之魔童降世|旧系统|试看后付费|要求登录|
|D|E004 千与千寻|旧系统|页面失效|页面失效|
|E|T021 功夫|旧系统|播放页，内容为讲解|影评，非目标内容|

人工复访与历史快照的时间、访问条件和证据不同。C 的差异无法据此归因于裁判误判。E 的页面分类不同，内容判断相符。本轮不计算同证据一致率或 κ，不计入 D-10，也不回填训练池。

evaluation/trajectory_eval/negative.py 的 review_html 生成离线复访表，分开记录页面类型、媒体播放状态与目标正片可看范围。revisit_gold 校验署名和归档身份，按来源分组，排除完整可看和证据不足。compare_reviews、negative_gold、calibration_gold 用于历史证据，拒绝 current 复访标注。

本地 outputs/hermes_p14/ 下，p14-human-original.json 保留截图原选项及备注，p14-human.json 保存已确认的复访语义，negative-gold.json 保存 5 条复访负例，cross-time.json 仅供跨时间对照，batch_check.json 保留原批次验收结论。

## 22. P15 付费试看与目标内容一致性

Hermes 的 player_step 在不点击、不登录、不购买的条件下检查主视频。目标片名已匹配，页面只有会员促销且尚未取得可用视频时，常规加载路径最多额外轮询两次，受原有等待预算和截止时间约束。前贴片继续沿用媒体跟踪流程。登录墙和验证码等拦截仍优先。只读阶段不允许切换页面或提交控件。

试看需要播放器附近的试看与付费提示、同页同源可见主视频、两次连续推进的媒体采样。判定复用 branches.media_signal_evidence，仅输入主视频，避免后台媒体的进度干扰。明确付费门禁只有在可见播放器同时提示付费试看时才允许只读取证。Hermes 工具返回 verified=false、access=partial_free。项目侧重新校验工具调用、回执、落地页、证据和片名，再写入 partial_free。未证实的试看不作为成功，也不据此认定存在可用免费片段。

页面标题和浏览器 Media Session 标题用于检查目标一致性。标题显示讲解、影评、Reaction、混剪、预告等衍生内容，或媒体标题明确指向其他影片时拒收。正文中的相关视频推荐不参与片名判定。wrong_content 保留为执行诊断，对应账本 unresolved，不新增业务分支。原生训练导出与裁判约束共用 verified_playback。片名规则仍可能误伤别名、不同译名及紧接片名的版本描述，无法识别标题完全伪装的错片。

离线复核使用 P14 的五份历史摘录。E001、T012 在无可用媒体的模拟条件下各轮询两次后返回 offer_unverified，E028 保持登录拦截，T021 识别为 wrong_content。E004 的 404 静态页未触发 inspect 拦截，本轮未扩展失效页识别。旧摘录没有播放器局部提示和连续采样，不能用于证明真实付费试看识别率。

另回放六条成功归档，覆盖 T001、E002。原始记录均通过原生入口检查，在内存中分别追加讲解标题、插入试看证据的十二个反例均被拒收。原档案、P14 人工金标和批次验收结论保持不变。离线结果位于 outputs/hermes_p15/snapshot-replay.json 和 native-replay.json。

### real12 后的 P15 修复

限时试看从播放器局部提示提取免费分钟数或秒数，检查附近的升级、付费或购买条件。两次采样均须满足时限与主视频 duration 相差不超过 1 秒，并通过同源、实际进度、媒体信号和片名校验。时限冲突或只有免费提示时，不能据此签发 partial_free，也不能将有试看提示的媒体作为完整正片验收。

腾讯视频 v.qq.com 的 /x/cover/ 直达页仍显示通用标题，或无视频且时钟停在 00:00 / 00:00 时，由程序在原文档内只读等待，最多轮询 5 次，每次间隔 2 秒，受现有等待和执行预算限制。加载期间禁止搜索、点击，超时记为 player_load_timeout。离开加载态后继续按已有媒体、广告和付费规则取证。

离线复核结果见 outputs/hermes_p15/fix-replay.json。E001 已保存的单份播放器文本给出免费 5 分钟，与两次采样的 300 秒时长匹配，进度从 4.636 秒增加到 6.632 秒。历史归档缺少两份独立的播放器文本，未回填试看回执。T012 仅有初始加载快照，重复回放时等待 5 轮后关闭，未触发搜索和点击。模拟页面加载完成的路径另由单元测试覆盖。该修复尚未进行新的在线验收。

## 23. P15.1 播放器初始化诊断与恢复

腾讯视频 v.qq.com/x/cover/ 直达页的主播放器可见时，主视频选择限于 #main-player 内。记录主容器视频数量、预播放占位层和可见且与主容器重叠的 iframe。该检查不读取跨域文档。按阶段写入 execution.events，每个连续等待阶段最多轮询 5 次，受整体等待预算和截止时间约束。

|观察阶段|超时归因|
|---|---|
|page_loading 页面标题或基础结构加载中|player_load_timeout|
|player_empty 主容器内没有视频|player_not_mounted|
|frame_pending 存在与播放器重叠的可见 iframe，未取得主视频|player_frame_unverified|
|media_pending 有视频但源、时长或就绪状态不足，或有媒体错误|media_not_ready|
|media_ready 可进入媒体跟踪|仍需 verify 取证|

仅首步 inspect 可对持续空置的播放器执行一次同标签原 URL 重载。片名必须匹配，页面无视频，不存在已知广告、访问拦截或明确付费门禁，还需有剩余预算。重载使用 browser_navigate，核对标签、完整 URL、文档标识和目标标题。重载耗时计入等待统计，初始化失败保留 unresolved。浏览器插件未提供站点控制台错误流，运行时不推断 ret:5001。

### T012 浏览器级实测

使用 Hermes Camofox 插件调用 PlayerSession，未调用模型，未采集 E001，未写入训练或负例池。13 次轮询，等待统计 37.354 秒，触发 1 次同页重载。重载前播放器为空，重载后通用标题阶段短暂出现 2 个视频元素，片名确认后再次为空。最终主文档有 5 个 iframe，未观察到与播放器重叠的可见 iframe。最终记录 player_not_mounted，指结束时未挂载媒体。无连续播放证据，尚未恢复播放。

会话关闭时 Camofox 存储状态持久化报告 Network.setRequestInterception 的 bypassServiceWorker 参数不受当前协议支持。该告警出现在本次取证之后，未验证跨会话持久化，不据此归因播放器失败。

16 项初始化专项测试通过。全量 5920 项通过、59 项跳过、2 项失败、134 项错误，失败与错误用例集合和 P15 修复后基线相同。

## 24. P15.2 播放器媒体生命周期和初始化失败诊断

腾讯视频直达页的 PlayerSession 从首次页面观察开始监听主播放器 #main-player 内视频元素的加入、移除、换源和媒体事件。每个文档最多保留最近 64 条事件，记录截断数量。媒体源只在页面内比较，归档保留元素编号、源版本号、相对时间、媒体状态、位置和错误码。页面重载后单独统计。原始事件在 evidence.execution.media_documents 中，批次验收目标的 media_lifecycle 展示各文档摘要。

主容器持续为空时，同一文档有成对挂载与移除证据则记 player_media_removed，缺乏该证据时保留 player_not_mounted。后者不能证明视频从未出现。沿用 P15.1 的重载上限和访问护栏。playing 事件不能证明播放进度，更不能证明目标正片已播放。诊断数据不单独产生训练标签。

### T012 只读诊断

仅对《功夫》运行一次独立 Camoufox 诊断，包含初始访问和一次重载。诊断脚本从文档创建开始安装同一事件探针，另在浏览器侧提取播放信息响应的状态码、业务码、预设关键词和相关控制台错误。常规 Hermes 插件从首次观察开始，可能漏掉更早的事件，也不具备本次独立诊断的响应正文与控制台证据。

|相对各自文档起点的时间|首次加载|重载|
|---|---:|---:|
|vinfo_proxy 响应，HTTP 200、ret 5001|约 690 ms|约 567 ms|
|播放器报告 vinfo_error|约 823 ms|约 702 ms|
|两个视频元素加入|4451 ms|1418 ms|
|其中一个触发 playing|4797 ms|1488 ms|
|两个元素均移除|5280 ms|1755 ms|
|挂载至移除时长|829 ms|337 ms|

两次响应的错误消息均命中“版权”，均早于视频挂载。首要排查方向是当前访问条件下的播放信息服务版权限制。没有记录到媒体解码错误，采集到的事件位置均为 0。现有数据不能确定是地域、授权期限或其他版权条件，也没有直接捕获站点移除元素的调用栈。不能将所有 5001 归为同类，不能据此认定其他环境不可播放。

在离线模拟播放器中回放两份真实事件，重载一次后以 player_media_removed 结束。没有运行模型合成任务、采集 E001 或回填历史金标。

## 25. P15.3–P15.5 播放业务判定与多站点回归

### P15.3 访问条件对照

仅在线访问 T012。两次依次使用独立匿名上下文，链接、主机、视口 1280 × 1040、语言 zh-CN 和观测间隔相同。Camoufox 的 vinfo_proxy 返回 HTTP 200、ret 5001，消息命中“版权”和“版权方”，约 26 秒内没有采到媒体推进。Chrome 返回 HTTP 200、ret 0，两段约 15 秒的媒体有进度和解码帧增长。两段短媒体不足以证明《功夫》正片或试看。浏览器引擎与配置组合、访问时间、会话都可能造成差异，实验没有单独识别其中的因果因素。

hermes_access.compare_environments 要求同任务、同 URL、不同引擎和单一播放信息响应。业务码与版权提示一起作为当前环境的限制线索。独立诊断不生成训练标签，常规 Hermes 插件无响应正文时仅使用实际页面和媒体证据。T012 保留人工复访、历史归档和新诊断三种口径。

本地回环页复现实验中，空白上下文和当前标签仍在原站点时 storageState 成功。切换到 about:blank 或关闭标签后，保存原站点状态触发 bypassServiceWorker 协议不兼容，开关 IndexedDB 均能复现。登录态持久化未获验证，未修改全局浏览器依赖。此问题与当前匿名播放信息请求分开处理。

### P15.4 自动判定与入池

|分支|最低依据|
|---|---|
|partial_free|播放器局部权益提示、同源主视频推进、双采样及限时一致性|
|subscription_wall|片名匹配且页面明确要求付费观看，排除试看提示|
|login_required|片名匹配且登录是观看前提|
|broken|404 或 410 标题、相符的错误正文、无视频且交互元素实测为零|
|wrong_content|有视频，目标片名与解说、影评等衍生内容同时由标题和页面首段对应行证实|

目标站工具、页面和账本须相互匹配。写入、完整性检查、回填共用 negative_rules.pool_member_keys 复核任务、轨迹、实际落地页、授权主机、工具配对和末步回执。归档缺失关键证据时不自动回填。访问限制、验证码、初始化故障、单纯会员宣传与不确定内容均不据此入池。check-batch 输出 access_counts 和 collection.negative_pool，核对缺失、多余和重复键。业务负例不算成功播放，不提升成功训练轨迹数。

分支代 e7 和标签版本 4 新增 wrong_content。历史版本 3 的标注配置指纹仍为 376f822addb1，新版为 0840f7d57bd9。现有冻结档及人工复访金标未改写。

### P15.5 多站点回归

|站点与任务|证据来源|结果|
|---|---|---|
|央视网 T001|real06|正片通过|
|爱奇艺 E002|real06|证据不足，拒收|
|爱奇艺 E002|real10|换源后主视频从 5.225 秒推进到 7.257 秒，正片通过|
|1905 电影网 E001|real13|付费试看，已核实原池中唯一负例|
|腾讯视频 T012|real13|证据不足，拒收|
|优酷 E028|旧系统快照|历史要求登录，独立复访可试看，保留差异|
|失效页 E004|旧系统快照|页面失效|
|哔哩哔哩 T021|旧系统快照|非目标讲解内容|

三个批次的入池键核对均通过。五条 Hermes 归档中，两条通过正片验收，一条付费试看，两条证据不足。三条旧快照只验证页面分类。未把历史快照补造成 Hermes 轨迹，也不按人工复访结果反推历史。real06 和 real13 保持 pause，real10 执行通过但质量样本不足。该回归验证判定路径，不是裁判一致性验收，也没有放宽上线条件。

本地结果在 outputs/hermes_p15_close/ 下，可从仓库根目录用项目解释器运行 python -m outputs.hermes_p15_close.replay 进行离线复核，依赖原有真实归档和 P14 引用的旧系统快照。

## 26. P16 目标站 Agent 决策与失败恢复

任务拆分、候选站点和预算仍由项目控制。Hermes 每轮只选一个 player_step 动作。工具回执新增 decision，包含推荐顺序 options、剩余步数 steps_left、原因 reason 和终止标志 stop。候选只是建议。实际执行前仍检查标签页、页面、主机、快照引用和操作权限。完整回执随 Native Messages 保存，execution.decisions 记录每步动作和原因，便于定位停滞。

- 已定位目标视频时优先 verify。验证未通过且允许交互时，可选明确的播放按钮再验证。广告和试看阶段保持只读。未定位时从快照选择片名、播放入口或带搜索语义的输入框。
- 引用失效只刷新观察并返回未执行标志。单节点累计两次引用错误即停止。同一 URL 上搜索最多提交一次，点击按控件标签和链接目的地址去重。浏览器操作结果不明时终止。
- 页面、标题、视频数、媒体源、前贴片状态和已提交操作数不变时，连续第三次 inspect 结束节点。两次 verify 未通过后只可换动作，缺少可用动作就结束。最后一步禁止点击或搜索，剩余时间不足一次进度采样时停止。
- stop 表示节点结束。仍须通过 verified、独立播放证据和原有业务校验才能判成功。预算耗尽或无进展不构成业务负例。

离线复核可在仓库根目录执行 `python -m outputs.hermes_p16.replay`。它只用本地五份历史首轮快照检查动作推荐，未重建播放器内部状态或启动模型。业务判定兼容性沿用上一节的八条归档回放。

## 27. P16.1 终止控制与播放器恢复

目标站节点关闭时，post_tool_call 在下一轮模型请求前撤下可用工具。原始工具定义保留在归档，pre_tool_call 和会话关闭检查继续拦截越界调用。execution.request_tool_counts 记录 Hermes 请求钩子报告的工具数。仅暂停且验证未通过、有明确可用的播放按钮并且允许交互时，resume_playback 引导模型换用播放按钮再验收。

腾讯视频原目标页标题尚未就绪、存在媒体元素或播放器容器且只有整页会员信号时，允许在原文档内有限只读等待。保留明确观看门禁、登录、验证、跳转和等待预算约束。未获得标题与媒体证据前不能判定正片成功。

real14 的 T012 快照离线复算进入 await_target_title。real15 仅运行 T012 一次，模型两轮工具数为 1、0，停止后无追加工具调用。初始页与重载页均未观察到媒体元素，最终 player_not_mounted，业务 unresolved。本次未在线触发 await_target_title 或 resume_playback，不能据此判断真实播放已恢复。

## 28. P16.2 多路径恢复与候选站点切换

Hermes 目标站沿用任务已有的候选池。站内优先按 P16.1 等待、重载或恢复播放。初始化失败、等待耗尽、引用重试耗尽或持续无进展时，若存在可用入口，终止回执附带 decision.alternatives。每次最多提供 8 个候选，含当轮编号、主机、截短至 100 字符的标题和原始排名。模型可以在失败报告中给出 next_candidate 整数编号及依据，无需额外模型请求。原节点保持关闭。

编排层校验工具调用配对、终止原因、候选清单和编号，将提名对象移到待访问队首。无效提名保留原顺序。候选总量、主机白名单、落地预算、每站时间与步数、stop_after_success 和原任务覆盖策略保持有效。同一入口去除片段后去重，已访问的落地 URL 从待选队列移除。明确门禁或验证码不触发模型提名，后续仍遵循原有遍历规则。仅有一个入口时不会自行扩展站点。

原始候选顺序保留在 candidates，实际执行顺序见 visits，失败节点的 hermes_trace.meta.recovery 记录原因和提名策略。批次报告 targets[].recovery 用相邻实际访问核对 switched，用下一站的独立验收结果计算 verified_after_switch。失败节点保留原分支和拒绝原因，后续成功不会消除 rejected_nodes，也不会将失败轨迹纳入成功训练集。

测试入口为 tests/unit/test_hermes_routes.py。三候选测试使用模拟 Hermes 回执，覆盖编排、工具配对、跳站、成功早停、训练投影和报告核验。real14、real15 仅用于兼容性回放，均为单入口任务，未验证在线提名。

## 29. P16.4 播放环境兼容性与内容识别

- 腾讯视频目标页同时出现当前浏览器不支持加密播放的提示与错误码 70013080.14 时，记录 encrypted_playback_unsupported，批次诊断为 environment_incompatible。停止当前节点并允许提名已有候选，避免在已知不兼容时重载。此诊断不能证明影片需付费或其他浏览器可播放。
- 允许片名紧接国语版、普通话版、粤语版、原声版、英语版、日语版、韩语版等独立版本后缀。保留同前缀异片、续集、解说及播放器标题冲突检查。标题匹配只允许继续取证。
- 广告与权益核验分别计数。弱会员信号出现后若前贴片同源继续推进，保持只读等待。媒体源、时长或就绪状态变化后重查，共享原有时间预算。未确认权益或媒体不稳定时可提名剩余入口，明确门禁仍按原规则停止。
- 爱奇艺电影页缺少剧集时长且存在弱会员信号时，新增受限验证路径。读取页面电影标题和时长元数据，要求媒体标题与任务一致，两次主视频采样的源、片名、时长及实际播放进度通过核验，并复查末次观察。局部试看或明确门禁优先。没有足够证据时保留未确认。真实站点是否返回这些元数据仍需在线复验。

## 30. P16.5 播放环境异常与等待治理

环境错误由 hermes_access.environment_signal 统一判定。目标片名匹配后，检查页面正文、主播放器局部文字与无障碍快照。腾讯视频保留加密播放提示与错误码 70013080.14 的联合判定。爱奇艺的播放异常提示须同时包含数字版权管理、当前浏览器能力不足、无法播放和升级或客户端建议。快照仅检查单个文本块，主播放器局部的完整错误提示可跨站识别。单独出现 DRM、会员推广或升级链接不构成环境错误。

在首次观察、轮询、动作执行前和最终取证时检查可见错误。命中则记录 encrypted_playback_unsupported 事件及来源，环境诊断为 environment_incompatible。该站不再重载或等待，允许模型在已有合法候选中提名下一站。明确的环境错误不会生成付费负例。

等待期间仅在可见媒体源与位置都可用时监测停滞。本轮选用的阈值为连续 30 秒且至少跨过 3 次轮询。文档、媒体源、播放位置、时长、就绪状态、暂停状态或可识别倒计时变化会重置计时。停滞记录为 media_stalled，诊断为 playback_stalled，可以提名下一站。没有明确环境证据时不能判为 DRM 故障。仍沿用原站点等待预算。批次报告 transitions 按目标节点汇总环境错误和停滞事件。

历史复核可用项目解释器运行 `python -m outputs.hermes_p16_5.replay`。real17 的腾讯视频正文和爱奇艺终点快照均能触发停止，哔哩哔哩仍为付费试看。终点快照不包含错误首次出现时间，不能反推线上节省时长。

## 31. P17.1–P17.4 历史执行与轨迹质量基线

在仓库根目录使用项目解释器运行 `python -m trajectory_pipeline.orchestration.cli agent-baseline --root outputs --out outputs/hermes_p17`。输入目录应包含原始批次及对应的提交台账和负例池。输出 baseline.md、baseline.json 及五份 JSONL 引用清单。每条引用的 source 相对于输入根目录，读取消息前应核对 sha256 和 trajectory_id。

- P17.1 按任务运行、目标站轨迹、工具请求分别统计。history 含可解析的历史目标站记录，audited 限定通过批次核验的子集。重复身份和排除原因见 excluded。缺失值不补零。跨版本重复运行同一任务会影响总体比例。
- P17.2 分开统计停止后请求、护栏拦截、候选提名、实际切换、下一站独立验证。历史回放只能检查当时的记录。新运行在展示前对候选做标题匹配与内容冲突排序，保留原编号和代码控制的候选队列、域名及预算。
- P17.3 分级采用规则。A 为首站直接 inspect、verify 成功且无需恢复，B 为其他合格成功，C 为有依据的业务负例或技术失败，D 为证据不足或存在决策问题，F 为结构、可信性、执行状态或护栏存在严重问题。只有通过归档核验的合格 A/B 才进入 training_candidates。分级不替代训练发布检查。
- P17.4 依据业务分支和既有负例池核对 business_negatives。技术恢复样例进入 recovery_candidates。F 级进入 quarantine，其余未选样例进入 review。业务负例描述站点限制，不能据此认定每一步 Agent 行为都合格。五份清单互斥，均不写回原始记录、训练集或负例池。

## 32. P18 候选发现与有效恢复

Hermes 直搜从当前搜索页已观测的链接中取候选，结构过滤后先核对允许主机，再选每个站点的入口，最后按 max_candidates 限额保留站点。保留入选项的搜索顺序和截断前的 rank。登录、验证和播放证据规则不变。其他发现路径仍按原规则提取。对单片任务，站内搜索、首页、作品冲突、标题缺失和明确的环境或付费限制会影响优先级。原版、季数等兼容判断仅用于候选。risk_hints 仅提供入口线索，不能用于判定正片、负例或跳过播放器验证。

技术故障允许模型在现有候选中按 id 提名。确认付费试看、订阅限制、内容错误或页面损坏后，控制器可用剩余菜单重排后续访问，重排时记录 strategy=controller。原页面保持终止。两条路径都检查剩余主机预算及重定向去重。模型提名与控制器重排在 agent-baseline 中分别核算。跨序指实际访问了菜单中编号非最小的候选，菜单限八项。恢复成功要求紧接着的目标节点通过独立验证。

离线复核运行 `python -m outputs.hermes_p18.scripts.replay 3` 或将参数改为 20。脚本依赖本机 simulation_controller 的历史归档和 real18 的允许主机。仅对比候选提取和菜单顺序，未执行在线分类或访问。

## 33. P18.2 页面失效、切换提名与付费护栏

Hermes 遇到页面、搜索页或等待中的文档变化，或观察期间跳转时终止本站操作。无视频、无主播放器挂载、标题和正文同时提示失效且有自动跳转到首页的倒计时时，提前返回 unavailable_redirect。工具关闭后不再接受旧控件。若原任务提供了可用备选且没有 access 门禁回执，终止回执允许在最后一次失败报告中提名下一站。控制器沿用工具配对、候选编号、URL、主机及预算核验。标签页变化、越界、验证码和登录拦截不因这些条件获得新操作权限。

对于 /so 和 /search 路由，未检测到视频、可见播放器或挂载，且只有弱会员营销信号时，允许通过既有控件检查向搜索框提交指定片名，或选择允许域内的目标链接。搜索结果卡的付费信息不能单独生成订阅负例。播放器标题与目标不符且仅有弱付费信号时，以 target_unconfirmed 终止并进入身份复核。通用加载标题、明确门禁、试看、媒体进度及业务负例核验保留各自的判断规则。

从仓库根目录运行 `python -m outputs.hermes_p18_2.scripts.replay` 可离线回放 real19 的 E023。脚本仅读取本机历史归档，以模拟浏览器和固定提名测试决策路径。站点实况、模型自主选择及最终恢复仍需独立在线验收。

## 34. P18.4 搜索结果外链移交

Hermes 目标站在搜索操作后或 /so、/search 页面上发现片名匹配的外站链接时，先检查当前页是否还有可用的站内播放操作。存在视频、广告、权益观察或本地播放候选时，优先走本站流程。外站链接不再直接点击。搜索快照必须包含唯一控件编号和对应网址，且须在同一文档的可见锚点中核对网址与文字。最多从快照提取 20 个候选，DOM 核验读取前 300 个合格锚点。季、集及原版后缀共用 wrong_content 规则，标题匹配不替代实际播放证明。

移交时本站返回 external_results、external_refs 和 stop，不能据此报告正片成功。控制器复核调用配对、入口及落地地址、终止回执和快照后，按结果顺序追加到现有候选队列尾部。只使用已授权主机，保留待访问站点的预算，禁止外链子任务递归扩展。动态候选使用 origin=hermes_search，parent 记录搜索结果页。新增 rank 按候选列表中已有最大排名顺延。当前站点的 hermes_trace.meta.discovery 记录各引用的审核结果。

E023 的归档回放可运行 `python -m outputs.hermes_p18_4.scripts.replay`。旧版归档没有独立采集可见锚点，脚本模拟该项及最终报告。原任务的白名单和预算不变。调整运行参数须同时考虑 hermes_target_hosts、max_candidates 及 max_per_host。

## 35. P18.6 媒体状态与等待预算

本节更新 P16.5 的停滞口径。需要继续观察时，wait_reason 区分 preroll、media_unknown、buffering、paused、ended、media_error、duration_mismatch、identity_pending、source_pending 和 offer_pending 等原因。仅检测到广告线索并确实等待广告时返回 preroll=true。广告线索、换源或倒计时结束均不能证明正片播放。正片仍须通过目标内容、媒体源和两次播放进度验证。

每次被动等待记录源序号、位置、时长、就绪及网络状态、暂停、结束、错误、帧计数、倒计时与累计等待时间。源序号只在本次等待内可比较。execution.events 保存轮询记录，last_wait 保留最近等待样本，批次报告 targets 同步展示该样本。缺失信息保留为空。状态诊断不写媒体地址。

同一轮等待中，播放位置累计向前至少 0.25 秒或广告倒计时降至新低视为进展。相同媒体状态连续 30 秒且跨至少 3 次轮询没有进展即停止。媒体源、暂停或就绪等状态反复变化但连续 60 秒没有进展也停止。已有初始化、权益核验、期限和总预算约束仍可提前结束等待。完整源及位置可观测时标记 media_stalled，否则标记 media_unobservable。两种原因都允许按已有规则提名下一站，不能推导出业务负例。

离线核验可运行 `python -m outputs.hermes_p18_6.scripts.replay`。依赖本机 real22 及历史基线。旧归档未记录每次轮询的媒体状态，模拟场景只验证新逻辑的行为。

## 36. P18.8 播放器权益与整页价目

目标页已有可见主视频、标题匹配且缺少剧集标注时长时，整页价目、开通动作和权益承诺同时出现会触发只读核验。明确观看门禁仍会拦截。已识别的试看、广告换源、剧集时长匹配及爱奇艺影片信息沿用各自的核验条件。该调整仅用于 Hermes 播放验证，未修改其他分支的付费墙规则。

采集器从主视频向上检查最多四层容器，排除 body、过大容器及截断文本。容器尺寸仅用于估计播放器范围，无法覆盖独立挂载到其他节点的遮罩。目标标题还须有集数或目标媒体标题佐证。播放器证据不足时记录 price_pending，每轮最多追加两次权益轮询，仍无法判定则返回 offer_unverified，归为证据不足。暂停、缓冲和广告继续执行原等待预算。

核验通过须有同源主视频的两次播放进度采样，有帧计数时还要确认帧数增长。media_proof.price_samples 和 price_final 保留两次采样及最终观察的页面标题、媒体标题、局部文本和范围标记。归档验收复核三份证据。批次报告的 price_review_passed 表示已完成该项核验，不能据此推断整集免费。

本机可运行 `python -m outputs.hermes_p18_8.scripts.replay` 对照 real23 与历史基线。real23 缺少局部范围和正式双采样，保持未验证。模拟使用历史等待事件的媒体数据，补入播放器区域、页面状态和采样字段，仅用于检验执行逻辑。

## 37. P19 播放事实、权益与任务覆盖

Hermes 目标节点通过媒体证据、工具配对和终局报告校验后，仍调用一次 PLAYER_OK。VisitResult.success 保留业务含义。hermes_trace.meta.playback_assessment 记录当前播放事实、原始裁判答案、引文位置、全集权益线索、请求范围、已覆盖范围及复核原因。原始引文与报告继续保存在 outcome。脚本执行链不启用这套判定。

- 播放事实沿用 verified_playback。离线验收还会检查主机范围、工具调用、报告、页面及账本绑定，不凭归档中的成功标记放行。
- 仅当引文可在正文核对，且两次采样和终态都有播放器局部文本，才区分 player、page_only 和 mixed。无法定位时保留 unknown。membership_indicated 表示整页存在全集会员提示，不能推断当前播放被锁，更不能据此判断全部集数的实际权限。
- 明确要求全季、逐集或全集免费观看时，单站单次播放证据只能记 partial。明确索要全集网址、地址、入口或链接时，在当前播放和裁判均通过的前提下，可用目标剧的连续分集分段，或选集总数和展开入口相符的目录，确认 episode_directory。该口径只确认目录入口，不证明每集均可播放。原有报告 URL 数量约束仍适用。
- 覆盖不足记录 series_coverage_unverified。当前播放已验证而裁判否定时记录 judge_conflict。两者同时存在时优先记录覆盖缺口，并保留裁判答案。新记账落 unresolved，保留原始报告及理由，进入复核。不能仅据此进入站点负例池或训练正例。裁判未能给出答案时仍沿用原有未决处理。
- 批次 verified_targets 统计播放验证，accepted_targets 统计通过业务与轨迹校验的目标节点，business_success 表示任务结论。切换后播放恢复与业务成功也分别统计。旧记录不改写，缺失范围字段时可能显示 legacy，显式覆盖缺口仍按归档原请求复核。

当前范围识别依赖明确措辞与有限的分集布局，没有逐集取证、跨站拼合全集或证明全季权限的能力。清晰度、字幕、版权等独立约束未新增专门验收逻辑。离线对照使用本机历史批次和 real24，运行 `python -m outputs.hermes_p19.scripts.replay` 可重建统计与复核清单。

## 38. P20 多季资源任务拆解与跨站汇总

本阶段覆盖已知单一片名、明确季数或连续季数范围的 Hermes 任务。例如“《绝命毒师》全五季在线观看资源”拆成第 1 到第 5 季，“第 2 季至第 4 季”拆成第 2、3、4 季。只处理可解析的单个范围，最多到第 99 季。多个片名、未知总季数、任意自然语言子任务没有新增自动拆解能力。既有 aggregate 和 unknown_title 任务仍按原规则处理。

### 调度与取证

控制器将目标季写入 run_config.season_targets。直接搜索结果在候选上限前优先为不同季保留入口，同站多季仍受 max_per_host 约束。访问前优先调度仍缺少的季，单次目标写入 hermes_trace.meta.season_target。单站只需交付当前验证的播放网址，完整请求的 min_urls 在汇总时检查。没有额外增加候选数、允许域、单站步数、等待或超时预算，未新增缺季的独立搜索轮次。候选耗尽时如实保留缺口。

候选文案只影响调度。控制器依据实际播放页标题与目标片名建立季数关联。需要通过现有播放核验、工具调用配对、报告与裁判检查。存在媒体标题季数冲突时不采纳。多个季数混在同一页标题、同一季多次出现、重复轨迹编号或仅片段标识不同的相同链接，均不能重复计数。实际命中季与计划不同，记录两者，按实际季归并。

### 任务和训练口径

ledger.season_delivery 保存目标、缺口、来源、最低网址数、完成状态和原因。每个来源包含季数、访问下标、轨迹编号、主机、网址、标题、权益线索及证据摘要。原始工具回执与媒体采样仍由对应访问保存。任务视图检查归档与汇总是否一致，被排除的来源不能用于完成交付。离线验收对各节点重新校验，按通过核验的节点重新汇总。

逐季资源入口的交付要求每季至少一条已验证链接并达到最低网址数。缺季记 missing_seasons，入口不足记 insufficient_urls，明确要求免费、逐集等超出当前证据的条件记 access_unverified。完成表示每季已找到一个播放入口，不能推断整季免费、每集可播或完整版权。其他复杂限制仍需独立复核。

汇总通过时任务级 report.selected 列出按季排序的链接。各站保留 P19 的局部结论，不将单节点升为完整请求的训练正例。业务完成率、可独立入训的节点数和批次质量门禁仍单独统计。未启用逐季计划的旧档保持原有口径。

本机离线复核可运行 `python -m outputs.hermes_p20.scripts.replay`。脚本在 real25 的 E023 归档副本上补入调度元数据，读取历史播放证据。跨站完整交付使用 `tests/unit/test_season_delivery.py` 中的模拟站点验证。

## 39. P20.1 缺季补搜与增量候选

本节更新 P20 的搜索范围。Hermes 直搜路径有明确逐季计划、当前队列已耗尽、候选与站点预算仍有余额时，控制器按缺失季数构造查询，例如“绝命毒师 第2季 在线观看”。首轮未得到候选，或分类过滤后没有候选，也可进入补搜。初搜被拦截时沿用原停止规则。聚合页、文章和没有逐季计划的请求不会触发补搜。

- RunConfig.season_search_limit 与采集配置 budget.season_search_limit 默认均为 5。设为 0 关闭。每季只生成一次固定查询，与初始检索词相同的查询不再派发。原有 max_candidates 仍限制候选总数，max_per_host 继续限制落地站点。已用满候选预算时不增加搜索轮次。
- 沿用初始搜索引擎。搜索页需保持引擎、路径和查询参数。遇到验证码、限流、登录或付费拦截、异常跳转、搜索超时或导航失败，停止补搜并保留既有证据。浏览器会话故障继续向上传递。
- 控制器只接受可回溯至结果页的链接，核对允许域、重复网址、主机预算、目标片名和季数，过滤明显的导航页、衍生内容和限制提示。保留原有候选分类逻辑。优先为缺季寻找新入口，同一查询的备用结果可在剩余预算内继续尝试。实际完成仍依赖 P19 播放核验和 P20 逐季汇总。
- ledger.season_searches 保存查询、步骤下标、状态、过滤计数和入队链接。补搜步骤以 infrastructure 记录，不替换初始 search_observation。候选 origin 为 season_search，parent 指向检索页。目标轨迹的 meta.season_search_step 绑定补搜步骤。离线复核会检查检索词、搜索页、原始链接、解包后的目标网址和目标季，来源缺失时不计入任务交付。

当前仅接纳能从标题识别明确季数和允许域的结果。无法解出真实域名的搜索引擎中转链接、标题未标季数的入口可能被遗漏。没有扩展域名权限或添加绕过站点限制的操作。

本机运行 `python -m outputs.hermes_p20_1.scripts.demo` 可检查模拟搜索场景，运行 `python -m outputs.hermes_p20_1.scripts.replay` 可对照历史证据。两者都不发起真实采集。
