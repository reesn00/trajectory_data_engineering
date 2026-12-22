# OpenAI 轨迹搜索过程拼接适配方案

> 本文记录任务回放 v4 的原始设计。下文关于训练文件保持不变的约束仅适用于旧版导出。新直搜训练格式 `search.v1` 也展开搜索过程，详见[运行手册](运行手册.md)。

适用流程为 `hermes-retrieval-1`。本次调整任务级轨迹导出和校验，运行时分工保持不变。

## 1. 目标与依据

读者打开 `*_openai.json`，应当能从用户问题一路看到搜索词、搜索页、提取出的网址、筛选依据、Hermes 实际收到的候选，以及后续推荐、授权、访问、验证和结论。

以 `task_20261222_17` 的 T001 样本 `d501945cd00048b5be46f06878505c1e` 为验收基准。对照 `events/T001__f3d2f4a4.jsonl` 和现有 OpenAI 文件，已确认以下事实。

- e2 至 e10 都由编排器执行。百度结果页有 155 条链接，程序提取 56 个候选，授权域名筛选排除 55 个，保留排名 12 的央视网网址。
- e11 下发的 `arguments.results` 与 e14 返回的 JSON 解析后相等。现有视图只展示 Hermes 通过 `get_search_results({})` 读取这份数据，读者看不到候选的来源。
- e15 的 `reason` 是 Hermes 推荐候选 12 的业务理由。e17 由编排器选定并授权具体 URL，e18 将授权返回给 Hermes。保留这组调用的原始参数和回执。

任务理解、关键词生成、发起和获取搜索、筛选、授权、补搜决策仍归编排器。Hermes 阅读下发结果、推荐网站、执行站内操作、决定验证播放并总结。拒绝推荐时仍由排查器选站、编排器授权。播放器采样和联合判定逻辑保持原样。

## 2. 替换位置和事件映射

对每轮能与真实搜索关联的首次成功读取，将原 `get_search_results` 请求和对应返回**整对替换**为以下业务工具调用及返回。保留用户问题及后续会话。事件编号仅用于解释本样本。

每批首次合成时，采集一次合成主机的系统版本、平台与架构、终端名称和带时区的时间，保存到任务记录的 `synthesis_env`。各会话的 system 末尾追加“轨迹合成时的运行环境”信息。复核时按 `meta.search_projection` 中的 `system_suffix` 还原 Hermes 原始输入。历史档案重建沿用原快照，缺少该字段的旧档保持原样。

| 事件 | 任务级工具调用 | 返回内容与处理 |
| --- | --- | --- |
| e2–e3 | `search({"engine":"baidu","query":"武林外传 在线观看"})` | 读取真实请求参数，返回执行状态和 `requested_url`。发出搜索不代表已读到页面。 |
| e4–e6 | `observe({"url":"…"})` | 传入 e4 的完整 URL。返回 e5 的实际 URL、页标题、正文、截断标志和链接数。e6 放行记录留在来源映射中，拦截时展示原因并停止展开。 |
| e7–e9 | `extract_candidates({"source_call_id":"…"})` | 引用本轮 observe 的调用 ID，按 e9 原顺序返回 `total` 及全部候选。e7–e8 作为提取依据，禁止用未匹配的标题填充候选。 |
| e10–e14 | `filter_candidates({"source_call_id":"…","allowed_hosts":["tv.cctv.com"]})` | 引用提取调用，使用 e10 的授权域名和筛选统计。核对 e11 与 e14 后，将实际交付内容作为本次返回。e12–e14 原始调用、准入和回执保留在审计记录中。 |
| e15 起 | `recommend_candidates` → `site_navigate` → `verify_playback` → `report_site_result` → 最终回答 | 保留原调用 ID、参数、返回与答案。e17 的授权已体现在 e18 中，避免二次展示。 |

表中省略号只用于排版。`source_call_id` 是导出时生成的前序引用。e9 是决策事件，e10 是护栏事件，两者的工具参数仅由真实字段和引用构造。

提取结果逐项映射 `rank → candidate_id`、`text → title`，保留原 URL，按 URL 解析 host。对标记为 `opaque_redirect` 的链接，目标域名未知，host 留空。本样本有 54 条此类链接。候选 12 的标题保持空字符串。筛选返回保留 e14 所有字段，新增 `counts` 展示各阶段数量。该样本的目标返回如下。

```json
{
  "search_id": "420b304ca98749c792b68dfacaed0fc6",
  "query": "武林外传 在线观看",
  "counts": {"extracted": 56, "out_of_scope": 55, "accepted": 1, "delivered": 1},
  "candidates": [
    {
      "candidate_id": 12,
      "title": "",
      "host": "tv.cctv.com",
      "url": "https://tv.cctv.com/2014/07/27/VIDE1406399770522952.shtml?srcfrom=baidualading&event2=bdtg_pc_hkafjzpq",
      "eligible": true
    }
  ]
}
```

`out_of_scope` 取自 `filters.hermes_out_of_scope`，`accepted` 和 `delivered` 分别按 e10 与 e14 的列表计数。其他任务可能存在去重、访问上限或已访问网站，不能把全部差额都归因于域名限制。缺少证据的统计项省略。早期批次使用 `accessible`，新版使用 `eligible`，按原回执保留字段名。

## 3. 拼接与校验规则

1. **先验原始会话。** 沿用事件顺序、摘要、请求输入、工具准入、授权和导航校验。按 `action_id` 配对起止事件，按任务内时序和搜索节点聚合搜索过程，再用 `dispatch`、会话 `node_id`、查询词、候选与 `search_id` 绑定交付。禁止按固定消息下标或只按关键词匹配。
2. **再生成任务视图。** 每个步骤生成一条 `assistant.tool_calls` 和一条 `role=tool` 消息，`function.arguments` 与返回 `content` 为 JSON 字符串。按轨迹、轮次、事件和步骤生成稳定且无冲突的调用 ID，返回的 `tool_call_id` 必须一一匹配。同步补齐工具声明，当前会话不再使用 `get_search_results` 时移除该声明。业务工具仅供导出，不注册进 Hermes。
3. **明确谁执行了动作。** 在 `meta.search_projection` 按会话和调用 ID 记录 `actor`、`source_event_ids`、`projected`、被替换的调用 ID 和原始消息区间。四个搜索工具的 `function.description` 写明由编排器执行，单独打开 OpenAI 文件也能识别。展示端按来源标注执行者。保留 `action_provenance` 和真实调用数，单列视图调用数。任务视图展示 56 个候选，Hermes 实际读取范围仍为 e14。
4. **确保可逆。** 在元数据保存还原所需的原始消息对及工具声明差异，按会话还原后使用原 `inputs` 执行 `session_steps` 校验。再校验视图的配对、来源、候选、计数及未改动消息。完整事件可用时重建并逐项比对。任一真实回执或授权冲突均报错，不用拼接结果覆盖异常。
5. **保持数据边界。** 搜索页只导出表中需要的字段，排除完整 DOM、调试信息和内部指令。沿用凭据检查与截断标志。新增步骤不得进入模型请求、训练样本、监督索引和模型调用统计。

### 多轮与异常

| 现场情况 | 处理规则 |
| --- | --- |
| 同轮换站、拒绝后的排查授权、总结纠错 | 不重放搜索。若有成功读取，用 `load_retrieval_context` 引用本轮 `search_id` 或当前会话 ID，原样返回该次交付的候选、授权、历史、证据及纠错字段。保留 `previous_sessions` 的真实边界。 |
| 新一轮补搜 | 仅在有新搜索事件时展开该轮。现有 `_supplement` 未单独记录候选提取，筛选直接引用 observe。缺失的引擎、候选全集和数量不推测。 |
| 空候选、搜索失败或拦截 | 展示已发生的请求、返回和停止原因，保留实际下发的 `finish` 与 `reason`。无交付的补搜留在审计中，禁止接到无关的总结会话。 |
| 读取被拒、失败、中断或缺少可关联来源 | 保留原始调用和错误，记录未展开原因。缺失必须存在的事件或发现关联冲突时，沿用校验失败处理。 |

## 4. 改动范围与执行顺序

| 顺序 | 文件或模块 | 交付与检查点 |
| --- | --- | --- |
| 1 | [检索契约测试](../tests/contract/test_retrieval_flow.py)、新增 `tests/unit/test_search_projection.py` | 固定单轮和异常样例。把“训练消息等于任务视图”拆成“训练消息等于真实节点”和“视图可还原原会话”两项断言。 |
| 2 | 新增 `assembler/search_projection.py`、[检索视图](../assembler/retrieval_view.py) | 实现事件归组、拼接、来源映射与工具声明。原始会话验完再生成 `task-view.v4`，从同一份投影生成普通消息。 |
| 3 | [任务记录](../assembler/task_trajectory.py)、[原生导出](../assembler/native.py)、[视图导出](../assembler/native_views.py) | 在任务元数据标记版本。由同一份投影生成 `native/records.jsonl` 中的 `openai` 字段、`views/*_openai.json`、`*_messages.json`、`*_meta.json` 和 `task_views/*.json`。保留历史 v3 读取与重建路径。 |
| 4 | [投影校验](../projection.py)、[展示导出](../evaluation/ls_bridge/exporter.py)、[原生评估](../evaluation/scout/native.py) | 复用公共校验逻辑。v4 分开验证原始会话与拼接结果，旧版沿用原校验。检查多会话展示及评估数据选择，保持训练来源不变。 |
| 5 | [原生审计](../orchestration/plugins/evaluation.py)、[阶段注册](../orchestration/registry.py) | 核对重建一致性，更新受影响阶段缓存版本。用批次 17 原始归档在独立目录离线重导，保留历史产物。 |

## 5. 验收与回退

- T001 单会话由 5 对工具调用、13 条消息变为 **8 对工具调用、19 条消息**。前四对依次为搜索、观察、提取、筛选，无重复读取。system 保留业务提示并追加一份合成环境，`new.messages[1] == old.messages[1]`，`new.messages[10:] == old.messages[4:]`。
- 逐条核对 56 个候选及其顺序。筛选返回去除 `counts` 后与 e14 解析结果相等。推荐、授权、访问均指向候选 12，播放验证与最终结论原样保留。
- `native/nodes.jsonl`、`training.jsonl`、`preview.jsonl`、`supervision.jsonl` 与同一归档的旧版导出逐字节一致。同一份归档和环境快照重复重建 v4 结果一致。
- 单测覆盖同词多轮、补搜缺字段、无候选、拒绝后授权、纠错、读取失败。篡改候选、来源、回执、调用 ID 或监督索引必须被拒绝。通过检索契约、任务事件、原生轨迹、展示导出和评估测试后运行全量 pytest。
- 若无法还原原始会话或训练产物发生变化，停止发布 v4，切回 v3 导出并保留差异报告。无需重新搜索或重跑 Hermes。
