# 轨迹管线函数调用图

在仓库根目录运行。工具复用项目依赖 PyYAML，其余只用标准库。静态扫描不会启动采集、导入插件、执行历史版本或切换工作区。

## 日常检查

```bash
uv run python -m scripts.check_delivery
uv run python -m scripts.check_callgraph --config collect_delivery --base HEAD --fail-on-new
uv run python -m scripts.check_callgraph --full --base HEAD~1 --out outputs/callgraph/full
```

`check_delivery` 保护人工指定的关键调用。函数图会自动发现从指定入口消失的函数。默认入口为 `collect_delivery`，单独使用 `--full` 选择全部入口。每次都会索引整个生产包，排除 tests、research、output 和缓存。可用 `--config` 指定仓库内编排 YAML 的文件名、文件名去掉后缀或下列入口组。

| 入口组 | 范围 |
|---|---|
| agent_delivery | 标准 collect_delivery 的阶段及 Hermes 执行分支 |
| scripted_delivery | 旧脚本链的静态对照 |
| sdk | 从 orchestration 导出的 Pipeline 构造器与公开方法，覆盖配置、运行、恢复、重试和治理等可能路径 |
| e2e | 验收入口，包含在线运行和离线回放的可能路径 |
| governance | 维护及黄金集入口 |
| diagnostics | 独立诊断模块的 main 函数 |
| all | CLI、Python SDK、配置中启用的处理器及独立诊断入口的并集，保留条件分支 |

使用 `--config sdk` 查询 Python 调用方可直接进入的路径。标准生产检查仍使用 `--config collect_delivery`，从 CLI 的 run 命令追踪至 SDK 和执行器。SDK 入口不替代 CLI，因此外部能调用某个方法不会掩盖 CLI 接线丢失。对比 SDK 引入前的提交时，旧版本的 SDK 入口集合为空。

`--base` 比较指定 Git 提交与工作区，包括未提交的生产源码。比较已提交的改动时，基线应指向改动之前的提交。对比依据是函数的模块和限定名。删除、重命名与仍然存在却失去入口路径的函数分开报告。匿名函数以同一作用域内的序号标识，调整顺序可能影响差分。

默认退出码 0 表示分析完成。加上 `--base ... --fail-on-new` 后，所选入口出现新增不可达函数返回 1。参数、源码或配置解析错误返回 2。删除的函数及未解析调用不会自动导致失败。接入 CI 时保留原有契约检查，并确保仓库有基线提交。

## 查询

```bash
uv run python -m scripts.check_callgraph --callers executor.hermes_player:verified_playback --depth 1
uv run python -m scripts.check_callgraph --callees executor.retrieval:Retrieval.run --depth 3
uv run python -m scripts.check_callgraph --module rationale
uv run python -m scripts.check_callgraph --module refine --full
```

`direct` 是相邻节点，`members` 是指定距离内的节点，默认不限距离。`entry_path` 是从入口到目标的一条可解析路径。查询会展示指定配置允许的局部关系，即使目标本身从该入口不可达，也能排查孤立子图。模块查询包含子包和各入口的可达计数。默认报告在 `outputs/callgraph/`，定向查询使用其中的 `query/`。用 `--out` 保存多份结果。

- `report.html` 可离线打开，支持筛选、上下游跳转、历史路径、未解析调用和运行记录对照。
- `report.json` 包含不可达候选、孤立分组、差分和运行时差异。`cut_edges` 包含从当前仍可达的调用方指向已删除或已失去路径的目标的旧边。
- `graph.json` 包含全部节点、内部调用、外部调用、仅注册的回调、未解析调用点和各入口的可达集合。使用节点 ID 关联文件，边的行号位于调用方。
- `graph.dot` 包含所选配置允许的内部调用，查询时只导出所选子图。实线表示直接解析，虚线表示推断。

## 运行时对照

```bash
uv run python -m scripts.callgraph.profile validate -c collect_delivery
uv run python -m scripts.check_callgraph --config collect_delivery --runtime outputs/callgraph/runtime.json
```

已存在本地验收批次时，可将第一行的 `validate -c collect_delivery` 换为 `e2e replay --batch-id e2e_001`，再用 `--config e2e` 对照。根据本地存档选择实际批次 ID。回放会按原 CLI 规则写入验收报告，返回码遵循验收状态。

`scripts.callgraph.profile` 会真正执行后面的 CLI 子命令。每次覆盖 `outputs/callgraph/runtime.json`，记录当前线程的项目符号和直接调用计数，不采集参数或返回值。协程恢复可能重复计数。外部库、其他线程、Hermes 子进程和匿名函数不纳入该观测。对照按符号和调用对去重，将类构造与实际进入的 __init__ 对齐。使用同一代码版本、同一入口的记录进行比较。

## 判读限制

静态图是可能路径。对象类型、继承、参数、工厂、注入、调度和插件关系依赖有限轮推断。相同变量的多个可能来源会合并，配置分支只对已识别的管线结构做筛选。Python 动态属性、反射、框架回调和隐式协议可能漏识别。模块初始化以可达模块的顶层调用为补充入口。仅注册的回调单列，不能据此推断已执行。未解析项也包含普通容器方法。

`unreachable` 仅用于复核，不能作为删除依据。实测超出静态范围时，先查分析器是否漏掉动态派发。静态可达但单次未观测到，可能只是样本没有触发该分支。哪怕两者都确认调用存在，返回值是否参与交付仍需要数据契约测试。
