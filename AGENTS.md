明白了，是给 **Python 项目**定制 AGENTS.md。结合之前的讨论（注释规范、文档可信度、文件存放等），下面是精简整合后的完整版本：
---
# AGENTS.md
> AI Agent 在本仓库工作时的行为准则。精简为准，严格执行。
## 一、注释规范
- **默认不写注释**：不复述代码功能、不写临时约束（“此处先这样”）、不写显而易见的逻辑。
- **必须注释的场景**：
  - 反范式 / 非常规写法 → 说明**为什么**这样写（非写了什么）。
  - 踩坑代码 → 注明坑点与避坑原因（如依赖行为差异、平台坑、并发陷阱）。
- Docstring 仅用于**公开 API**（模块级、公开类/函数），内部函数默认不写。
## 二、文档可信度
- README、设计文档等**仅作参考**，一切以**实际代码或运行实测**为准。
- 文档与代码冲突 → 以代码为准，顺手修正文档；文档过时 → 更新或删除。
- 禁止凭文档猜测行为，不确定就读源码或写最小脚本验证。
## 三、项目结构
- **严禁混放**：测试不进 `src/`，产物不散落根目录，调试脚本不混入业务包。
- 测试框架遵循项目既有配置（pytest 优先），新测试文件命名 `test_<模块名>.py`。
- 临时验证代码放 `scripts/` 或直接丢弃，不得留在 `src/`。
## 四、Python 代码纪律
- 遵循 **PEP 8** 与项目既有风格（缩进、命名、import 分组：标准库 → 三方 → 本项目）。
- Python 版本以后端实际版本为准，不使用超出版本的新语法（如不确定 `match`、`|` 类型注解是否可用，先查 `pyproject.toml`/CI 配置）。
- 类型注解：**公共 API 必写**，内部代码可省略；不引入 `typing_extensions` 除非必要。
- 错误处理：不裸 `except:`，不吞异常；失败路径明确报错或记日志。
- 最小改动原则：只改任务相关代码，不顺手重构、不改格式、不删“看似无用”代码。
- 新增依赖需说明理由并确认兼容性，禁止随意引入包。
## 五、验证要求
- 每次修改后至少运行受影响模块的相关测试：`pytest tests/test_<模块>.py`
- 涉及全局影响的改动，跑全量 `pytest`。
- 无法验证时，明确告知用户未验证及原因。
- 示例/验证脚本的输出写入 `outputs/`，不打印到根目录文件。
## 六、沟通原则
- 汇报简洁：**改了什么、为什么、如何验证**。
- 发现文档与实际不符、代码隐患，主动指出但未经确认不擅改。
- 涉及环境差异（Python 版本、OS、依赖版本）的坑，注释 + 汇报中都要提及。
## 七、批次运行
- 跑任务固定使用 agent 模式（Hermes）：批次配置从 `trajectory_pipeline/orchestration/configs/collect_delivery.yaml` 复制，`run` 阶段保留 `executor_mode: agent`、`driver: camofox`；不得再用 `scripted_delivery` 或任何 `executor_mode: scripted` 的旧配置作为跑任务模板。
- agent 模式需要 `TRAJECTORY_HERMES_PYTHON`、`TRAJECTORY_HERMES_REPO`、`TRAJECTORY_HERMES_CAMOFOX_PLUGIN`，以及 `TRAJECTORY_HERMES_TARGET_HOSTS` 或 `params.hermes_target_hosts`；产物是 `native/` 与 `orchestration/native_audit.json`，不含 P2/P3/T/Scout，不适用 Label Studio 上传。
- 只有用户明确要求脚本链路时才使用 `scripted_delivery`。
