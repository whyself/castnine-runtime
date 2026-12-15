# AGENTS.md

Cast Runtime（`castnine-runtime`）是面向视觉生成、理解与复原模型的统一本地推理引擎。

## 工作纪律
- 回复与文档使用简体中文；代码、命令、标识符和 Git 提交信息使用英文。
- 向用户解释架构与原理时，少堆内部代码符号；常见英文术语与配置关键词（如 `auto`）可直接使用。
- 新模块或架构改动在未编写架构文档或未得到用户明确允许前，严禁提前动手编写实现代码；架构文档编写完成后也必须等用户审核通过后再动手实施。
- 静态声明中心（`registry/`）与后端声明只记录客观能力与资源规格，禁止写入调度偏好或选型优先级；选型与调度启发式规则一律收敛在独立可插拔策略层（Demo 为 `static_policy.py`）。
- 注释只写代码里无法表现的内容与逻辑，不复述代码，不为代码辩护。
- 文档和注释只写当前状态，不写变更经过、会话讨论或未提交草稿：只看 `HEAD` 的读者应能解析每个引用并验证每个断言。
- 编写或修缮文档时，遵守 [docs/AGENTS.md](docs/AGENTS.md)。
- 仅在用户明确要求时执行 `git commit`、`git push` 或发布；涉及大权重下载、环境变更或长时 GPU 任务的操作先确认。
- 提交信息采用英文 Conventional Commits：`<type>: <subject>`（常用类型 `feat`、`fix`、`docs`、`refactor`、`test`、`perf`、`build`、`ci`、`chore`），主题行用祈使句动词原形、小写开头、不加句号；较大或非直观改动空一行写正文说明原因、取舍与验证方式，长期规则写入文档。
- 保持原子提交，一次只解决一个主题；不提交密钥、临时文件、本地缓存或模型权重，不擅自改写已提交历史或跳过 hooks。
- 未经用户明确允许，不修改 `AGENTS.md`。

## 常用命令
- `git config core.hooksPath .githooks` — 启用仓库自带的 `pre-commit`、`commit-msg` 与 `pre-push` 钩子
- `python scripts/check_docs.py` — 校验 `docs/architecture/`、`backends/*/README.md` 文档结构与全仓 Markdown 相对链接

## 目录
- `runtime.yaml` — 主服务默认运行配置（监听地址、目标单卡、D 盘数据根目录与空闲超时）
- `pyproject.toml` — 控制面 Python 项目定义与 `cast` CLI 入口（不含深度学习重库）
- `.githooks/` — 跨语言 Git 钩子（`pre-commit`、`commit-msg`、`pre-push`）
- `registry/` — 统一静态声明中心（纯声明数据与锁文件，零业务代码）：
  - `artifacts/` — 产物类型契约（`builtin.yaml` 与可选 `custom/*.yaml` 科研命名子类型）
  - `envs/` — 隔离环境包（`envs/<env_profile_id>/`，含 `env.yaml`、`pyproject.toml`、`uv.lock`）
  - `models/` — 单模型家族包（`models/<model_id>/weights.yaml` 集中管理多量化变体，`<engine>-<workflow>.yaml` 与同目录 `.api.json` 描述原子 `Model × Engine` 黑盒单元）
  - `tasks/` — 公共任务文件夹（`tasks/<task_slug>/task.yaml` 与 `recipes/*.yaml`，定义可复用的语义子工作流及内置 `comfyui-workflow/` 透传任务）
- `backends/` — 后端引擎适配包（`backends/<id>/README.md`、`backend.yaml` 与零侵入桥接工具代码）
- `src/cast_runtime/` — Python 模块化单体核心包（与五篇核心架构一一对应）：
  - `api/` — 本地主服务 HTTP REST API、SSE 事件流与统一错误映射
  - `cli/` — CLI 入口（离线管理命令与主服务交互命令）
  - `sdk/` — Python SDK 客户端
  - `registry/` — 静态声明中心加载、规范化、三态就绪检查与文件锁资源拉取器
  - `planner/` — 统一规划器、硬约束/预算校验门与可插拔策略接口（`policy.py`）及独立静态规则实现（`static_policy.py`）
  - `executor/` — 跨工作流队列、前置 `pulling` 闸门、可插拔调度策略接口（`policy.py`）及独立静态规则实现（`static_policy.py`）、事件回馈主循环、产物验收、缓存与 GC
  - `workers/` — 受管隔离环境子进程管理、底层独立显存/内存探针与通用进程工具
  - `storage/` — SQLite 持久化与只读内容去重存储
- `examples/` — 现场展示与真机验收工作流样例
- `tests/` — 单元、契约与端到端冒烟测试
- `docs/` — 文档规范、核心架构文档（`docs/architecture/`）、接口与存储契约参考（`docs/reference/`）以及前期草案与参考资料（现有方案与企划文件尚未定稿，不作为已锁定的接口或实现规范）
- `scripts/` — 仓库机械校验脚本（`check_docs.py`）
