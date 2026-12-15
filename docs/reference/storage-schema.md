# Storage Schema & Core Contracts

本文档定义 Cast Runtime Demo 版的 SQLite 持久化表结构与核心内存态数据结构，用于编码前对齐；对应架构背景见 [API Workflow and Artifacts](../architecture/api-workflow-and-artifacts.md)、[Planner and Policy](../architecture/planner-and-policy.md) 与 [Queue and Executor](../architecture/queue-and-executor.md)。

## 1. SQLite 持久化表结构

单机默认使用单一 SQLite 数据库文件（开启 WAL 模式与外键约束），通过单调递增的 `schema_version` 标识结构版本。

### 1.1 `runs`（工作流运行主表）

记录每次提交的 `Workflow`、入队前冻结的 `ExecutionPlan` 快照以及整次运行的生命周期状态。

| 字段 | 类型 | 约束 | 说明 |
| --- | --- | --- | --- |
| `run_id` | `TEXT` | `PRIMARY KEY` | 运行唯一标识 |
| `idempotency_key` | `TEXT` | `UNIQUE`（可空） | 请求幂等键；同键同 `request_hash` 直接返回已有 `run_id`，同键异请求返回 `409 IDEMPOTENCY_CONFLICT` |
| `request_hash` | `TEXT` | `NOT NULL` | 规范化请求体的 SHA-256 摘要，用于幂等键等价核验 |
| `parent_run_id` | `TEXT` | 可空 | 显式单步重试时指向原 `run_id` |
| `status` | `TEXT` | `NOT NULL` | `pulling` / `queued` / `running` / `succeeded` / `failed` / `cancelling` / `cancelled` / `unknown` |
| `workflow_json` | `TEXT` | `NOT NULL` | 原始不可变 `Workflow` JSON（含 `Task`、`Quality`、`Budget`） |
| `plan_json` | `TEXT` | `NOT NULL` | 入队前校验冻结的 `ExecutionPlan` JSON（无未解析 `auto`） |
| `error_json` | `TEXT` | 可空 | 结构化错误摘要（失败时填写） |
| `created_at` | `TEXT` | `NOT NULL` | ISO-8601 UTC 创建时间 |
| `started_at` | `TEXT` | 可空 | 首个步骤开始执行时间 |
| `finished_at` | `TEXT` | 可空 | 终态结束时间 |

索引：`idx_runs_status_created (status, created_at)`。

### 1.2 `run_steps`（单步状态与执行追踪表）

记录每条工作流中每个 `Step` 的调度状态、缓存命中情况、输入输出产物绑定与外部任务对账信息。提交受理创建 `runs` 时同步为工作流全部步骤建立 `run_steps` 记录：`pulling` 阶段全部步骤为 `pending`；正式入队时无前驱步骤解析输入并进入 `ready`，其余下游步骤在上游全部成功后解析输入、写入 `queued_at` 并转入 `ready`。

| 字段 | 类型 | 约束 | 说明 |
| --- | --- | --- | --- |
| `run_id` | `TEXT` | `NOT NULL`, `FOREIGN KEY` | 所属运行标识 |
| `step_id` | `TEXT` | `NOT NULL` | 工作流内唯一节点标识 |
| `depends_on_json` | `TEXT` | `NOT NULL DEFAULT '[]'` | 前驱 `step_id` 列表（持久化只存前驱，运行期内存自动推导前驱/后继双向邻接表） |
| `status` | `TEXT` | `NOT NULL` | `pending` / `ready` / `running` / `succeeded` / `failed` / `skipped` / `cancelling` / `cancelled` / `unknown` |
| `model_id` | `TEXT` | `NOT NULL` | 来源实体标识：模型黑盒记录 `<model_id>`，外部原生 ComfyUI 透传任务记录 `comfyui-workflow` |
| `implementation_id` | `TEXT` | `NOT NULL` | 选定的具体展开候选标识（如 `z-image-turbo@comfyui-generate:comfyui_int8` 或 `comfyui-workflow@comfyui`） |
| `backend_id` | `TEXT` | `NOT NULL` | 选定的后端标识（如 `diffusers`、`comfyui`、`lightx2v`） |
| `env_profile_id` | `TEXT` | `NOT NULL` | 绑定的隔离环境模板标识 |
| `worker_config_hash` | `TEXT` | `NOT NULL` | 进程启动配置指纹（后端 + 环境模板 + 启动显存档位等启动参数摘要） |
| `instance_fingerprint` | `TEXT` | `NOT NULL` | 模型实例指纹（后端 + 环境锁 + 权重修订 + 初始化配置与原生配置摘要） |
| `cache_hit` | `INTEGER` | `NOT NULL DEFAULT 0` | `1` 表示命中 `step_cache` 短路复用，`0` 表示实际执行 |
| `external_job_id` | `TEXT` | 可空 | 外部异步任务标识（如 ComfyUI 提交前预先生成并落库的 `prompt_id`），用于断线或重启对账 |
| `inputs_json` | `TEXT` | 可空 | 解析后的输入端口到 `artifact_id` 映射；`pulling` 或等待上游完成前为空 |
| `outputs_json` | `TEXT` | 可空 | 全部输出端口通过验收后发布的端口到 `artifact_id` 映射 |
| `effective_params_json` | `TEXT` | `NOT NULL` | 最终生效参数（含公共任务映射参数、明确解析的 `seed` 与后端专属选项） |
| `error_json` | `TEXT` | 可空 | 结构化错误（含错误码、原因、修复建议与可否重试；`skipped` 步骤可标注上游失败跳过或整图停止派发） |
| `queued_at` | `TEXT` | 可空 | 依赖就绪并进入队列时间；处于 `pulling` 或 `pending` 前为空 |
| `started_at` | `TEXT` | 可空 | 开始执行时间 |
| `finished_at` | `TEXT` | 可空 | 结束时间 |

主键：`PRIMARY KEY (run_id, step_id)`；索引：`idx_run_steps_status (status, queued_at)`。

### 1.3 `artifacts`（只读产物台账）

记录上传的原始素材与每步验收通过后发布的只读 `Artifact` 元数据；文件本体按 `sha256` 内容去重落盘于受管只读目录（内容完全一致时不重复写入物理文件），永不原地覆盖。单步产生多个输出时，须全部端口验收通过后统一落盘，并在同一 SQLite 事务中原子写入 `artifacts`、更新 `run_steps` 与写入 `step_cache`。

GC 保护范围覆盖所有非终态运行（`pulling`、`queued`、`running`、`cancelling`、`unknown`）引用的产物以及 `pinned = 1` 的产物：扫描活跃引用时同时覆盖不可变 `workflow_json` 中的直接输入 `artifact_id`、`run_steps.inputs_json` 已解析输入与 `outputs_json` 已发布输出，确保 `pulling` 与 `pending` 阶段输入不会被误删。Demo 阶段 GC 与产物发布经由主服务互斥锁串行执行并跳过活跃临时目录，避免发布与清理竞态；`failed` 运行保留的上游产物在 `--max-age` 窗口内受保护，超期被手动 `cast gc` 清理后若再次单步重试则显式报错。服务启动或执行 `cast gc` 时同步清理非活跃残留临时目录与未被 `artifacts` 表引用的孤立物理文件。

| 字段 | 类型 | 约束 | 说明 |
| --- | --- | --- | --- |
| `artifact_id` | `TEXT` | `PRIMARY KEY` | 产物唯一标识 |
| `kind` | `TEXT` | `NOT NULL` | 内置基础种类：`image` / `video` / `audio` / `mask` / `tensor` / `text` / `json`（完整定义见 [Artifacts Reference](./artifacts.md)） |
| `artifact_type` | `TEXT` | `NOT NULL` | 产物类型标识（基础名或 `registry/artifacts/` 中的命名子类型） |
| `file_path` | `TEXT` | `NOT NULL` | 按 `sha256` 寻址的只读物理文件路径（相对存储根目录） |
| `sha256` | `TEXT` | `NOT NULL` | 文件内容 SHA-256 摘要，用于物理文件去重与复用前完整性核验 |
| `size_bytes` | `INTEGER` | `NOT NULL` | 文件字节大小 |
| `pinned` | `INTEGER` | `NOT NULL DEFAULT 0` | `1` 表示受保护产物，执行 `cast gc` 时跳过清理 |
| `metadata_json` | `TEXT` | `NOT NULL` | 按 `kind` 必填的元数据 JSON（详见 [Artifacts Reference](./artifacts.md#1-基础-artifact-类型与验收定义表)） |
| `source_run_id` | `TEXT` | 可空 | 产出该产物的 `run_id`（用户直接上传素材为空） |
| `source_step_id` | `TEXT` | 可空 | 产出该产物的 `step_id` |
| `source_port` | `TEXT` | 可空 | 产出端口名（如 `video`、`features`） |
| `upstream_config_hash` | `TEXT` | 可空 | 生成该产物的有效配置与上游输入摘要，用于局部重试防误用 |
| `created_at` | `TEXT` | `NOT NULL` | 发布时间 |

索引：`idx_artifacts_sha256 (sha256)`、`idx_artifacts_source (source_run_id, source_step_id)`。

### 1.4 `step_cache`（步骤级受控结果缓存表）

本文档为步骤级结果缓存键的唯一权威定义。命中时直接复用已有 `artifact_id`，不产生新文件拷贝。

- **缓存键组成（`cache_key`）**：按规范化 JSON 计算 SHA-256，包含输入端口映射（每项取 `artifact_type`、`sha256` 及影响计算与兼容性的关键语义元数据，排除时间、路径与来源 Run 等非计算字段）、`model_id`（模型黑盒记 `<model_id>`，外部 ComfyUI 透传记 `comfyui-workflow`）、`implementation_id`、`package_version`、`weight_revision`（多权重变体记全部绑定权重的规范化修订摘要，无权重或外部野生图记 `"none"`）、`env_lock_hash`、`config_or_template_hash`（覆盖原生配置或节点图内容及全部影响执行的权重角色注入、端口、节点与参数映射）、含明确解析整数 `seed` 在内的完整 `effective_params` 以及目标单卡 `device_name`。
- **命中与关闭语义**：命中 `step_cache` 后须核实所有目标产物文件存在、物理 `sha256` 一致且满足本次验收要求；若产物文件缺失或损坏，视为未命中并自动移除该失效条目后转正常执行。调用方设置 `reuse_cache = false` 或 `--no-cache` 时仅跳过查询强制重算，执行成功后仍以 `INSERT OR REPLACE` 写回最新缓存条目；执行 `cast gc` 清理过期产物时同步移除失效条目。

| 字段 | 类型 | 约束 | 说明 |
| --- | --- | --- | --- |
| `cache_key` | `TEXT` | `PRIMARY KEY` | 按上述完整缓存身份计算的 SHA-256 |
| `model_id` | `TEXT` | `NOT NULL` | 逻辑模型标识 |
| `implementation_id` | `TEXT` | `NOT NULL` | 模型实现标识 |
| `package_version` | `TEXT` | `NOT NULL` | 模型包语义版本 |
| `weight_revision` | `TEXT` | `NOT NULL` | 锁定的权重修订号（无权重实现记 `"none"`） |
| `env_lock_hash` | `TEXT` | `NOT NULL` | 隔离环境锁摘要 |
| `outputs_json` | `TEXT` | `NOT NULL` | 缓存的输出端口到 `artifact_id` 映射 |
| `hit_count` | `INTEGER` | `NOT NULL DEFAULT 0` | 命中次数统计 |
| `created_at` | `TEXT` | `NOT NULL` | 首次写入时间 |
| `last_hit_at` | `TEXT` | 可空 | 最近命中时间 |

### 1.5 `execution_records`（历史运行记录表）

面向实验复现与策略只读上下文的历史观测表，统一承载速度、显存、错误与可选的质量评估字段。仅对到达 `succeeded`、`failed`、`cancelled` 的实际执行或缓存命中步骤落盘记录；`skipped` 步骤只留在 `run_steps`，`unknown` 步骤在完成显式对账并确认终态后落盘。

| 字段 | 类型 | 约束 | 说明 |
| --- | --- | --- | --- |
| `record_id` | `TEXT` | `PRIMARY KEY` | 记录唯一标识 |
| `run_id` | `TEXT` | `NOT NULL` | 所属 `run_id` |
| `step_id` | `TEXT` | `NOT NULL` | 所属 `step_id` |
| `device_name` | `TEXT` | `NOT NULL` | 目标单卡型号（如 `NVIDIA GeForce RTX 4090`） |
| `backend_id` | `TEXT` | `NOT NULL` | 后端标识 |
| `model_id` | `TEXT` | `NOT NULL` | 逻辑模型标识 |
| `package_version` | `TEXT` | `NOT NULL` | 模型包语义版本 |
| `implementation_id` | `TEXT` | `NOT NULL` | 具体实现标识 |
| `weight_revision` | `TEXT` | `NOT NULL` | 权重修订号（无权重实现记 `"none"`） |
| `env_lock_hash` | `TEXT` | `NOT NULL` | 隔离环境锁摘要 |
| `instance_fingerprint` | `TEXT` | `NOT NULL` | 模型实例指纹 |
| `effective_params_json` | `TEXT` | `NOT NULL` | 实际生效参数快照，保障 GC 后历史配置仍独立可追溯 |
| `output_hashes_json` | `TEXT` | 可空 | 输出端口到产物 `sha256` 映射，保障产物被 GC 清理后仍可追溯 |
| `status` | `TEXT` | `NOT NULL` | `succeeded` / `failed` / `cancelled` |
| `cache_hit` | `INTEGER` | `NOT NULL DEFAULT 0` | 是否缓存命中 |
| `cold_load_ms` | `INTEGER` | 可空 | 进程冷启动与权重加载耗时（热复用为 `0`） |
| `infer_ms` | `INTEGER` | 可空 | 纯推理执行耗时 |
| `transfer_ms` | `INTEGER` | 可空 | 输入输出文件交接与验收耗时 |
| `peak_vram_mib` | `INTEGER` | 可空 | 运行期间采集的峰值显存（缺测写空，不伪造） |
| `peak_host_ram_mib` | `INTEGER` | 可空 | 运行期间采集的峰值主机内存 |
| `quality_metrics_json` | `TEXT` | 可空 | 可选视觉质量评估器（`Evaluator`）写入的结构化打分 |
| `error_code` | `TEXT` | 可空 | 失败时的标准错误码 |
| `error_message` | `TEXT` | 可空 | 失败时的简要错误说明 |
| `created_at` | `TEXT` | `NOT NULL` | 记录落盘时间 |

索引：`idx_records_lookup (device_name, implementation_id, status, created_at)`。

---

## 2. 核心内存态契约摘要

### 2.1 `Workflow`（调用方提交的不可变请求）
- `workflow_id` / `request_version`
- `steps`：有向无环节点列表，每项包含 `step_id`、节点引用（以下之一：语义任务 `task` + 可选 `recipe`/`model`/`backend`/`weight_variant`；直接模型操作 `model` + `operation` + 可选 `backend`/`unit_id`/`weight_variant`；或嵌套子工作流 `workflow` / `steps`，支持 `Workflow` 拼 `Workflow`）、`inputs`（支持 `artifact_id` 或 `{from: "<step_id>.<port>"}`）、`params`、`options`、`reuse_cache`（默认 `true`，可显式关闭）与输出验收预期。
- `auto_pull`：布尔开关（默认 `false`）；开启后允许针对计划中缺失的环境与权重执行入队前自动拉取。
- `quality`：质量约束（如 `preference: quality | balanced | speed`、禁止降帧或最低分辨率倍率底线）。
- `budget`：预算约束（如 `max_vram_mib`、`max_host_ram_mib`、`max_parallel_steps`、超时上限）。

### 2.2 `ExecutionPlan`（规划器选型并递归扁平化后的不可变施工单）
- `plan_id`、`workflow_hash`、`target_device`（配置指定的单一目标卡，如 `cuda:0`）。
- `missing_resources`：本机尚未就绪的隔离环境模板与权重文件清单（全就绪时为空列表；存在不可拉取项时显式标注原因）。
- `steps`：经选型与递归扁平化（Flatten）后的纯最小 `Model × Engine` 原子步骤列表，每步已解析所有 `auto` 字段，直接冻结 `model_id`、`package_version`、`unit_id`、`implementation_id`、`operation`、`weight_variant`、`backend_id`、`env_profile_id`、`env_lock_hash`、`weight_revision`、`config_or_template_hash`、可选 `colocate_group`、执行所需的绑定资源路径与端口/节点/参数映射、`worker_config_hash`、`instance_fingerprint`、展开后的 `effective_params`（含已解析整数 `seed`）与 `acceptance_spec`。注册表热重载只影响新规划；执行前核验冻结资源身份与摘要，缺失或被替换时显式报 `MISSING_RESOURCE`，禁止静默重绑定注册表。

### 2.3 `ReadOnlyContextSnapshot`（供给规划器与运行期决策中枢的只读视图）
- `registry_summary`：全部合法的 `Model × Engine` 黑盒变体、语义任务与配方（`registry/tasks/`）、后端与原生原子工具 Schema 摘要及其资源状态（`ready` / `available` 及缺失诊断；`invalid` 声明不进入快照），规划器按 `auto_pull` 决定候选范围；
- `hardware_snapshot`：独立探针采集的采样时间戳、目标单卡型号、CUDA 算力（`compute_capability`）、总显存、实时可用显存、主机总内存与实时可用内存；
- `queue_snapshot`：当前运行中步骤、所有排队工作流与就绪步骤清单（由 `depends_on` 在内存中维护前驱与后继双向邻接表，含 `worker_config_hash`、`instance_fingerprint`、优先级与等待时长）以及存活 Worker 列表；
- `history_records`：按硬件与候选实现过滤后的近期 `execution_records` 摘要。
