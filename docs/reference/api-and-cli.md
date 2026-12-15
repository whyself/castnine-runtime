# API & CLI Reference

本文档定义 Cast Runtime 的对外 CLI 命令、Python SDK 入口、本地主服务 HTTP REST API 与统一错误码契约；对应架构背景见 [API Workflow and Artifacts](../architecture/api-workflow-and-artifacts.md) 与 [Queue and Executor](../architecture/queue-and-executor.md)。

CLI 与 Python SDK 的运行与查询操作均为无状态调用，全部通过本地主服务 HTTP 接口提交和查询，不在调用方进程内各自调度显卡。本地管理命令（`cast doctor`、`cast pull`、`cast serve`）可在主服务未启动时离线独立执行，其中 `cast pull` 与主服务 `auto_pull` 共用同一资源准备实现并按目标资源加本地文件锁。

## 1. CLI 命令清单

| 命令 | 运行方式 | 关键参数 / 选项 | 行为说明 |
| --- | :---: | --- | --- |
| `cast doctor` | 本地离线 | `--device <id>`、`--json` | 检查目标单卡驱动、CUDA 算力、显存与内存、`uv`、FFmpeg、共享权重目录及已登记后端就绪状态 |
| `cast pull <target>` | 本地离线 | `<model_id\|task_id\|backend_id\|env_profile_id>`、`--backend <id>`、`--variant <v>`、`--verify-only` | 按本地文件锁解析依赖锁与权重修订号，按需构建 `uv` 隔离环境并校验摘要后写入只读共享权重缓存 |
| `cast serve` | 本地启动 | `--host 127.0.0.1`、`--port 8421`、`--device cuda:0`、`--config <path>` | 启动唯一主服务（含注册表、规划器、队列、执行器与进程管理器）；默认仅监听本机 |
| `cast models` | 走主服务 | `--ready-only`、`--json` | 列出 `registry/models/` 中的模型家族、权重变体、拆分的 `Model × Engine` 黑盒单元与就绪态诊断 |
| `cast tasks` | 走主服务 | `--ready-only`、`--json` | 列出 `registry/tasks/` 中的语义任务、端口契约、公共参数词典、挂载配方（`recipes/`）与可用候选数 |
| `cast plan <workflow.yaml>` | 走主服务 | `--device <id>`、`--json` | 走完整候选筛选、策略选型、递归扁平化（Flatten）与硬校验门，输出展开后的扁平 `ExecutionPlan` 与诊断；不加载权重、不入队 |
| `cast run` | 走主服务 | `<workflow.yaml>` 或 `--task <t>`（含 `comfyui-workflow@1`）或 `--model <m> --op <o>`、`--recipe <r>`、`--backend <b>`、`--variant <v>`、`--profile <p>`、`--input <port>=<path>`、`--param <k>=<v>`、`--option <k>=<v>`、`--auto-pull`、`--no-cache`、`--detach` | 归一为声明式 `Workflow` 提交主服务（`--no-cache` 关闭步骤缓存查询，成功仍写回；`--auto-pull` 允许入队前拉取缺失环境与权重；前台捕获 `Ctrl+C` 转发正式取消请求，完成后展示可点击的本地文件与 HTTP 产物链接） |
| `cast status <run_id>` | 走主服务 | `--watch`、`--json` | 显示运行状态、各扁平步骤状态、缓存命中标记、产物链接、耗时/显存观测与结构化错误 |
| `cast queue` | 走主服务 | `--json` | 显示当前运行中步骤、排队工作流与就绪步骤、等待时长、存活 Worker 与实时显存余量 |
| `cast cancel <run_id>` | 走主服务 | `--wait` | 移出未启动步骤，对运行中步骤下发取消或终止命令，核实停机与显存归还后记为 `cancelled` |
| `cast retry <run_id>` | 走主服务 | `--step <step_id>`、`--override <k=v>` | 仅当原 Run 与目标扁平 Step 均处于 `failed` 或 `cancelled`，且该步输入已解析并仍有效时允许重试；生成独立单步 `Workflow` 并记录 `parent_run_id`（`--override` 仅允许覆盖参数、选项、质量或预算；`pulling` 失败直接重新提交） |
| `cast reconcile <run_id>` | 走主服务 | `--action <probe\|mark-failed>` | 针对 `unknown` 冻结运行执行显式对账：`probe` 核查外部任务状态；`mark-failed` 确认原受管进程退出后记为 `failed` 并解冻设备 |
| `cast gc` | 走主服务 | `--max-age <7d>`、`--max-size <50GB>`、`--dry-run` | 保护所有非终态运行引用与 `pinned=1` 产物，清理超期未引用产物、失效 `step_cache`、孤立物理文件与残留临时目录 |

## 2. Python SDK 入口

SDK 封装主服务 HTTP 客户端，所有本地文件路径入参自动上传并转换为只读 `artifact_id`：

- **执行入口**（均在服务端统一归一为声明式 `Workflow`）：
  - `client.run_task(task, inputs=None, params=None, recipe="auto", model="auto", backend="auto", weight_variant="auto", profile=None, options=None, quality=None, budget=None, reuse_cache=True, auto_pull=False)`
  - `client.run_model(model, operation, inputs=None, params=None, backend="auto", unit_id=None, weight_variant="auto", profile=None, options=None, quality=None, budget=None, reuse_cache=True, auto_pull=False)`
  - `client.run_comfyui_workflow(workflow_api_json, inputs=None, node_overrides=None, input_node_mapping=None, output_node_mapping=None, options=None, reuse_cache=True, auto_pull=False)`（语法糖，底层归一为 `task: comfyui-workflow@1`）
  - `client.run_workflow(workflow, reuse_cache=None, auto_pull=None)`（支持多步与嵌套子工作流拼接）
- **规划与生命周期控制**：
  - `client.plan(workflow, device=None)` — 干跑选型、递归扁平化并输出不可变 `ExecutionPlan` 与诊断
  - `client.get_run(run_id)` / `client.wait(run_id, on_event=None)` — 查询或流式等待运行完成
  - `client.cancel(run_id)` — 发送取消请求
  - `client.retry(run_id, step_id, overrides=None)` — 显式单步重试
  - `client.reconcile(run_id, action="probe")` — 对 `unknown` 运行发起显式对账或解冻设备
  - `client.get_queue()` — 读取跨工作流队列与实时资源快照
  - `client.upload_artifact(path, kind, artifact_type=None, metadata=None)` / `client.download_artifact(artifact_id, dest_path)`

## 3. 本地主服务 HTTP REST API

默认基地址：`http://127.0.0.1:8421/v1`（仅本机监听）。

| 分类 | 方法与路径 | 请求体 / 查询参数 | 成功响应摘要 |
| --- | --- | --- | --- |
| **健康检查** | `GET /health` | 无 | 主服务状态、目标单卡、CUDA 算力、冻结状态、实时显存与内存水位 |
| **能力发现** | `GET /models` | `?ready_only=true` | 已登记模型家族、权重变体、引擎黑盒单元与就绪/缺失诊断 |
| **能力发现** | `GET /models/{model_id}` | 无 | 单个模型家族的权重变体、各引擎工作流单元、参数与档位详情 |
| **能力发现** | `GET /tasks` | `?ready_only=true` | 已登记语义任务（含 `comfyui-workflow@1`）、公共参数词典与配方列表 |
| **能力发现** | `GET /tasks/{task_id}` | 无 | 单个语义任务的契约与全部配方详情 |
| **能力发现** | `GET /backends` | 无 | 已登记后端基准版本、默认环境、开放原子工具清单与就绪状态 |
| **产物管理** | `POST /artifacts` | `multipart/form-data`（文件 + `kind` + 可选 `artifact_type` + 可选 `metadata`） | 校验必填语义元数据并落盘只读素材，返回 `artifact_id`、`artifact_type`、`sha256` 与 `metadata` |
| **产物管理** | `GET /artifacts/{artifact_id}` | 无 | 产物元数据、来源 `run_id`/`step_id` 与文件大小 |
| **产物管理** | `GET /artifacts/{artifact_id}/content` | 无 | 以只读文件流下载产物本体 |
| **规划预演** | `POST /plans` | `{workflow, device?}` | 选型与递归扁平化后的 `ExecutionPlan`、合法候选与排除原因 |
| **提交运行** | `POST /runs` | `Workflow` JSON（含可选 `auto_pull`）+ 可选 `Idempotency-Key` 头 | 首次提交返 `202 Accepted`（初始状态为 `pulling` 或 `queued`）；同幂等键同 `request_hash` 返 `200 OK`，同键异请求返 `409 IDEMPOTENCY_CONFLICT` |
| **运行详情** | `GET /runs/{run_id}` | 无 | 始终返 `200 OK`，包含运行总状态、各扁平 `Step` 状态、`cache_hit`、输出 `artifact_id`、观测指标与异步错误对象 |
| **运行事件流** | `GET /runs/{run_id}/events` | SSE（`text/event-stream`） | 实时推送前置 `pulling` 准备进度、步骤状态变更、后端进度事件与终态事件 |
| **取消运行** | `POST /runs/{run_id}/cancel` | 无 | 运行中/排队/拉取中返 `202 Accepted`；已 `cancelled` 幂等返 `200 OK`；其余终态返 `409 INVALID_STATE` |
| **单步重试** | `POST /runs/{run_id}/retry` | `{step_id, overrides?}` | 核验上游产物有效后返 `202 Accepted` 并创建独立单步新 `run_id`（`parent_run_id` 指向原运行） |
| **显式对账** | `POST /runs/{run_id}/reconcile` | `{action: "probe" \| "mark_failed"}` | 返 `200 OK` 与对账后的 Run/Step 状态及设备冻结状态 |
| **队列快照** | `GET /queue` | 无 | 运行中步骤、排队工作流与就绪步骤、等待时长、存活 Worker 与实时资源快照 |
| **产物清理** | `POST /gc` | `{max_age_days?, max_size_bytes?, dry_run?}` | 回收未受保护的过期产物、失效缓存与孤立物理文件，返回释放文件数与回收字节数 |

## 4. 统一结构化错误契约

所有同步拒绝与异步运行报错均使用统一 JSON 结构，不在底层隐式换方案或静默降质：

```json
{
  "code": "OUT_OF_MEMORY",
  "step_id": "gen",
  "message": "目标显存余量不足，无法完成推理执行。",
  "hint": "可切换至 low_vram 档位或更轻量量化变体后显式重试步骤 gen。",
  "retryable": true,
  "details": {}
}
```

### 4.1 同步 HTTP API 错误（请求提交与控制阶段直接返回）

| 标准错误码 | HTTP 状态码 | 典型触发场景 |
| --- | :---: | --- |
| `INVALID_INPUT` | `400` | 工作流成环、嵌套子工作流递归成环、引用不存在端口、非法参数值、非法原生 ComfyUI JSON、特征表示或维度不匹配 |
| `NOT_FOUND` | `404` | 请求的 `run_id`、`step_id`、`artifact_id`、`model_id`、`task_id` 或 `recipe_id` 不存在 |
| `NO_MATCH` | `422` | 无满足参数约束、CUDA 算力或平台硬件门槛的合法候选组合 |
| `BUDGET_EXCEEDED` | `422` | 静态估算显存或主机内存超出设备物理容量或用户硬预算，或硬预算下估算未知（如野生 ComfyUI 图） |
| `MISSING_RESOURCE` | `409` | 未开启 `auto_pull` 且缺权重/环境、缺失项无可用拉取源、或单步重试依赖的上游产物已被 GC 清理 |
| `IDEMPOTENCY_CONFLICT` | `409` | 相同 `Idempotency-Key` 对应不同的规范化请求体摘要 |
| `INVALID_STATE` | `409` | 对非法的当前状态执行控制操作（如取消已成功运行、对非 `unknown` 运行发起对账、对非失败/取消步骤重试） |
| `UNKNOWN_STATE` | `409` | 目标设备因既有 `unknown` 运行处于冻结态，拒绝派发或需先完成显式对账 |

### 4.2 异步运行终态错误（写入 `runs.error_json` 与 `run_steps.error_json`）

运行受理返 `202 Accepted` 后进入异步执行；后续故障记录在运行与步骤对象的 `error` 字段中，查询 `GET /runs/{run_id}` 始终返回 HTTP `200 OK`。

| 标准错误码 | 典型触发场景 | 默认 `retryable` |
| --- | --- | :---: |
| `MISSING_RESOURCE` | `pulling` 阶段环境构建、权重下载或摘要校验失败，或执行前冻结资源/ComfyUI 本地节点与权重缺失 | `true` |
| `OUT_OF_MEMORY` | 推理执行中途发生显存溢出 | `true` |
| `BACKEND_FAILED` | 外部引擎返回执行错误、子进程异常崩溃或调用超时 | `true` |
| `INVALID_OUTPUT` | 产物文件缺失、损坏、尺寸/倍率/帧数或张量形状未通过验收 | `true` |
| `CANCELLED` | 调用方主动取消（独立于故障统计，支持针对目标步骤显式重试） | `true` |
| `UNKNOWN_STATE` | 外部异步请求发出后服务中断导致结果未明，设备已冻结待显式对账 | `false` |
