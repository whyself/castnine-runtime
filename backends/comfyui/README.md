---
date: 2026-12-15
code:
  - backends/comfyui/backend.yaml
  - backends/comfyui/tools.py
---

# ComfyUI

## 是什么

ComfyUI 是视觉生成与复原领域事实上的节点工作流生态后端（主仓及常用管理工具采用 `GPL-3.0`），在 Cast Runtime 中承担社区工作流与自定义节点兼容角色，使既有验证通过的节点图可直接纳入统一调度与跨后端接力。

桥接采用零源码侵入的独立受管服务进程方式接入：由主服务在锁定的隔离环境模板（含指定 Python 版本、ComfyUI 本体版本、插件提交号与 `uv` 依赖锁）下启动独占本地端口的 ComfyUI 子进程，并通过命令行挂载只读共享权重目录，全程仅经由官方 HTTP 与 WebSocket 接口通信，避免同进程导入与源码复制以降低 `GPL-3.0` 耦合风险（整体托管契约见 [Worker and Backends](../../docs/architecture/worker-and-backends.md)，通用工具信封与进程工具见 [Backend & Process Tools Reference](../../docs/reference/backend-tools.md)）。

## 适配能力

以声明式原生原子工具集合向执行器与决策中枢暴露能力（并为 Demo 静态规则提供默认确定性调用序列）：

### 原生原子工具清单

| 工具名 | 关键入参 | 返回结果摘要 | 说明 |
| --- | --- | --- | --- |
| `comfyui_check_ready` | `worker_id`、`required_nodes`、`required_models`（按模型目录分组，如 `checkpoints`、`diffusion_models`） | `ready`、`missing_nodes`、`missing_models`、`system_stats` | 调用 `GET /object_info`、`GET /models/{folder}` 与 `GET /system_stats`，在提交图前精准拦截缺失插件或权重 |
| `comfyui_upload_asset` | `worker_id`、`local_path`、`asset_type`（`image` 等） | `remote_name`、`subfolder`、`type` | 调用 `POST /upload/image`（或受管输入目录映射）将上游只读产物送入 ComfyUI 可读位置 |
| `comfyui_submit_prompt` | `worker_id`、`prompt_id`、`workflow_api_json`、`client_id` | `prompt_id`、`external_job_id`、`queue_number` | 执行器先生成规范小写带连字符 UUID 作为 `prompt_id` 并持久化至 `run_steps.external_job_id`，再调用 `POST /prompt` 传入该 `prompt_id` 提交节点图，缩小断线无 ID 窗口 |
| `comfyui_await_prompt` | `worker_id`、`prompt_id`、`client_id` | `external_status`、`output_refs`、`node_timings`、`error_details` | 监听 `WS /ws` 进度与节点事件，断线时结合 `GET /queue` 与 `GET /history/{prompt_id}` 对账并返回输出引用列表（执行器依据 `external_status` 判定成败，不能仅凭信封 `status=ok` 视为成功） |
| `comfyui_fetch_outputs` | `worker_id`、`output_refs`、`port_mapping`、`output_dir` | `outputs`（端口名 → 临时文件路径） | 调用 `GET /view` 拉取产出文件到指定临时目录，按端口名交回执行器验收 |
| `comfyui_free` | `worker_id`、`unload_models`、`free_memory` | `accepted` | 调用 `POST /free` 请求卸载模型与清理缓存；`accepted=true` 仅代表请求已受理，是否彻底释放由上层决策中枢结合底层显存探针复核，有残留时下发 `worker_terminate` |
| `comfyui_interrupt` | `worker_id`、`prompt_id` | `deleted_from_queue`、`interrupted`、`stopped` | 先按目标 `prompt_id` 调用 `POST /queue`（`delete`）移除尚未开始执行的待跑项，再针对运行中任务调用 `POST /interrupt`，随后结合队列/历史核实目标已停止；若 `stopped=false` 则由上层决策中枢下发 `worker_terminate` 兜底 |

### Demo 静态规则默认工具序列

1. 目标环境模板与启动显存档位（`worker_config_hash`）对应的 Worker 未存活，或已有 Worker 的启动显存档位不匹配 → 按需先释放/终止旧 Worker，再执行 `worker_start`（附 `--port`、`--extra-model-paths-config`、`--cache-none` 与选定显存档位参数）；
2. 其他 Worker 占显存 → 对旧 Worker 发对应释放工具，探针核查显存仍不足时再发 `worker_terminate`；
3. 服务首次就绪或切换模板 → `comfyui_check_ready`；
4. 有本地输入素材 → `comfyui_upload_asset`；
5. 提交并等待完成 → `comfyui_submit_prompt` → `comfyui_await_prompt` → `comfyui_fetch_outputs` → 执行器验收全部临时产物并单事务发布只读 `Artifact`。

### 核心覆盖范围

- **受管独占进程与外部多环境隔离**：通过 `--extra-model-paths-config` 复用全局只读权重目录；存在 Python 版本或插件依赖冲突的工作流模板各自归属独立环境模板目录，运行时通过切换不同受管子进程补齐 ComfyUI 单进程缺失的多环境隔离。启动默认附加 `--cache-none`，确保由 Cast 的 `step_cache` 统一掌管结果缓存与 `--no-cache` 强制重算语义。
- **启动级与节点级显存优化透传**：支持按规划器选定结果透传官方低显存启动档位（普通档默认省略显存参数，低显存档按锁定版本支持的 `--lowvram` 等开关透传并纳入 `worker_config_hash`，档位变更需重启 Worker）以及模板中显式暴露的节点参数（如分块 VAE 解码或量化加载选项）。可选扩展生态（如 `ComfyUI-Manager` 在线装插件能力）不纳入基准隔离环境，所有节点均通过环境锁离线固定。

## 未适配

基于 ComfyUI 基础服务默认开放的官方接口，以下能力暂未桥接：

- **WebSocket 实时二进制预览帧（`PREVIEW_IMAGE` / `PREVIEW_IMAGE_WITH_METADATA`）**：ComfyUI 的 `/ws` 二进制协议原生推送采样中间预览帧，当前仅监听状态、节点与进度事件，未桥接预览帧用于过程内画质判断或自动早停。
- **遮罩上传（`POST /upload/mask`）与全量清空队列（`POST /queue` 的 `clear` 操作）**：ComfyUI 官方提供专用遮罩上传与整队列批量清空接口；Demo 首批基准以图生视频为主且按单 `prompt_id` 精准取消，暂未桥接这两类接口。

## 局限

- **严禁同进程导入与源码复制**：受 `GPL-3.0`（及桌面端 `AGPL-3.0`）协议边界约束，项目技术红线限定主服务与工具层仅通过独立子进程和 HTTP/WebSocket 网络协议与 ComfyUI 交互，禁止直接导入其 Python 模块或复制源码；实际对外分发时须另行核定开源许可义务。
- **受管子进程独占运行，不附着外部手动实例**：受管模型模板挂在 `registry/models/<model_id>/`（按权重角色动态注入节点，零硬编码权重），外部任意原生节点图通过内置任务 `comfyui-workflow@1` 透传执行（须走 `comfyui_check_ready` 校验本地节点与共享权重，不支持自动拉取未知权重）；系统始终连接自己拉起的受管子进程，不附着用户手动打开的外部 ComfyUI 进程。
- **单步骤黑盒粒度限制**：把多个模型合封进同一份 ComfyUI 模板图并挂在单个 `Step` 下时，Cast 无法在图内部做跨模型换模调度或局部单步重试，一旦后半段失败只能重跑整张模板图。
- **缺乏步内动态调参接口**：ComfyUI 官方外部 API 不支持在采样中途动态修改 KSampler 的剩余步数或引导强度，若需步内调质必须依赖专门的自定义节点。
- **社区插件显存泄漏与状态脆弱**：大量第三方自定义节点在 OOM 或 `/free` 之后仍会残留未归还显存，必须依赖底层显存探针复核与必要时的子进程终止兜底，跨环境切换也会带来额外启动耗时。
