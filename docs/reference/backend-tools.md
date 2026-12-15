# Backend & Process Tools Reference

本文档定义 Cast Runtime Demo 版跨后端共用的底层原子工具协议，包含统一调用/回馈信封、独立硬件显存与内存探针格式以及通用进程管理工具；各具体后端开放的原生原子工具清单与默认调用序列归属在各自后端目录的 `README.md` 中，整体托管契约见 [Worker and Backends](../architecture/worker-and-backends.md)。

## 1. 统一工具调用、回馈与进度协议

每一条工具调用严格遵循 **“执行器校验参数与权限 → 底层执行单次原子操作 → 如实回馈结果唤醒执行器”** 的契约，底层不隐藏重试、降级或私自终止进程的决策。

### 调用输入
- `call_id`：单次工具调用唯一标识
- `tool`：已声明的工具名称（如 `worker_start`、`lightx2v_generate`、`comfyui_free`）
- `worker_id`：目标受管 Worker 标识（`worker_start` 除外）
- `run_id` / `step_id`：可选关联运行与步骤标识（执行器在途关联与进度转发使用；队列空闲清理等进程级操作可为空）
- `args`：符合该工具参数 Schema 的结构化入参
- `timeout_sec`：本次调用超时上限

### 回馈输出
- `call_id`、`tool`、`worker_id`（`worker_start` 失败时允许为 `null`）
- `status`：`ok` / `error`（`ok` 仅表示工具调用与底层通信成功并拿到结构化结果；`ready=false`、`external_status=failed`、`released=false`、`accepted=true` 等业务条件由执行器结合硬件探针解释决定后续动作）
- `duration_ms`：本次工具实际耗时
- `result`：工具声明的结构化返回数据（成功时填写）
- `error`：标准结构化错误（失败时填写，见 [API & CLI Reference](./api-and-cli.md#4-统一结构化错误契约)）

### 进度事件与超时处置
- **异步进度事件**：长时间运行的推理或拉取操作通过统一最小事件对象向执行器上报进度（`run_id`、`step_id`、`current`、`total`、`message`），经主服务转发给 SSE 订阅端。
- **超时与迟到回馈**：调用超时或任务已进入 `cancelling` 后，执行器标记该 `call_id` 失效并丢弃后续迟到的业务回馈；在释放单卡执行权前，执行器仍须确认对应推理已停止或通过 `worker_terminate` 清理受管进程。

---

## 2. 独立硬件显存与内存观测（Read-only Probe）

由独立底层探针（NVIDIA NVML + 系统内存接口）直接采集并上报给上层决策中枢，不属于某一个后端工具：

- `sampled_at`：采样时间戳
- `device_id`：绑定目标单卡标识（如 `cuda:0`）
- `device_name`：显卡型号
- `compute_capability`：CUDA 算力版本（如 `"12.0"`、`"8.9"`，无法采集时为 `null`）
- `vram_total_mib` / `vram_used_mib` / `vram_free_mib`：显存总量、已用与实时可用量（无法采集时标为 `null`，不伪造）
- `host_ram_total_mib` / `host_ram_available_mib`：主机总内存与可用内存
- `alive_workers`：当前受管存活 Worker 列表（含 `worker_id`、`backend_id`、`env_profile_id`、`worker_config_hash`、`pid`、`loaded_fingerprint`、`state`）

---

## 3. 通用进程管理工具（Process Manager Tools）

所有后端共用的底层子进程生命周期原子工具：

| 工具名 | 必填入参 | 返回结果摘要 | 说明 |
| --- | --- | --- | --- |
| `worker_start` | `backend_id`、`env_profile_id`、`device_id`、`worker_config_hash`、`launch_args?` | `worker_id`、`pid`、`endpoint`（本地端口或 IPC 通道） | 核验目标隔离环境已由 `cast pull` 或前置 `pulling` 构建就绪（不在运行期现场装包），拉起受管子进程并通过 `CUDA_VISIBLE_DEVICES` 绑定目标单卡、挂载只读共享权重目录 |
| `worker_probe` | `worker_id` | `alive`、`healthy`、`worker_config_hash`、`loaded_fingerprint`、`uptime_sec` | 检查子进程存活、控制通道可达性与当前驻留配置与实例指纹 |
| `worker_terminate` | `worker_id`、`grace_sec?` | `terminated`、`exit_code` | 优雅关闭目标 Worker 进程树，超时后强制终止整个进程树以确保无孤儿 GPU 进程残留 |

---

## 4. 各后端原生原子工具入口

具体后端开放的原生原子工具、参数边界、默认工具序列与未适配项统一维护在各后端目录的 `README.md`：

- **[Diffusers](../../backends/diffusers/README.md)**（Demo 首批真机原生后端）
- **[ComfyUI](../../backends/comfyui/README.md)**（Demo 首批真机节点工作流后端）
- **[LightX2V](../../backends/lightx2v/README.md)**（面向 Linux 高显存环境的视频加速扩展后端）
