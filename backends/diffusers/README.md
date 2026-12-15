---
date: 2026-12-15
code:
  - backends/diffusers/backend.yaml
  - backends/diffusers/tools.py
  - backends/diffusers/worker_entry.py
---

# Diffusers

## 是什么

Diffusers 是基于 PyTorch 与 Hugging Face `diffusers` 生态的标准化原生扩散推理后端（`Apache-2.0`），在 Cast Runtime Demo 版中承担主力原生图像生成角色（当前仓库已注册 `sdxl-turbo` 与 `z-image-turbo` 两套文生图原子黑盒，适配器本身亦支持图生图/编辑类 `image_path` 透传），依托 PyTorch 官方预编译生态跨 Windows 与 Linux 开箱运行，无需本地编译专用 CUDA 扩展。

桥接采用零源码侵入的受管独立 Python Worker 方式接入：由主服务在锁定的 `uv` 隔离环境中启动常驻子进程，壳内包装官方 `DiffusionPipeline` 生命周期（按配置加载与挂载卸载策略 → 热复用推理 → 显式释放），并统一指向只读共享权重缓存目录（整体 Worker 托管契约见 [Worker and Backends](../../docs/architecture/worker-and-backends.md)，通用工具信封与进程工具见 [Backend & Process Tools Reference](../../docs/reference/backend-tools.md)）。

## 适配能力

以声明式原生原子工具集合向执行器与决策中枢暴露能力（并为 Demo 静态规则提供默认确定性调用序列）：

### 原生原子工具清单

| 工具名 | 关键入参 | 返回结果摘要 | 说明 |
| --- | --- | --- | --- |
| `diffusers_load` | `worker_id`、`model_path`、`config_dir?`、`pipeline_cls`、`instance_fingerprint`、`init_options`（`torch_dtype`、`variant`、`cpu_offload`、`vae_tiling`、`vae_slicing`、`attention_slicing` 等） | `loaded_fingerprint`、`load_ms`、`reused` | 若 Worker 当前已载入同一 `instance_fingerprint` 则直接返回复用；否则按锁定参数加载 `DiffusionPipeline`（支持分组件目录与 `from_single_file(..., config=config_dir, local_files_only=True)` 单文件共享权重）并应用显存优化开关 |
| `diffusers_generate` | `worker_id`、`instance_fingerprint`、`request_params`（`prompt`、`negative_prompt`、`image_path`、`seed`、`num_inference_steps`、`guidance_scale`、`width`、`height`、`strength` 等）、`output_dir`、`output_delivery?`（`artifact` / `in_process` / `both`）、`input_handles?` | `outputs`（落盘端口 → 临时文件路径）、`inproc_handles`（直传端口 → 结构化句柄与轻量元数据）、`infer_ms`、`steps_completed` | 核对热驻留指纹一致后，优先从 `input_handles` 直接取回进程内对象（缺省时读取 `image_path`），按整数 `seed` 重新构造本次专属 `torch.Generator` 并执行推理；按 `output_delivery` 将结果落盘到 `output_dir` 和/或存入 Worker 内存句柄表返回轻量句柄 |
| `diffusers_drop_handles` | `worker_id`、`handle_ids` | `dropped_count` | 在最后一个消费者完成、步骤失败或 Run 取消后，从受管 Worker 进程内句柄表中移除对应内存/显存对象引用并回收显存缓存；与 `diffusers_release` 生命周期独立 |
| `diffusers_cancel` | `worker_id`、`call_id` | `accepted`、`cooperative` | 在 `diffusers_generate` 运行期间由执行器并发投递取消标记；支持回调中断的管道在 `callback_on_step_end` 中置 `pipe._interrupt = True`，取消后严禁发布返回图像或写入缓存，不支持或超时由执行器下发 `worker_terminate` 兜底 |
| `diffusers_release` | `worker_id` | `released`、`cleared_fingerprint` | 仅在 Worker 壳内移除当前模型管道引用、触发垃圾回收并清理 CUDA 缓存，**保留**句柄表中仍被下游依赖的进程内对象以支持同进程跨模型直传（`load A → generate A → release A → load B → generate B → drop_handles`）；Worker 退出时全部句柄自然失效 |

### 参数阶段边界

- **初始化选项（`init_options`，实际生效值全部进入 `instance_fingerprint`）**：
  - 共同身份：`pipeline_cls`、冻结 `weight_revision`、`env_lock_hash` 与 `config_or_template_hash`；
  - 精度与显存选项：`torch_dtype`（如 `bf16` / `fp16`）、`variant`（如 `fp16`）、`cpu_offload`（`none` / `model` / `sequential`，调用卸载前不先整体搬到 CUDA）、`vae_tiling` / `vae_slicing`（在支持该能力的 VAE 上调用 `pipe.vae.enable_tiling()` / `pipe.vae.enable_slicing()`）、`attention_slicing`（仅在未用 SDPA 或显存极端吃紧时按需启用）。
- **单次请求参数（`request_params`，不进入实例指纹，影响结果的字段全部进入步骤缓存键）**：
  - 整数 `seed`（规划阶段仅解析并冻结整数，由 Worker 每次生成现场重新构造 `torch.Generator(device="cpu").manual_seed(seed)`，热复用管道时禁止复用上一请求的 Generator）、`prompt`、`negative_prompt`、`image_path`（由 Worker 解码为管道接受的 `image` 输入）、`num_inference_steps`、`guidance_scale`、`width`、`height`、`strength` 等；
  - 模型对外采用与公共任务一致的统一参数名（如 `steps`、`guidance_scale`），仅在调用 Diffusers 管道前通过 `backend_binding.param_aliases` 翻译为管道原生字段（如 `num_inference_steps`）。

### Demo 静态规则默认工具序列

1. 目标环境与进程配置（`worker_config_hash`）对应的 Worker 未存活 → `worker_start`；
2. 其他 Worker 占显存 → 对旧 Worker 发对应释放工具，探针核查显存仍不足时再发 `worker_terminate`；
3. 目标 Worker 当前驻留了不同的 `instance_fingerprint` → 先 `diffusers_release` 清理旧管道，再调用 `diffusers_load`（指纹一致则跳过实现热复用）；
4. 执行推理 → `diffusers_generate` → 执行器验收全部临时产物并单事务发布只读 `Artifact`。

### 核心覆盖范围

- **跨平台开箱运行与模型热复用**：直接复用官方 PyTorch + `diffusers` 预编译依赖，在 Windows 与 Linux 单卡环境下均可稳定运行；连续请求仅变更提示词、随机种子、采样步数、引导强度或输入素材时直接复用显存中常驻管道，跳过冷加载。
- **内置显存管理透传**：按规划器选定结果透传官方模型级卸载（`enable_model_cpu_offload`）、顺序卸载（`enable_sequential_cpu_offload`）以及 VAE 级分块/切片（`pipe.vae.enable_tiling()`、`pipe.vae.enable_slicing()`），以在中等显存单卡上承接大参数量扩散模型推理（具体峰值内存与耗时受主机可用内存与模型磁盘精度影响）。
- **步级进度与协作式中断**：对支持 `callback_on_step_end` 的管道上报每步采样进度，并在收到并发 `diffusers_cancel` 工具信号后于当前采样步结束后置 `pipe._interrupt = True` 中止剩余去噪（取消后丢弃可能生成的解码图且不写入缓存）；不支持回调中断的管道在取消时直接由执行器通过 `worker_terminate` 回收。

## 未适配

基于上游 `diffusers` 已开放的官方接口，以下能力暂未桥接：

- **外挂权重与条件插件动态加载（`load_lora_weights`、`load_ip_adapter`、`ControlNet` 多条件组合）**：Demo 首版聚焦单管道稳定推理与跨后端接力，暂未桥接运行时动态叠挂 LoRA 或多路控制网络。
- **算子图编译与在线量化配置（`torch.compile`、`BitsAndBytesConfig`、`TorchAoConfig`）**：上游提供编译加速与在线 4/8-bit 量化接口，因编译预热长且平台兼容性差异大，暂未纳入 Demo 白名单。
- **多卡分布式加载（`device_map="balanced"` 与并行推理）**：Demo 严格限定单卡边界，暂未接入多卡切分接口。

## 局限

- **缺少专用极端加速内核**：与针对特定视频大模型深度定制的 C++/CUDA 推理引擎相比，通用 PyTorch/`diffusers` 路径在超长视频推理上的极限吞吐偏低。
- **依赖版本隔离成本**：前沿新模型往往要求升级 `diffusers` 或 `transformers` 主版本，存在版本冲突的模型需拆建独立的 `env_profile` 虚拟环境与受管 Worker。
- **强卸载带来耗时权衡**：开启 `sequential` 卸载虽可显著压低峰值显存，但频繁的主机内存与显存间权重搬运会明显拉长单步推理延迟，且不包含将整份模型温暂存至内存再秒级回迁的零残留通用接口。
- **协作式取消存在管道与单步粒度限制**：部分管道不支持 `callback_on_step_end`，且 SDXL 触发 `pipe._interrupt = True` 跳过剩余去噪后仍可能继续执行 VAE 解码（或单步模型在唯一去噪完成后才触发回调）；执行器在取消状态下严禁发布此类产物或写缓存，超时或不支持协作取消时由 `worker_terminate` 兜底。
