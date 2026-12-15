---
date: 2026-12-15
code:
  - backends/lightx2v/backend.yaml
---

# LightX2V

## 是什么

LightX2V 是面向视频生成与视频复原的高性能原生推理后端（`Apache-2.0`）。在当前仓库中，`backends/lightx2v/backend.yaml` 仅作为面向 Linux 高显存视频加速环境的**声明型扩展后端协议**保留（尚未提供 `registry/envs/lightx2v-base/`、`backends/lightx2v/tools.py`、受管 Worker 入口或已注册模型，因此在当前本机注册表中状态为 `invalid` 且不参与本机真机验收）。

计划桥接方式采用零源码侵入的受管独立 Python Worker：由主服务在锁定的 `uv` 隔离环境中启动常驻子进程，壳内包装上游新版统一配置接口 `LightX2VPipeline(config)`、`pipe.generate(**request_params)` 与 `pipe.close()`（候选锁定上游提交 `5cd83015f06805ef02fc24bf7ed48df5203d2e9e`），并统一指向只读共享权重目录（整体 Worker 托管契约见 [Worker and Backends](../../docs/architecture/worker-and-backends.md)，通用工具信封与进程工具见 [Backend & Process Tools Reference](../../docs/reference/backend-tools.md)）。

## 适配能力

以声明式原生原子工具集合向执行器与决策中枢暴露能力（并为 Demo 静态规则提供默认确定性调用序列）：

### 原生原子工具清单

| 工具名 | 关键入参 | 返回结果摘要 | 说明 |
| --- | --- | --- | --- |
| `lightx2v_load` | `worker_id`、`model_path`、`model_cls`、`task`、`base_config_path`、`instance_fingerprint`、`init_options`（详见下方按模型划分的初始化字段） | `loaded_fingerprint`、`load_ms` | 若 Worker 当前已载入同一 `instance_fingerprint` 则直接返回复用；否则合并冻结原生配置与 `init_options`，构造 `LightX2VPipeline(config)` 加载模型 |
| `lightx2v_generate` | `worker_id`、`instance_fingerprint`、`request_params`（`seed`、`prompt`、`negative_prompt`、`image_path`、`video_path`、`size`、`num_frames`、`sr_ratio`、`match_target_size`、`task`）、`output_dir` | `outputs`（端口名 → 临时文件路径）、`infer_ms`、`steps_completed` | 核对当前热驻留指纹一致后由 Worker 在 `output_dir` 内生成 `save_result_path` 并调用 `pipe.generate(...)`，流式上报进度回调，完成后返回临时产物路径 |
| `lightx2v_release` | `worker_id` | `released`、`cleared_fingerprint` | 调用 `pipe.close()` 销毁生成器引用并清理 CUDA 缓存；是否需要进一步终止进程由上层决策中枢结合显存探针决定 |

### 参数阶段边界（首批基准模型）

- **初始化选项（`init_options`，实际生效值全部进入 `instance_fingerprint`）**：
  - 共同身份：`model_cls`、`model_variant`（按需）、`task`（固定时）、冻结 `weight_revision`、`env_lock_hash` 与 `config_or_template_hash`；
  - Wan2.2-TI2V-5B：`infer_steps`、`sample_guide_scale`、`enable_cfg`、`sample_shift`、`fps`、`self_attn_1_type`、`cross_attn_1_type`、`cpu_offload`、`offload_granularity`、`t5_cpu_offload`、`vae_cpu_offload`、`vae_offload_cache`（以及具体实现开放的组件级量化如 `dit_quant_scheme`）；
  - SeedVR2-3B：`sr_segment_length`、`infer_steps`、`fps`、`use_tiling_vae`、`cpu_offload`、`offload_granularity`、`color_fix`。
- **单次请求参数（`request_params`，不进入实例指纹，但影响结果的字段全部进入步骤缓存键）**：
  - `seed`（规划阶段明确解析）、`prompt`、`negative_prompt`、`image_path`、`video_path`、`size`（`[height, width]` 顺序）、`num_frames`、`sr_ratio`、`match_target_size`、`task`；
  - 模型对外采用与公共任务一致的统一参数名（如 `scale`、`guidance_scale`），在调用 LightX2V 管道前通过 `backend_binding.param_aliases` 翻译为上述原生字段（如 `sr_ratio`、`sample_guide_scale`）。
  - **SeedVR2 倍率映射约定**：上游 SeedVRRunner 的输出尺寸同时受 `sr_ratio` 与默认目标面积 `size` 影响；对严格倍率超分公共任务，适配器须同时按输入宽高与倍率计算目标 `size` 并设置 `match_target_size=true`（科研场景禁止额外裁剪或插值时显式关闭 `match_target_size` 并由内置尺寸校验器严格拦截）。

### Demo 静态规则默认工具序列

1. 目标环境与进程配置（`worker_config_hash`）对应的 Worker 未存活 → `worker_start`；
2. 其他 Worker 占显存 → 对旧 Worker 发对应释放工具，探针核查显存仍不足时再发 `worker_terminate`；
3. 目标 Worker 当前驻留了不同的 `instance_fingerprint` → 先 `lightx2v_release` 清理旧实例，再调用 `lightx2v_load`（指纹一致则跳过实现热复用）；
4. 执行推理 → `lightx2v_generate` → 执行器验收全部临时产物并单事务发布只读 `Artifact`。

### 核心覆盖范围

- **实例指纹与模型热复用**：将权重修订、原生配置摘要与上述初始化选项纳入实例指纹；连续请求仅变更提示词、随机种子或输入素材时直接复用常驻实例，跳过冷启动。
- **步内原生显存与加速优化**：按规划器选定结果合并原生配置，开启 CPU 卸载（含块级/模型级粒度及 T5、VAE 分项卸载）、组件离线量化、分块 VAE 解码与注意力算子选择。
- **步骤进度追踪与独立运行**：桥接上游进度回调向上汇报采样步数；不依赖 ComfyUI 或社区节点，可独立支撑纯原生与跨后端两条验收链路。

## 未适配

基于锁定候选提交（`5cd83015f06805ef02fc24bf7ed48df5203d2e9e`）已开放的上游接口，以下能力暂未桥接：

- **内置 HTTP 服务模式（`lightx2v.server`）**：LightX2V 自带独立 FastAPI 服务入口，Demo 通过受管 Python Worker 直接包装官方 Python API，未桥接该 HTTP 服务模式。
- **单步多卡序列并行配置**：LightX2V 原生支持 Ulysses 等多卡并行配置，Demo 专注单卡边界，暂未接入并行配置及多进程组清理逻辑。
- **LoRA 权重动态挂载配置**：LightX2V 原生开放了初始化阶段的 LoRA 挂载配置，Demo 首批基准用不到，暂未桥接。

## 局限

- **缺少步内动态调控接口**：LightX2V 上游主要提供进度回调，缺少步级张量读写、中途改引导强度或早停输出半成品的标准接口，不改上游源码无法直接支持推理中途动态调质。
- **缺少运行中优雅中断接口**：`LightX2VPipeline.generate()` 当前不提供中途优雅中断接口，运行中取消需通过终止受管 Worker 子进程完成，导致后续同模型请求重新承受进程重启与模型权重冷加载耗时。
- **无整份模型内存温暂存接口且初始化参数变更需重建**：单个 `LightX2VPipeline` 实例绑定单一初始化配置，不提供标准的整份模型退回主机内存温暂存接口；采样步数、引导强度、卸载粒度或量化方案等初始化参数变更后必须先释放再重新加载。
- **版本与算子强绑定**：LightX2V 迭代较快且部分加速算子（如 FP8 与特定注意力内核）强依赖具体显卡架构与 CUDA/PyTorch 版本，必须由后端声明严格锁定经实机验证的提交号与依赖锁；当前候选提交的本机 GPU 兼容性与显存表现须在适配阶段实测锁定。
