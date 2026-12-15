# Package & Manifest Reference

本文档定义 Cast Runtime 的静态声明目录结构与 YAML 清单契约，覆盖统一静态声明中心 `registry/`（产物类型 `artifacts/`、隔离环境 `envs/`、按引擎拆分的模型资产 `models/` 与语义任务文件夹 `tasks/`）、根目录运行配置 `runtime.yaml` 以及后端包 `backends/`；对应架构背景见 [Registry and Packaging](../architecture/registry-and-packaging.md) 与 [Planner and Policy](../architecture/planner-and-policy.md)。

静态声明中心与后端声明只记录客观能力、物理权重、硬件门槛与资源规格，禁止写入调度偏好或选型优先级。

## 1. 目录组织约定

```text
runtime.yaml                            主服务默认运行配置（监听地址、目标单卡、存储根目录、空闲超时）
registry/
  artifacts/
    builtin.yaml                        7 种内置基础 Artifact 类型定义表
    custom/<name>.yaml                  可选自定义科研命名子类型声明
  envs/<env_profile_id>/
    env.yaml                            隔离环境声明（引擎版本、Python 版本、源码与插件锁、权重挂载）
    pyproject.toml                      uv 项目描述文件
    uv.lock                             锁定的 Python 依赖文件
  models/<model_id>/
    README.md                           可选的模型家族说明
    weights.yaml                        模型家族纯权重清单（全部官方精度/量化变体、文件角色与硬件门槛）
    <engine>-<workflow>.yaml            独立引擎黑盒声明（单流程可简写为 <engine>.yaml，每文件对应 1 个 operation × 多权重选择）
    <engine>-<workflow>.api.json        ComfyUI 引擎配套纯拓扑节点图（紧挨对应 YAML 存放，零硬编码权重文件名）
  tasks/<task_slug>/
    task.yaml                           外部语义契约（端口、全可 auto 公共参数词典、验收规则）
    recipes/<recipe_id>.yaml            该语义下的组装配方（绑定多选型或拼接多步原子黑盒，可标 colocate: in_process）
  tasks/comfyui-workflow/
    task.yaml                           内置原生 ComfyUI 透传任务声明（直接运行外部任意 workflow.api.json）
backends/<backend_id>/
  README.md                             后端适配说明、原生原子工具清单、未适配项与局限
  backend.yaml                          后端声明（基准引擎版本、默认环境、工具与选项白名单）
  tools.py                              后端原生原子工具桥接实现
```

---

## 2. 模型家族权重清单（`registry/models/<model_id>/weights.yaml`）

每个模型家族维护一份 `weights.yaml`，统一管理该家族全部官方权重变体（不同量化精度、单文件打包版、分体多文件版或附属/拆件权重）；目录内禁止存放大权重本体或认证令牌。

### 2.1 顶层约束

| 字段 | 必填 | 说明 |
| --- | :---: | --- |
| `schema_version` | 是 | 清单协议版本（当前为 `1`） |
| `model_id` | 是 | 模型家族唯一标识，与目录名一致（如 `z-image-turbo`、`sdxl-turbo`） |
| `package_version` | 是 | 模型包语义版本（如 `1.0.0`） |
| `description` | 对外发布必填 | 简短用途说明，仅供阅读，不参与路由或校验 |
| `variants` | 是 | 权重变体映射（无权重纯测试模型写 `{}`），键为模型家族内唯一的 `weight_variant` 名（如 `diffusers_bf16`、`comfyui_bf16`、`comfyui_int8`、`comfyui_nvfp4`） |

### 2.2 `variants.<variant_id>`（权重变体与文件角色）

| 字段 | 必填 | 说明 |
| --- | :---: | --- |
| `source` | 是 | 上游来源类型（`huggingface`、`direct_url`）与 `repo_id` 或 `url` |
| `revision` | 是 | 锁定的具体提交号或不可变标签，禁止使用浮动的 `main` / `latest` |
| `root_dir` | 否 | 目录加载型模型（如 Diffusers `from_pretrained`）在共享权重根目录下的相对目录路径 |
| `hardware_requirements` | 否 | 该权重量化格式的客观硬件门槛（如 Blackwell NVFP4 声明 `min_compute_capability: "10.0"`） |
| `files` | 是 | 文件列表，每项包含 `remote_path`、`target_path`、可选 `role`（语义角色，如 `unet`、`clip`、`vae`、`checkpoint`、`upscale_model`，供引擎黑盒按角色自动注入节点）、`size_bytes` 与 `sha256`（裸 URL 必填） |

---

## 3. 最小引擎黑盒声明（`registry/models/<model_id>/<engine>-<workflow>.yaml`）

模型目录下除 `weights.yaml` 外的每个 `*.yaml` 文件（推荐以 `<engine>-<workflow>.yaml` 命名，单流程可简写为 `<engine>.yaml`）均代表一个扁平独立的 `Model × Engine` 执行单元，每个文件对应**单一 `operation`** 及该引擎工作流支持的多种权重选择。同一模型目录可通过多个 YAML 文件提供多个 `operation`（如 `diffusers-generate.yaml`、`diffusers-img2img.yaml`、细粒度拆件 `diffusers-encode.yaml`）或同一引擎下的不同打包形态（如 `comfyui-generate.yaml` 分体图与 `comfyui-aio.yaml` 单文件打包图），全部共享同目录的 `weights.yaml`。

| 字段 | 必填 | 说明 |
| --- | :---: | --- |
| `schema_version` | 是 | 清单协议版本 |
| `model_id` | 是 | 所属模型家族标识，须与目录名一致 |
| `unit_id` | 是 | 该引擎黑盒单元唯一标识（如 `z-image-turbo@comfyui-generate`、`z-image-turbo@diffusers-generate`） |
| `operation` | 是 | 本文件承载的操作名（如 `generate`、`upscale`、`encode_text`、`decode_vae`） |
| `backend` | 是 | 所属后端标识（如 `diffusers`、`comfyui`、`lightx2v`） |
| `backend_version` | 是 | 所需后端的兼容版本范围（如 `>=0.36.0,<1.0.0`），非锁死版本 |
| `env_profile` | 否 | 显式绑定的隔离环境标识；省略时自动继承所属后端的 `default_env_profile` |
| `hardware_requirements` | 否 | 该引擎工作流附加的客观硬件要求（如平台或最低算力），与所属后端及选中权重变体的要求合并校验 |
| `inputs` / `outputs` | 是 | 本操作的输入输出端口定义（引用 `registry/artifacts/` 中定义的 `artifact_type` 与内置命名验收规则） |
| `params` | 是 | 本操作对外统一的推理参数定义（含类型、范围、默认值、`multiple_of`、是否允许 `auto`）；采用标准通用参数名（如 `steps`） |
| `options` | 是 | 后端专属运行选项白名单（如 Diffusers 的 `torch_dtype`、`cpu_offload`、`vae_tiling`，ComfyUI 的 `vram_mode`），标明生命周期作用域（`launch` / `init` / `request`） |
| `backend_binding` | Diffusers / LightX2V 必填 | 后端加载与参数翻译配置：如 `pipeline_cls`、`load_mode`（`pretrained` / `single_file`）、`scheduler_cls`、`param_aliases`（将对外统一参数名如 `steps` 翻译为后端原生名 `num_inference_steps`） |
| `template` | ComfyUI 必填 | ComfyUI 节点图配置：`path`（同目录相对路径如 `comfyui-generate.api.json`，或直接内嵌 `graph` 对象）、`required_nodes`、`weight_role_mapping`（将 `weights.yaml` 的文件 `role` 自动映射到对应节点字段与模型子目录）、`input_node_mapping`、`output_node_mapping`、`param_node_mapping` 与可选静态 `node_overrides` |
| `weight_variants` | 是 | 本工作流兼容的权重变体映射（键为引用 `weights.yaml` 中的变体名，或以列表组合引用主权重与附属权重；无权重操作写 `{}`）。每项包含该权重变体下的 `profiles`（命名运行档位及其 `options` 与冷启动 `resource_estimate`）及可选 `param_overrides` |

注册表加载器会自动把每个引擎黑盒文件按 `weight_variants` 展开为独立的规范化候选（`implementation_id` 形如 `<unit_id>:<weight_variant>`），并按角色自动推导 `required_models` 与节点覆盖，纳入 `config_or_template_hash` 保障缓存隔离。

---

## 4. 语义任务文件夹（`registry/tasks/<task_slug>/`）

每个外部语义任务占据独立文件夹，分为**语义契约 `task.yaml`** 与**组装配方 `recipes/*.yaml`** 两部分。科研私有操作无需归入任何公共任务，可直接通过 `model + operation` 调用。

### 4.1 外部语义契约（`registry/tasks/<task_slug>/task.yaml`）

| 字段 | 必填 | 说明 |
| --- | :---: | --- |
| `schema_version` | 是 | 清单协议版本 |
| `task_id` | 是 | 带版本的语义任务唯一标识（如 `text-to-image@1`、`image-super-resolution@1`、`comfyui-workflow@1`） |
| `description` | 是 | 任务语义描述与交付约定，供人类与上层智能体理解 |
| `mode` | 否 | 默认为 `declarative`（由 `recipes/` 组装）；内置 ComfyUI 透传任务声明为 `comfyui_passthrough` |
| `inputs` / `outputs` | 是 | 标准输入输出端口的 `artifact_type` 契约 |
| `params` | 是 | 跨模型统一公共参数词典（定义参数名、类型、宽松合法范围与是否必填）；**除必填项外一律不写死默认值**，全部默认留白（`allow_auto: true`），由选中模型的 `operation` 默认值或策略在选型后落定 |
| `acceptance_rules` | 是 | 内置命名机械校验器列表（如 `image_readable`、`image_scale_matches`） |

### 4.2 任务配方（`registry/tasks/<task_slug>/recipes/<recipe_id>.yaml`）

配方描述完成某语义任务的一种可行组装方式：既可将单个模型在多引擎、多量化上的候选聚合为单步多选型配方，也可将多个细粒度原子黑盒拼装成多步子流程。

| 字段 | 必填 | 说明 |
| --- | :---: | --- |
| `schema_version` | 是 | 清单协议版本 |
| `recipe_id` | 是 | 任务文件夹内唯一配方标识（如 `z-image-turbo`、`sdxl-turbo`） |
| `task` | 是 | 归属的 `task_id`，须与所在任务文件夹一致 |
| `description` | 否 | 配方说明 |
| `colocate` | 否 | 进程协同约束，可选 `none`（默认，文件边界）或 `in_process`（多步配方约束在同一引擎常驻进程内直传中间张量句柄，不强制跨进程落盘） |
| `steps` | 是 | 配方内部有向无环步骤列表（单步或多步）。每步包含 `step_id`、可选 `inputs` 连线、`candidates` 选择器列表（指定 `{model, operation, backend?, unit_id?, weight_variant?}`，缺省维度自动展开为全部合法变体）以及可选固定 `param_overrides` |
| `outputs` | 是 | 将配方内部步骤端口映射到任务对外 `outputs` 端口（如 `image: { from: gen.image }`） |

### 4.3 内置原生 ComfyUI 透传任务（`registry/tasks/comfyui-workflow/task.yaml`）

`comfyui-workflow@1` 直接承接用户从 ComfyUI 导出的任意原生 `workflow.api.json`，无需预注册静态模板包：

| 参数 / 端口 | 必填 | 说明 |
| --- | :---: | --- |
| `inputs` | 否 | 任意命名的上游产物端口，配合 `input_node_mapping` 上传并注入图中对应 `LoadImage` 节点 |
| `params.workflow_api_json` | 是 | 原生 ComfyUI API JSON 对象（CLI 亦支持传本地 `.json` 文件路径并自动读取） |
| `params.node_overrides` | 否 | 动态节点字段覆写映射（如 `{"4": {"text": "..."}, "8": {"seed": 42}}`） |
| `params.input_node_mapping` | 否 | 输入端口名到 ComfyUI `{node_id, field}` 的映射 |
| `params.output_node_mapping` | 否 | 对外输出端口名到 ComfyUI `{node_id, field?, index?, expected_width?, expected_height?}` 的映射；省略时按图中输出节点自动收集结果 |
| `options.vram_mode` | 否 | ComfyUI 启动显存档位（`default` / `lowvram`） |
| `options.env_profile` | 否 | 可选指定目标 ComfyUI 隔离环境（默认继承 `comfyui` 后端的 `default_env_profile`） |

---

## 5. 后端声明（`backends/<backend_id>/backend.yaml`）

后端与模型同为一等注册实体，锁定基准引擎版本、默认隔离环境与对外开放的原子工具白名单。

| 字段 | 必填 | 说明 |
| --- | :---: | --- |
| `schema_version` | 是 | 清单协议版本 |
| `backend_id` | 是 | 后端唯一标识，与目录名一致（如 `diffusers`、`comfyui`、`lightx2v`） |
| `adapter` | 是 | 绑定的工具桥接模块标识 |
| `engine_version` | 是 | 默认环境对应的上游引擎版本，供未单独声明版本的环境包回退校验 |
| `default_env_profile` | 是 | 后端默认隔离环境标识（如 `diffusers-base`、`comfyui-base`） |
| `hardware_requirements` | 是 | 后端最低平台、架构、加速器与显存门槛 |
| `tools` | 是 | 对外开放的原生原子工具列表与参数 Schema（见 [Backend & Process Tools Reference](./backend-tools.md)） |
| `capabilities` | 是 | 显式布尔能力声明（如外部显存释放、优雅中断、节点自检、步进进度回调、`in_process_handoff` 同进程内存/显存直传能力） |

---

## 6. 隔离环境包（`registry/envs/<env_profile_id>/env.yaml`）

把引擎版本、Python 版本、`uv` 依赖锁以及带插件引擎的源码与插件提交号打包锁定。隔离环境的构建与校验仅在 `cast pull` 或主服务前置 `pulling` 阶段执行（按目标资源加本地文件锁），运行期 `worker_start` 仅核验已就绪环境并拉起子进程。

| 字段 | 必填 | 说明 |
| --- | :---: | --- |
| `env_profile_id` | 是 | 环境包唯一标识，与目录名一致（如 `diffusers-base`、`comfyui-base`） |
| `backend_id` | 是 | 所属后端标识 |
| `engine_version` | 否 | 该隔离环境实际锁定的上游引擎版本（如 `"0.43.0"`、`"0.48.0"`）；存在时优先用于校验模型 `backend_version` 兼容范围，省略时回退所属后端的 `engine_version` |
| `python_version` | 是 | 锁定的 Python 版本（如 `"3.12"`） |
| `pyproject_toml` | 是 | 指向同目录 `pyproject.toml` |
| `uv_lock` | 是 | 指向同目录 `uv.lock`（参与计算 `env_lock_hash`） |
| `engine_source` | 按后端 | 锁定的引擎仓库地址与精确提交号或标签 |
| `plugins` | 否 | 锁定的插件列表，每项指定仓库地址与精确提交号 |
| `shared_weights_mount` | 是 | 挂载全局只读共享权重目录的方式（环境变量或 ComfyUI `--extra-model-paths-config` 目录映射） |

`registry/artifacts/` 的产物类型声明格式与 7 种内置基础种类定义见 [Artifacts Reference](./artifacts.md)。
