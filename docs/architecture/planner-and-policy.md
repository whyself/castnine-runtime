---
date: 2026-12-15
code:
  - src/cast_runtime/planner/planner.py
  - src/cast_runtime/planner/policy.py
  - src/cast_runtime/planner/static_policy.py
---

# Planner and Policy

## 是什么

Cast Runtime 在工作流入队前负责选型、递归扁平化与冻结配方的统一规划与策略仲裁层。它接收调用方提交的声明式 `Workflow`（含 `Task` 语义节点、嵌套子 `Workflow` / `Recipe`、直接 `Model + Operation` 黑盒与原生 `comfyui-workflow` 步骤）及 `Quality / Budget` 约束，结合只读上下文快照（含硬件显存、内存、CUDA 算力与历史执行记录），将所有留白为 `auto` 的选型与参数解析并摊平为不可变、纯由最小 `Model × Engine` 原子黑盒组成的 `ExecutionPlan`。

```mermaid
flowchart TD
    W["声明式 Workflow<br/>Task / Recipe / Model+Op / 子 Workflow<br/>Quality / Budget"]
    C["只读上下文快照<br/>合法黑盒与配方、硬件显存/内存/算力、历史记录、队列视图"]

    subgraph planner["统一规划器（入队前）"]
        P1["1. 候选展开与硬件/预算硬过滤"]
        S["2. 策略实现（可插拔）<br/>静态规则 / 优化算法 / 推理智能体<br/>选定配方、黑盒、量化变体并填补 auto"]
        P2["3. 递归扁平化（Flatten）<br/>展开嵌套子工作流与多步配方，重连端口"]
        P3["4. 参数合并校验并冻结计划"]
    end

    E["不可变扁平 ExecutionPlan<br/>纯最小 Model × Engine 原子步骤 + missing_resources"]
    G{"本机资源已就绪？"}
    Q["进入工作流队列"]
    L["进入前置拉取（pulling）"]
    F["同步拒绝（MISSING_RESOURCE）"]

    W --> P1
    C --> P1
    P1 -->|合法候选| S
    W --> S
    C --> S
    S -->|选型方案| P2
    P2 --> P3
    P3 --> E
    E --> G
    G -->|已就绪| Q
    G -->|auto_pull 且可拉取| L
    G -->|未开启或不可拉取| F
```

### 关键架构约束与设计意图

1. **选型、递归扁平化与冻结收拢在同一入队前阶段**
   - 规划器按“硬约束筛出合法候选 → 策略完成整图选型并填补授权 `auto` → 递归展开嵌套子工作流与多步配方（Flatten）→ 统一校验并冻结 `ExecutionPlan`”四段顺序运行，冻结结果中禁止残留未解析的 `auto` 或未展开的嵌套节点。
   - 选型与跨步切换成本在整图层面联合决策，避免单步选型与整图编排脱节。
   - 当嵌套子工作流或多步配方声明 `colocate: in_process` 时，规划器强制校验组内所有原子步骤落在同一支持 `capabilities.in_process_handoff: true` 的后端、同一隔离环境且冻结出完全一致的 `worker_config_hash`（启动参数一致）；同时在冻结计划中为每个输出端口固化传递模式 `output_delivery`（`in_process` / `artifact` / `both`）：仅由组内下游消费的纯中间端口定为 `in_process`（跳过落盘与缓存写回），跨进程消费者或工作流最终出口定为 `artifact`，同时兼具组内直传与落盘需求的端口定为 `both`。对不具备 `in_process_handoff` 能力的外部服务后端，规划期明确拒绝 `colocate: in_process`。

2. **两级 `auto` 授权与清晰的参数合并顺序**
   - 系统开放两类 `auto` 空间：选型级 `auto`（配方 `recipe`、模型 `model`、引擎 `backend`、量化变体 `weight_variant`、运行档位 `profile` 与运行选项 `options`）和模型操作参数级 `auto`（各模型 `operation.params` 显式允许 `auto` 的推理参数如 `width`、`height`、`steps`、`guidance_scale`、`seed`）。
   - `Task` 契约对非必填公共参数保持留白，绝不提前写入固定默认值；参数按严格优先级合并：`模型 operation 默认值 < 后端/变体/profile 覆盖 < 策略填充授权 auto < 用户显式锁定值`。用户未传入的可选公共参数不强制筛选掉未声明该参数的模型，用户显式传入的模型扩展参数在目标候选支持时允许直接透传。

3. **可插拔策略与客观硬件硬过滤门**
   - 静态规则、代价优化算法与推理智能体实现统一的 `PlanningPolicy` 协议，消费深拷贝后的只读上下文快照，不直接触碰显卡、数据库或子进程。
   - 硬件硬过滤门在策略选型前和冻结校验前双重把关：校验后端平台与最低显存、权重变体客观硬件要求（如 CUDA 算力 `min_compute_capability` 阻止非 Blackwell 显卡选用 NVFP4）、候选档位静态估算是否超出本机物理总显存或总内存、以及用户显式硬预算（`budget.max_vram_mib` / `budget.max_host_ram_mib`）。策略产出若越权改写用户锁定字段、注入非 `auto` 字段或违反硬件与预算约束，规划器直接同步拒绝。

4. **原生 ComfyUI 透传任务（`comfyui-workflow`）的规划边界**
   - 当步骤为 `comfyui-workflow` 时，规划器校验传入的原生 API JSON 结构合法性、输入输出节点映射与本机 `comfyui` 隔离环境就绪状态，自动从图中提取引用的节点类型与模型文件名写入冻结步骤的就绪自检清单，并将 `workflow_api_json` 与 `node_overrides` 摘要固化进 `config_or_template_hash`。
   - 外部野生图缺少上游权重来源与静态显存估算：规划期仅验证所绑 `comfyui` 环境可就绪（未开启 `auto_pull` 且环境未建时拒绝），不对未知权重触发下载，也不伪造静态显存数值（若用户显式设置了硬显存预算则按估算未知拒绝）。

5. **步骤级不可变资源身份与 `auto_pull` 闸门**
   - 冻结后的扁平 `ExecutionPlan` 为每个原子 `Step` 固化完整资源身份（`model_id`、`package_version`、`unit_id`、`operation`、`weight_variant`、`backend_id`、`env_profile_id`、`env_lock_hash`、`weight_revision`、`config_or_template_hash`、`worker_config_hash`、`instance_fingerprint`、目标设备、含确定整数 `seed` 的有效参数，以及每个输出端口的传递方式 `output_delivery`），并汇总 `missing_resources`。
   - 未开启 `auto_pull` 时仅从本机 `ready` 候选中规划；开启 `auto_pull` 时跨 `ready` 与 `available` 择优，将缺失项交由前置 `pulling` 阶段拉取校验后再正式入队。

## 与其他架构的关系

- **[API Workflow and Artifacts](./api-workflow-and-artifacts.md)**：消费不可变的声明式 `Workflow`，递归扁平化嵌套子工作流时保持外部端口语义与用户锁定字段不变，原始 `Workflow` 全程只读留存。
- **[Registry and Packaging](./registry-and-packaging.md)**：读取合法的 `Model × Engine` 黑盒、权重变体与硬件门槛、`Task` 语义契约与 `recipes/`，作为候选展开与校验的唯一静态事实源。
- **[Queue and Executor](./queue-and-executor.md)**：输出扁平原子步骤 `ExecutionPlan` 交由执行器排队调度，同时只读参考队列与热驻留快照，规划期与运行期信息单向流动。
- **[Worker and Backends](./worker-and-backends.md)**：规划阶段不加载权重、不启动子进程，依赖后端声明、工具参数白名单与硬件探针快照完成前置拦截。

## 曾经否决的方案

- **在公共任务 `task.yaml` 中预设模型默认值再在规划期覆盖模型参数**：会导致 `512×512` 这类陈旧默认值覆写新模型 `1024×1024` 原生配置，并破坏跨模型参数扩展性。
- **保留 `kind: task / model / native_workflow` 三套分裂的校验与参数映射分支**：导致同一模型跨入口和跨后端出现不同参数名，并使嵌套工作流拼接难以统一处理。
- **让静态声明携带 `priority` 字段替策略做主**：混淆客观能力与策略偏好，违背策略可插拔原则。
- **规划期不检查主机总显存、总内存与 CUDA 算力**：会导致低显存或旧架构显卡误选超出硬件承载力的量化变体（如 NVFP4）并在运行中途崩溃。
- **对外部野生 ComfyUI 图伪造静态显存估算放行硬预算**：会破坏硬预算约束的可信度。

## 局限

- 入队前一次性完成选型、扁平化与冻结的设计以单卡或同构设备为前提；异构多卡场景下不同卡型会影响可选量化精度与卸载方案，需改用按卡型延迟规划。
- Demo 静态基线策略（`static_policy.py`）仅按硬件/预算达标后的原生参考分辨率、默认档位与字典序确定性择优，尚未消费 `quality.preference` 或历史实测耗时/显存代价模型。
- 冷启动静态资源估算仅在匹配 `reference_input` 规格下具备参考价值，难以精确预测外部复杂 ComfyUI 图在执行中途的瞬时显存尖峰。
- 规划期扁平化负责展开嵌套工作流与配方，不做跨模型的算子级图融合或自动重写神经网络结构。
