---
date: 2026-12-15
code:
  - src/cast_runtime/models.py
  - src/cast_runtime/api/app.py
  - src/cast_runtime/api/routes.py
  - src/cast_runtime/cli/main.py
  - src/cast_runtime/sdk/client.py
  - src/cast_runtime/storage/store.py
---

# API Workflow and Artifacts

## 是什么

Cast Runtime 面向 CLI、Python SDK 与 HTTP 客户端的统一外部入口与核心数据契约层，将单次语义任务调用、直接模型操作调用、原生 ComfyUI 节点图透传调用与多步嵌套流水线全部归一为声明式 `Workflow`；步间数据按运行边界分为**同进程内存/显存直传（`in_process` 句柄）**与**落盘边界只读 `Artifact`** 两种载体，其中 `Artifact` 专门承接跨进程交接、持久化最终输出、步骤缓存与重试溯源。

```mermaid
flowchart LR
    subgraph clients["调用方"]
        C1["CLI"]
        C2["Python SDK"]
        C3["HTTP 客户端"]
    end

    G["统一主服务入口"]
    W["声明式 Workflow<br/>可嵌套拼接 Task / Recipe / Model+Op / 子 Workflow"]
    H["同进程直传句柄（in_process）<br/>内存/显存直传、免落盘"]
    A["只读 Artifact（落盘载体）<br/>跨进程边界、持久化输出与缓存"]

    C1 --> G
    C2 --> G
    C3 --> G
    G --> W
    W -->|同进程相邻步骤| H
    W -->|落盘边界| A
    H -->|组出口落盘| A
```

### 关键架构约束与设计意图

1. **全入口归一为声明式 `Workflow`，全机单一主服务仲裁**
   - 无论调用方按外部语义任务（`task`）、具体模型操作（`model + operation`）、外部 ComfyUI 原生图（`comfyui-workflow`）还是多步嵌套 DAG 提交，入口层全部规范化为同一份声明式 `Workflow`；单次调用在内部即为单步工作流。
   - CLI、Python SDK 与第三方应用作为无状态客户端对接唯一本地主服务，禁止在调用方进程内各自调度显卡，防止多客户端并发互抢显存。

2. **支持 `Workflow` 拼接 `Workflow`，原始契约只读不可变**
   - `Workflow` 承载三类顶层输入：步骤图与输入依赖、质量约束（`Quality`，含 `preference: quality | balanced | speed` 与底线指标）以及预算约束（`Budget`，含显存、内存与超时上限）。
   - 每个 `Step` 支持自由引用四种积木之一并任意串联：公共 `Task` 语义节点（可按需加 `recipe` / `model` / `backend` / `weight_variant` 过滤）、嵌套子 `Workflow`（内联子图或已注册配方，实现 `Workflow` 拼 `Workflow`）、直接指定的最小 `Model + Operation` 黑盒、以及原生 ComfyUI 透传任务 `comfyui-workflow`。
   - 提交后原始 `Workflow` 的逻辑拓扑、依赖边与 `Quality / Budget` 硬约束永久只读锁定；规划器仅在授权的 `auto` 空间内选型、递归扁平化展开嵌套子工作流并冻结执行计划，不擅自增删逻辑目标或放松底线。

3. **扁平化后的原子 `Step` 携带可机械验收交付目标**
   - 经过规划期递归扁平化（Flatten）后，执行计划中的每个 `Step` 均对应一次最小 `Model × Engine` 黑盒调用（或一次原子执行的外部 ComfyUI 图），作为运行期唯一的调度、唤醒、缓存与失败重试单元。
   - 每个 `Step` 必须具备明确的可机械验收目标（预期输出端口类型、媒体可读性、尺寸/倍率或张量形状规则），无论底层后端采用何种内部优化，均以产出通过验收为准。
   - 模型内部亚模块流式卸载、分块解码等优化由单个黑盒的运行选项控制；当多个相邻原子黑盒通过嵌套子工作流或多步配方拼接并声明 `colocate: in_process` 时，组内纯中间边在支持该能力的受管引擎进程内直接通过内存/显存对象句柄交接，跳过编码与磁盘 I/O，而跨进程边界与工作流最终对外产物以只读 `Artifact` 落盘交付。

4. **双载体数据边界：同进程直传与落盘 `Artifact` 各司其职**
   - **`in_process` 句柄（同进程易失载体）**：仅存在于同一受管常驻 Worker 进程的内存/显存句柄表中，用于同一 `colocate: in_process` 组内相邻步骤传递图像对象、潜变量或科研张量，携带结构化轻量元数据供端口兼容校验，不写入磁盘、`artifacts` 表或 `step_cache`，随下游消费完成或运行结束即释放。
   - **`Artifact`（落盘持久化载体）**：专门用于需要落盘的边界——跨进程/跨后端交接、工作流最终对外输出、跨运行 `step_cache` 复用与失败后单步重试。落盘输出先写入独立临时目录，通过机械验收后按内容哈希去重写入只读存储，并在单事务内注册不可变 `Artifact`；原始素材与已发布产物永不被原地覆盖。
   - 两种载体均遵守同一套强语义端口类型契约（科研张量显式声明 `dtype`、`shape`、`axes` 与 `representation`），上下游端口类型或表示空间不兼容时在规划期直接拒绝。

5. **按边界选载体，保障隔离、缓存与可追溯**
   - 跨引擎、跨进程或对外交付边界统一采用只读落盘 `Artifact`，保障进程故障隔离、局部失败后上游产物留存与单步显式重试；同进程相邻步骤在声明 `colocate: in_process` 时自动使用进程内直传，避免无意义的序列化落盘与重新解码开销。
   - 步骤级受控缓存仅针对已落盘的 `Artifact` 边界生效，按完整确定性缓存键精确匹配（定义见 [Storage Schema & Core Contracts](../reference/storage-schema.md#14-step_cache步骤级受控结果缓存表)），调用方可显式关闭复用强制重算，命中状态在运行记录中明示。

## 与其他架构的关系

- **[Registry and Packaging](./registry-and-packaging.md)**：本层定义 `Workflow` 与 `Artifact` 通用结构，具体的产物类型、模型黑盒签名、公共任务语义与配方由注册表提供索引。
- **[Planner and Policy](./planner-and-policy.md)**：消费本层提交的声明式 `Workflow`，完成选型、嵌套子工作流递归扁平化与参数冻结，全程不改写原始 `Workflow`。
- **[Queue and Executor](./queue-and-executor.md)**：以扁平化后的原子 `Step` 为最小调度、缓存与重试单位，按只读 `Artifact` 契约发布产物并解锁下游。
- **[Worker and Backends](./worker-and-backends.md)**：不感知上层任务语义或嵌套结构，仅按底层工具调用接收绑定后的产物路径与参数，并将候选输出交回执行器验收。

## 曾经否决的方案

- **为模型调用、任务调用与原生 ComfyUI 模板分别维护三套互不兼容的执行入口与参数体系**：导致同一模型在不同入口下参数名分裂、无法自由嵌套拼接，且排障与缓存逻辑重复分叉。
- **允许底层规划器在运行期动态改写用户逻辑工作流拓扑**：会把创作意图与资源调度混为一谈，破坏实验可复现性。
- **把科研张量当作无类型二进制文件透传**：丧失规划期维度与特征表示空间校验能力，错配会延迟到深度计算阶段报错。
- **默认跨进程共享裸显存指针交接中间数据**：不同引擎显存分配器不兼容，上游进程难以安全释放显存，且下游崩溃会丢失中间结果。
- **允许 CLI 或 SDK 在各自进程内直接抢占本地显卡**：多客户端并发互盲必然导致显存冲突与模型反复冷加载。

## 局限

- Demo 版同进程 `in_process` 句柄直传仅在声明 `capabilities.in_process_handoff: true` 且共享同一 `worker_config_hash` 的受管 Python Worker 进程（如 Diffusers）内生效；外部 HTTP 服务类后端（如 ComfyUI）的多模型无落盘拼接在单张原生节点图内部完成，跨进程仍通过落盘 `Artifact` 交接。
- 同进程 `in_process` 中间句柄属于进程内易失对象，不落盘、不写入 `step_cache`，亦不支持越过该中间边做独立单步重试（需重跑该同进程组或整条工作流）。
- 步骤级结果缓存仅基于完整确定性缓存键精确匹配，不做跨硬件或近似参数复用。
- 外部接口面向本机单机可信调用，不提供公网鉴权、多租户隔离或任意服务器路径无校验直读。
- 工作流拓扑在提交后保持静态有向无环图，不支持单次运行内的条件分支或循环。
