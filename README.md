# Castnine Runtime

Castnine Runtime（`castnine-runtime`）是统一视觉模型本地推理引擎。

```mermaid
flowchart TD
    subgraph entry["调用入口（CLI / Python SDK / HTTP）"]
        M["模型级接口<br/>Model + Operation"]
        T["任务级接口<br/>Task 与配方"]
        F["工作流接口<br/>嵌套 Workflow / ComfyUI 透传"]
    end

    W["声明式 Workflow"]

    subgraph obs["运行事实与观测"]
        D1["静态声明注册表<br/>registry/ 与 backends/"]
        D2["硬件与显存/内存探针"]
        D3["历史运行与缓存记录"]
    end

    subgraph policy["可插拔策略层"]
        R["默认静态策略"]
        G["优化算法"]
        A["推理智能体"]
    end

    C["只读上下文快照<br/>能力 · 硬件 · 历史 · 当前排队与已加载模型"]
    H["统一策略接口"]
    P["统一规划器<br/>硬件硬过滤、整图选型与填补 auto"]
    V["递归扁平化与计划冻结<br/>展开子图、确定内存直传或落盘并冻结计划"]
    PULL["前置资源拉取（pulling）<br/>按需构建隔离环境与校验共享权重"]
    Q["跨工作流队列<br/>多工作流统一排队与步骤依赖解锁"]
    E["运行时执行器<br/>缓存命中复用、进程管理、工具校验与产物验收"]

    TD["Diffusers 原生工具集"]
    WD["受管 Diffusers 进程"]
    TC["ComfyUI 原生工具集"]
    WC["受管 ComfyUI 进程"]
    TL["LightX2V 原生工具集"]
    WL["受管 LightX2V 进程"]

    INPROC["同进程直传句柄（in_process）<br/>组内相邻步骤内存/显存直传"]
    S["只读 Artifact 产物与运行记录<br/>跨进程交接 · 最终输出 · 缓存与重试"]

    M --> W
    T --> W
    F --> W

    W ~~~ D1
    W ~~~ D2
    W ~~~ D3
    W ~~~ R
    W ~~~ G
    W ~~~ A

    D1 --> C
    D2 --> C
    D3 --> C
    R --> H
    G -.-> H
    A -.-> H
    C --> H

    W --> P
    C --> P
    H -->|入队选型建议| P
    P --> V
    V -->|资源已就绪| Q
    V -.->|auto_pull| PULL
    PULL --> Q
    Q --> E
    H -->|运行期调度建议| E

    E --> TD --> WD
    E --> TC --> WC
    E -.-> TL -.-> WL

    WD -.->|组内零落盘直传| INPROC
    WD -->|落盘边界| S
    WC --> S
    WL -.-> S
```

### 核心概念与调用入口

Castnine Runtime 的底层核心抽象是 **Workflow**。一条 Workflow 由多个原子步骤 **Step** 组成，每个 Step 对应一个本地提前声明好的 `Model × Engine` 黑盒推理单元（粒度可以自由划分，既可以是一整条生图管线，也可以拆成文本编码、去噪、VAE 解码等独立步骤）。Workflow 支持嵌套，一个 Workflow 可以直接包含另一个 Workflow；**Task** 则是挂在同目标 Workflow 上的一层语义标签（如 `t2i`、`i2v`、`i2i`）。相邻 Step 之间的产物可以通过显存直传、内存直传，或者通过统一约束的只读 **Artifact** 落盘交接（目前在显式声明同进程时走内存句柄直传，其余默认落盘，显存直传与自适应交接仍在完善中）。

面向上层，系统暴露三类接口，底层全部归一为 Workflow 执行：

- **模型级接口**：直接调用单个已注册模型的某项推理操作，例如生图、VAE 编码等；
- **任务级接口**：按语义标签运行一类目标相同的 Workflow（如 `t2i`、`i2v`、`i2i`）；
- **工作流接口**：运行编排好的多步 Workflow，同时原生兼容 ComfyUI 工作流。

### 调用与入队前规划

用户调用上述任意接口时，既可以精确填写全部参数，也可以加上 `--auto-pull` 让 Castnine Runtime 主动拉取所需的模型权重和依赖环境。

此外，大部分配置字段（模型、引擎、量化变体、运行参数等）都支持填写 `auto`——例如做生图任务时只传任务名和提示词。此时，统一规划器会把用户请求（含质量、速度等要求）连同本地注册的模型资产、硬件条件、显存与内存水位、历史运行记录作为上下文，交给可插拔的**策略层**（背后可以是静态策略、优化算法或推理智能体，当前默认使用静态策略）。规划器在完成硬件和预算过滤后，结合策略建议确定全部 `auto` 参数、展开嵌套子图并冻结执行计划，按需拉取缺失资源后送入执行层。

### 运行期执行循环与底层引擎

进入执行层后，执行器面对的是一个由参数确定的 `Step` 组成的 Workflow 队列，每个 Workflow 实时标记已经解锁的 Step。执行器维护一个事件驱动的主循环（平时休眠不空转），只在四类情况发生时触发下一轮决策：有新的 Workflow 就绪入队、上一条底层工具执行完成或出错返回、用户发起取消请求，以及定时巡检到期（例如此前不足的显存恢复空闲，或长时间无任务需要释放显存和回收空闲进程）。

每次触发时，执行器会把当前队列中已解锁的 Step、已经启动的进程和加载好的模型、历史运行记录，以及底层探针采集的实时显存和内存情况整理成上下文，交给运行期策略层，由它产出下一步要调用的具体原子工具——比如启停隔离进程的工具，Diffusers 的加载、生成、释放和取消工具，以及 ComfyUI 的自检、提交图、释放显存和中断工具。如果该 Step 命中了本地缓存，则会直接复用结果跳过推理；在推理运行期间，执行器支持并发下发取消或终止工具中断任务，同时预留了步内检查点（Yield-Resume），支持未来可控引擎在推理中途回传中间信号、动态调参或提前早停。

执行层之下就是完成接口适配的各个后端推理引擎（如 Diffusers、ComfyUI 等）。不同引擎及存在依赖冲突的模型各自运行在独立的虚拟环境子进程中，共享本地同一份只读模型权重，既隔离了模型与插件之间的依赖冲突，又避免权重重复占用磁盘。

## Demo 演示指令

```powershell
# 1. 硬件探针与注册表就绪检查
cast doctor
cast models
cast tasks

# 2. 任务级极简调用（模型、后端、量化全 auto；重复执行相同参数自动命中缓存）
cast run --task text-to-image@1 --param prompt="a red fox in snow" --param seed=42

# 3. 任务级调用手动切后端（自动释放显存并切到 Diffusers 隔离进程）
cast run --task text-to-image@1 --model sdxl-turbo --backend diffusers --param prompt="a brass mechanical owl on an oak desk" --param seed=108

# 4. 模型级接口精确指定模型、操作、后端与量化变体
cast run --model z-image-turbo --op generate --backend comfyui --variant comfyui_int8 --param prompt="minimalist ink landscape of misty mountains" --param seed=2026 --param width=1024 --param height=1024

# 5. 多步组合任务（一条命令自动展平为“生图 → 2 倍超分”两步依次执行）
cast run --task text-to-image-upscale@1 --param prompt="a red fox in snow" --param seed=42

# 6. 查看实时队列、常驻受管进程与显存水位
cast queue
```

> 任一 `cast run` 可附加 `--auto-pull`（自动拉取缺失权重与环境）或 `--no-cache`（跳过缓存强制重算）。

## 当前局限（待开发）

- **同进程内存/显存直传待完善**：目前仅在显式声明同进程的 Diffusers 进程内支持 CPU 内存图像直传；暂不支持留白 `auto` 由执行器运行期自动决定“直传还是落盘”，也未扩展到 GPU 显存张量（Latent / Embedding）直传、显存与内存动态腾挪和跨进程显存共享；直传中间数据不写缓存、不支持单步重试。
- **仅启用默认静态策略**：目前按硬件硬过滤与默认静态策略选型、按先进先出排队，尚未接入基于历史实测数据的优化算法、推理智能体、同类模型聚合排产、异步预热、模型内存温暂存与自动画质打分。
- **仅限本机单卡**：仅托管单张本地 GPU，不支持多卡并发调度、异构多卡规划和跨机远程节点。
- **算子调优与后端能力覆盖有限**：Attention 加速算子（如 FlashAttention / SageAttention）目前随各引擎默认选择，暂未统一开放算子切换、`torch.compile`、在线量化及动态 LoRA/ControlNet；实机已验 Diffusers 与 ComfyUI（LightX2V 仅完成契约声明），原生 ComfyUI 透传图不支持自动拉取未知权重。
- **静态工作流与本机隔离**：工作流提交后不可动态分支或循环，步内早停与动态调参仅预留接口；隔离依赖本地 `uv` 虚拟环境与子进程，不含公网鉴权或操作系统级安全沙箱。
