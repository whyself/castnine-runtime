# Artifacts Reference

本文档定义 Cast Runtime 的标准只读 `Artifact` 类型体系、元数据与端口兼容契约、发布前机械验收规则，以及 `registry/artifacts/` 的声明规范；对应架构背景见 [API Workflow and Artifacts](../architecture/api-workflow-and-artifacts.md)，持久化台账表见 [Storage Schema & Core Contracts](./storage-schema.md#13-artifacts只读产物台账)。

> **载体边界说明**：`Artifact` 专门作为**落盘边界的持久化传递载体**（跨进程/跨后端交接、工作流最终对外输出、步骤缓存写回与单步重试依赖）。当相邻步骤声明 `colocate: in_process` 且在同一支持 `in_process_handoff` 的受管 Worker 进程内运行时，纯内部中间边使用进程内内存/显存句柄直传（`in_process`），不落盘、不入 `artifacts` 表，但仍遵守下文相同的类型与元数据兼容规则。

## 1. 基础 `Artifact` 类型与验收定义表

所有步骤的输入输出端口与用户上传素材均归属以下 7 种内置基础种类；运行时内置校验器按 `kind` 执行解码、元数据提取与发布前机械验收。

| `kind` | 允许落盘格式 | 必填 `metadata_json` 字段 | 上下游端口兼容规则 | 发布前机械验收标准 |
| --- | --- | --- | --- | --- |
| `image` | `.png` / `.jpg` / `.jpeg` / `.webp` | `width`、`height`、`channels`、`color_space` | `kind` 相同；若下游声明色彩空间或通道数约束则须匹配 | 图像库可完整解码，`width > 0` 且 `height > 0` |
| `video` | `.mp4` / `.mkv` / `.mov` / `.webm`（默认 `.mp4`） | `width`、`height`、`fps`、`frame_count`、`duration_sec`、`codec`、`has_audio` | `kind` 相同；尺寸、帧率或音轨要求受任务或操作限制时双阶段校验 | FFmpeg/ffprobe 可完整读取视频流、宽高与帧数有效；超分等任务须满足倍率、帧数一致且时长误差不超过一帧 |
| `audio` | `.wav` / `.flac` / `.mp3` | `sample_rate`、`channels`、`duration_sec`、`codec` | `kind` 相同；若下游要求特定采样率或声道数则须匹配 | FFmpeg/ffprobe 可完整读取音频流，采样率与时长有效 |
| `mask` | `.png` / `.npy`（视频遮罩可为多帧 `.npy` 或灰度 `.mp4`） | `width`、`height`、`frame_count`（静态为 `1`）、`value_range` | `kind` 相同；与配对的图像或视频在空间宽高（及帧数）上须对齐 | 单通道可完整解码，数值落在声明范围内且维度与配对媒体匹配 |
| `tensor` | `.safetensors` / `.npy` | `dtype`、`shape`、`axes`、`representation` | `dtype`、固定维度值、`axes` 语义列表与 `representation` 特征空间须完全一致，任意一项不匹配即拒绝连接 | 张量文件可完整加载，实际 `dtype` 与 `shape` 同声明约束一致且无截断损坏 |
| `text` | `.txt` / `.srt` / `.vtt`（UTF-8） | `format`（如 `plain`、`srt`、`vtt`）、`char_count` | `kind` 相同；若下游要求特定文本格式（如字幕时间轴）则须匹配 | 合法 UTF-8 文本，格式符合声明要求 |
| `json` | `.json`（UTF-8） | `schema_id`（可选，用于评分报告、检测框或 VQA 结构化契约） | `kind` 相同；若下游声明 `schema_id` 则须一致 | 合法 UTF-8 JSON，可解析且符合声明字段结构 |

---

## 2. 上传声明与通用只读发布流程

1. **素材上传声明**：调用方上传素材时指定基础 `kind`（及可选命名 `artifact_type`，省略时默认等于 `kind`）；文件可解码出的属性（如宽高、帧数、采样率、实际 `dtype` 与 `shape`）由内置校验器自动提取，无法从文件推断的语义元数据（如 `tensor` 的 `axes`、`representation`）须由请求 `metadata` 或命名 `artifact_type` 的固定 `constraints` 提供，缺失则直接返回 `400 INVALID_INPUT` 拒绝注册。
2. **临时产出与全端口验收**：步骤执行先将候选产出写入独立临时目录；单步存在多个输出端口时，须全部端口通过 `kind`、子类型约束及步骤内置验收规则校验后才允许发布，任一端口校验失败直接报错 `INVALID_OUTPUT` 并清理临时文件，确保失败步骤产物对外不可见。
3. **原子落盘与单事务提交**：计算每个文件 `sha256`，按内容哈希去重移入只读存储目录（若物理文件已存在则共享同一物理文件），并在单一 SQLite 事务中原子写入 `artifacts`、更新 `run_steps` 状态与输出绑定以及写入 `step_cache`。
4. **只读保护与回收边界**：已发布产物只读且永不原地覆盖，下游仅通过 `artifact_id` 引用；GC 保护全部非终态运行（`pulling`、`queued`、`running`、`cancelling`、`unknown`）引用的产物及 `pinned = 1` 的产物，超出保留窗口的未引用产物由手动 `cast gc` 清理（同时清理残留临时目录与孤立物理文件）。

---

## 3. 产物类型声明目录（`registry/artifacts/`）

`registry/artifacts/` 集中声明 `registry/tasks/` 与 `registry/models/` 端口可引用的产物类型，内置 7 种基础种类存放于 `registry/artifacts/builtin.yaml`，按需派生的命名科研子类型（如 `lab-frame-embedding@1` 基于 `tensor`、`vqa-score@1` 基于 `json`）可按文件存放在 `registry/artifacts/custom/*.yaml`，避免多个清单重复手抄相同的维度与约束定义。

| 字段 | 必填 | 说明 |
| --- | :---: | --- |
| `artifact_type` | 是 | 产物类型标识（内置基础名，或带版本的命名子类型如 `lab-frame-embedding@1`） |
| `kind` | 是 | 映射到的 7 种内置基础种类之一：`image` / `video` / `audio` / `mask` / `tensor` / `text` / `json` |
| `allowed_extensions` | 是 | 允许的文件后缀白名单 |
| `required_metadata` | 是 | 发布前必须提取并写入 `metadata_json` 的键清单 |
| `compatibility_keys` | 是 | 上下游端口连接时必须严格比对的字段列表（如张量的 `dtype`、`axes`、`representation`） |
| `constraints` | 否 | 命名子类型附加的固定约束（如固定 `shape` 末维并用 `null` 表示可变维度如 `[null, 1024]`、默认 `representation`、固定 `format` 或 JSON `schema_id`）；跨端口尺寸或倍率对齐由 `registry/tasks/` 或模型引擎黑盒引用的内置命名校验器执行 |
