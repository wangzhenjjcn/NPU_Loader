# Project SPEC — Local Feature Search (LFS)

**版本**：v1.0
**目标**：在本机（Windows 优先）扫描用户有访问权限的文件夹，对**文本 / 图像 / 视频 / 音频**进行**特征抽取与索引**，实现像 Everything 的“超快检索”，但检索对象是**内容与特征**（语义、标签、OCR、相似度、多模态）。
**硬件加速**：优先使用 **NPU**（Intel® NPU via OpenVINO；AMD Ryzen AI NPU via ONNX Runtime + VitisAI EP / WinML），并提供 GPU/CPU 回退路径。
**隐私**：全离线、本地存储、用户可控的目录与策略。

---

## 1. 功能范围（MVP → v1.0）

### 1.1 MVP（4–6 周）

* **文件扫描**：按用户指定目录递归扫描，建立元数据（路径、大小、MIME、修改时间、哈希）。
* **文本特征**

  * 纯文本/Markdown/代码：生成**文本嵌入**（Text Embedding），可关键词检索与语义召回。
  * PDF/Office：提取可见文本（先用解码器+简易布局，无需版面还原）。
* **图像特征**

  * 通用分类标签（场景/物体若干大类，轻量模型）。
  * **Embedding 向量**（支持以图搜图/相似查重）。
  * OCR（光学字符识别，输出文本→再做文本嵌入）。
* **音频特征**

  * **音频嵌入**（与文本对齐的语义空间，支持文本↔音频检索）。
  * 语音简要转录（小模型，可选）。
* **视频特征**

  * 关键帧抽取（固定间隔/镜头切分）；对关键帧做图像特征。
  * 生成“时间线摘要”（关键帧时间戳+标签）。
* **索引与检索**

  * 统一检索框：**文本检索**（关键词/语义）、**以图搜图**、**以音搜音**。
  * 过滤器：类型、时间、大小、路径、标签。
  * 结果预览：高亮命中片段 / 关键帧缩略图 / 相似度分数。
* **NPU 加速**（Win11 优先）

  * Intel：OpenVINO `"NPU"` 设备尝试；
  * AMD：ONNX Runtime + `"VitisAIExecutionProvider"` 尝试；
  * 失败回退：GPU（DirectML/CUDA，择一）→ CPU。
* **增量索引与实时监听**：建立文件系统 watcher，变化时增量更新。
* **安全与隐私**：仅索引用户授权目录；敏感模式（如人脸检索）默认关闭。

### 1.2 v1.0（+2–4 周）

* **更丰富的标签**（目标检测/人像抠图/内容安全粗分类）。
* **高级检索**：多模态混合（文本+图片）、布尔条件与权重。
* **批/并发/缓存优化**（首编译缓存、批大小自适应、节流）。
* **索引维护**：碎片整理、并行重建、备份/恢复。
* **可视化诊断**：吞吐、延迟、设备利用率、内存占用面板。
* **导入/导出**：索引与配置导入导出。

---

## 2. 架构总览

```
┌──────────────────────── UI (Electron + React/TS) ────────────────────────┐
│  全局搜索框 / 筛选 / 结果列表 / 预览 / 任务面板 / 设置                      │
│    │              WebSocket/HTTP (localhost, token)                     │
└────┬────────────────────────────────────────────────────────────────────┘
     │
┌────▼─────────────────────── Local Service (Python 3.11) ─────────────────┐
│  API 层（FastAPI/HTTP + WS）                                              │
│  ├─ Orchestrator（任务编排：扫描→抽取→索引→检索）                         │
│  ├─ Scheduler（批/并发/重试/速率限制/资源预算）                           │
│  ├─ FS Scanner（递归扫描、哈希、Watcher）                                 │
│  ├─ Extractors（Text/Image/Audio/Video/OCR，多进程工作池）                 │
│  │    └─ Accelerator Abstraction（NPU/GPU/CPU 统一接口）                  │
│  ├─ Indexer                                                              │
│  │    ├─ Metadata Store（SQLite）                                        │
│  │    └─ Vector Index（HNSWlib/FAISS；分模态分桶）                        │
│  └─ Search Engine（多模态召回 + 过滤 + 排序）                             │
└──────────────────────────────────────────────────────────────────────────┘
```

**语言/框架**

* 后端服务：Python 3.11（FastAPI + Uvicorn；watchdog；ffmpeg/ffprobe；numpy/onnxruntime/openvino；hnswlib/faiss；pydantic）。
* 桌面 UI：Electron 30+、React 18、TypeScript 5、Vite。
* 操作系统：**Windows 11（24H2+ 优先）**；保留 Linux/macOS CPU/GPU 回退（后续版本）。

---

## 3. 关键技术设计

### 3.1 加速层（NPU/GPU/CPU 抽象）

```python
# python/lfs/accel/provider.py
class Accelerator(Enum):
    INTEL_NPU = "intel_npu"
    AMD_NPU   = "amd_npu"
    GPU       = "gpu"
    CPU       = "cpu"

class SessionConfig(BaseModel):
    precision: Literal["int8","fp16","fp32"] = "int8"
    batch_size: int = 8
    cache_dir: str = ".cache/models"
    provider: Accelerator | None = None  # None=auto

class InferenceSession(Protocol):
    def run(self, inputs: dict[str, np.ndarray]) -> dict[str, np.ndarray]: ...
    def warmup(self): ...

def detect_best_provider() -> Accelerator:
    # 伪代码：优先探测 INTEL_NPU → AMD_NPU → GPU → CPU
    # 实现：尝试 import openvino 并编译到 "NPU"；尝试 onnxruntime 的 VitisAI EP；再尝试 DML/CUDA；否则 CPU
    ...

def create_session(model_path: str, cfg: SessionConfig) -> InferenceSession:
    # 返回具体 Session：OpenVINO(NPU) / ORT(VitisAI) / ORT(DML/CUDA) / ORT/OV(CPU)
    ...
```

> 说明：**不强绑定某厂商**。抽象层只暴露“run/precision/batch/cache”等通用能力，便于选择与回退。

### 3.2 模态特征与模型（建议）

* **文本**：小型中文/多语嵌入模型（ONNX，int8/fp16），维度 384–768。
* **图像**：轻量 CLIP/ViT 或 Mobile embedding（ONNX，int8/fp16）。
* **音频**：CLAP/AudioCLIP 类嵌入（与文本 embedding 可对齐）。
* **视频**：关键帧→图像模型（平均/加权池化）；必要时补充动作小模型。
* **OCR**：轻量检测+识别（ONNX），将文本并入文本索引。

> 模型以 **ONNX** 为主，量化优先 **INT8/FP16**。提供 `tools/convert_and_quantize/*.py`。

### 3.3 向量与元数据存储

* **Metadata（SQLite）**

  * `files(id, path, mime, size, mtime, sha256, status, created_at, updated_at)`
  * `features(id, file_id, modality, dim, shard, offset, has_ocr, labels_json)`
  * `text_chunks(id, file_id, chunk_id, text, embedding_ref)`
  * `thumbnails(file_id, kind, path)`
  * `settings(k, v)`、`jobs(id, type, payload_json, state, progress)`
* **Vector Index（HNSWlib/FAISS）**

  * **按模态分库**：`index/image`, `index/text`, `index/audio`, `index/video`。
  * 向量存放：.bin；映射（id→offset）保存在 SQLite 的 `features.embedding_ref`。
  * 提供**快照/备份**与**冷热分层**（近期文件与历史分层）。

### 3.4 扫描与增量

* 初次扫描：可配置并发与 I/O 限速；跳过系统目录与默认忽略（`node_modules`, `.git`, `AppData\Local\Temp` …）。
* Watcher：文件变更（创建/修改/删除）事件进入队列，**幂等**更新。
* 去重：基于 `sha256(size+mtime+sample)` 快速判重；相同哈希仅索引一次，多路径记录软链接映射。
* 任务调度：**批处理**（积攒到 batch_size）、**背压**（内存/设备利用率阈值）、**重试**（指数退避）。

### 3.5 检索流程

* 解析查询：文本 / 图片 / 音频 / 混合。
* 生成查询向量（同一模态或跨模态对齐）。
* 召回：向量 ANN（topK×N 分片），并行查询多模态；
* 过滤：SQL where（类型/时间/路径/标签）；
* 排序：相似度 + 新鲜度 + 质量分（权重可调）。
* 命中解释：文本命中高亮，图像相似度热区（可选），视频定位关键帧时间戳。

---

## 4. API 规范（本地 HTTP + WebSocket）

**Base URL**：`http://127.0.0.1:7077/api/v1`（令牌鉴权：`Authorization: Bearer <token>`）
**返回包装**：

```json
{ "ok": true, "data": { ... }, "error": null, "trace_id": "..." }
```

### 4.1 扫描/索引

* `POST /scan/start`

  * body: `{ "paths": string[], "recursive": true, "ignore_globs": string[], "follow_symlinks": false }`
  * desc: 立即启动扫描任务（去重合并）。
* `POST /scan/stop`：停止当前扫描（安全暂停）。
* `GET /scan/status`

  * resp: `{ "phase": "idle|scanning|extracting|indexing", "queued": n, "progress": 0..1, "eta_sec": n }`
* `POST /index/rebuild`

  * body: `{ "modalities": ["text","image","audio","video"], "full": false }`

### 4.2 搜索

* `POST /search/text`

  * body: `{ "q": "string", "top_k": 50, "filters": { "mime":[], "type":[], "path_glob":[], "mtime": { "from": "...", "to": "..." } } }`
  * resp: `hits: [{ file_id, path, score, highlights: [{text, range:[s,e]}] }]`
* `POST /search/image`

  * body: `multipart/form-data` with `file` / `{ "image_b64":"..." }`
  * resp: `hits: [{ file_id, path, score, box: [x1,y1,x2,y2]? }]`
* `POST /search/audio` / `POST /search/video`

  * 类似 `image`；`video` 结果附带关键帧时间戳。
* `POST /search/multi`

  * body: `{ "text":"...", "image_b64":"...", "weights": {"text":0.7,"image":0.3}, "top_k":50 }`
* `GET /files/{id}`

  * resp: `{ meta, features: {labels, ocr_text?, embedding_dim}, previews: {thumb, snippet} }`

### 4.3 设置/设备/模型

* `GET /system/devices` → `{ "detected": ["intel_npu","gpu"], "current": "intel_npu" }`
* `POST /system/devices/select` → `{ "provider":"intel_npu|amd_npu|gpu|cpu" }`
* `GET /models` → 已注册模型列表（名称/模态/维度/精度/路径/状态）
* `POST /models/optimize` → 量化/转换任务（异步）

### 4.4 任务 & 日志

* `GET /jobs` → 最近 N 个任务状态
* `GET /logs/tail?level=info&lines=200` → 文本日志尾部
* WebSocket `/ws` → 推送事件：`scan_progress`, `job_state`, `new_results` …

**错误码**：

* `400` 参数错误、`401` 未授权、`403` 禁止访问、`409` 任务冲突、`500` 内部错误。
* `error` 字段统一：`{ code:"E_INDEX_BUSY", message:"...", details:{} }`

---

## 5. UI 交互概要（Electron + React）

* **全局搜索栏**：输入文本；支持粘贴图片/音频；拖拽文件触发“以此为查询”。
* **过滤器侧栏**：类型（文/图/音/视）、时间区间、路径、标签。
* **结果列表**：缩略图/图标、标题、路径、相似度、时间；多选批量操作（定位、打开所在文件夹）。
* **预览窗格**：

  * 文本：命中高亮，展开上下文。
  * 图像：缩略与主要标签；（可选）相似热区覆盖层。
  * 视频：关键帧走马灯与时间线；
  * 音频：波形/梅尔谱缩略图 + 片段播放。
* **任务面板**：扫描/抽取/索引进度，吞吐、设备占用、错误摘要。
* **设置**：目录授权、忽略规则、设备/精度/批大小、隐私开关（是否开启人脸/内容安全等）。

---

## 6. 代码规范与工程结构

### 6.1 工程结构（建议）

```
lfs/
├─ apps/
│  ├─ ui/                     # Electron + React
│  └─ service/                # Python FastAPI 服务
├─ models/                    # 模型与配置（不提交大文件；用下载脚本）
├─ tools/
│  ├─ convert_and_quantize/   # 模型转换与量化脚本
│  └─ bench/                  # 性能基准工具
├─ docs/                      # 设计、API、用户手册、变更记录
└─ scripts/                   # 打包/发布/CI 脚本
```

### 6.2 Python（service）

* **风格**：PEP8；**类型**：`mypy --strict`；**格式化**：`black` + `isort`；**静态检查**：`ruff`。
* **依赖管理**：`uv` 或 `poetry`；锁定 minor 版本。
* **测试**：`pytest`，覆盖率 ≥ 80%。
* **日志**：`structlog`/`logging` JSON 格式，`trace_id` 贯穿。

### 6.3 TypeScript/React（ui）

* **TS**：`"strict": true`；**ESLint + Prettier**；**路径别名**：`@/components`, `@/api`。
* **状态**：`zustand` 或 `redux-toolkit`；**请求**：`axios`。
* **UI 库**：Fluent UI / MUI（二选一）。
* **E2E 测试**：`Playwright`（核心用户流）。
* **Accessibility**：基本 ARIA 与键盘导航。

### 6.4 提交与版本

* **提交规范**：Conventional Commits（`feat: ...` / `fix: ...` / `docs: ...`）
* **分支模型**：`main`（受保护）+ `feat/*`；PR 必须通过 CI + Code Review（1 人以上）。
* **版本**：SemVer（`v0.1.0` 起）；**API 版本**：URL 前缀 `/api/v1`。

---

## 7. 开发任务列表（适配 Cursor 的逐步执行）

### Sprint 0（1–2 天）— 项目脚手架

* [ ] 初始化 `apps/service`（FastAPI + Uvicorn + basic routes + swagger）。
* [ ] 初始化 `apps/ui`（Electron + Vite + React + TS；基础窗口与热更新）。
* [ ] 跨进程鉴权（随机 token 存本地安全位置）。
* [ ] CI：GitHub Actions（lint、type-check、test）。

### Sprint 1（1 周）— 扫描与元数据

* [ ] FS Scanner：递归扫描、哈希、MIME 判断；SQLite 落库。
* [ ] Watcher（watchdog）：变更→任务队列；任务幂等。
* [ ] API：`/scan/start|stop|status`；UI：目录授权与进度条。
* [ ] 日志骨架（JSON）+ 错误码。

### Sprint 2（1–1.5 周）— 特征抽取（文本/图像/OCR）

* [ ] 加速抽象层：`Accelerator` 探测与会话工厂。
* [ ] 文本嵌入（ONNX，小模型）；分块策略、归一化。
* [ ] 图像 embedding + 简单标签；OCR 管线（检测→识别→入库）。
* [ ] 向量索引（HNSWlib）：`text`/`image` 两个库；`add`/`search`。
* [ ] API：`/search/text`、`/search/image`；UI：基础结果列表与预览。

### Sprint 3（1 周）— 音频/视频与混合检索

* [ ] 音频 embedding（与文本对齐）；可选短转写。
* [ ] 视频关键帧（ffmpeg）→ 图像管线重用；时间线索引。
* [ ] `/search/audio`、`/search/video`、`/search/multi`；UI：拖拽搜索与多模态权重。

### Sprint 4（1 周）— 性能与稳定性

* [ ] 批处理/并发/节流；首编译**缓存**（模型编译产物）。
* [ ] 回退链路（NPU→GPU→CPU）和熔断；
* [ ] 备份/恢复、索引快照；
* [ ] 诊断面板（吞吐/延迟/设备利用率粗指标）。

### Sprint 5（0.5–1 周）— 打包与文档

* [ ] 打包：UI（Electron Forge/Builder），Service（PyInstaller）。
* [ ] 安装/升级脚本；用户引导（首次运行向导）。
* [ ] 文档与示例数据；可发布二进制（内部）。

**验收标准（每 Sprint）**

* 关键 user story 可从 UI 走通；
* 单测通过率 ≥ 80%，E2E 覆盖主流程；
* 性能基线（见 §10）。

---

## 8. 安全、合规与隐私

* **目录授权**：仅索引用户明确选择的路径；默认**不**扫描系统目录。
* **敏感特征**：人脸/内容安全类特征默认关闭；开启时需要二次确认。
* **本地存储**：索引与向量只存**本机**；可选**加密数据库**或磁盘加密。
* **数据删除**：删除索引后要清理向量与缩略文件。
* **最小化**：仅保存必要元数据与压缩向量；原始内容永不复制。
* **崩溃转储**：不包含用户内容片段。
* **许可**：第三方模型与依赖遵循原始许可；在 `docs/THIRDPARTY.md` 列出。

---

## 9. 性能目标（MVP）

* **初次索引**：SATA HDD 上 ≥ 50 files/sec；NVMe 上 ≥ 150 files/sec（含轻量特征）。
* **搜索时延**：本地 ANN top-50 在 50ms–150ms（缓存热）。
* **内存**：常驻 < 800MB（不含模型权重峰值）；
* **能耗**：NPU 可用时优先调度至 NPU；CPU 使用率控制阈值可配。

> 提供 `tools/bench/bench_*.py`：统计文件数、平均向量维度、QPS、P95 延迟等。

---

## 10. 日志与可观测性

* **结构化日志**（JSON）：`ts, level, trace_id, span, event, file_id, path, details`。
* **日志级别**：`debug|info|warn|error`；生产默认 `info`。
* **审计日志**：变更索引的操作、设置更改、模型切换。
* **度量**：Prometheus 格式本地端点（`/metrics`）：队列长度、吞吐、延迟、错误率、设备占比。
* **崩溃与重试**：指数退避；超过阈值标记文件为 `failed` 并记录 `last_error`。

---

## 11. 文档清单（提交到 `docs/`）

* `README.md`：安装、运行、已知问题。
* `SPEC.md`（本文件）：唯一事实来源。
* `ARCHITECTURE.md`：组件图、数据流、时序图。
* `API.md`：由 FastAPI 自动导出 + 手写补充。
* `MODELS.md`：模型/精度/维度/来源/量化方法。
* `OPERATIONS.md`：备份/恢复/迁移/常见故障。
* `SECURITY.md`、`PRIVACY.md`：策略与开关。
* `CHANGELOG.md`：版本历史（Keep a Changelog）。
* `CONTRIBUTING.md`：开发、测试、提交规范。
* `STYLEGUIDE.md`：Python/TS 代码风格细节。

---

## 12. 关键接口/类型（示例）

### 12.1 Python（Pydantic 模型）

```python
# apps/service/lfs/schemas.py
class FileMeta(BaseModel):
    id: int
    path: str
    mime: str
    size: int
    mtime: float
    sha256: str

class SearchFilters(BaseModel):
    mime: list[str] = []
    type: list[Literal["text","image","audio","video"]] = []
    path_glob: list[str] = []
    mtime: dict | None = None  # {"from": "...", "to": "..."}

class SearchRequest(BaseModel):
    q: str | None = None
    image_b64: str | None = None
    audio_b64: str | None = None
    video_b64: str | None = None
    top_k: int = 50
    filters: SearchFilters = Field(default_factory=SearchFilters)
    weights: dict[str, float] = {}  # {"text":0.7,"image":0.3}
```

### 12.2 TypeScript（UI 调用层）

```ts
// apps/ui/src/api/types.ts
export type SearchFilters = {
  mime?: string[];
  type?: Array<"text"|"image"|"audio"|"video">;
  path_glob?: string[];
  mtime?: { from?: string; to?: string };
};

export type SearchResult = {
  file_id: number;
  path: string;
  score: number;
  highlights?: Array<{text: string; range: [number, number]}>;
  preview?: { thumb?: string; timestamp?: number };
};
```

---

## 13. 示例：NPU 会话与推理（骨架）

### 13.1 Intel NPU（OpenVINO）

```python
# apps/service/lfs/accel/intel_openvino.py
import numpy as np
import openvino as ov

class OVNpuSession:
    def __init__(self, model_path: str, precision: str = "int8", cache_dir: str = ".cache/models"):
        self.core = ov.Core()
        self.core.set_property({"CACHE_DIR": cache_dir})
        model = self.core.read_model(model_path)
        # 视具体模型而定，也可在 convert 时静态量化
        self.compiled = self.core.compile_model(model, "NPU")

    def warmup(self):
        pass

    def run(self, inputs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        res = self.compiled(inputs)
        return {k.any_name: v for k, v in zip(self.compiled.outputs, res)}
```

### 13.2 AMD NPU（ONNX Runtime + VitisAI EP）

```python
# apps/service/lfs/accel/amd_vitisai.py
import onnxruntime as ort
import numpy as np

class VitisAiSession:
    def __init__(self, model_path: str, cache_dir: str = ".cache/models"):
        providers = [("VitisAIExecutionProvider", {"cache_dir": cache_dir}),
                     "CPUExecutionProvider"]
        self.sess = ort.InferenceSession(model_path, providers=providers)

    def warmup(self):
        pass

    def run(self, inputs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        outs = self.sess.run(None, inputs)
        return {o.name: v for o, v in zip(self.sess.get_outputs(), outs)}
```

### 13.3 统一创建

```python
# apps/service/lfs/accel/factory.py
def create_session(model_path: str, cfg: SessionConfig) -> InferenceSession:
    provider = cfg.provider or detect_best_provider()
    if provider == Accelerator.INTEL_NPU:
        from .intel_openvino import OVNpuSession
        return OVNpuSession(model_path, cfg.precision, cfg.cache_dir)
    if provider == Accelerator.AMD_NPU:
        from .amd_vitisai import VitisAiSession
        return VitisAiSession(model_path, cfg.cache_dir)
    # 省略 GPU/CPU；用 onnxruntime 默认 EP
    ...
```

---

## 14. 示例：图像管线（骨架）

```python
# apps/service/lfs/pipeline/image_pipeline.py
class ImagePipeline:
    def __init__(self, embed_model_path: str, session_cfg: SessionConfig):
        self.sess = create_session(embed_model_path, session_cfg)
        self.input_name = None
        self.output_name = None

    def preprocess(self, img: np.ndarray) -> np.ndarray:
        # resize / normalize / nchw
        ...

    def embed(self, img: np.ndarray) -> np.ndarray:
        x = self.preprocess(img)
        out = self.sess.run({self.input_name: x})
        vec = out[self.output_name].squeeze()
        # L2 normalize
        return vec / (np.linalg.norm(vec) + 1e-12)
```

---

## 15. 质量保障与验收

* **功能验收**

  * 指定 1–3 个目录，含≥1 万文件；初次索引完成；文本/图像/音频/视频检索可用；
  * 以图搜图：预期相似图片（编辑版本/不同尺寸）top-10 内召回率 ≥ 80%。
* **性能验收**：达成 §9 目标。
* **稳定性**：连续运行 24h，无崩溃；错误率 < 0.5%。
* **隐私**：敏感开关默认关闭，导出日志无用户内容。

---

## 16. 风险与对策

* **NPU 兼容/驱动差异** → 保持**回退链路**与**会话抽象**；提供模型兼容清单。
* **大规模索引内存压力** → 分片索引 + mmap + 冷热分层；
* **OCR/转写质量不稳** → 允许用户关闭或延迟执行（低优先级队列）。
* **视频解码开销高** → 关键帧抽样可调；大文件延后处理。
* **法律/许可** → 仅使用开源许可兼容的模型与依赖；文档列出。

---

## 17. 开发环境与运行

* **Windows 11（推荐）**：Python 3.11 x64、Node 20+、ffmpeg。
* `apps/service`: `uv sync && uv run uvicorn lfs.app:app --reload`
* `apps/ui`: `pnpm i && pnpm dev`
* 生产：PyInstaller 打包 service；Electron Builder 打包 UI；安装器合并二者。

---

## 18. 对 Cursor 的执行提示（可直接粘贴给 Cursor）

1. **读取本文件**并创建工程骨架（§6.1 结构）。
2. 先完成 **Sprint 0–1** 所有任务并提供可运行的扫描+状态 API。
3. 逐 Sprint 实现功能并在每轮输出：

   * 通过的测试截图/日志；
   * `docs/CHANGELOG.md` 更新；
   * 打包产物与运行说明（简短）。
4. 每完成一项 API，自动生成/更新 `docs/API.md` 与 TypeScript 客户端。
5. 所有模型与大文件**不入库**；提供下载脚本或占位符与模拟器（可生成随机向量用于管道联调）。
6. 性能回归基线（§9）每次构建后自动执行，输出对比表。

---

## 19. 许可证与第三方

* 代码建议使用 **Apache-2.0**；
* 第三方库与模型遵照其各自许可证（在 `docs/THIRDPARTY.md` 明示）。

---

### 附录 A：忽略与白名单策略（默认）

* 忽略：`C:\Windows\*`, `C:\Program Files*`, `.git`, `node_modules`, `AppData\Local\Temp`, 大于 2GB 的视频（可调）
* 白名单：用户选定目录优先；可覆写忽略规则。

### 附录 B：示例 `.env`

```
LFS_PORT=7077
LFS_TOKEN=随机生成
LFS_DB=./data/lfs.sqlite
LFS_INDEX_DIR=./data/index
LFS_CACHE_DIR=./.cache
```

### 附录 C：Definition of Done（每功能）

* 文档：README/CHANGELOG/API 更新
* 测试：单元 ≥ 80% 覆盖；E2E 用例通过
* 性能：未回退；基准不回退 >5%
* 安全：日志脱敏；配置可导出导入
* 代码：lint/mypy/tsc 通过；PR review 完成

---
 