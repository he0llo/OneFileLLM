# OneFileLLM

将完整的大语言模型权重、Byte-Level BPE 分词器、纯 JavaScript 推理引擎与 Material Design 3 聊天界面全部打包进**单个独立 HTML 文件**，体积严格控制在 **100 MB 以内**，断网环境下双击（`file://`）即可在浏览器本地进行流式中文对话。

- **真·单文件完全离线**：零后端、零 CDN、零网络字体、零外部 JS/CSS/WASM 文件，构建期自动执行静态正则审计，严禁任何外部资源加载标签或网络 API 调用。
- **零重型框架**：不依赖 `Transformers.js`、`WebLLM`、`ONNX Runtime Web` 或 WASM，仅使用原生 JS `TypedArray` + `Blob` Web Worker 从零实现 Llama / MoE 推理引擎。
- **严格体积工程**：`Q8_0`/`Q4_0` 分组量化 + `.mm2b` 自定义二进制格式 + HTML-Safe Base122 + 超 95 MB 自动 `gzip`（浏览器原生 `DecompressionStream` 流式解压），连 145M 参数的 MoE 模型也能压进 ~82.5 MB。

---

## 主要实现了什么

### 1. 三款实测可用的离线单文件中文大模型

所有版本共用同一套配置驱动的推理引擎、分词器、Worker 与前端 UI，仅通过 `--variant` 切换导出与打包：

| 版本 | 模型架构 | 量化 | 传输编码与分片 | `.mm2b` 权重 | 最终 HTML 体积 | 数值对齐（vs HF FP32） |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **MiniMind2-Small 26M** | Dense `8L × 512D`, GQA `8/2`, Vocab `6400` | `Q8_0` | `raw` (Base64) · 18 片 | 27.48 MB | **36.97 MB** (`36,966,803 B`) | Cosine `0.999467` |
| **MiniMind2 104M** | Dense `16L × 768D`, GQA `8/2`, Vocab `6400` | `Q4_0` | `raw` (Base64) · 38 片 | 58.63 MB | **78.50 MB** (`78,497,359 B`) | Cosine `0.974926` |
| **MiniMind2-MoE 145M** | MoE `8L × 640D`, GQA `8/2`, `4E(Top2)+1S` | `Q4_0` | `gzip+base122` · 46 片 | 81.72 MB | **82.52 MB** (`82,518,977 B`) | — |

> 以上 HTML 文件均通过 `< 100,000,000 B` 硬红线与零外部请求静态审计（构建产物已加入 `.gitignore`，推荐通过 GitHub Releases 分发）。

### 2. 完整的 Material Design 3 离线对话前端

- **响应式 MD3 界面**：浅色 / 深色主题切换、水波纹交互、桌面端可折叠侧栏（Rail 模式）、移动端抽屉菜单。
- **多会话本地管理**：新建对话、搜索过滤、置顶/取消置顶、重命名、删除（支持 Snackbar 撤销）、清空全部；对话与推理参数自动保存至浏览器 `localStorage`（兼容 `file://`）。
- **流畅对话体验**：实时流式输出与随时中断、Markdown / GFM 表格 / 代码语法高亮与一键复制、消息编辑重发与重新生成、中文输入法防误触、回到底部按钮。
- **可调推理参数与监控**：在设置面板中调整 `System Prompt`、`Temperature`、`Top-P`、`Repetition Penalty`、`Max Tokens`，输入框底部实时显示生成速度（`tokens/s`）与上下文用量。

---

## 怎么实现的

整体构建与浏览器端运行链路如下：

```mermaid
flowchart LR
    A["HF Checkpoint<br/>(safetensors / bin)"] --> B["prepare_model.py<br/>Q8_0/Q4_0 量化 + 精简分词器"]
    B --> C[".mm2b 二进制权重<br/>+ tokenizer_slim.json"]
    C --> D["build_html.py<br/>Base64 / Base122 + 自动 Gzip<br/>分片嵌入 + 离线静态审计"]
    D --> E["单个独立 .html<br/>(&lt; 100 MB)"]
    E --> F["浏览器双击 file://<br/>Blob Web Worker 逐片解码并释放 DOM"]
    F --> G["纯 JS TypedArray 引擎<br/>+ Byte-Level BPE 流式解码"]
    G --> H["Material Design 3<br/>流式对话 UI"]
```

### 1. 自定义 `.mm2b` v1 二进制格式与量化

`scripts/prepare_model.py` 将原始权重转换为**固定头部 + UTF-8 JSON 元数据 + 4 字节对齐 Payload** 的 `.mm2b` 格式：

- **SoA（Structure-of-Arrays）分组量化**（`group_size = 32`）：每个 2D 权重张量拆分为独立的 `scales`（FP16 `Uint16Array`）与量化数据区：
  - `q8_0`：`Int8Array`，每组 32 字节 + 2 字节 scale（34 B / 32 参数）。
  - `q4_0`：`Uint8Array`，每 2 个 4-bit 权重打包为 1 字节（低 4 位偶下标 / 高 4 位奇下标，偏移 `+8` 映射至 `[0, 15]`），每组 16 字节 + 2 字节 scale（18 B / 32 参数）。
- **消除舍入偏差**：导出时先将每组 `scale` 舍入为 FP16，再使用 `float32(scale_f16)` 量化权重整数，保证浏览器反量化结果与导出端完全一致。
- **零拷贝与去冗余**：`RMSNorm` 保留 FP32，浏览器端直接以 `Float32Array` 视图零拷贝读取；启用 `tie_word_embeddings` 时不重复存储 `lm_head.weight`，推理时直接复用 `embed_tokens`。

### 2. HTML-Safe Base122 + 自动 Gzip + 分片释放

为了把 145M MoE 模型塞进 100 MB 的单文件 HTML 并避免加载时内存爆炸：

- **HTML-Safe Base122 编码**：相比 Base64（33% 膨胀），Base122 以 7-bit UTF-8 传输大幅减少体积开销；`scripts/build_html.py` 将 6 个在 `<script>` 中不安全的字符（`\0, \n, \r, &, <, \`）转义为 2 字节 UTF-8 字符，从数学上杜绝 `</script>` 与 `<!--` 破坏内嵌标签。
- **自动 Gzip 兜底**：当估算未压缩 HTML 体积超过 `95 MB`（如 `MiniMind2-MoE 145M`）时，自动启用 `gzip -9` 压缩，并在浏览器 Worker 内通过原生 `DecompressionStream('gzip')` 流式解压。
- **逐片传输与 DOM 即时释放**：权重按固定分片拆成多个 `<script class="mm2-weight-chunk" type="text/plain">` 标签。主线程每发送一个分片给 Worker 后，**立即清空其 `textContent` 并从 DOM 中移除**；Worker 端直接通过查表将字符串解码写入预分配 `ArrayBuffer`（不调用 `atob()`），避免峰值内存翻倍。

### 3. 完全配置驱动的纯 JS 推理引擎（`src/engine.js`）

- **零硬编码维度**：启动时从 `.mm2b` JSON 头动态解析 `hidden_size`、`num_hidden_layers`、`num_attention_heads`、`num_key_value_heads`、`head_dim`、`intermediate_size`、`vocab_size`、`rope_theta`、`rms_norm_eps`、`tie_word_embeddings` 以及 MoE 相关配置（`use_moe`、`n_routed_experts`、`num_experts_per_tok`、`n_shared_experts`）。
- **核心算子**：完整实现 `RMSNorm`、**Half-Split RoPE**（与 HuggingFace `rotate_half` 严格对齐）、`GQA` 分组查询注意力、`SwiGLU`、Top-K Softmax MoE 门控路由（支持概率归一化与共享专家）以及 `repetition_penalty` + `temperature` + `top_p` 采样。
- **高性能与低 GC 策略**：初始化时预计算 65536 项 `FP16_TO_FP32` 查表，在 `matvecQ8` / `matvecQ4` 融合反量化点积内核中零 `DataView` 开销；预分配并复用工作缓冲避免推理循环频繁触发垃圾回收。
- **KV Cache 公共前缀复用**：多轮对话追问时自动对比新旧 token 序列的公共前缀，仅 prefill 新增部分；超出 `maxContextLen` 时自动截断并保留 system prompt 与最近轮次。

### 4. 纯 JS Byte-Level BPE 分词与中文防乱码（`src/tokenizer.js`）

- 对齐 HuggingFace `PreTrainedTokenizerFast` 的 `ByteLevel` 预分词与 `merges` 贪心合并（同时兼容二元数组与空格字符串两种 `merges` 格式），严格遵循 ChatML 对话模板且不重复拼接 `bos_token_id`。
- **跨 token UTF-8 残余字节缓冲**：小词表（6400）下单个汉字常被拆分为多个 byte-level token。流式解码器缓存未凑齐完整 UTF-8 字符的尾字节，待下一 token 到达后再输出，确保流式渲染全程**零 `\ufffd` 乱码**。

### 5. `file://` 兼容、可中断推理与双端对齐

- **内联 Blob Web Worker**：由于 `file://` 协议限制外部 Worker 与 ES Module，构建时将 `src/tokenizer.js`、`src/engine.js` 与 `src/worker.js` 拼装为文本内嵌，运行时通过 `new Blob(...)` + `URL.createObjectURL` 启动 Worker。
- **无需 `SharedArrayBuffer` 的实时中断**：推理循环每生成一个 token 即通过 `setTimeout(0)` 让出事件循环，随时响应主线程发来的 `stop` / `reset` 消息。
- **单一事实来源（UMD）**：`tokenizer.js` 与 `engine.js` 不使用 ESM `import/export`，而是采用 UMD 导出。`scripts/verify_alignment.py` 使用 Node.js 直接执行与浏览器**完全同一份源码**，与 Python HuggingFace 模型进行分词、流式解码、Base122 往返、MoE 路由与末位 logits 数值对齐校验。
- **自动化离线门禁**：`scripts/build_html.py` 剔除不透明权重分片后对 HTML/CSS/JS 执行正则审计，拦截 `<script src>`、`<link href>`、`@import`、`url(http...)`、`fetch(`、`XMLHttpRequest`、`WebSocket`、`EventSource` 等外链与网络调用（仅豁免设置“关于”中带 `data-about-link="1"` 的纯文本被动超链接）。

---

## 快速开始

### 直接使用（推荐）

前往 [GitHub Releases](https://github.com/he0llo/OneFileLLM/releases) 下载任意一个离线 HTML 文件，断网直接双击用现代浏览器（Chrome / Edge / Firefox / Safari）打开即可对话。

### 从源码自行构建

#### 环境要求
- Python 3.10+
  - 导出与打包依赖：`numpy`、`safetensors`、`huggingface_hub`
  - 精度对齐验证额外需要：`torch`、`transformers`、`Node.js`

#### 构建步骤

```powershell
# 1. 下载模型、量化导出 .mm2b 与精简分词器（可选：26m | 104m | moe）
python scripts/prepare_model.py --variant 26m
python scripts/prepare_model.py --variant 104m
python scripts/prepare_model.py --variant moe

# 2. （可选）运行 HF vs Node.js 分词、Base122 与前向 logits 对齐验证
python scripts/verify_alignment.py --variant 26m
python scripts/verify_alignment.py --variant 104m
python scripts/verify_alignment.py --variant moe

# 3. 打包为完全离线单文件 HTML（输出到 dist/ 并自动执行体积与离线审计）
python scripts/build_html.py --variant 26m
python scripts/build_html.py --variant 104m
python scripts/build_html.py --variant moe
```

常用构建参数（`scripts/build_html.py`）：
- `--encoding auto|base64|base122`：权重传输编码（`moe` 默认 `base122`，其余默认 `base64`）。
- `--compress auto|none|gzip`：估算体积超过 `--gzip-threshold`（默认 `95,000,000` 字节）时自动开启 `gzip -9`。
- `--max-ctx`：浏览器端最大上下文长度（默认 `2048`）。

---

## 项目结构

```text
OneFileLLM/
├── AGENTS.md                        # 项目硬性约束与工程约定
├── docs/
│   └── PROJECT_PLAN.md              # 详细方案设计、.mm2b 格式规范与验收记录
├── scripts/
│   ├── prepare_model.py             # 下载/读取权重、q8_0/q4_0 量化、导出 .mm2b 与精简分词器
│   ├── build_html.py                # 单文件打包、Base122/Gzip 分片、体积报告与离线静态审计
│   └── verify_alignment.py          # Python HF vs Node.js 分词、解码、路由与 logits 对齐校验
├── src/
│   ├── tokenizer.js                 # 纯 JS Byte-Level BPE 编码 + 跨 token UTF-8 流式解码器
│   ├── engine.js                    # 纯 JS 配置驱动 Llama/MoE 推理引擎（q8_0/q4_0 + KV Cache）
│   ├── worker.js                    # Blob Web Worker：分块解码、流式解压、可中断推理循环
│   └── template.html                # 纯原生 Material Design 3 响应式离线聊天 UI
├── .gitignore                       # 排除 models/、build/、dist/ 与缓存目录
└── README.md
```

> 本地运行生成的 `models/`（原始权重）、`build/`（量化中间文件）和 `dist/`（打包后的大体积 HTML 成品）已通过 `.gitignore` 排除，保持 Git 仓库轻量清爽。

---

## 致谢与作者

- **作者**：[he0llo](https://github.com/he0llo/OneFileLLM)
- **模型来源**：感谢开源项目 `jingyaogong/MiniMind` 系列提供的轻量中文对话模型权重（`MiniMind2-Small`、`MiniMind2`、`MiniMind2-MoE`）。
