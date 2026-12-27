# OneFileLLM

将完整的大语言模型权重、Byte-Level BPE 分词器、纯 JS / 内联微体积 WASM SIMD128 推理与微调引擎、可选微型本地知识检索（Micro-RAG）以及 Material Design 3 聊天界面全部打包进**单个独立 HTML 文件**，体积严格控制在 **100 MB 以内**，断网环境下双击（`file://`）即可在浏览器本地进行流式中文对话与小样本微调。

- **真·单文件完全离线**：零后端、零 CDN、零网络字体、零外部 JS/CSS/WASM 文件，构建期自动执行静态正则审计，严禁任何外部资源加载标签或网络 API 调用。
- **零重型框架 + 7.98 KB 内联 WASM SIMD128**：不依赖 `Transformers.js`、`WebLLM`、`ONNX Runtime Web` 或外部工具链；纯 Python 直接生成的 7,984 B WASM SIMD128 内核与 `.mm2b` 权重零拷贝共享 `WebAssembly.Memory`，Prefill 实测提速 **4.07×–5.70×**，不支持 SIMD 的浏览器自动无感回退纯 JS。
- **浏览器端低配友好分级 QLoRA 微调**：冻结前缀特征缓存 + 最后 2–3 层 Attention & FFN（MoE 为 Shared Expert + FP32 路由）LoRA，内置 12 条防遗忘锚点回放、过拟合早停与可选微型本地知识检索协同（Micro-RAG），支持 5–15 句知识点快速微调并一键导出 `.mm2lora` 或新的 `< 100 MB` 单文件 HTML。
- **严格体积工程**：`Q8_0`/`Q4_0` 分组量化 + `.mm2b` 自定义二进制格式 + HTML-Safe Base122 + 超 95 MB 自动 `gzip`（浏览器原生 `DecompressionStream` 流式解压），连 145M 参数的 MoE 微调版也仅 **~82.71 MB**。

---

## 主要实现了什么

### 1. 三款实测可用的离线单文件中文大模型

所有版本共用同一套配置驱动的推理引擎、分词器、Worker 与前端 UI，仅通过 `--variant` 切换导出与打包：

| 版本 | 模型架构 | 量化 | 传输编码与分片 | `.mm2b` 权重 | 原版 HTML (`v1.0`) | 微调版 HTML (`*_ft`) | 数值对齐（vs Py Dequant） |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **MiniMind2-Small 26M** | Dense `8L × 512D`, GQA `8/2`, Vocab `6400` | `Q8_0` | `raw` (Base64) · 18 片 | 27.48 MB | 36.97 MB (`36,966,803 B`) | **37.16 MB** (`37,160,240 B`) | Cosine `1.00000000` |
| **MiniMind2 104M** | Dense `16L × 768D`, GQA `8/2`, Vocab `6400` | `Q4_0` | `raw` (Base64) · 38 片 | 58.63 MB | 78.50 MB (`78,497,359 B`) | **78.69 MB** (`78,690,796 B`) | Cosine `>= 0.9999` |
| **MiniMind2-MoE 145M** | MoE `8L × 640D`, GQA `8/2`, `4E(Top2)+1S` | `Q4_0` | `gzip+base122` · 46 片 | 81.72 MB | 82.52 MB (`82,518,977 B`) | **82.71 MB** (`82,712,414 B`) | Cosine `1.00000000` (路由 `8/8`) |

> 以上 HTML 文件均通过 `< 100,000,000 B` 硬红线与零外部请求静态审计（构建产物已加入 `.gitignore`，推荐通过 GitHub Releases 分发）。

### 2. 完整的 Material Design 3 离线对话前端

- **响应式 MD3 界面与动效**：浅色 / 深色主题切换、水波纹交互、标签页与列表入场动画、桌面端可折叠侧栏（Rail 模式）、移动端抽屉菜单；设置、微调与纠错弹窗防止点击外部误关闭。
- **多会话本地管理**：新建对话、搜索过滤、置顶/取消置顶、重命名、删除（支持 Snackbar 撤销）、清空全部；对话与推理参数自动保存至浏览器 `localStorage`（兼容 `file://`）。
- **流畅对话体验**：实时流式输出与随时中断、每条回复下方常驻显示生成速度（`tokens/s`）、Markdown / GFM 表格 / 代码语法高亮与一键复制、消息编辑重发、重新生成与「纠错并加入微调」、中文输入法防误触、回到底部按钮。
- **可调推理参数**：在设置面板中调整 `System Prompt`、`Temperature`、`Top-P`、`Repetition Penalty`、`Max Tokens` 以及是否显示「已参考本地知识」提示标签（默认关闭），输入框底部实时显示生成速度（`tokens/s`）与上下文用量。

### 3. 离线微调与知识工作台（`*_ft.html`）

- **样本与知识管理**：支持手动添加单条问答、批量粘贴 5–15 句纯知识点一键拆解多角度问答、导入 `.jsonl` / `.json` / `.txt`，以及从聊天记录一键纠错加入训练集。
- **可选微型本地知识检索协同（Micro-RAG）**：默认提供开关与召回测试框；中文 bigram + 英文词元平滑 BM25 检索带严格相关性门控，无关日常提问返回 0 条（零污染）。
- **浏览器缓存命名档案**：基于 `IndexedDB`（按模型签名隔离）管理多个微调档案，支持 `新建(未微调)`、`另存为`、`重命名`、`删除` 与下拉切换；训练完成自动保存到浏览器缓存而不自动下载文件。
- **导入与导出**：支持 `.mm2lora` (`MM2L` v1) FP16 轻量权重文件导入/导出，以及**一键导出内嵌 LoRA 与知识库的微调版单文件 HTML**（Worker 原生 `CompressionStream('gzip')` + JS `encodeBase122`，导出后仍 `< 100 MB`）。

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

### 6. 零依赖内联 WASM SIMD128 与分级 QLoRA 微调

- **纯 Python 生成 WASM SIMD128（`scripts/build_wasm_simd.py` → `src/wasm_simd.js`）**：无需 `clang`/`rustc`/`emcc`，直接输出 **7,984 B** `.wasm` 二进制（含 `Q8_0`/`Q4_0`/`F32` 前向、免转置反向及 4-token 批处理 `matmul4_*`）；单次算子校验最大误差 `<= 7.63e-6`，4-token Q4 批处理实测 **7.18×** 加速。
- **分级 QLoRA 反向引擎（`src/trainer.js`）**：支持 `fast`（顶部 SiLU Bottleneck Adapter + `deltaFinalNorm` + 独立 `lmHead` LoRA）、`balanced`（冻结前缀特征缓存 + 最后 2–3 层 Attn & FFN/Shared Expert + FP32 路由 LoRA）、`full`（全层 QLoRA）三档模式；`scripts/verify_finetune.py` 与 PyTorch autograd 逐张量校验，26M（三档）/ 104M / MoE 145M 梯度余弦相似度全部达到 **`1.000000`**。
- **低配端到端 10 句知识实测**（`balanced` 档，`rank=8`，60 步）：
  - **26M**：Loss `2.395 → 0.002`｜缓存 `4.3s` + 训练 `14.5s`｜`.mm2lora` `397.0 KB`｜WASM Prefill **5.70×**
  - **104M**：Loss `2.699 → 0.000`｜缓存 `25.8s` + 训练 `43.0s`｜`.mm2lora` `748.7 KB`｜WASM Prefill **4.25×**
  - **MoE 145M**：Loss `2.499 → 0.000`｜缓存 `20.8s` + 训练 `56.6s`｜`.mm2lora` `477.5 KB`｜WASM Prefill **4.07×**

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
# 1. （可选）重新生成并自测内联 WASM SIMD128 内核（生成 src/wasm_simd.js）
python -B scripts/build_wasm_simd.py

# 2. 下载模型、量化导出 .mm2b 与精简分词器（可选：26m | 104m | moe）
python -B scripts/prepare_model.py --variant 26m
python -B scripts/prepare_model.py --variant 104m
python -B scripts/prepare_model.py --variant moe

# 3. （可选）运行 HF vs Node.js 推理对齐回归校验
python -B scripts/verify_alignment.py --variant 26m
python -B scripts/verify_alignment.py --variant 104m
python -B scripts/verify_alignment.py --variant moe

# 4. （可选）运行 PyTorch vs JS 梯度对齐、10 句知识端到端微调、RAG 与 HTML 校验
python -B scripts/verify_finetune.py

# 5. 打包为完全离线单文件微调版 HTML（输出 dist/*_ft.html 并自动执行体积与离线审计）
python -B scripts/build_html.py --variant 26m
python -B scripts/build_html.py --variant 104m
python -B scripts/build_html.py --variant moe
```

常用构建参数（`scripts/build_html.py`）：
- `--encoding auto|base64|base122`：权重传输编码（`moe` 默认 `base122`，其余默认 `base64`）。
- `--compress auto|none|gzip`：估算体积超过 `--gzip-threshold`（默认 `95,000,000` 字节）时自动开启 `gzip -9`。
- `--max-ctx`：浏览器端最大上下文长度（默认 `2048`）。

---

## 项目结构

```text
OneFileLLM/
├── docs/
│   └── PROJECT_PLAN.md              # 详细方案设计、.mm2b 格式规范与验收记录
├── scripts/
│   ├── build_wasm_simd.py           # 纯 Python 生成 7.98 KB WASM SIMD128 内核与自测
│   ├── prepare_model.py             # 下载/读取权重、q8_0/q4_0 量化、导出 .mm2b 与精简分词器
│   ├── build_html.py                # 单文件打包、Base122/Gzip 分片、体积报告与离线静态审计
│   ├── verify_alignment.py          # Python HF vs Node.js 分词、解码、路由与 logits 对齐校验
│   └── verify_finetune.py           # 梯度对齐、10 句端到端微调、Micro-RAG、Base122 与 HTML 校验
├── src/
│   ├── wasm_simd.js                 # 自动生成的内联 WASM SIMD128 算子与内存布局封装
│   ├── tokenizer.js                 # 纯 JS Byte-Level BPE 编码 + 跨 token UTF-8 流式解码器
│   ├── engine.js                    # 纯 JS/WASM 配置驱动 Llama/MoE 推理引擎（含 LoRA 旁路与转置/批处理算子）
│   ├── trainer.js                   # 分级 QLoRA 微调引擎（特征缓存、锚点回放、.mm2lora FP16 序列化）
│   ├── rag.js                       # 微型本地知识检索协同（中文 bigram BM25 + 问答拆解）
│   ├── worker.js                    # Blob Web Worker：分块解码、WASM 初始化、微调训练与 HTML/LoRA 导出
│   └── template.html                # 纯原生 Material Design 3 响应式离线对话与微调工作台 UI
├── .gitignore                       # 排除 models/、build/、dist/ 与缓存目录
└── README.md
```

> 本地运行生成的 `models/`（原始权重）、`build/`（量化中间文件）和 `dist/`（打包后的大体积 HTML 成品）已通过 `.gitignore` 排除，保持 Git 仓库轻量清爽。

---

## 致谢与作者

- **作者**：[he0llo](https://github.com/he0llo/OneFileLLM)
- **模型来源**：感谢开源项目 `jingyaogong/MiniMind` 系列提供的轻量中文对话模型权重（`MiniMind2-Small`、`MiniMind2`、`MiniMind2-MoE`）。
