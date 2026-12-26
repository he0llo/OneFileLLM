# MiniMind2-Small (26M) 完全离线单文件 HTML 实施方案

> **状态**：待确认（文档已就绪，尚未开始下载模型与编写实现代码）
> **关联规则**：[AGENTS.md](../AGENTS.md)

---

## 1. 项目背景与阶段目标

本阶段目标是构建一个**完全离线、单文件、双击即用（`file://` 协议）**的 HTML 页面 `dist/minimind2_26m_offline.html`，内置 `jingyaogong/MiniMind2-Small`（26M 参数，原生中文对话模型），在断网浏览器环境中实现流畅的流式中文对话。

核心策略：
- **先小后大**：用 26M 快速验证「权重导出 → 量化打包 → 纯 JS 分词与推理 → 流式中文 UI → 精度对齐」全链路。
- **架构预留**：推理引擎、二进制格式与构建脚本从第一天起完全配置驱动，并同时实现 `q8_0` 与 `q4_0` 双内核，后续切换到 104M（`jingyaogong/MiniMind2`）无需修改引擎、分词器或前端代码。

---

## 2. 已核实的本地环境与模型规格

### 2.1 本地开发环境（已实测）

| 项目 | 实测结果 |
| :--- | :--- |
| 工作区 | `c:\AppEnglish\WorkSpace\Work`（当前为空，非 git 仓库） |
| Python | `3.12.7` |
| 已装 Python 包 | `torch 2.5.1+cu121`、`transformers 5.6.0`、`safetensors 0.8.0`、`huggingface_hub 1.20.1`、`modelscope 1.37.1`、`numpy 2.2.6`、`tokenizers 0.22.2` |
| Node.js | `v24.11.1` |
| 网络连通性 | Hugging Face (`https://huggingface.co`) 与 `hf-mirror.com` 均直连 HTTP 200；同时脚本支持 `--model-dir` 与可配置 ModelScope 源 |

> 备注：实测探针中 `https://modelscope.cn/api/v1/models/gongjy/MiniMind2-Small/repo?...` 返回 404，因此默认下载源优先使用 Hugging Face（可回退 `hf-mirror.com`），并保留 `--model-dir` 与 `--source modelscope --model-id ...` 支持。

### 2.2 模型规格对比：`MiniMind2-Small (26M)` vs `MiniMind2 (104M)`（已实测 HF 原始配置）

| 参数 / 属性 | `jingyaogong/MiniMind2-Small` (26M) | `jingyaogong/MiniMind2` (104M) |
| :--- | :--- | :--- |
| `architectures` / `model_type` | `LlamaForCausalLM` / `llama` | `LlamaForCausalLM` / `llama` |
| `hidden_size` | `512` | `768` |
| `num_hidden_layers` | `8` | `16` |
| `num_attention_heads` | `8` | `8` |
| `num_key_value_heads` | `2` | `2` |
| `head_dim` | `64` | `96` |
| `intermediate_size` | `1408` | `2048` |
| `vocab_size` | `6400` | `6400` |
| `max_position_embeddings` | `32768` | `32768` |
| `rms_norm_eps` | `1e-5` | `1e-5` |
| `rope_theta` | `1000000.0` | `1000000.0` |
| `rope_scaling` | `null` | `null` |
| `hidden_act` | `silu` | `silu` |
| `attention_bias` / `mlp_bias` | `false` / `false` | `false` / `false` |
| `tie_word_embeddings` | `true` | `true` |
| `bos_token_id` / `eos_token_id` | `1` / `2` | `1` / `2` |
| `model.safetensors` (FP16) | `51,667,832` B（74 个 tensor） | `208,078,080` B |
| 量化 2D 参数总数 | `25,821,184` | `104,005,632` |
| RMSNorm 1D 参数总数 | `8,704` | `25,344` |
| `group_size=32` 整除性 | `512`, `1408` 均为 32 倍数 | `768`, `2048` 均为 32 倍数 |

### 2.3 Tokenizer 与 ChatML 规范（已实测）

- **类型**：`PreTrainedTokenizerFast`，`model.type = "BPE"`，词表 `vocab_size = 6400`，`merges = 6141` 条。
- **关键细节**：`model.merges` 在 `tokenizer.json` 中为**二元数组** `["Ġ", "t"]` 格式（导出器同时兼容字符串格式）。
- **流水线**：`normalizer: None`；`pre_tokenizer: ByteLevel(add_prefix_space=False, trim_offsets=True, use_regex=True)`；`post_processor: None`；`decoder: ByteLevel`。
- **特殊 Token**：
  - `0`: `<|endoftext|>`（`pad_token` / `unk_token`）
  - `1`: `<|im_start|>`（`bos_token`）
  - `2`: `<|im_end|>`（`eos_token`）
- **`add_bos_token` / `add_eos_token`**：均为 `false`。
- **ChatML 对话模板**（来自 `chat_template.jinja`）：
  ```text
  <|im_start|>system
  {system_prompt}<|im_end|>
  <|im_start|>user
  {user_message}<|im_end|>
  <|im_start|>assistant
  {assistant_message}<|im_end|>
  ```
  生成提示词末尾为 `<|im_start|>assistant\n`，不在最前额外重复添加 `bos_token_id`。

### 2.4 体积测算

按 `group_size = 32`、FP16 scale（2 B/组）、FP32 RMSNorm（4 B/参数）计算：

| 模型 & 量化 | 权重二进制 (`.mm2b`) | Base64 编码后 | 预计最终 HTML | 相对约束 |
| :--- | :--- | :--- | :--- | :--- |
| 26M `q8_0`（34 B/32） | ~27.47 MB | ~36.63 MB | **~37.0 MB** | 低于 50 MB 目标 & 100 MB 红线 |
| 26M `q4_0`（18 B/32） | ~14.56 MB | ~19.41 MB | **~19.8 MB** | 远低于 50 MB |
| 104M `q4_0`（18 B/32） | ~58.60 MB | ~78.14 MB | **~78.5 MB** | 低于 100 MB 硬红线 |

---

## 3. 二进制权重格式规范（`.mm2b` v1）

采用**固定前缀 + UTF-8 JSON 元数据头 + 4 字节对齐 Payload** 设计，便于扩展与跨语言校验：

### 3.1 文件布局

```text
[0..3]    magic           4B ASCII: "MM2B"
[4..7]    version         uint32 LE: 1
[8..11]   header_json_len uint32 LE: UTF-8 JSON 字节长度
[12..15]  reserved        uint32 LE: 0
[16..]    header_json     header_json_len 字节 UTF-8 JSON
[pad..]   padding         0..3 字节补零，对齐至 4 字节边界
[data..]  payload         各 tensor 按头信息 offset 存放（均 4 字节对齐）
```

### 3.2 `header_json` 核心字段

```json
{
  "format": "mm2b",
  "version": 1,
  "model_name": "MiniMind2-Small",
  "quant_type": "q8_0",
  "group_size": 32,
  "scale_dtype": "f16",
  "norm_dtype": "f32",
  "config": {
    "hidden_size": 512,
    "num_hidden_layers": 8,
    "num_attention_heads": 8,
    "num_key_value_heads": 2,
    "head_dim": 64,
    "intermediate_size": 1408,
    "vocab_size": 6400,
    "max_position_embeddings": 32768,
    "rms_norm_eps": 1e-5,
    "rope_theta": 1000000.0,
    "tie_word_embeddings": true,
    "bos_token_id": 1,
    "eos_token_id": 2
  },
  "tensors": [
    {
      "name": "model.embed_tokens.weight",
      "dtype": "q8_0",
      "shape": [6400, 512],
      "scales_offset": 0,
      "scales_bytes": 204800,
      "data_offset": 204800,
      "data_bytes": 3276800
    }
  ]
}
```

### 3.3 SoA（Structure-of-Arrays）分块量化布局

每个量化 2D 张量 `[rows, cols]`（要求 `cols % group_size === 0`）按行优先切分为 `groups_per_row = cols / 32` 组：

1. **Scales 区**：`Uint16Array`，共 `rows * groups_per_row` 个 FP16 scale（小端），末尾补零对齐至 4 字节。
2. **Quant Data 区**：
   - **`q8_0`**：`Int8Array`，每组 32 个 `int8`，取值范围 `[-127, 127]`。反量化：`w = q * f16_to_f32(scale)`。
   - **`q4_0`**：`Uint8Array`，每组 16 字节（32 个 4-bit 权重）。字节 `k` 的**低 4 位**存偶数元素 `2k`、**高 4 位**存奇数元素 `2k+1`；存储时加偏移 `+8`（映射 `[-8, 7]` → `[0, 15]`，量化时裁剪到 `[-7, 7]` 或 `[-8, 7]`）。反量化：`w = (nibble - 8) * f16_to_f32(scale)`。
3. **量化精度细节**：先计算 `scale_f32 = max(|group|) / qmax`，将其转换为 FP16 后再还原为 `scale_q = float32(float16(scale_f32))`，并用 `round(group / scale_q)` 得到最终整数，消除 scale 舍入误差。
4. **运行时加速**：JS 初始化时一次性构建 65536 项 `FP16_TO_FP32` (`Float32Array`) 查表，点积内核内直接 `FP16_TO_FP32[scales[g]]`，零 `DataView` 调用。
5. **RMSNorm 张量**：以 `float32` 连续存储（4 字节对齐），加载时直接用 `new Float32Array(buffer, base + offset, len)` 零拷贝视图读取。

---

## 4. 模块详细设计

### 4.1 `scripts/prepare_model.py`
- 参数：`--model-dir`（优先本地目录）、`--repo-id`（默认 `jingyaogong/MiniMind2-Small`）、`--source`（`auto|hf|hf-mirror|modelscope`）、`--quant`（`q8_0|q4_0`，默认 `q8_0`）、`--group-size`（默认 `32`）、`--out-dir`（默认 `build/`）。
- 流程：
  1. 定位或下载模型文件（`config.json`、`model.safetensors`、`tokenizer.json`、`tokenizer_config.json`、`chat_template.jinja`）。
  2. 读取 `config.json` 与 `safetensors` 权重，校验 `tie_word_embeddings` 与维度整除性。
  3. 按 `q8_0` / `q4_0` 量化所有 2D 权重（跳过独立 `lm_head.weight` 若 tied），RMSNorm 保留 FP32，写出 `build/model_<quant>.mm2b`。
  4. 精简 `tokenizer.json` + `tokenizer_config.json` 导出 `build/tokenizer_slim.json`（仅保留 `vocab` / `id_to_token`、`merges`、特殊 token、`chat_template` 相关信息，去除无用训练元信息）。
  5. 打印量化前后字节数、压缩比、及 Base64 内嵌后的预估 HTML 体积。

### 4.2 `src/tokenizer.js`
- 纯 JS 无依赖 UMD 模块（浏览器全局 + Node `module.exports`）。
- 编码 `encode(text, { addSpecial = true })`：
  - 按特殊 token（`<|endoftext|>`、`<|im_start|>`、`<|im_end|>` 等，最长优先）切分，特殊 token 直接映射 ID，避免被 BPE 拆分。
  - 普通文本使用与 HF `ByteLevel(use_regex=True)` 对齐的 GPT-2 预分词正则切块。
  - 每块 UTF-8 编码后通过 `bytes_to_unicode` 映射为 byte-level 字符序列。
  - 使用预建 `mergeRank` (`Map`) 执行 BPE 贪心最小 rank 合并，查 `vocab` 得 token ID。
- 对话模板 `applyChatTemplate(messages, { addGenerationPrompt = true })`：与 `chat_template.jinja` 严格一致，生成 `<|im_start|>role\ncontent<|im_end|>\n`。
- 流式防乱码解码器 `createStreamDecoder()`：
  - 内部维护 `unicode_to_bytes` 映射与待拼接的残余字节缓冲 `pendingBytes`。
  - 每次 `push(tokenId)` 先把该 token 对应的原始字节追加到 `pendingBytes`，结合 UTF-8 多字节序列边界与 `new TextDecoder('utf-8', { fatal: false })` 仅解码**已完整**的 UTF-8 字符，残缺尾字节留待下一 token，保证流式全程**零 `\ufffd`**。
  - 生成结束调用 `flush()` 输出/收尾残留字节。

### 4.3 `src/engine.js`
- 纯 JS 无依赖 UMD 模块，完全由 `.mm2b` 头中的 `config` 与 `quant_type` 驱动。
- 核心组件：
  - `loadFromArrayBuffer(buffer)`：解析魔数、版本、头 JSON，构建各层零拷贝 TypedArray 视图；建立 `FP16_TO_FP32` 查表；按 `config` 预计算 `RoPE` `cos`/`sin` 缓存（按需扩展至 `maxSeqLen`）与复用工作区（`x`、`xb`、`xb2`、`q`、`k`、`v`、`att`、`hb`、`hb2`、`logits`）。
  - 算子：`rmsNorm`、`applyRopeHalfSplit`、`matvecQ8` / `matvecQ4`（融合反量化点积）、`embedLookupQ8` / `embedLookupQ4`（按需反量化单行 token 向量）、`swiGLU`（`silu(gate) * up`）。
  - 注意力与缓存：`GQA`（`qHeads / kvHeads` 组映射）+ 预分配 `KV Cache`（支持**公共前缀复用**，多轮追问无需重复 prefill 历史）+ **滑动窗口截断**（超出 `maxContextLen` 时保留 system prompt 与最近完整对话轮次）。
  - 采样：`repetition_penalty` → `temperature`（`<= 0` 时走贪婪 `argmax`）→ `top_p` nucleus sampling（复用缓冲避免频繁分配）。
  - 暴露单步前向 `forwardToken(tokenId, pos)` 以便 `scripts/verify_alignment.py` 直接对比 HF logits。

### 4.4 `src/worker.js`
- 通过 `Blob` + `URL.createObjectURL` 内联运行（`src/tokenizer.js` + `src/engine.js` + `src/worker.js` 源码拼装）。
- 消息协议：
  - `init`：接收 Base64 字符串或分片，执行**分块 Base64 解码写入预分配 `ArrayBuffer`**（按固定 chunk 如 1MB 字符切片），持续回报 `progress`（阶段、百分比、已解码字节）。
  - `generate`：接收对话 `messages` 与采样参数（`temperature`、`top_p`、`max_tokens`、`repetition_penalty`、`max_context`），在生成循环内每 token 回传 `token` 增量文本与实时统计（`tokens/s`、上下文长度、prefill 耗时），每步通过 `setTimeout(0)` / 消息让出事件循环检查 `stop` 标志以实现**实时中断**。
  - `stop` / `reset`：置位中断标志 / 清空 KV Cache。

### 4.5 `src/template.html`
- 纯原生 HTML5 + CSS3（支持 `prefers-color-scheme` 深浅色自适应，零外部字体与图标）。
- 界面要素：
  - 顶部标题栏：模型名称、量化类型与参数规模徽章（由构建时元数据自动填充，104M 时自动更新）。
  - 模型解码加载进度条（解码完成自动折叠/隐藏并释放 DOM 中 Base64 文本内存）。
  - 聊天消息区：用户/助手气泡区分、流式增量渲染、`textContent` 安全转义避免 XSS、自动滚动（用户上滑时不强制抢滚）。
  - 输入区：多行输入框（`Enter` 发送、`Shift+Enter` 换行）、发送 / 停止 / 清空按钮。
  - 折叠式设置面板：`System Prompt`、`Temperature`、`Top-P`、`Max Tokens`、`Repetition Penalty`。
  - 底部状态栏：离线就绪状态、生成速度（`tokens/s`）、当前上下文长度 / 上限。
- 权重嵌入：`<script id="mm2-weights-b64" type="text/plain">...</script>` + `<script id="mm2-tokenizer-json" type="application/json">...</script>`。

### 4.6 `scripts/build_html.py`
- 参数：`--weights`（默认 `build/model_q8_0.mm2b`）、`--tokenizer`（默认 `build/tokenizer_slim.json`）、`--out`（默认 `dist/minimind2_26m_offline.html`）。
- 合并 `src/template.html`、`src/tokenizer.js`、`src/engine.js`、`src/worker.js`、精简分词器与分块换行的 Base64 权重。
- 自动化校验：
  1. 输出各模块字节数明细表（UI/代码、Tokenizer、权重二进制、Base64、总 HTML 大小）。
  2. 硬红线校验：总字节数 `< 100,000,000`（26M 时提示是否 `< 50 MB`）。
  3. 离线校验：正则扫描剔除权重数据后的 HTML/CSS/JS，确认零 `http://` / `https://` 外链资源加载标签、`@import`、`fetch(`、`XMLHttpRequest`、`WebSocket`、`EventSource`。

### 4.7 `scripts/verify_alignment.py`
- 调用本地 Python HF（`AutoTokenizer` + `AutoModelForCausalLM`）与 Node.js（直接加载 `src/tokenizer.js`、`src/engine.js`）做双端对齐校验：
  1. **分词对齐**：测试句（`"你好，请介绍一下你自己"`）、多轮 ChatML 模板、中英混排、标点、换行与 emoji，要求 token ID 序列 **100% 完全一致**。
  2. **流式解码防乱码**：对上述中文测试句逐 token 调用 `StreamDecoder.push()`，断言每一步输出均不包含 `\ufffd`（``），且最终拼接结果与原始字符串一致。
  3. **前向 Logits 对齐**：对比 `q8_0` 量化权重在 HF（参考 FP32 / 量化仿真）与 Node `src/engine.js` 上的末位 logits **余弦相似度**、**RMSE**、**Max Abs Diff**、**Top-1 / Top-5 重合度**。
  4. **生成合理性验证**：贪婪解码生成前 15~20 个 token，打印输出中文文本确认无维度错位、RoPE 符号错误或乱码。
  5. **4-bit 链路抽测**：若存在 `build/model_q4_0.mm2b`（或传 `--check-q4`），同时验证 `q4_0` 的前向 logits 合理性与生成输出。

---

## 5. 实施步骤顺序

确认本方案后，按以下顺序逐步推进与验证：

1. **Step 1**：编写 `scripts/prepare_model.py`，拉取 `jingyaogong/MiniMind2-Small`（26M）并导出 `build/model_q8_0.mm2b`（以及 `q4_0` 测试包）和 `build/tokenizer_slim.json`，核对体积报告。
2. **Step 2**：编写 `src/tokenizer.js`，实现 byte-level BPE 编码、ChatML 模板与跨 token UTF-8 流式解码器，立即用 Node 对齐 HF `AutoTokenizer` 验证 100% 一致。
3. **Step 3**：编写 `src/engine.js`，实现配置驱动 Llama 架构、融合 `q8_0`/`q4_0` 算子、half-split RoPE、GQA KV Cache、滑动窗口截断与采样器。
4. **Step 4**：编写 `scripts/verify_alignment.py`，跑通 `q8_0` 与 `q4_0` 的 HF vs Node 数值对齐与中文贪婪续写验证。
5. **Step 5**：编写 `src/worker.js` 与 `src/template.html`，实现 Blob Worker 分块 Base64 解码、流式聊天 UI、折叠设置面板、中断与状态栏。
6. **Step 6**：编写 `scripts/build_html.py`，打包生成 `dist/minimind2_26m_offline.html`，输出体积报告并完成离线外链静态校验。
7. **Step 7**：执行端到端冒烟验证（检查产物内嵌 JS 语法、双击/`file://` 兼容性要点及最终报告汇总）。

---

## 6. 双版本构建与验收记录（26M & 104M 已实测通过）

通过 `--variant 26m|104m` 统一管理两个版本，引擎、分词器、Worker 与前端 UI 零硬编码共享同一套源码：

```powershell
# 104M (Q4_0) — 当前主力版本
python scripts/prepare_model.py --variant 104m
python scripts/verify_alignment.py --variant 104m
python scripts/build_html.py --variant 104m

# 26M (Q8_0) — 轻量兼容版本
python scripts/prepare_model.py --variant 26m --model-dir models/MiniMind2-Small
python scripts/verify_alignment.py --variant 26m
python scripts/build_html.py --variant 26m
```

### 实测体积与精度对比

| 版本 | 量化 | `.mm2b` 原始 | 最终 HTML 大小 | 编码/分片 | `vs HF FP32` Cosine | `vs Py Dequant` Cosine | 解码速度 (Node 单线程) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `MiniMind2-Small` (26M) | `q8_0` | `27,482,864 B` (27.48 MB) | **`36,862,276 B` (36.86 MB)** | raw / 18 shards | `0.999467` (16/16 exact) | `1.00000000` | ~39 tok/s |
| `MiniMind2` (104M) | `q4_0` | `58,629,888 B` (58.63 MB) | **`78,392,846 B` (78.39 MB)** | raw / 38 shards | `0.974926` (Top-1 match, 4/5 Top-5) | `1.00000000` | ~11–13 tok/s |

> `scripts/build_html.py` 默认 `--compress auto`：若估算原始 Base64 HTML 超过 `95,000,000` 字节，自动启用 `gzip -9` + 浏览器原生 `DecompressionStream('gzip')` 流式解压（实测 104M 开启 gzip 后可进一步降至 **`70.53 MB`**），确保最终单文件稳稳低于 `100,000,000` 字节。
