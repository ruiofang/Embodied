# 🎯 LocateAnything · Jetson Orin 部署说明（中文）

基于 NVIDIA **LocateAnything-3B** 视觉-语言定位模型（Qwen2.5-3B + Moon-ViT），在 **Jetson Orin（aarch64, sm87, JetPack 6 / CUDA 12.6）** 上的离线推理与实时摄像头演示工程。

> 🇺🇸 上游英文文档：[README.md](README.md) · [训练](document/TRAINING.md) · [数据](document/DATA_PREPARATION.md) · [评测](evaluation/README.md) · [结果](document/RESULTS.md)

---

## ✨ 项目能做什么

| 能力 | 说明 |
|---|---|
| 🎯 **目标检测** | 给定多个类别词，定位图像中的所有实例（输出带类别标签的边界框） |
| 🔎 **指代理解** | 用一句自然语言描述定位画面里的目标（"穿红衣服的人"） |
| 🔤 **场景文字检测 / OCR 定位** | 在图片中圈出所有文字 |
| 🖱️ **GUI 元素定位** | 在屏幕截图中点出/框出按钮、菜单等 UI 元素 |
| 📍 **点定位** | 给出目标的中心点坐标 |

模型用 **Parallel Box Decoding (PBD)** 把整框 `(x₁,y₁,x₂,y₂)` 一次性并行解码出来，远快于传统 token-by-token 的坐标生成。

---

## 🖥️ 测试硬件 / 软件

| 项目 | 版本 |
|---|---|
| 平台 | NVIDIA Jetson Orin（aarch64，sm_87 / Ampere） |
| 系统 | Ubuntu + JetPack 6（R36.4） |
| CUDA | 12.6（`/usr/local/cuda-12.6`） |
| Python | 3.10 |
| PyTorch | 2.8.0（自带 CUDA 12.6） |
| transformers | 4.57.1 |
| flash-attn | 2.8.2（可选，已装但模型 forward 未启用 fa2 路径，详见下方限制） |

> ⚠️ **MagiAttention 不能在 Orin 上编译**：其核心 FFA 内核硬编码 `arch=compute_90a`，使用 Hopper/Blackwell 专属 MMA 指令（`SM100_MMA_F8F6F4_SS`、UMMA、WGMMA、TMA），**Ampere（含 Orin sm87）无法支持**。本工程在 Orin 上自动回退到 PyTorch SDPA。

---

## 📁 工程结构

```
Embodied/
├── locateanything_worker.py       # 通用推理 Worker（一次加载，多次复用）
├── run_annotate.py                # 单图标注脚本（命令行）
├── webui/
│   ├── local_web.py               # Web UI：上传图片 → 可视化检测结果（端口 7860）
│   ├── realtime_web.py            # Web UI：摄像头实时检测（MJPEG 流，端口 7861）
│   ├── run_local_web.sh           # 启动 local_web 的脚本
│   ├── index.html                 # 上传页前端
│   └── realtime.html              # 实时页前端
├── models/
│   └── LocateAnything-3B/         # 模型权重（已迁入工程目录，约 7.2 G）
├── assets/
│   ├── images/                    # 测试图
│   └── results/                   # 标注输出
└── eaglevl/                       # 上游训练/模型实现源码
```

模型默认从 `models/LocateAnything-3B/` 加载，避免 `~/.cache` 被清空时丢权重。

---

## 🚀 快速上手

### 1. 单图标注

```bash
cd /home/orin/Downloads/Eagle/Embodied
.venv/bin/python run_annotate.py \
  --image assets/images/OIP.jpeg \
  --prompt "person,car,bicycle" \
  --output assets/results/OIP_annotated.jpg
```

可调参数：

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--image` | `assets/images/OIP.jpeg` | 输入图片 |
| `--prompt` | `person,car,bicycle` | 类别（用 `,` 或 `，` 分隔） |
| `--model` | 工程内 `models/LocateAnything-3B` | 模型路径 |
| `--device` | `cuda` | 推理设备 |
| `--dtype` | `bf16` | 推理精度，可选 `bf16` / `fp16` |
| `--generation_mode` | `fast` | `fast`(MTP) / `slow`(NTP) / `hybrid` |
| `--max_new_tokens` | `256` | 单次生成最大 token，太短会截断 |
| `--temperature` | `0.0` | `0` 为贪心解码 |
| `--realtime` | 关 | 低时延预设（fast + 贪心 + 96 tokens） |

输出示例（`raw_answer`）：

```
<ref>person</ref><box><181><246><344><685></box>
<ref>car</ref><box><0><356><127><600></box><box><287><358><523><597></box> ...
<ref>bicycle</ref><box><223><431><306><756></box>
```

`run_annotate.py` 内的 `parse_labeled_boxes()` 已正确处理"一个 `<ref>` 后跟多个 `<box>`"的格式（继承上一次类别名）。

### 2. 上传图片 Web UI

```bash
cd /home/orin/Downloads/Eagle/Embodied
bash webui/run_local_web.sh
# 浏览器打开 http://<orin-ip>:7860
```

环境变量（脚本和 [`webui/local_web.py`](webui/local_web.py) 都支持）：

```bash
MODEL_PATH=...           # 模型路径，默认工程内副本
DEVICE=cuda              # 设备
LOCAL_FILES_ONLY=1       # 离线模式
```

### 3. 摄像头实时检测

```bash
cd /home/orin/Downloads/Eagle/Embodied
DTYPE=bf16 CAMERA=4 .venv/bin/python webui/realtime_web.py
# 浏览器打开 http://<orin-ip>:7861
```

环境变量：

| 变量 | 默认 | 说明 |
|---|---|---|
| `DTYPE` | `fp16` | 推理精度，**Orin 推荐 `bf16`**（fp16 易出空结果） |
| `CAMERA` | `4` | `/dev/videoN` 节点号 |
| `CAP_WIDTH` / `CAP_HEIGHT` | `640` / `480` | 摄像头分辨率 |
| `INFER_LONG_SIDE` | `640` | 推理时图片长边 |
| `MAX_NEW_TOKENS` | `256` | 太短会截断输出 |
| `QUANT` | `none` | `int8` / `int4`（依赖 bitsandbytes，aarch64 上可能不可用） |

页面上可在文本框输入新的类别词触发重新检测。

### 4. 在 Python 里直接用 Worker

```python
import torch
from PIL import Image
from locateanything_worker import LocateAnythingWorker

worker = LocateAnythingWorker(
    "models/LocateAnything-3B",       # 工程内模型路径
    device="cuda",
    dtype=torch.bfloat16,
    local_files_only=True,            # 离线
)

img = Image.open("xxx.jpg").convert("RGB")

# 多类别检测
print(worker.detect(img, ["person", "car"])["answer"])

# 指代定位（多实例）
print(worker.ground_multi(img, "穿红衣服的人")["answer"])

# 文字检测
print(worker.detect_text(img)["answer"])

# GUI 元素点定位
print(worker.ground_gui(img, "搜索按钮", output_type="point")["answer"])
```

更多接口见 [`locateanything_worker.py`](locateanything_worker.py)：`predict / detect / ground_single / ground_multi / ground_text / detect_text / ground_gui / point` 以及 `parse_boxes / parse_points`。

---

## 📐 输出格式与坐标解析

模型生成的特殊 token：

- **边界框**：`<ref>类别</ref><box><x1><y1><x2><y2></box>`，坐标是 `[0, 1000]` 的整数（除以 1000 得到相对坐标）
- **点**：`<box><x><y></box>`
- **无目标**：`<box>none</box>`

通用解析（保留类别）：

```python
import re

def parse_labeled_boxes(answer, w, h):
    pat = re.compile(r"<ref>(.*?)</ref>|<box><(\d+)><(\d+)><(\d+)><(\d+)></box>")
    boxes, label = [], "object"
    for m in pat.finditer(answer):
        if m.group(1) is not None:
            label = m.group(1).strip() or "object"; continue
        x1, y1, x2, y2 = map(int, m.group(2, 3, 4, 5))
        boxes.append(dict(label=label,
                          x1=x1/1000*w, y1=y1/1000*h,
                          x2=x2/1000*w, y2=y2/1000*h))
    return boxes
```

---

## ⚡ 性能现状（Jetson Orin）

| 指标 | 数值 | 说明 |
|---|---|---|
| 单次推理 | **~2–3 s** | bf16 + SDPA + `max_new_tokens=256` |
| 推理后端 | SDPA（PyTorch 内置） | MagiAttention 无法编译，flash-attn 已装但模型 forward 未注册 fa2 分支 |

> 💡 **0.3 s 是论文里 H100 单卡的数字（12.7 BPS）**，Orin 算力约为 H100 的 1/10，且缺 Hopper 的 WGMMA/TMA，物理上达不到该数字。Orin 现实目标是 ~1–2 s。

可进一步提速的方向：

1. 给 `modeling_qwen2.py` 增加 `flash_attention_2` 分支（已装 flash-attn 2.8.2，但模型 forward 只识别 magi/sdpa）
2. 减小 `max_new_tokens`、固定输入分辨率、`torch.compile`
3. 关闭 verbose、避免每帧重 tokenize

---

## 🛠️ 常见问题

**Q：第一次跑很慢、输出空？**
A：第一次 `from_pretrained` 会编译/加载远程模块，正常现象。如果输出空，先把 `DTYPE` 设成 `bf16`，并把 `MAX_NEW_TOKENS` 提到 ≥ 256。

**Q：实时页面出框但全部叫 `object`？**
A：旧版 `parse_labeled_boxes` 只让紧贴 `<ref>` 的第一个 box 拿到标签，已修正为"沿用最近一次 `<ref>`"。如果你自己改过解析器请同步修。

**Q：摄像头打不开？**
A：检查 `ls /dev/video*`，把 `CAMERA` 设成对应编号；浏览器侧调用本地摄像头需要安全上下文（`localhost` 或 HTTPS）。

**Q：bitsandbytes int8/int4 报错？**
A：aarch64 上没有官方预编译 wheel，会自动回退到原 dtype，不影响功能。

**Q：MagiAttention 编译失败？**
A：**别再尝试了**，Orin sm87 不支持。详见 [`/memories/repo/deployment-notes.md`](.) 中的记录：FFA 内核引用了 Blackwell-only 的 `cute::SM100_MMA_F8F6F4_SS`。

---

## 📦 模型管理

模型权重已从 HF 缓存复制到工程目录：

```
models/LocateAnything-3B/   ← 7.2 G，已加入 .gitignore
```

如需重新放置，把 HF 缓存里的 snapshot 解链复制即可：

```bash
SRC=~/.cache/huggingface/hub/models--nvidia--LocateAnything-3B/snapshots/<HASH>
DST=./models/LocateAnything-3B
mkdir -p "$DST"
rsync -aL "$SRC"/ "$DST"/
```

---

## 📜 许可

- 代码：Apache 2.0
- 模型：[NVIDIA License](LICENSE_MODEL)

## 📖 引用

```bibtex
@article{wang2025locateanything,
  title={LocateAnything: Fast and High-Quality Vision-Language Grounding with Parallel Box Decoding},
  author={Wang, ...},
  journal={...},
  year={2025}
}
```

详细方法、数据集、训练细节见上游英文 [README.md](README.md)。
