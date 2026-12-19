![Antigravity & Gemini × Google Colab A100 封面](./images/header_5_2.jpg)

# 别只用网页版 Gemini 了！用 AI Agent 接管 Google Colab A100，一键部署 Qwen4-35B-A3B（512K 上下文 + 103 tok/s）

很多人开通了 **Google AI Pro** 会员后，平时只用来在网页上跟 Gemini 聊天，其实你白白浪费了里面最值钱的两项开发者算力福利：

1. **每月赠送 200 个 Google Colab 计算单元（Compute Units）**：可以直接白嫖云端 **NVIDIA A100 80GB** 或 **L4 24GB**，200 单元足够跑十几个小时的 A100 或 40+ 小时的 L4。
2. **每月赠送 \$10 Google Cloud / Gemini API 抵扣金**：在 Google AI Studio 绑定结算后每月自动到账，有效期 12 个月。

更香的是，Google 官方推出了命令行工具 **`google-colab-cli`**。这意味着我们完全不需要在浏览器里打开 Notebook 手动点点点——**直接让本地的 AI Agent（Gemini / Antigravity / Claude Code / Codex）通过命令行自动申请 A100、拉取模型、启动推理服务、暴露公网 API，甚至用完自动关机停费！**

本文手把手带你跑通这套流程，实测在 Colab A100 80GB 上部署 **Qwen4-35B-A3B-Uncensored**，稳开 **512K 超长上下文**，生成速度高达 **103 tokens/s**，并附上我们踩遍全网的真实避坑清单。

---

## 一、整体架构与推理引擎选型（为什么选 `llama.cpp`？）

![Colab A100 部署 Qwen4-35B-A3B 架构总览](./images/architecture.jpg)

**Qwen4-35B-A3B** 是 MoE（混合专家）架构，总参数 35B，但每个 Token 仅激活 **3B 参数**，原生支持 1M 上下文，非常适合高并发与超长文本推理。

在动手之前，我们把主流推理引擎在 Colab（Python 3.13 + CUDA）上全测了一遍，结论非常明确：

| 推理引擎 | 实测结果 | 原因说明 |
| :--- | :--- | :--- |
| **`llama.cpp`** | **✅ 唯一实测稳跑** | 支持 GGUF 量化、支持 512K KV Cache 量化、支持 L4 显存+内存混合卸载，A100 跑 **103 tok/s** |
| **`vLLM`** | ❌ 暂不兼容 | 当前版本在 Colab 加载 `qwen4_moe` FP8 权重时易报 `Engine core initialization failed` |
| **`SGLang`** | ❌ 依赖编译失败 | 依赖的 `outlines_core` 在 Colab Python 3.13 环境下缺少预编译 wheel |
| **`Basalt`** | ❌ 硬件不符 | 仅支持 NVIDIA Blackwell（RTX 50 系），Colab 的 A100/L4 不支持 |

所以现阶段在 Colab 上部署 Qwen4，**`llama.cpp` + `AD-Q4_K_M`（GGUF）就是最稳、最快的选择**。

---

## 二、保姆级部署流程

### Step 1：本地安装官方 `google-colab-cli` 并授权

首先在本地 Mac/Linux 终端安装 Google 官方 CLI 工具：

```bash
uv tool install google-colab-cli
# 或者 pip install google-colab-cli
```

首次运行 `colab usage`，终端会打印一个 Google OAuth 授权链接。在浏览器打开并用开通了 **Google AI Pro** 的账号登录授权，把授权码粘回终端即可看到额度：

```bash
colab usage
# Current balance: 200.00 compute units
# Usage rate: 0.00/hr
# Active assignments: 0
```

> ⚠️ **macOS 必坑**：如果执行 `colab` 命令报 `SSL: CERTIFICATE_VERIFY_FAILED`，先导出 `certifi` 证书路径：
> ```bash
> export SSL_CERT_FILE="$(python3 -c 'import certifi; print(certifi.where())' 2>/dev/null || ls ~/.local/share/uv/tools/google-colab-cli/lib/python*/site-packages/certifi/cacert.pem | head -n 1)"
> ```

---

### Step 2：申请 A100 80GB（含 503 重试与 L4 降级）

![Colab CLI 终端与 103.5 tok/s 性能实测](./images/dashboard.jpg)

A100 属于高需求卡，海外高峰期偶发 `HTTP 503` 资源紧张。建议用 `-s llm` 指定固定会话名，并循环重试 3 次：

```bash
for i in 1 2 3; do
  out=$(colab new -s llm --gpu A100 --high-mem 2>&1) && echo "$out" | grep -q READY && break
  sleep 10
done
```

* **A100 80GB（High-RAM）**：配 **167GB 内存 + 236GB 磁盘**，消耗约 `13.10` 单元/小时，性能拉满。
* **L4 24GB 降级方案**：如果实在抢不到 A100，可以改用 `colab new -s llm --gpu L4`，每小时仅消耗约 `4.8` 单元（省近三分之二），配合 `-ngl 22` 把部分层自动卸载到 53GB 系统内存里照样能跑。

---

### Step 3：准备 `llama.cpp` CUDA 引擎（一次编译，终身 0 秒复用）

在 Colab 上首次从零编译 CUDA 版 `llama-server` 大约需要 **10–15 分钟**（只编译 `llama-server` 目标）：

```bash
git clone --depth 1 https://github.com/ggml-org/llama.cpp && cd llama.cpp
cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=80 -DLLAMA_CURL=OFF
cmake --build build --config Release -j$(nproc) --target llama-server
```

⚡ **提速秘诀（把后续开机压到 4 分钟）**：
编译完成后，把 `/content/llama.cpp/build/bin` 打包成 `llama-bin.tar.gz`（压缩后仅约 **64 MB**）存到本地或 NAS。下次重开 Colab 时，用 `split -b 8m` 切成 8MB 小块分片上传再合并解压，**直接 0 秒跳过编译**：

```bash
# 本地切分并分片上传（避免单次 64MB 触发 WebSocket 上传超时）
rm -rf /tmp/llama_parts && mkdir -p /tmp/llama_parts
split -b 8m llama-bin.tar.gz /tmp/llama_parts/part_
for f in /tmp/llama_parts/part_*; do
  colab upload -s llm "$f" "/content/$(basename "$f")" || exit 1
done

# 远端合并解压
colab exec -s llm << 'EOF'
import subprocess
subprocess.run('cat /content/part_* > /content/llama-bin.tar.gz && mkdir -p /content/llama.cpp/build && tar -xzf /content/llama-bin.tar.gz -C /content/llama.cpp/build && rm -f /content/part_*', shell=True, check=True)
EOF
```

---

### Step 4：高速拉取 `Qwen4-35B-A3B-Uncensored`

Colab 机房出口带宽极快，拉取 `AD-Q4_K_M`（两个分片共约 36–39 GB）通常只需要 **3 分半钟**：

```bash
pip install -q -U "huggingface_hub[hf_xet]"
HF_XET_HIGH_PERFORMANCE=1 hf download AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF \
  Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-00001-of-00002.gguf \
  Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-00002-of-00002.gguf \
  --local-dir /content/models
```

> ⚠️ **避坑**：千万别直接用 `--include "*Q4_K_M*"` 这种宽泛通配符！很多 Hugging Face 仓库的子目录里还放了历史备份或单文件版本，通配符会让你一次性多下 70GB+ 直接撑爆磁盘。务必先用 HF API 查出精确文件名再下载。

---

### Step 5：启动 512K 上下文服务 + Cloudflare 公网穿透

用 `llama-server` 启动 OpenAI 兼容接口（A100 80GB 全塞显存 + Flash Attention + KV Cache `q4_0` 量化稳开 **512K 上下文**）：

```bash
/content/llama.cpp/build/bin/llama-server \
  -m /content/models/Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-00001-of-00002.gguf \
  -ngl 999 -c 524288 -fa on -ctk q4_0 -ctv q4_0 \
  --jinja --api-key "你的自定义密钥" \
  --port 18080 --host 127.0.0.1
```

再用 `cloudflared`（免注册）把 `18080` 端口映射成临时公网 HTTPS 地址：

```bash
curl -fsSL https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -o /content/cloudflared
chmod +x /content/cloudflared
/content/cloudflared tunnel --url http://127.0.0.1:18080 --no-autoupdate
```

终端会输出一个 `https://xxx.trycloudflare.com` 网址：
* **浏览器直接使用**：直接打开网址就是内置的 Web 聊天界面（右上角 Settings 填入 API Key 即可）。
* **接入任何 AI 客户端 / Agent**：Base URL 填 `https://xxx.trycloudflare.com/v1`，API Key 填你设定的密钥。

---

## 三、实测性能数据

在 **Colab A100 80GB** 上对上述服务进行真实压测：
* **短对话生成速度**：**103.51 tokens/s**
* **超长上下文（44.8 万 tokens）生成速度**：依然稳定在 **72.31 tokens/s**，Prompt 处理速度 **2,679–2,930 tokens/s**（且多轮命中前缀缓存后只需 **0.3 秒**即可开始输出）。

---

## 四、实测踩坑红线（6 条血泪总结）

![Colab 部署 LLM 五大避坑要点](./images/pro_tips.jpg)

1. **端口避坑**：Colab 后端自身占用了 `8080` 端口，启动 `llama-server` 务必改用 `18080` 等非冲突端口。
2. **接 Agent 必加 `--jinja`**：如果不加 `--jinja`，一旦客户端发来带复杂工具（`tools`）的 JSON Schema，模型会直接吐 1 个 token 就异常中止。
3. **防自动回收（最重要）**：不要用 `nohup ... &` 拉起服务后就退出 `colab exec`！退出后 Jupyter Kernel 变为 `IDLE`，Colab 后端通常会在 60–90 分钟内判定挂机并回收虚拟机。长时运行请使用 `colab exec -s llm --timeout 0` 在前台保持连接并每 20 秒打印一次心跳。
4. **严禁在 Colab 内用 `rclone` / `aria2c` 大流量外发**：容易触发 Colab 反滥用策略导致 VM 被秒注销。
5. **客户端 `maxTokens` 设在 `16384+`**：Qwen4 默认带思考过程（`reasoning_content`），如果客户端单次输出上限设太小（如 1024/2048），思考还没结束就会被截断。如果不需要思考，可在服务端加 `--chat-template-kwargs '{"enable_thinking":false}'`。
6. **公网防盗刷与用完关机**：公网隧道务必加 `--api-key` 防止被 CT Log 爬虫扫到盗刷；不用时立刻执行 `colab stop -s llm && colab usage` 确认归零停费。

---

## 五、终极玩法：沉淀成 Agent Skill 🤖

把上面这一整套申请机器、分片传包、拉取模型、心跳保活和关机停费的流程写成一个标准的 `SKILL.md`（放在 `~/.agents/skills/colab-llm-server/SKILL.md`）。

以后无论你用 **Antigravity、Gemini、Claude Code、Codex 还是 Cursor**，只要对它说一句：

> “按 `colab-llm-server` Skill 帮我开一台 A100 跑 Qwen4，把 API 地址发我。”

Agent 就会全自动在后台完成所有操作，几分钟后直接把可用网址递到你手上！

📦 **完整图文教程 & 脱敏版 Agent Skill 已开源到 GitHub**：  
https://github.com/Jonh3366/colab-qwen4-guide
