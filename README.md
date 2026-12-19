# 用 Gemini / AI Agent 接管 Google Colab A100：一键部署 Qwen4-35B-A3B-Uncensored（512K 上下文 + 103 tok/s）

> **X（Twitter）Thread 串推文案 + 配图排版指南**（可直接分段复制发布）

---

## 1/8 · 开头 Hook（建议配图 1：架构总览图）

![Colab A100 部署 Qwen4-35B-A3B 架构总览](./images/architecture.jpg)

开通 **Google AI Pro** 后，别只用网页版 Gemini！
它每月还送 **200 个 Colab 计算单元 + \$10 Gemini API 额度**。

配合 Google 官方新出的 `google-colab-cli`，我让 AI Agent（Gemini / Antigravity / Claude Code）直接接管 Colab A100 80GB，一键部署 **Qwen4-35B-A3B-Uncensored**（512K 上下文 + OpenAI API），实测输出 **103 tokens/s**！

保姆级流程 + 血泪避坑指南 🧵👇

---

## 2/8 · Step 1：本地安装官方 Colab CLI

不需要开浏览器点点点，全靠官方终端工具 `google-colab-cli` 让 Agent 自动操控：

```bash
uv tool install google-colab-cli
# 首次运行触发 Google OAuth 登录，并查看赠送额度
colab usage
```

⚠️ **macOS 必坑**：如果报 `SSL: CERTIFICATE_VERIFY_FAILED`，先导入 certifi 证书变量：

```bash
export SSL_CERT_FILE=$(python3 -c 'import certifi; print(certifi.where())' 2>/dev/null || ls ~/.local/share/uv/tools/google-colab-cli/lib/python*/site-packages/certifi/cacert.pem | head -n 1)
```

---

## 3/8 · Step 2：申请 A100 / L4 云端算力（建议配图 2：终端与性能实测图）

![Colab CLI 终端与 103.5 tok/s 性能实测](./images/dashboard.jpg)

用 CLI 一键拉起带高内存的 A100 80GB 实例（建议始终用 `-s` 指定会话名）：

```bash
for i in 1 2 3; do
  out=$(colab new -s llm --gpu A100 --high-mem 2>&1) && echo "$out" | grep -q READY && break
  sleep 10
done
```

💡 高峰期 A100 偶发 `503` 没卡，可以降级用 `--gpu L4`（24GB 显存 + 53GB 内存，每小时仅耗 ~4.8 单元，比 A100 的 13.1 单元省三分之二）。

---

## 4/8 · Step 3：准备 `llama.cpp` CUDA 引擎

为什么选 `llama.cpp`？实测 Qwen4 MoE 新架构在部分推理框架上容易因依赖或适配器报错，**`llama.cpp` 是目前最稳、且唯一同时兼容 A100 和 L4 混合显存的选择**。

首次在 Colab 上编译 CUDA 版（约 10–15 分钟）：

```bash
git clone --depth 1 https://github.com/ggml-org/llama.cpp && cd llama.cpp
cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=80 -DLLAMA_CURL=OFF
cmake --build build --config Release -j$(nproc) --target llama-server
```

⚡ **提速秘诀**：编完后把 `build/bin` 打包成 `llama-bin.tar.gz`（仅 ~64 MB）存好，下次重开切成 8MB 小块 `colab upload` 秒传解压，**0 秒编译**！

---

## 5/8 · Step 4：高速拉取 Qwen4-35B-A3B-Uncensored

Colab 机房带宽极高，拉 `AD-Q4_K_M`（约 36–39 GB）只要 3 分半钟：

```bash
pip install -q -U "huggingface_hub[hf_xet]"
HF_XET_HIGH_PERFORMANCE=1 hf download AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF \
  Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-00001-of-00002.gguf \
  Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-00002-of-00002.gguf \
  --local-dir /content/models
```

⚠️ **避坑**：别用宽泛的 `--include "*Q4_K_M*"`！仓库子目录常有重复备份，通配符会多下 70GB+ 撑爆磁盘。

---

## 6/8 · Step 5：启动 512K 上下文服务 + 公网穿透

用 `llama-server` 启动 OpenAI 兼容接口（A100 80GB 全塞显存 + KV 量化稳开 512K）：

```bash
/content/llama.cpp/build/bin/llama-server \
  -m /content/models/Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-00001-of-00002.gguf \
  -ngl 999 -c 524288 -fa on -ctk q4_0 -ctv q4_0 \
  --jinja --api-key "你的自定义密钥" \
  --port 18080 --host 127.0.0.1
```

> 如果是 **L4 24GB**，把参数改成 `-ngl 22 -c 65536 -fa on -ctk q4_0 -ctv q4_0` 自动卸载部分层到系统内存。

再用 `cloudflared` 映射公网 HTTPS 地址（免注册）：

```bash
curl -fsSL https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -o /content/cloudflared
chmod +x /content/cloudflared
/content/cloudflared tunnel --url http://127.0.0.1:18080 --no-autoupdate
```

拿到 `https://xxx.trycloudflare.com`，后面加 `/v1` 就能直接填进任何 AI 客户端！

---

## 7/8 · 血泪踩坑总结，必看 ⚠️（建议配图 3：避坑清单卡片）

![Colab 部署 LLM 五大避坑要点](./images/pro_tips.jpg)

折腾完总结的 5 条核心避坑点：

1. **端口避坑**：Colab 占用了 `8080`，千万别用 8080，改用 `18080`。
2. **接 Agent 必加 `--jinja`**：不加的话客户端一发复杂工具 JSON Schema，模型就会吐 1 个 token 直接罢工。
3. **防自动回收**：别用 `nohup ... &` 后退出 `colab exec`，Kernel 变 `IDLE` 后过一会儿会被回收！要前台 `--timeout 0` 定期打印心跳保活。
4. **客户端 `maxTokens` 设 16384+**：Qwen4 默认带思考过程，设太小会被截断。
5. **安全与省钱**：公网隧道务必加 `--api-key` 防爬虫盗刷；不用时立刻执行 `colab stop -s llm` 关机停费！

---

## 8/8 · 终极玩法：沉淀成 Agent Skill 🤖

把上面这套命令、避坑参数和心跳脚本写进一个标准的 `SKILL.md`（放在 `~/.agents/skills/colab-llm-server/SKILL.md`）。

以后不管是 **Gemini、Antigravity、Claude Code 还是 Cursor**，只要一句：

> “用 Colab Skill 帮我开一台机器跑 Qwen4，把 API 地址发我。”

Agent 就会自己申请显卡、传二进制包、拉权重、保活隧道，喝杯咖啡回来直接开聊！
