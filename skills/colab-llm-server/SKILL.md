---
name: colab-llm-server
description: >-
  Deploy open-source GGUF LLMs (e.g., Qwen4, Llama) on Google Colab GPUs (A100/L4)
  via `colab` CLI and `llama.cpp`, expose an OpenAI-compatible API and Web UI
  over Cloudflare Tunnel, and manage runtime lifecycle to save compute units.
---

# Colab LLM Server (一键云端大模型部署)

在 Google Colab GPU 上快速部署开源大模型（GGUF），提供 **OpenAI 兼容 API（支持 `--jinja` 工具调用与 512K 上下文）** 与 **Web 聊天界面**，并安全管理算力计费。

## 前置条件

1. 已安装 `google-colab-cli` 并完成 OAuth 授权（`uv tool install google-colab-cli && colab usage`）。
2. macOS 若遇到 `SSL: CERTIFICATE_VERIFY_FAILED`，在命令前加上：
   ```bash
   export SSL_CERT_FILE="$(python3 -c 'import certifi; print(certifi.where())' 2>/dev/null || ls ~/.local/share/uv/tools/google-colab-cli/lib/python*/site-packages/certifi/cacert.pem | head -n 1)"
   ```

## 标准部署流程

### 1. 申请 GPU 会话（带 503 重试与 L4 降级）
A100 偶发 `503` 资源紧张，建议循环重试 3 次，失败可降级 `--gpu L4`：
```bash
for i in 1 2 3; do
  out=$(colab new -s llm --gpu A100 --high-mem 2>&1) && echo "$out" | grep -q READY && break
  sleep 10
done
```

### 2. 准备推理引擎（`llama-server`）
* **推荐（0 秒编译）**：若已有预编译好的 CUDA `llama-bin.tar.gz`（约 64 MB），切分成 8 MB 小块用 `colab upload` 上传（避免单次大文件上传超时），然后在远端合并解压：
  ```bash
  rm -rf /tmp/llama_parts && mkdir -p /tmp/llama_parts
  split -b 8m llama-bin.tar.gz /tmp/llama_parts/part_
  for f in /tmp/llama_parts/part_*; do
    colab upload -s llm "$f" "/content/$(basename "$f")" || exit 1
  done
  colab exec -s llm << 'EOF'
  import subprocess
  subprocess.run('cat /content/part_* > /content/llama-bin.tar.gz && mkdir -p /content/llama.cpp/build && tar -xzf /content/llama-bin.tar.gz -C /content/llama.cpp/build && rm -f /content/part_*', shell=True, check=True)
  EOF
  ```
* **首次从零编译**（约 10–15 分钟）：
  ```bash
  git clone --depth 1 https://github.com/ggml-org/llama.cpp
  cd llama.cpp
  cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=80 -DLLAMA_CURL=OFF
  cmake --build build --config Release -j$(nproc) --target llama-server
  ```

### 3. 高速拉取 GGUF 模型
先通过 Hugging Face API 确认精确分片文件名（避免宽泛通配符重复下载子目录备份），再启用 `HF_XET_HIGH_PERFORMANCE=1` 拉取：
```bash
pip install -q -U "huggingface_hub[hf_xet]"
HF_XET_HIGH_PERFORMANCE=1 hf download <REPO_ID> <SHARD_1> <SHARD_2> --local-dir /content/models
```

### 4. 启动 `llama-server`（黄金避坑参数）
* **端口避坑**：Colab 自身占用 `8080`，务必改用 `18080` 等端口。
* **工具调用必加 `--jinja`**：配合 Qwen4 等模型接 Agent 时，必须加 `--jinja`，否则遇到复杂 `tools` 定义容易吐 1 个 token 直接罢工。
* **512K 超长上下文（A100 80GB）**：`-ngl 999 -c 524288 -fa on -ctk q4_0 -ctv q4_0`。
* **L4 24GB 混合模式**：`-ngl 22 -c 65536 -fa on -ctk q4_0 -ctv q4_0`。
* **公网安全**：绑定公网隧道时建议加上 `--api-key "$LLAMA_API_KEY"` 防止被扫描盗刷。
```bash
/content/llama.cpp/build/bin/llama-server \
  -m /content/models/<FIRST_SHARD>.gguf \
  -ngl 999 -c 524288 -fa on -ctk q4_0 -ctv q4_0 \
  --jinja --api-key "<YOUR_API_KEY>" \
  --port 18080 --host 127.0.0.1
```

### 5. 暴露公网网址（`cloudflared`）
```bash
curl -fsSL https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -o /content/cloudflared
chmod +x /content/cloudflared
/content/cloudflared tunnel --url http://127.0.0.1:18080 --no-autoupdate
```
* **网页聊天**：打开生成的 `https://*.trycloudflare.com`
* **API 接入**：Base URL 填 `https://*.trycloudflare.com/v1`，客户端 `maxTokens` 建议设在 `16384+`。

### 6. 防空闲回收与关机停费
* **防回收**：切勿用 `nohup ... &` 后直接退出 `colab exec`（Kernel 变 `IDLE` 会被策略回收）；长任务建议使用 `colab exec -s llm --timeout 0` 前台定期打印心跳。
* **用完关机停费**：
  ```bash
  colab stop -s llm
  colab usage
  ```
