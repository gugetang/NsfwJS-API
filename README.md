# NsfwJS-API

对 NSFWJS 进行封装，以提供 API。Go 实现。

NSFWJS 的三个内置模型全部保留，五类分数全部真实输出：

| 模型 | 输入 | 说明 |
|---|---|---|
| `MobileNetV2` | 224×224 | 小模型，~90% 准确率 |
| `MobileNetV2Mid` | 224×224 | 中模型（graph），~93% 准确率 |
| `InceptionV3` | 299×299 | 大模型 |

五类：`Drawing`（安全绘画/动漫）、`Hentai`（色情绘画）、`Neutral`（安全）、`Porn`（色情）、`Sexy`（性感非色情）。

预处理与 NSFWJS 一致：归一化到 [0,1]，双线性缩放（alignCorners）。

## 使用说明

服务启动后监听 23456。分类接口只接受 POST 上传图片，浏览器直接打开 `/classify` 返回 405 是正常的；浏览器可打开 `/`、`/health`、`/models` 查看状态。

地址按调用方位置选：同一台服务器的其它容器用宿主机网关或公网 IP，外部程序用公网 IP 或域名，不要用 127.0.0.1（那指调用方自己）。

部署完成后，分类接口地址就是：

```
http://IP或域名:23456/classify
```

例如 `http://1.2.3.4:23456/classify`，POST 上传图片字段 `image` 即可。

判定示例：`porn + hentai >= 0.4` 视为露点删除，`sexy` 不计入（泳装保留），阈值按需调整。


```bash
# 单张分类（默认 MobileNetV2，与官方一致），返回五类分数
curl -F "image=@a.jpg" http://localhost:23456/classify
# {"drawing":0.01,"hentai":0.02,"neutral":0.90,"porn":0.03,"sexy":0.04}

# 选模型
curl -F "image=@a.jpg" "http://localhost:23456/classify?model=MobileNetV2"
curl -F "image=@a.jpg" "http://localhost:23456/classify?model=MobileNetV2Mid"

# NSFWJS classify 格式：topk 排序预测
curl -F "image=@a.jpg" "http://localhost:23456/classify?format=predictions&topk=3"
# [{"className":"Neutral","probability":0.90},...]

# 批量
curl -F "images=@a.jpg" -F "images=@b.webp" http://localhost:23456/classify-many

# infer：原始五类输出 + 排序预测
curl -F "image=@a.jpg" http://localhost:23456/infer

# GIF 逐帧分类（可 ?fps=2 抽帧），返回每帧分数与各类别最高分
curl -F "image=@a.gif" http://localhost:23456/classify-gif

curl http://localhost:23456/models
curl http://localhost:23456/health
```

可选鉴权：设置环境变量 `API_KEY` 后，请求需带 `X-API-Key: <key>` 或 `Authorization: Bearer <key>`。

## 部署

镜像与二进制均支持 **linux/amd64、linux/arm64** 多架构，默认端口 **23456**。

### 1. Docker Compose（推荐）

```yaml
services:
  nsfwjs-api:
    image: ghcr.io/gugetang/nsfwjs-api:latest
    container_name: NsfwJS
    restart: unless-stopped
    init: true
    ports:
      - "23456:23456"
    environment:
      # 模型三选一：MobileNetV2 小模型（224，约90%，快，官方默认）/ MobileNetV2Mid 中模型（224，约93%）/ InceptionV3 大模型（299，最准）
      MODEL: "InceptionV3"
      # API_KEY: "change-me"  # 可选鉴权，不设则不鉴权
      # LOG: "off"  # 分类日志开关，默认开，off 关闭
    logging:
      driver: json-file
      options:
        max-size: "10m"
        max-file: "3"
```

```bash
docker compose up -d
```

### 2. Docker 单命令

```bash
docker run -d --name NsfwJS --restart unless-stopped \
  -p 23456:23456 \
  -e MODEL=MobileNetV2 \
  ghcr.io/gugetang/nsfwjs-api:latest
```

### 3. 二进制 + systemd

```bash
curl -fsSL https://raw.githubusercontent.com/gugetang/NsfwJS-API/main/deploy/install.sh | bash
# 监听 23456，systemctl status nsfwjs
```

或手动从 Releases 下载 `nsfwjs-linux-amd64.tar.gz` / `nsfwjs-linux-arm64.tar.gz`（含二进制、三个模型、ONNX Runtime 库、systemd 单元），解压后：

```bash
tar -xzf nsfwjs-linux-amd64.tar.gz && cd nsfwjs
ONNXRUNTIME_LIB=$PWD/libonnxruntime.so ./nsfwjs
```

### 4. 源码构建

需要 Go 1.23+、gcc（cgo）和 ONNX Runtime 共享库：

```bash
CGO_ENABLED=1 go build -o nsfwjs .
ONNXRUNTIME_LIB=/path/to/libonnxruntime.so ./nsfwjs
```

### 5. 1Panel / 宝塔等面板

用上面的 docker-compose.yml 在面板里建编排即可，镜像 `ghcr.io/gugetang/nsfwjs-api:latest`，端口按需改映射。

## 环境变量

| 变量 | 默认 | 说明 |
|---|---|---|
| `PORT` | `23456` | 监听端口 |
| `MODEL` | `MobileNetV2` | 默认模型：MobileNetV2 / MobileNetV2Mid / InceptionV3 |
| `API_KEY` | 空 | 设置后启用鉴权 |
| `LOG` | 开 | 分类日志开关，`off` 关闭 |
| `MODEL_DIR` | `model` | 模型目录 |
| `ONNXRUNTIME_LIB` | `/usr/local/lib/libonnxruntime.so` | ONNX Runtime 共享库 |
