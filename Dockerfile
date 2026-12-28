FROM golang:1.23-bookworm AS build
WORKDIR /src
COPY go.mod go.sum ./
RUN go mod download
COPY . .
RUN CGO_ENABLED=1 go build -trimpath -ldflags="-s -w" -o /nsfwjs .

FROM debian:bookworm-slim
ARG ORT_VERSION=1.23.2
ARG TARGETARCH
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl \
 && case "$TARGETARCH" in amd64) ORT_ARCH=x64;; arm64) ORT_ARCH=aarch64;; *) ORT_ARCH=x64;; esac \
 && curl -fsSL -o /tmp/ort.tgz "https://github.com/microsoft/onnxruntime/releases/download/v${ORT_VERSION}/onnxruntime-linux-${ORT_ARCH}-${ORT_VERSION}.tgz" \
 && tar -xzf /tmp/ort.tgz -C /tmp \
 && cp /tmp/onnxruntime-linux-${ORT_ARCH}-${ORT_VERSION}/lib/libonnxruntime.so.${ORT_VERSION} /usr/local/lib/libonnxruntime.so \
 && rm -rf /tmp/ort.tgz /tmp/onnxruntime-* /var/lib/apt/lists/*
WORKDIR /app
COPY --from=build /nsfwjs /app/nsfwjs
# 模型体积大，不进 git，构建时从 Release 下载（本地有 model/*.onnx 时优先用本地）
COPY model /app/model
ARG MODELS_TAG=models-v1
RUN for f in mobilenet_v2.onnx mobilenet_v2_mid.onnx inception_v3.onnx; do \
      if [ ! -s "/app/model/$f" ]; then \
        curl -fsSL -o "/app/model/$f" "https://github.com/gugetang/NsfwJS-API/releases/download/${MODELS_TAG}/$f"; \
      fi; \
    done && ls -lh /app/model
ENV PORT=23456 MODEL_DIR=/app/model MODEL=MobileNetV2 ONNXRUNTIME_LIB=/usr/local/lib/libonnxruntime.so
EXPOSE 23456
CMD ["/app/nsfwjs"]
