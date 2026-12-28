#!/usr/bin/env bash
# 二进制 + systemd 一键安装（linux amd64/arm64）
set -euo pipefail
ARCH=$(uname -m)
case "$ARCH" in
  x86_64) GOARCH=amd64 ;;
  aarch64|arm64) GOARCH=arm64 ;;
  *) echo "unsupported arch: $ARCH"; exit 1 ;;
esac
VERSION=${VERSION:-latest}
if [ "$VERSION" = "latest" ]; then
  URL="https://github.com/gugetang/NsfwJS-API/releases/latest/download/nsfwjs-linux-${GOARCH}.tar.gz"
else
  URL="https://github.com/gugetang/NsfwJS-API/releases/download/${VERSION}/nsfwjs-linux-${GOARCH}.tar.gz"
fi
echo "downloading $URL"
curl -fsSL "$URL" -o /tmp/nsfwjs.tar.gz
mkdir -p /opt/nsfwjs
tar -xzf /tmp/nsfwjs.tar.gz -C /tmp
cp -r /tmp/nsfwjs/. /opt/nsfwjs/
chmod +x /opt/nsfwjs/nsfwjs
cp /opt/nsfwjs/nsfwjs.service /etc/systemd/system/nsfwjs.service
systemctl daemon-reload
systemctl enable --now nsfwjs
sleep 2
curl -s http://127.0.0.1:23456/health && echo " nsfwjs installed on :23456"
