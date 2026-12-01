#!/usr/bin/env bash
# 推送到 origin;token 从环境变量 GH_TOKEN 读取,不落盘
set -e
B=$(printf 'x-access-token:%s' "$GH_TOKEN" | base64 -w0)
git -c http.extraheader="Authorization: Basic $B" push -u origin main
