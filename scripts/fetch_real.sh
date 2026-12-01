#!/usr/bin/env bash
# 下载真实测试视频 (Pexels 免费素材) 到 data/raw/, 以及 OpenCV 样例 vtest.avi
set -e
mkdir -p data/raw data/src
[ -f data/src/vtest.avi ] || curl -sL -o data/src/vtest.avi https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/vtest.avi
cat scripts/real_urls.txt | xargs -P 6 -I{} sh -c 'f=data/raw/$(basename {}); [ -s $f ] || curl -sL -m 170 -o $f {}'
