#!/usr/bin/env python3
"""为人工核对标签生成缩略图拼图: 每个视频一行, 均匀取 N 帧。用法: contact_sheet.py out.jpg v1 v2 ..."""
import sys, cv2, numpy as np

def row(path, n=6, w=240):
    cap = cv2.VideoCapture(path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    ims = []
    for i in np.linspace(0, max(0, total - 2), n).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, f = cap.read()
        if not ok:
            f = np.zeros((10, 10, 3), np.uint8)
        h = int(f.shape[0] * w / f.shape[1])
        ims.append(cv2.resize(f, (w, 135)))
    r = np.hstack(ims)
    cv2.putText(r, path.split('/')[-1][:30], (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    return r

if __name__ == "__main__":
    cv2.imwrite(sys.argv[1], np.vstack([row(p) for p in sys.argv[2:]]))
