#!/usr/bin/env python3
"""Try camera indexes 0-5 and show each for 2 s in a window titled with its index."""

import sys
import time

import cv2

backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY

for idx in range(6):
    cap = cv2.VideoCapture(idx, backend)
    ok, frame = (cap.read() if cap.isOpened() else (False, None))
    if not ok:
        print(f"index {idx}: not available")
        cap.release()
        continue
    print(f"index {idx}: OK  {frame.shape[1]}x{frame.shape[0]}")
    title = f"camera index {idx}"
    end = time.time() + 2.0
    while time.time() < end:
        ok, frame = cap.read()
        if ok:
            cv2.imshow(title, frame)
        cv2.waitKey(30)
    cv2.destroyWindow(title)
    cap.release()

cv2.destroyAllWindows()
