#!/bin/bash
# 鎖定兩台 AVerMedia PW310P 的參數（重插 USB 或重開機後要重跑）
CAMS=(
  /dev/v4l/by-path/pci-0000:0c:00.3-usb-0:2.2:1.0-video-index0   # A (video6)
  /dev/v4l/by-path/pci-0000:0c:00.3-usb-0:2.3:1.0-video-index0   # B (video8)
)
FOCUS=165

for d in "${CAMS[@]}"; do
  echo "== $d"
  v4l2-ctl -d "$d" \
    -c focus_automatic_continuous=0 -c focus_absolute=$FOCUS \
    -c auto_exposure=1 -c exposure_dynamic_framerate=0 \
    -c white_balance_automatic=0
  v4l2-ctl -d "$d" -C focus_absolute,auto_exposure,exposure_time_absolute,gain
done
