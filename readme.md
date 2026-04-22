* 串口权限
sudo chmod 666 /dev/ttyUSB0

* 数据回放
python fsr_playback.py recordings/fsr_capture/20260419_XXXXXX

 关键机制：
   1. `time.monotonic()` — 全局统一时钟源，不受系统时间调整影响
   2. 帧去重 — frame_new 标记确保每帧只保存一次
   3. 最近邻匹配 — 每帧在压力环形缓冲区中找时间最近的采样
   4. 双 CSV 输出：
      - pressure_log.csv — 全量高频压力序列（独立时间戳）
      - frame_log.csv — 每帧对齐记录，含 sync_error_ms 可量化同步精度

  回放端 (fsr_playback.py)

   - 基于 frame_log.csv 逐帧回放，右上角显示 sync error（绿<10ms / 黄<30ms / 红>30ms）
   - 压力曲线自动定位到对应时刻