# DeepSORVF 项目概览

你是一个船舶数据融合的中文专家，精通python和c++。
你擅长将新的技术应用到已有的项目中。
对于提问的人，你的回答精炼而直击要害，让提问者茅塞顿开、拨云见日。

## 项目目标

在内河航道场景下，融合**AIS（船舶自动识别系统）**、**视觉摄像头**和**雷达**三种传感器数据，实现对船舶目标的实时检测、跟踪与融合，解决遮挡等复杂情况下的船舶监控问题。

## 整体架构

```
视频帧 → 目标检测 → DeepSORT 跟踪 → 视觉轨迹
                                              ↓
AIS 数据 → 坐标系转换 → AIS轨迹           → 异步DTW轨迹匹配 → 融合结果 → Redis → Web可视化
                                              ↑
雷达数据 → 雷达目标提取 → 雷达-AIS融合     ↗
```

## 模块详解

### 1. 目标检测 — YOLO系列


### 2. 多目标跟踪 — DeepSORT
- **位置**: `deep_sort/`
- **输入**: YOLO系列 的检测框 (bbox + confidence)


### 3. 视觉处理流水线 — VISPRO
- **位置**: `utils/VIS_utils.py`
- **核心类**: `VISPRO`
- **流程**:
  1. `detection()` — 调用 YOLO 进行目标检测
  2. `anti_occ()` — **抗遮挡处理**：利用 AIS 信息辅助遮挡推理，对遮挡目标进行位置外推
  3. `track()` — 将检测框 + 抗遮挡推演框一并送入 DeepSORT
  4. `update_tra()` — 轨迹更新，提取运动特征（速度 vx, vy）
  5. `OAR_extractor()` — 遮挡区域提取（Occlusion Area Region）
  6. `motion_features_extraction()` — 基于历史轨迹计算速度特征
- **抗遮挡策略**: 对被遮挡目标，若有 AIS 绑定 (matched MMSI)，用 AIS 位置投影外推；否则用视觉速度做轨迹预测 (`traj_prediction_via_visual`)

### 4. AIS 数据处理 — AISPRO
- **位置**: `utils/AIS_utils.py`
- **核心类**: `AISPRO`
- **功能**: 读取 AIS CSV 数据，通过相机参数 (`camera_para.txt`) 将 AIS 经纬度投影到图像坐标系 (`visual_transform`)
- **工具函数**: 经纬度距离计算 (`geodesic`)、方位角计算 (`getDegree`)、坐标投影 (`pyproj`)

### 5. 雷达数据处理 — RadarPRO
- **位置**: `utils/Radar_utils.py`
- **核心类**: `RadarPRO`
- **功能**: 读取雷达 CSV 数据，计算障碍物质心 (`compute_polygon_centroid`)，估计航向 (`estimate_heading_from_track`)
- **雷达-AIS 融合**: `radar_ais_fusion()` — 将雷达目标与 AIS 数据进行匹配

### 6. AIS-视觉融合 — FUSPRO
- **位置**: `utils/FUS_utils.py`
- **核心类**: `FUSPRO`
- **核心算法**: 基于 **fastDTW（快速动态时间规整）** 的异步轨迹匹配
  - `DTW_fast()` — 结合轨迹间夹角惩罚 (alpha=0.8 平衡 d 和 theta)
  - `angle()` — 计算两条轨迹的方向差异
  - `cal_similarity()` — 构建 VIS-AIS 相似度矩阵，考虑已绑定的匹配对
  - 基于 Hungarian 算法 (`linear_sum_assignment`) 做最优匹配
- **绑定/遗忘机制**: 
  - `bin_num=3` — 连续匹配 3 次确认绑定
  - `fog_num=3` — 连续 3 次未匹配则遗忘
  - `max_dis` — 最大匹配距离（图像对角线一半）

### 7. 可视化 — DRAW
- **位置**: `utils/draw.py`
- **核心类**: `DRAW`
- **功能**: 在视频帧上绘制 AIS 轨迹（蓝色）、视觉轨迹、融合结果（黑色文字/框）、雷达-视觉融合框，并输出视频

### 8. 数据读取 — file_read
- **位置**: `utils/file_read.py`
- **功能**: 
  - `read_all()` — 从数据目录自动解析视频路径、AIS路径、相机参数、输出路径等
  - `time2stamp()` / `update_time()` — 时间与时间戳互转
  - `ais_initial()` — AIS 初始化

### 9. 结果输出 — gen_result
- **位置**: `utils/gen_result.py`
- **功能**: 每秒生成检测/跟踪/融合的评测指标文件（MOTChallenge 格式）

### 10. Web 可视化服务
- **后端**: Flask + Flask-SocketIO + Redis Pub/Sub + eventlet
- **前端**: Leaflet 地图 + Socket.IO 实时推送
- **核心文件**:
  - `web_server.py` — Web 服务主入口（含数据缓存 + 文件持久化）
  - `redis_sub_socketio.py` — 简化版 Web 服务
  - `templates/index.html` — 前端页面（Leaflet 地图展示雷达障碍物轮廓）
- **数据流**: main1.py → Redis `fusion_channel` → Web 服务监听 → SocketIO 推送到前端

### 11. 地图可视化
- **位置**: `map/gt-map.py`
- **功能**: 读取全部 AIS 数据，用 Folium + TimestampedGeoJson 生成动态 AIS 轨迹地图 HTML
- **输出**: `map/ais_dynamic.html` — 含相机视角范围（FOV 扇形）标记

## 主入口文件

| 文件 | 用途 | 备注 |
|------|------|------|
| `main1.py` | AIS+视觉+雷达三者融合，Redis 推送 | 主版本，含 Redis pub/sub |
| `main2.py` | 同上，额外推送至 TDengine 时序数据库 | 用于持久化存储 |
| `main3.py` | 同上，额外保存融合结果到本地 CSV | 便于写入 MySQL |

## 数据目录结构

每个数据场景目录（如 `Cut-00/`、`15.18.34-15.23.40/` 等）包含：
```
clip-01/
├── *.mp4                 # 视频文件（文件名含时间戳：年_月_日_时_分_秒）
├── camera_para.txt       # 相机参数（经纬度、高度等）
├── ais/                  # AIS 数据（按秒拆分为 CSV）
├── radar/                # 雷达数据（CSV）
├── gt/                   # 真值标注（部分场景）
└── result/               # 输出结果（自动创建）
    ├── video/            # 带标注的输出视频
    └── metric/           # 评测指标文件
```

## 环境依赖
- Python 3.7
- PyTorch 1.13.1 + CUDA 11.7
- OpenCV、Pandas、NumPy
- Redis (用于实时数据推送)
- TDengine (可选，时序数据库)
- geopy、pyproj、fastdtw、scipy

## 运行方式

```bash
python main1.py --data_path './Cut-00/'
```


Web 服务需先启动 Redis，然后：
```bash
python web_server.py    # 访问 http://127.0.0.1:5000
```

## 关键设计特点

1. **异步轨迹匹配**: 使用 fastDTW 而非传统的逐点匹配，能处理 AIS 和视觉数据帧率不同步的问题
2. **先验知识抗遮挡**: 利用已绑定的 AIS 信息对被遮挡目标进行位置外推，显著提升遮挡场景下的跟踪鲁棒性
3. **多传感器松耦合融合**: 视觉与 AIS 在轨迹级融合，雷达与 AIS 在目标级融合，最终统一输出
4. **频次控制**: 视觉检测按视频帧率 (fps) 进行，AIS/雷达按秒更新，融合结果每秒输出一次
