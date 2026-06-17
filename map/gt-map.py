# 读取全部AIS文件夹里的文件，展示在地图上
import os
import pandas as pd
import folium
import math
from folium.plugins import TimestampedGeoJson

# === 基础设置 ===
ais_folder = r"E:\DeepSORVF-main\\15.18.34-15.23.40\\ais"  # ← 修改为你的 AIS 数据文件夹路径

output_html = os.path.join(r"E:\\DeepSORVF-main\\map", "ais_dynamic.html")

# === 相机位置信息（经纬度 + 朝向 + 视场角）===
camera_lon = 119.456878   # 相机经度
camera_lat = 25.984671   # 相机纬度
camera_heading = 168      # 相机朝向角（0=北，90=东，180=南，270=西）
fov_angle = 90           # 水平视场角（°）
ray_length = 0.02       # 射线长度（单位：经纬度差，大约200m左右）

# === 获取所有 CSV 文件并排序 ===
csv_files = sorted([
    os.path.join(ais_folder, f)
    for f in os.listdir(ais_folder)
    if f.endswith(".csv")
])

features = []

# === 遍历所有 AIS 文件 ===
for csv_file in csv_files:
    try:
        df = pd.read_csv(csv_file)
        if len(df) == 0:
            continue

        # 文件名 → 时间戳格式
        timestamp = os.path.basename(csv_file).replace(".csv", "")
        timestamp = timestamp.replace("_", "-", 2).replace("_", "T", 1).replace("_", ":", 2) + "Z"

        for _, row in df.iterrows():
            try:
                lon, lat = float(row["lon"]), float(row["lat"])
                mmsi = int(row["mmsi"])
                speed = row.get("speed", "N/A")
                course = row.get("course", "N/A")

                popup_text = (
                    f"<b>MMSI:</b> {mmsi}<br>"
                    f"<b>Speed:</b> {speed} kn<br>"
                    f"<b>Course:</b> {course}°<br>"
                    f"<b>Time:</b> {timestamp}"
                )

                feature = {
                    "type": "Feature",
                    "geometry": {"type": "Point", "coordinates": [lon, lat]},
                    "properties": {"time": timestamp, "popup": popup_text, "icon": "ship"},
                }
                features.append(feature)

            except Exception as e:
                print(f"⚠️ 解析 {csv_file} 时出错: {e}")
    except Exception as e:
        print(f"⚠️ 读取 {csv_file} 时出错: {e}")

# === 构建 GeoJSON 数据 ===
geojson = {"type": "FeatureCollection", "features": features}

# === 地图中心 ===
if features:
    avg_lat = sum(f["geometry"]["coordinates"][1] for f in features) / len(features)
    avg_lon = sum(f["geometry"]["coordinates"][0] for f in features) / len(features)
else:
    avg_lat, avg_lon = camera_lat, camera_lon

# === 创建地图 ===
m = folium.Map(location=[camera_lat, camera_lon], zoom_start=15)

# === 1️⃣ 添加相机中心点（红色标记） ===
folium.CircleMarker(
    location=[camera_lat, camera_lon],
    radius=6,
    color="red",
    fill=True,
    fill_color="red",
    popup="Camera Center",
).add_to(m)

# === 2️⃣ 计算视场范围两条射线 ===
def destination_point(lat, lon, bearing, distance):
    """根据起点经纬度、方位角和距离计算终点经纬度"""
    R = 6378.1  # 地球半径 km
    d = distance * 111  # 约1度≈111km
    lat1 = math.radians(lat)
    lon1 = math.radians(lon)
    brng = math.radians(bearing)
    lat2 = math.asin(math.sin(lat1) * math.cos(d / R) +
                     math.cos(lat1) * math.sin(d / R) * math.cos(brng))
    lon2 = lon1 + math.atan2(math.sin(brng) * math.sin(d / R) * math.cos(lat1),
                             math.cos(d / R) - math.sin(lat1) * math.sin(lat2))
    return math.degrees(lat2), math.degrees(lon2)

# 计算两条边界射线的端点
left_bearing = (camera_heading - fov_angle / 2) % 360
right_bearing = (camera_heading + fov_angle / 2) % 360

left_end = destination_point(camera_lat, camera_lon, left_bearing, ray_length)
right_end = destination_point(camera_lat, camera_lon, right_bearing, ray_length)

# === 3️⃣ 绘制视场范围线（两条射线 + 扇形区域） ===
folium.PolyLine(
    locations=[[camera_lat, camera_lon], list(left_end)],
    color="orange", weight=2, dash_array="5, 5"
).add_to(m)

folium.PolyLine(
    locations=[[camera_lat, camera_lon], list(right_end)],
    color="orange", weight=2, dash_array="5, 5"
).add_to(m)

# 可选：绘制半透明扇形
folium.Polygon(
    locations=[[camera_lat, camera_lon], list(left_end), list(right_end)],
    color="orange", fill=True, fill_opacity=0.2
).add_to(m)

# === 4️⃣ 添加动态 AIS 点 ===
TimestampedGeoJson(
    geojson,
    transition_time=300,
    period="PT1S",
    add_last_point=True,
    auto_play=True,
    loop=False,
).add_to(m)

# === 保存地图 ===
m.save(output_html)
print(f"✅ 动态AIS地图已生成: {output_html}")
