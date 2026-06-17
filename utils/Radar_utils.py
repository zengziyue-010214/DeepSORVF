# utils/Radar_utils.py



import os

import pandas as pd

import math

import numpy as np

from geopy.distance import geodesic

import math

from shapely.geometry import Point, Polygon



class RadarPRO:

    def __init__(self, t, camera_para, radar_dir="radardata"):

        self.radar_dir = radar_dir

        self.last_second = -1

        self.last_targets = []

        self.last_fusion_result = []

        self.t = t

        self.obstacle_tracks = {}  # 存储障碍物历史质心轨迹，格式：{obstacle_id: [(timestamp, lon, lat), ...]}

        self.camera_para = camera_para  # 假设你传入相机参数



    def compute_polygon_centroid(self, coords):

        """计算闭合多边形的几何质心"""

        if len(coords) < 3:

            return (sum(p[0] for p in coords) / len(coords),

                    sum(p[1] for p in coords) / len(coords))



        coords = coords + [coords[0]]  # 闭合多边形



        A = 0.0

        Cx = 0.0

        Cy = 0.0



        for i in range(len(coords) - 1):

            x0, y0 = coords[i]

            x1, y1 = coords[i + 1]

            cross = x0 * y1 - x1 * y0

            A += cross

            Cx += (x0 + x1) * cross

            Cy += (y0 + y1) * cross



        A *= 0.5

        if A == 0:

            return (sum(p[0] for p in coords[:-1]) / (len(coords) - 1),

                    sum(p[1] for p in coords[:-1]) / (len(coords) - 1))



        Cx /= (6.0 * A)

        Cy /= (6.0 * A)

        return (Cx, Cy)



    def estimate_heading_from_track(self, track):

        if len(track) < 2:

            return 0.0

        _, lon1, lat1 = track[-2]

        _, lon2, lat2 = track[-1]

        d_lon = (lon2 - lon1) * 111320 * math.cos(math.radians((lat1 + lat2) / 2))

        d_lat = (lat2 - lat1) * 110540

        angle = math.degrees(math.atan2(d_lon, d_lat)) % 360

        return angle





    def radar_ais_fusion(self, radar_targets, timestamp, AIS_cur):

        from geopy.distance import geodesic

        current_second = timestamp // 1000



        if timestamp % 1000 < self.t:

            candidate_matches = [] 

            obstacles_to_process = [] 



            for idx, r in enumerate(radar_targets):

                if r.get('type') != 'obstacle':

                    continue

                coords = r.get('coords', [])

                if not coords or len(coords) < 3: 

                    continue

                

                lon_center, lat_center = self.compute_polygon_centroid(coords)

                obstacles_to_process.append({

                    'index': idx,

                    'radar_data': r,

                    'coords': coords, 

                    'lon': lon_center,

                    'lat': lat_center

                })



            for obs_idx, obs in enumerate(obstacles_to_process):

                for _, a in AIS_cur.iterrows():

                    try:

                        ais_lat, ais_lon = a['lat'], a['lon']

                        

                        # 1. 粗过滤 (120米)

                        # 注意：geodesic 参数必须是 (lat, lon)

                        centroid_dist = geodesic((ais_lat, ais_lon), (obs['lat'], obs['lon'])).meters

                        

                        if centroid_dist < 140:

                            # 2. 精细比对

                            min_dist_to_vertex = float('inf')

                            for pt in obs['coords']:

                                # 重要修正：确保 pt[1] 是纬度，pt[0] 是经度，或者根据你实际数据调整

                                # 如果报错，请尝试交换 pt[0] 和 pt[1]

                                target_pt = (pt[1], pt[0]) if abs(pt[0]) > 90 else (pt[0], pt[1])

                                

                                d = geodesic((ais_lat, ais_lon), target_pt).meters

                                if d < min_dist_to_vertex:

                                    min_dist_to_vertex = d

                            

                            candidate_matches.append({

                                'dist': min_dist_to_vertex,

                                'obs_idx': obs_idx,

                                'mmsi': a['mmsi']

                            })

                    except Exception as e:

                        # 捕获异常防止服务崩溃，并打印错误数据方便调试

                        print(f"融合计算跳过一条异常数据: {e}")

                        continue



            candidate_matches.sort(key=lambda x: x['dist'])



            matched_obs_indices = {} 

            used_mmsis = set()



            for match in candidate_matches:

                o_idx = match['obs_idx']

                mmsi = match['mmsi']

                if o_idx not in matched_obs_indices and mmsi not in used_mmsis:

                    matched_obs_indices[o_idx] = mmsi

                    used_mmsis.add(mmsi)



            fused_results = []

            for i, obs in enumerate(obstacles_to_process):

                best_match = matched_obs_indices.get(i)

                res_item = {

                    'type': 'obstacle',

                    'id': obs['radar_data']['id'],

                    'lon': obs['lon'],

                    'lat': obs['lat'],

                    'heading': None,

                    'in_fov': obs['radar_data'].get('in_fov', False),

                    'coords': obs['coords'],

                    'matched_mmsi': int(best_match) if best_match is not None else None

                }

                fused_results.append(res_item)



            self.last_fusion_result = fused_results

            self.last_second = current_second



        return self.last_fusion_result



    def filter_points_in_fov(self, df, camera_params):

        lon_cam = camera_params[0]

        lat_cam = camera_params[1]

        heading = camera_params[2]

        fov_hor = camera_params[5] * 1.02  # 可视角放宽些以保证匹配容错



        def point_in_fov(row):

            lon = row['longitude']

            lat = row['latitude']



            d_lon = (lon - lon_cam) * 111320 * math.cos(math.radians(lat_cam))

            d_lat = (lat - lat_cam) * 110540

            angle = math.degrees(math.atan2(d_lon, d_lat))

            diff_angle = (angle - heading + 360) % 360

            if diff_angle > 180:

                diff_angle = 360 - diff_angle

            in_fov = diff_angle <= fov_hor / 2



            #if not in_fov:

                #print(f"不在范围内lon={lon:.6f}, lat={lat:.6f}, diff_angle={diff_angle:.2f}")



            return in_fov



        mask = df.apply(point_in_fov, axis=1)

        return df[mask].copy()





    def read(self, camera_para, timestamp, Time_name):

        """

        读取雷达目标数据（仅保留目标轮廓，每秒更新一次）

        """



        current_second = timestamp // 1000

        # 仅在每秒的起始阶段且秒数发生变化时更新

        if timestamp % 1000 < self.t and current_second != self.last_second:

            time_str = Time_name[:-4]

            # 仅保留障碍物文件路径

            obstacle_file = os.path.join(self.radar_dir, f"{time_str}_obstacles.csv")



            fused_targets = []



            # 只处理障碍物轮廓逻辑

            if os.path.exists(obstacle_file):

                df = pd.read_csv(obstacle_file)

                # 按障碍物ID分组

                grouped = df.groupby('obstacle_id')



                for obs_id, group in grouped:

                    # 提取轮廓点并按点索引排序，确保多边形闭合顺序正确

                    # 注意：这里保持原始 [longitude, latitude] 顺序

                    coords = group.sort_values('point_index')[['longitude', 'latitude']].values.tolist()

                    

                    # FOV 过滤逻辑：判断轮廓是否在视野内

                    group_fov = self.filter_points_in_fov(group, camera_para)

                    # 判定标准：如果超过一半的点在视野内，则标记为 in_fov

                    in_fov = len(group_fov) >= len(group) / 2



                    fused_targets.append({

                        'type': 'obstacle',

                        'id': int(obs_id),

                        'coords': coords,

                        'in_fov': in_fov

                    })



            # 更新缓存

            self.last_targets = fused_targets

            self.last_second = current_second



        return self.last_targets


def publish_obstacle_data(RA_fus, timestamp, t, publish_fn):
    """
    将雷达-AIS融合后的障碍物数据构建并推送至 Redis。
    仅处理 type == "obstacle" 的目标，按秒推送。

    参数
    ----
    RA_fus : list[dict]
        RadarPRO.radar_ais_fusion() 的返回值列表。
    timestamp : int
        当前时间戳 (ms)。
    t : int
        帧间隔 (ms)，用于判断是否处于每秒起始时刻。
    publish_fn : callable
        Redis 发布回调，签名为 publish_fn(dict) -> None。
    """
    if timestamp % 1000 >= t:
        return  # 仅在每秒初推送

    obstacles = []
    for target in RA_fus:
        if target.get("type") != "obstacle":
            continue

        coords = target.get("coords")
        if not coords and "raw" in target:
            coords = target["raw"].get("coords", [])

        contour_latlon = []
        for p in coords:
            if len(p) == 2:
                lon_, lat_ = p
                contour_latlon.append([lat_, lon_])

        item = {
            "id": str(target.get("id", "")),
            "type": "obstacle",
            "lat": target.get("lat", 0),
            "lon": target.get("lon", 0),
            "contour": contour_latlon,
            "in_fov": target.get("in_fov", False),
            "timestamp": timestamp,
            "matched_mmsi": target.get("matched_mmsi", None)
        }
        obstacles.append(item)

    fused_data = {"obstacles": obstacles}
    publish_fn(fused_data)


