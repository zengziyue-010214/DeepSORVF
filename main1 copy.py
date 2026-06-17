#AIS和雷达数据融合
import eventlet
eventlet.monkey_patch()
import redis
import json

import time, imutils, cv2, argparse
import pandas as pd
import numpy as np
from utils.file_read import read_all, ais_initial, update_time
from utils.VIS_utils import VISPRO
from utils.AIS_utils import AISPRO
from utils.FUS_utils import FUSPRO
from utils.gen_result import gen_result
from utils.draw import DRAW
from utils.Radar_utils import RadarPRO

# Redis 连接
r = redis.Redis(host='localhost', port=6379, decode_responses=True)

def publish_fusion_data(data):
    """发布融合数据到 Redis 频道"""
    json_data = json.dumps(data)
    r.publish('fusion_channel', json_data)
    # print(f"[Redis Publisher] 发布数据，长度: {len(data)}")

def main(arg):
    ais_file, timestamp0, time0 = ais_initial(arg.ais_path, arg.initial_time)
    Time = arg.initial_time.copy()
    
    cap = cv2.VideoCapture(arg.video_path)
    im_shape = [cap.get(3), cap.get(4)]
    max_dis = min(im_shape)//2

    fps = int(cap.get(5))
    t = int(1000/fps)

    AIS = AISPRO(arg.ais_path, ais_file, im_shape, t)
    VIS = VISPRO(arg.anti, arg.anti_rate, t)
    FUS = FUSPRO(max_dis, im_shape, t)
    Radar = RadarPRO(t, arg.camera_para, radar_dir=arg.radar_path)
    DRA = DRAW(im_shape, t)

    name = 'demo'
    show_size = 500
    videoWriter = None
    bin_inf = pd.DataFrame(columns=['ID', 'mmsi', 'timestamp', 'match'])

    print('Start Time: %s || Stamp: %d || fps: %d' % (time0, timestamp0, fps))
    times  = 0
    time_i = 0
    sum_t  = []
    # 初始化上一次AIS处理时间
    frame_count = 0
    while True:
        _, im = cap.read()
        if im is None:
            break
        start = time.time()
        Time, timestamp, Time_name = update_time(Time, t)
        # =============================================================================
        #  1.AIS轨迹提取, 每一秒钟对AIS数据更新一次
        # =============================================================================
        AIS_vis, AIS_cur = AIS.process(arg.camera_para, timestamp, Time_name)
        # 每秒打印一次 AIS_cur

        # =============================================================================
        #  2.视觉轨迹提取
        # =============================================================================
        Vis_tra, Vis_cur = VIS.feedCap(im, timestamp, AIS_vis, bin_inf)
        # =============================================================================
        #  3.视觉AIS数据融合
        # =============================================================================
        Fus_tra, bin_inf = FUS.fusion(AIS_vis, AIS_cur, Vis_tra, Vis_cur, timestamp)
        # try:
        #     current_second = Time_name.split('_')[5] # 获取倒数第二段，即 SS 秒
            
        #     if current_second != last_second:
        #         print("Fus_tra", Fus_tra)
        #         last_second = current_second
        # except IndexError:
        #     # 防止 Time_name 格式异常导致程序崩溃
        #     pass
        # =============================================================================
        #  4.雷达数据提取
        # =============================================================================
        Radar_target = Radar.read(arg.camera_para, timestamp, Time_name)
        # =============================================================================
        #  5.雷达与AIS数据融合
        # =============================================================================
        RA_fus = Radar.radar_ais_fusion(Radar_target, timestamp, AIS_cur)
        # try:
        #     current_second = Time_name.split('_')[5] # 获取倒数第二段，即 SS 秒
            
        #     if current_second != last_second:
        #         print("RA_fus", RA_fus)
        #         last_second = current_second
        # except IndexError:
        #     # 防止 Time_name 格式异常导致程序崩溃
        #     pass
        # =============================================================================
        # =============================================================================
        #  6.雷达与AIS融合数据推送并可视化 (仅处理 Obstacle)
        # =============================================================================
        obstacles = []

        for target in RA_fus:
            # 彻底过滤掉 target 类型，只保留 obstacle
            if target.get("type") == "obstacle":
                # 优先取 coords 轮廓点（经纬度），若没有则尝试从 raw 里取
                coords = target.get("coords")
                if not coords and "raw" in target:
                    coords = target["raw"].get("coords", [])

                # 转换坐标顺序为 [lat, lon] 以适配前端 (Leaflet/Mapbox)
                contour_latlon = []
                for p in coords:
                    if len(p) == 2:
                        lon_, lat_ = p
                        contour_latlon.append([lat_, lon_])

                # 构造精简后的 obstacle 对象
                item = {
                    "id": str(target.get("id", "")),
                    "type": "obstacle",
                    "lat": target.get("lat", 0), # 建议加上质心 lat/lon，方便数据库录入
                    "lon": target.get("lon", 0),
                    "contour": contour_latlon,
                    "in_fov": target.get("in_fov", False),
                    "timestamp": timestamp,
                    "matched_mmsi": target.get("matched_mmsi", None)
                }
                obstacles.append(item)

        # 构造最终推送数据包，不再包含 targets 键
        fused_data = {
            "obstacles": obstacles
        }

        # 用 Redis 发布数据
        if timestamp % 1000 < t:  # 仅在每秒初推送
            # 只有当确实有障碍物时才推送，或者按需保持心跳
            publish_fusion_data(fused_data)
        # =============================================================================
        end = time.time() - start
        time_i += end
        if timestamp % 1000 < t:
            gen_result(times, Vis_cur, Fus_tra, arg.result_metric, im_shape)
            times += 1
            sum_t.append(time_i)
            print('Time: %s || Stamp: %d || Process: %.6f || Average: %.6f +- %.6f' %
                  (Time_name, timestamp, time_i, np.mean(sum_t), np.std(sum_t)))
            time_i = 0
        # =============================================================================
        #  6.视频与AIS融合结果显示
        # =============================================================================
        im = DRA.draw_traj(im, AIS_vis, AIS_cur, Vis_tra, Vis_cur, Fus_tra, RA_fus, timestamp)
        result = imutils.resize(im, height=show_size)
        # =============================================================================
        #  视频展示
        # =============================================================================
        if videoWriter is None:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            videoWriter = cv2.VideoWriter(arg.result_video, fourcc, fps, (result.shape[1], result.shape[0]))

        videoWriter.write(result)
        if frame_count % 5 == 0:
            cv2.imshow(name, result)
            if cv2.waitKey(1) & 0xFF == 27:
                break

        # cv2.imshow(name, result)
        # if cv2.waitKey(1) & 0xFF == 27:
        #     break

        # if cv2.getWindowProperty(name, cv2.WND_PROP_AUTOSIZE) < 1:
        #     break

    cap.release()
    videoWriter.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="DeepSORVF")
    parser.add_argument("--anti", type=int, default=1)
    parser.add_argument("--anti_rate", type=int, default=0)
    # 更换数据集======================================================================
    parser.add_argument("--data_path", type=str, default='./17.04.30-17.10.30/')
    parser.add_argument("--result_path", type=str, default='./result/')

    video_path, ais_path, result_video, result_metric, initial_time, camera_para, radar_path = \
        read_all(parser.parse_args().data_path, parser.parse_args().result_path)

    parser.add_argument("--video_path", type=str, default=video_path)
    parser.add_argument("--ais_path", type=str, default=ais_path)
    parser.add_argument("--result_video", type=str, default=result_video)
    parser.add_argument("--result_metric", type=str, default=result_metric)
    parser.add_argument("--initial_time", type=list, default=initial_time)
    parser.add_argument("--camera_para", type=list, default=camera_para)
    parser.add_argument("--radar_path", type=str, default=radar_path)

    arg = parser.parse_args()

    main(arg)
