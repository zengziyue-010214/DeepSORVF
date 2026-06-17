# 推送到TDengine
import eventlet
eventlet.monkey_patch()
import taos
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
# ===================== TDengine 连接 =====================
conn = taos.connect(host="127.0.0.1", user="root", password="taosdata", database="fusiondata")
cursor = conn.cursor()

# ===================== 推送函数 =====================

def insert_obstacles_tdengine(obstacles):
    if not obstacles:
        return

    values = []

    for o in obstacles:
        matched = o.get("matched_mmsi")

        # 只保存有 matched_mmsi 的障碍物
        if not matched:
            continue

        mmsi_sql = f"'{matched}'"

        # contour 转 string
        contour_str = json.dumps(o['contour'], ensure_ascii=False).replace("'", "\\'")

        values.append(
            f"({o['timestamp']}, "
            f"'{o['id']}', "
            f"{int(o['in_fov'])}, "
            f"{mmsi_sql}, "
            f"'{contour_str}')"
        )

    if not values:
        return

    sql = f"""
    INSERT INTO obstacle_t
    USING obstacle_log
    TAGS ('obstacle')
    VALUES
    {", ".join(values)}
    """

    cursor.execute(sql)
    print(f"✅ inserted obstacles: {len(values)}")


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
    last_print_time = 0
    print_interval = 1  # 秒

    first_frame = True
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
        current_time = time.time()
        if current_time - last_print_time >= print_interval:
            # print("AIS_vis", AIS_vis)
            # print("AIS_cur", AIS_cur)
            last_print_time = current_time
        # =============================================================================
        #  2.视觉轨迹提取
        # =============================================================================
        Vis_tra, Vis_cur = VIS.feedCap(im, timestamp, AIS_vis, bin_inf)
        # =============================================================================
        #  3.视觉AIS数据融合
        # =============================================================================
        Fus_tra, bin_inf = FUS.fusion(AIS_vis, AIS_cur, Vis_tra, Vis_cur, timestamp)
        # print("Fus_tra", Fus_tra)
        # =============================================================================
        #  4.雷达数据提取
        # =============================================================================
        Radar_target = Radar.read(arg.camera_para, timestamp, Time_name)
        # =============================================================================
        #  5.雷达与AIS数据融合
        # =============================================================================
        RA_fus = Radar.radar_ais_fusion(Radar_target, timestamp, AIS_cur)
        # print("RA_fus:", RA_fus)
        # =============================================================================
        #  6.雷达与AIS融合数据推送并可视化
        # =============================================================================
        # targets = []
        base_ts = (timestamp // 1000) * 1000 
        obstacles = []
        count_in_second = 0   # 用于当前秒内的障碍物序号
        for idx, target in enumerate(RA_fus):
            if target.get("type") != "obstacle":
                continue

            # 优先取 coords
            coords = target.get("coords")
            if not coords and "raw" in target:
                coords = target["raw"].get("coords", [])

    # [lon, lat] -> [lat, lon]
            contour_latlon = []
            for p in coords:
                if len(p) == 2:
                    lon_, lat_ = p
                    contour_latlon.append([lat_, lon_])
            ts_ms = base_ts + count_in_second
            count_in_second += 1
            item = {
                "id": str(target.get("id", "")),
                "contour": contour_latlon,
                "in_fov": target.get("in_fov", False),
                "matched_mmsi": target.get("matched_mmsi", None),
                "timestamp": ts_ms
            }
            obstacles.append(item)

        if obstacles:
            try:
                insert_obstacles_tdengine(obstacles)
                conn.commit()
            except Exception as e:
                print("TDengine insert error:", e)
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

        cv2.imshow(name, result)
        cv2.waitKey(1)

        if cv2.waitKey(1) & 0xFF == 27:
            break
        if cv2.getWindowProperty(name, cv2.WND_PROP_AUTOSIZE) < 1:
            break

    cap.release()
    videoWriter.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="DeepSORVF")
    parser.add_argument("--anti", type=int, default=1)
    parser.add_argument("--anti_rate", type=int, default=0)
    # 更换数据集======================================================================
    parser.add_argument("--data_path", type=str, default='./15.31.40-15.37.57/')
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
