#保存融合数据信息到excel，便于写入mysql
import eventlet
eventlet.monkey_patch()
import csv
import os
import datetime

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
    current_time_str = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # 重新定义文件名（每次运行都会生成不同的名字）
    # csv_file = r"E:\DeepSORVF-main\data_%s.csv" % current_time_str

    folder_name = arg.data_path.strip('./').strip('/')
    csv_file = os.path.join(r"E:\DeepSORVF-main", f"data_{folder_name}.csv")
    headers = ["Time_name", "id", "lat", "lon", "matched_mmsi", "in_fov"]

    # 只要是新生成的文件名，肯定不存在，直接创建并写表头
    os.makedirs(os.path.dirname(csv_file), exist_ok=True)
    with open(csv_file, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
    
    print(f"本次运行数据将保存至: {csv_file}")
    last_second = None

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
        # 保存逻辑
        try:
            # Time_name 格式通常是 YYYY_MM_DD_HH_MM_SS
            time_parts = Time_name.split('_')
            if len(time_parts) >= 6:
                current_second = time_parts[5] 
                
                # 每秒钟处理一次保存
                if current_second != last_second:
                    # 只要 RA_fus 里有数据就写入
                    # print("RA_fus:", RA_fus)
                    if RA_fus:
                        obstacles = [o for o in RA_fus if o.get('type') == 'obstacle']
                        if obstacles:
                            with open(csv_file, 'a', newline='', encoding='utf-8-sig') as f:
                                writer = csv.DictWriter(f, fieldnames=headers)
                                for obs in obstacles:
                                    writer.writerow({
                                        "Time_name": Time_name,
                                        # "timestamp": timestamp,
                                        "id": str(obs["id"]),
                                        "lat": obs["lat"],
                                        "lon": obs["lon"],
                                        # "type": "obstacle",
                                        # "heading": 0,
                                        "matched_mmsi": obs.get("matched_mmsi"),
                                        "in_fov": obs.get("in_fov", False)
                                    })
                            # print(f"Successfully saved {len(obstacles)} obstacles.") 
                    
                    last_second = current_second
        except Exception as e:
            print(f"Critical Save Error: {e}")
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

        #videoWriter.write(result)

        #cv2.imshow(name, result)

        if cv2.waitKey(1) & 0xFF == 27:
            break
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
    # parser.add_argument("--data_path", type=str, default='./15.24.25-15.29.25/')
    parser.add_argument("--data_path", type=str, default='./15.31.40-15.37.57/')
    # parser.add_argument("--data_path", type=str, default='./17.04.30-17.10.30/')✅️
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
