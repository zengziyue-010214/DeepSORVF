import pandas as pd
from IPython import embed
import numpy as np
import cv2
import time

def add_alpha_channel(img):
    """为JPG图像添加alpha通道"""

    b_channel, g_channel, r_channel = cv2.split(img)  # 拆分JPG图像BGR三通道
    alpha_channel = np.ones(b_channel.shape, dtype=b_channel.dtype) * 255  # 创建alpha通道(全255)
    img_new = cv2.merge((b_channel, g_channel, r_channel, alpha_channel))  # 合并BGR与alpha通道
    return img_new

def remove_alpha_channel(img):
    """移除JPG图像alpha通道"""
    b_channel, g_channel, r_channel, a_channel = cv2.split(img)
    jpg_img = cv2.merge((b_channel, g_channel, r_channel))
    return jpg_img

def draw_box(add_img, x1, y1, x2, y2, color, tf):
    y15 = y1+(y2-y1)//4
    # x15 = x1+(y2-y1)//4#+(x2-x1)//4
    x15 = x1+(x2-x1)//4    
    y45 = y2-(y2-y1)//4
    # x45 = x2-(y2-y1)//4#-(x2-x1)//4
    x45 = x2-(x2-x1)//4
        
    # 左上角边框
    cv2.line(add_img, (x1, y1), (x1, y15), color, tf)
    cv2.line(add_img, (x1, y1), (x15, y1), color, tf)
        
    # 右上角边框
    cv2.line(add_img, (x2, y1), (x2, y15), color, tf)
    cv2.line(add_img, (x45, y1), (x2, y1), color, tf)
        
    # 左下角边框
    cv2.line(add_img, (x1, y2), (x15, y2), color, tf)
    cv2.line(add_img, (x1, y45), (x1, y2), color, tf)
        
    # 右下角边框
    cv2.line(add_img, (x45, y2), (x2, y2), color, tf)
    cv2.line(add_img, (x2, y45), (x2, y2), color, tf)
    
    # 框线绘制完成
    
    return add_img

def draw_line(add_img, x1, y1, x2, y2, y_deta, color, tf):
    cv2.circle(add_img,(x1, y1), tf, color, tf//3)
    cv2.circle(add_img,(x2, y2), tf, color, tf//3)
        
    # 绘制L形连接线
    cv2.line(add_img, (x1, y1+tf), (x1, y1+y_deta), color, tf//2)
    cv2.line(add_img, (x1, y1+y_deta), (x2, y1+y_deta), color, tf//2)
    cv2.line(add_img, (x2, y1+y_deta), (x2, y2-tf), color, tf//2)
    return add_img

def inf_loc(x, y, w, h, w0, h0):
    """根据检测框位置计算信息面板坐标
    y1, y2, x1, x2: 信息面板矩形四个角的坐标
    """
    new_h0 = h0 + 40
    x1 = x - w0//2
    y1 = 25*h//30
    x2 = x + w0//2
    y2 = y1 + new_h0

    if x1 < 0:
        x1 = 0
        x2 = w0
    if x2 > w:
        x1 = w - w0
        x2 = w
    return x1, y1, x2, y2

def process_img(df_draw, x1, y1, x2, y2, fusion_current, w, h, w0, h0, Type):
    """
    处理单条融合结果，提取并整理绘图所需信息(MMSI/SOG/COG/LAT/LON/radar等)
    add_img: 待绘制的图像
    whiteB_img: 白色背景面板
    inf_img: 信息面板图像
    x1, y1: 检测框左上角坐标
    x2, y2: 检测框右下角坐标
    fusion_current: 当前帧的融合匹配信息

    return: 更新后的df_draw数据表
    """
    if Type:
        radar = bool(fusion_current['in_fov'][0]) if 'in_fov' in fusion_current.columns else False

        if radar:
            color = (0, 200, 0)  
        else:
            color = (204, 204, 128)  
        # color = (204,204,51)
        # add_img = draw_box(add_img, x1, y1, x2, y2, color, tf)
        inf_x1, inf_y1, inf_x2, inf_y2 = inf_loc((x1+x2)//2, y2, w, h, w0, h0)

        ais  = 1
        mmsi = int(fusion_current['mmsi'][0])
        sog  = round(fusion_current['speed'][0], 5)
        cog  = round(fusion_current['course'][0], 5)
        lat  = round(fusion_current['lat'][0], 5)
        lon  = round(fusion_current['lon'][0], 5)
        radar = bool(fusion_current["in_fov"][0]) if "in_fov" in fusion_current.columns else False  # 获取雷达FOV状态(True/False)

    else:
        color = (0,0,255)
        # add_img = draw_box(add_img, x1, y1, x2, y2, color, tf)
        inf_x1, inf_y1, inf_x2, inf_y2 = inf_loc((x1+x2)//2, y2, w, h, w0, h0)
        ais  = 0
        mmsi = -1
        sog  = -1
        cog  = -1
        lat  = -1
        lon  = -1
        radar = False

    # Create a new row as a DataFrame
    new_row = pd.DataFrame([{
        'ais': ais,
        'mmsi': mmsi,
        'sog': sog,
        'cog': cog,
        'lat': lat,
        'lon': lon,
        'box_x1': x1,
        'box_y1': y1,
        'box_x2': x2,
        'box_y2': y2,
        'inf_x1': inf_x1,
        'inf_y1': inf_y1,
        'inf_x2': inf_x2,
        'inf_y2': inf_y2,
        'color': color,
        'radar': radar   # 雷达FOV状态
        }])

    # Concatenate the new row to the existing DataFrame
    df_draw = pd.concat([df_draw, new_row], ignore_index=True)

    return df_draw

def draw(add_img, df_draw, tf):
    length = len(df_draw)
    if length != 0:
        y1 = df_draw['box_y2'][0]
        y2 = df_draw['inf_y1'][0]
        y = y2-y1

    i = 0
    
    for ind, inf in df_draw.iterrows():
        
        ais = inf['ais']
        mmsi = inf['mmsi']
        sog = inf['sog']
        cog = inf['cog']
        lat = inf['lat']
        lon = inf['lon']
        box_x1 = inf['box_x1']
        box_y1 = inf['box_y1']
        box_x2 = inf['box_x2']
        box_y2 = inf['box_y2']
        inf_x1 = inf['inf_x1']
        inf_y1 = inf['inf_y1']
        inf_x2 = inf['inf_x2']
        inf_y2 = inf['inf_y2']
        color  = inf['color']
        radar = inf.get('radar', False)

        add_img = draw_box(add_img, box_x1, box_y1, box_x2, box_y2, color, tf)
        
        
        if inf['ais'] == 1:
            cv2.rectangle(add_img, (inf_x1,inf_y1), (inf_x2,inf_y2), color, thickness=tf//3, lineType=cv2.LINE_AA)
            cv2.putText(add_img, 'MMSI:{}'.format(mmsi), (inf_x1+tf, inf_y1+tf*5),  cv2.FONT_HERSHEY_SIMPLEX, tf/8, color, tf//2)
            cv2.putText(add_img, 'SOG:{}'.format(sog)  , (inf_x1+tf, inf_y1+tf*11), cv2.FONT_HERSHEY_SIMPLEX, tf/8, color, tf//2)
            cv2.putText(add_img, 'COG:{}'.format(cog)  , (inf_x1+tf, inf_y1+tf*17), cv2.FONT_HERSHEY_SIMPLEX, tf/8, color, tf//2)
            cv2.putText(add_img, 'LAT:{}'.format(lat)  , (inf_x1+tf, inf_y1+tf*23), cv2.FONT_HERSHEY_SIMPLEX, tf/8, color, tf//2)
            cv2.putText(add_img, 'LON:{}'.format(lon)  , (inf_x1+tf, inf_y1+tf*29), cv2.FONT_HERSHEY_SIMPLEX, tf/8, color, tf//2)
            cv2.putText(add_img, f'RADAR:{radar}', (inf_x1 + tf, inf_y1 + tf*35), cv2.FONT_HERSHEY_SIMPLEX, tf/8, color, tf//2)


            add_img = draw_line(add_img, (box_x1+box_x2)//2, box_y2, (inf_x1+inf_x2)//2, inf_y1, y*(i+1)//(length+1), color, tf)

            i = i + 1
            
        else:
            cv2.rectangle(add_img, (inf_x1,inf_y1), (inf_x2,inf_y2), color, thickness=tf//3, lineType=cv2.LINE_AA)
            
            add_img = draw_line(add_img, (box_x1+box_x2)//2, box_y2, (inf_x1+inf_x2)//2, inf_y1, y*(i+1)//(length+1), color, tf)

            cv2.putText(add_img, 'NO AIS', (inf_x1+tf, (inf_y1+inf_y2)//2+tf*3), cv2.FONT_HERSHEY_SIMPLEX, tf/4, color, tf//2)

            i = i + 1

    return add_img

def filter_inf(df_draw, w, h, w0, h0, wn, hn, df):
    df_draw = df_draw.sort_values(by=['inf_x1'],ascending=True)
    df_new = pd.DataFrame(columns=['ais', 'mmsi', 'sog', 'cog',\
                'lat', 'lon', 'box_x1', 'box_y1', 'box_x2', 'box_y2',\
                                    'inf_x1', 'inf_y1', 'inf_x2', 'inf_y2', 'color'])
    index = 0
    for ind, inf in df_draw.iterrows():
        if inf['ais'] == 1:
            inf['inf_x1'] = index + df

            inf['inf_x2'] = inf['inf_x1'] + w0
            index = index + df + w0
        else:
            inf['inf_x1'] = index + df
            inf['inf_x2'] = inf['inf_x1'] + wn
            index = index + df + wn
        # Assuming inf is a DataFrame or a dict that can be converted to a DataFrame
        df_new = pd.concat([df_new, pd.DataFrame([inf])], ignore_index=True)


    return df_new

class DRAW(object):
    def __init__(self, shape, t):
        self.df_draw = pd.DataFrame(columns=['ais', 'mmsi', 'sog', 'cog',\
                'lat', 'lon', 'box_x1', 'box_y1', 'box_x2', 'box_y2',\
                                    'inf_x1', 'inf_y1', 'inf_x2', 'inf_y2', 'color'])
        self.w , self.h = int(shape[0]), int(shape[1])
        self.h0, self.w0 = self.h//8, self.w//12
        self.hn, self.wn = self.h//15, self.w//15
        self.tl = None or round(0.002 * (shape[0] + shape[1]) / 2) + 1
        self.tf = max(self.tl + 1, 1)  # font thickness
        self.t = t
        

    def draw_traj(self, pic, AIS_vis, AIS_cur, Vis_tra, Vis_cur, fusion_list, RA_fus, timestamp):
        add_img = pic.copy()
        if timestamp % 1000 < self.t:

            # # 构建 matched_mmsi -> in_fov 的快速查找字典
            # ra_fus_dict = {
            #     item['matched_mmsi']: item['in_fov']
            #     for item in RA_fus
            #     if item.get('matched_mmsi') is not None
            # }
            #         # 调试：打印特定mmsi对应的in_fov值
            # print("in_fov in ra_fus_dict for 412496058:", ra_fus_dict.get(412496058))   

            df_draw = pd.DataFrame(columns=['ais', 'mmsi', 'sog', 'cog',\
                'lat', 'lon', 'box_x1', 'box_y1', 'box_x2', 'box_y2',\
                                    'inf_x1', 'inf_y1', 'inf_x2', 'inf_y2', 'color'])
            mmsi_list = AIS_vis['mmsi'].unique()
            id_list = Vis_cur['ID'].unique()

            # 1. 遍历所有视觉检测目标
            for i in range(len(id_list)):
                # 1.1. 提取该ID的历史轨迹最后一帧信息
                id_current = Vis_tra[Vis_tra['ID'] == id_list[i]].reset_index(drop=True)
                last = len(id_current)-1
                if last != -1:
                    x1 = int(max(id_current['x1'][last],0))
                    y1 = int(max(id_current['y1'][last],0))
                    x2 = int(min(id_current['x2'][last],self.w))
                    y2 = int(min(id_current['y2'][last],self.h))
                    if id_current['timestamp'][last] == timestamp//1000 and len(fusion_list) != 0:
                        fusion_current = fusion_list[fusion_list['ID'] ==  id_current['ID'][last]].reset_index(drop=True)
                        # 若有AIS匹配结果
                        if len(fusion_current) != 0:
                            fusion_mmsi = fusion_current.loc[0, 'mmsi']
                            in_fov_value = False  # 默认值(不在视野内)

                            for item in RA_fus:
                                if item.get('matched_mmsi') == fusion_mmsi:
                                    in_fov_value = item.get('in_fov', False)
                                    # print("调试fusion_current 中的 mmsi:", fusion_mmsi)
                                    # print(f"in_fov in RA_fus for {fusion_mmsi}:", in_fov_value)
                                    break
                            # else:
                            #     print(f"RA_fus 中未找到 fusion_current 对应 mmsi {fusion_mmsi} 的 in_fov，设为 False")

                            # 将in_fov值写入fusion_current
                            fusion_current['in_fov'] = in_fov_value
                            # print(fusion_current[["mmsi", "in_fov"]])  # 调试：打印mmsi和in_fov列

                            df_draw = process_img(df_draw, x1, y1, x2, y2, fusion_current, self.w, self.h, self.w0, self.h0, Type=True)
                            
                        else:
                            fusion_current = []
                            df_draw = process_img(df_draw, x1, y1, x2, y2,\
                                      fusion_current, self.w, self.h, self.wn, self.hn, Type = False)

                            
                    # 无AIS匹配的视觉目标
                    else:
                        fusion_current = []
                        #print("无AIS匹配的视觉目标")
                        df_draw = process_img(df_draw, x1, y1, x2, y2, fusion_current, self.w, self.h, self.wn, self.hn, Type = False)      
            self.df_draw = filter_inf(df_draw, self.w, self.h, self.w0, self.h0, self.wn, self.hn, self.tf)


        # 绘制标注信息
        add_img = draw(add_img, self.df_draw, self.tf)

        return add_img
