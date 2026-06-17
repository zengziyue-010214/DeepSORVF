import time
from fastdtw import fastdtw
import pandas as pd
from scipy.spatial.distance import euclidean
import os
import math
import numpy as np
import matplotlib.pyplot as plt
#from scipy.optimize import linear_sum_assignment as linear_assignment
from scipy.optimize import linear_sum_assignment
from IPython import embed


def __reduce_by_half(x):
    # 轨迹压缩(二分缩减采样点)
    return [(x[i] + x[1+i]) / 2 for i in range(0, len(x) - len(x) % 2, 2)]

def angle(v1, v2, time_interval=1.0, static_speed_threshold=0.2):
    # VIS 向量
    # print("v1:", v1)
    # print("v2:", v2)
    if len(v1) >= 10:
        dx1 = v1[-1][0] - v1[-10][0]
        dy1 = v1[-1][1] - v1[-10][1]
        dt1 = 10 * time_interval
    else:
        dx1 = v1[-1][0] - v1[0][0]
        dy1 = v1[-1][1] - v1[0][1]
        dt1 = (len(v1) - 1) * time_interval

    # AIS 向量
    if len(v2) >= 5:
        dx2 = v2[-1][0] - v2[0][0]
        dy2 = v2[-1][1] - v2[0][1]
        dt2 = (len(v2) - 1) * time_interval
    else:
        dx2 = v2[-1][0] - v2[0][0]
        dy2 = v2[-1][1] - v2[0][1]
        dt2 = (len(v2) - 1) * time_interval

    # 计算平均速度
    speed1 = math.hypot(dx1, dy1) / dt1 if dt1 > 0 else 0
    speed2 = math.hypot(dx2, dy2) / dt2 if dt2 > 0 else 0

    # 判断是否静止
    if speed1 < static_speed_threshold or speed2 < static_speed_threshold:
        return 0, 0, 0  # 返回三个零(静止状态)

    # 正常角度计算
    angle1 = math.atan2(dy1, dx1)
    angle2 = math.atan2(dy2, dx2)
    diff = abs(angle1 - angle2)
    theta = diff if diff <= math.pi else 2 * math.pi - diff
    # print(f"dx1: {dx1:.2f}, dy1: {dy1:.2f}, angle1: {math.degrees(angle1):.2f}")
    # print(f"dx2: {dx2:.2f}, dy2: {dy2:.2f}, angle1: {math.degrees(angle2):.2f}")
    # print(f"theta: {theta:.2f}")


    return angle1, angle2, theta



def DTW_fast(traj0, traj1, alpha=0.8):
    # 1.计算轨迹间夹角
    if len(traj0)>1 and len(traj1)>1:
        _, _, theta = angle(traj0, traj1)
        traj0 = __reduce_by_half(traj0)
        traj1 = __reduce_by_half(traj1)
    else:
        theta = 0
    
    # 2.使用fastDTW
    d, path = fastdtw(traj0, traj1, dist=euclidean)

    #print("d:", d)
    #print("theta:", theta)
    #result = d * math.exp(theta)
    result = alpha * d + (1 - alpha) * theta * 100  # 乘100让量级可比
    #print("result:", result)
    return result


def traj_group(df_data, df_dataCur,  kind):
    """
    对数据轨迹按照MMSI呼号或者ID号进行分组，并获取每条船舶或者每个检测框的轨迹
    :param df_data: AIS数据或者视频数据
    :param kind: 数据类型AIS或VIS
    返回分组之后的轨迹列表以及每条轨迹对应的MMSI呼号列表或者ID号列表
    :return: trajData_list, trajLabel_list, trajInf_list
    """
    if kind == 'AIS':
        df_data['mmsi'] = df_data['mmsi'].astype(int)
        df_dataCur['mmsi'] = df_dataCur['mmsi'].astype(int)
        # print("df_data['mmsi']:", df_data['mmsi'].unique())
        # print("df_dataCur['mmsi']:", df_dataCur['mmsi'].unique())
    elif kind == 'VIS':
        df_data['ID'] = df_data['ID'].astype(int)
        df_dataCur['ID'] = df_dataCur['ID'].astype(int)


    # 1.初始化
    trajData_list = []  # 存储AIS位置信息(x,y)
    trajLabel_list = []  # 存储AIS的MMSI呼号
    trajInf_list = []  # 存储AIS所有信息
    
    # 2.AIS数据分组
    if kind == 'AIS':
        grouped = df_data.groupby('mmsi')
        for value, group in grouped:
            #print(f"\n--- MMSI: {value} ---")
            #print(group.head())  # 查看该船前几行数据
            # 仅记录当前时刻存在的船
            if value in df_dataCur['mmsi'].tolist():
                traj = group.values
                
                trajData_list.append(np.array(traj[:, [7, 8 ,3]]))
                trajLabel_list.append(int(traj[0, 0]))
                trajInf_list.append(traj)
    
    # 3.VIS数据分组
    elif kind == 'VIS':
        grouped = df_data.groupby('ID')
        for value, group in grouped:
            #print(f"\n--- ID: {value} ---")
            #print(group.head())
            # 仅记录当前时刻存在的船
            if value in df_dataCur['ID'].tolist():
                traj = group.values
                # 计算速度的模 (即速度大小)
                speeds = traj[:, 8]  # 速度列[vx, vy]
                speed_magnitudes = [np.sqrt(vx**2 + vy**2) for vx, vy in speeds]
                #trajData_list.append(np.array(traj[:, [5, 6, 8]]))
                trajData_list.append(np.array(list(zip(traj[:, 5], traj[:, 6], speed_magnitudes))))
                trajLabel_list.append(int(traj[0][0]))
                trajInf_list.append(traj)

    return trajData_list, trajLabel_list, trajInf_list

class FUSPRO(object):
    def __init__(self, max_dis, im_shape, t):
        # 最大匹配距离
        self.max_dis = max_dis
        self.im_shape = im_shape
        # 绑定次数阈值
        self.bin_num = 3
        # 遗忘阈值
        self.fog_num = 3
        # 每帧显示时间
        self.t = t
        # 记录视觉目标ID及出现帧数 {ID: frame_index}
        self.new_vis_targets = dict()  
        # 数据1: 当前时刻的匹配数据
        self.mat_cur  = pd.DataFrame(pd.DataFrame(columns=['ID/mmsi','timestamp', 'match']))
        # 数据2: 当前时刻的匹配信息
        self.mat_list = pd.DataFrame(columns=['ID', 'mmsi',\
                                'lon', 'lat', 'speed', 'course', 'heading', 'type', 'timestamp'])
        # 数据3: 当前时刻的绑定信息
        self.bin_cur  = pd.DataFrame(columns=['ID', 'mmsi', 'timestamp', 'match'])

    def initialization(self, AIS_list, VIS_list):
        # 参数初始化
        mat_las   = self.mat_cur
        bin_las   = mat_las[mat_las['match'] > self.bin_num]
        mat_cur   = pd.DataFrame(pd.DataFrame(columns=['ID/mmsi','timestamp', 'match']))
        bin_cur   = pd.DataFrame(columns=['ID', 'mmsi', 'timestamp', 'match'])
        
        mat_list  = pd.DataFrame(columns=['ID', 'mmsi',\
                                'lon', 'lat', 'speed', 'course', 'heading', 'type', 'x1',\
                                    'y1', 'w', 'h', 'timestamp'])
        
        return mat_cur, bin_cur, mat_las, bin_las, mat_list
    
    def cal_similarity(self, AIS_list, AIS_MMSIlist, VIS_list, VIS_IDlist, bin_las, current_frame_idx):
        # 初始化相似度矩阵
        matrix_S = np.zeros((len(VIS_list), len(AIS_list)))

        # 提取绑定信息(已有匹配对)
        binIDmmsi, bin_MMSI, bin_ID = [], [], []
        if len(bin_las) != 0:
            grouped = bin_las.groupby('ID/mmsi')
            for value, group in grouped:
                ID, MMSI = value.split('/')
                bin_ID.append(int(ID))
                bin_MMSI.append(int(MMSI))
                binIDmmsi.append(value)

        # 遍历所有 VIS 和 AIS 组合
        for i in range(len(VIS_list)):
            cur_ID = VIS_IDlist[i]
            for j in range(len(AIS_list)):
                cur_ID = VIS_IDlist[i]
                cur_mmsi = AIS_MMSIlist[j]
                cur_IDmmsi = f"{int(cur_ID)}/{int(cur_mmsi)}"

                # 情况1: 无绑定关系 -> 正常匹配流程
                if int(cur_mmsi) not in bin_MMSI and int(cur_ID) not in bin_ID:
                    # 计算角度
                    # theta = angle(VIS_list[i], AIS_list[j])
                    vis_dir, ais_dir, theta = angle(VIS_list[i], AIS_list[j])
                    # print(f"VIS_dir: {np.rad2deg(vis_dir):.2f}掳, AIS_dir: {np.rad2deg(ais_dir):.2f}掳, 胃 = {np.rad2deg(theta):.2f}掳 ({theta:.2f} rad)")

                    # 计算位置差
                    x_VIS, y_VIS = VIS_list[i][-1][0], VIS_list[i][-1][1]
                    x_AIS, y_AIS = AIS_list[j][-1][0], AIS_list[j][-1][1]
                    pos_dis = ((x_VIS - x_AIS) ** 2 + (y_VIS - y_AIS) ** 2) ** 0.5

                    # 计算速度差
                    speed_VIS = VIS_list[i][-1][2]
                    speed_AIS = AIS_list[j][-1][2]
                    # print(f"speed_VIS={speed_VIS}, speed_AIS={speed_AIS})")
                    speed_diff = abs(speed_VIS - speed_AIS)

                    # 综合差异距离
                    dis = pos_dis * 0.5 + speed_diff * 0.3

                    # 判断是否保留匹配
                    if ((theta is None and dis < self.max_dis) or 
                            (theta is not None and dis < self.max_dis and theta < math.pi * (5 / 6))) and \
                                speed_VIS != 0 and speed_AIS != 0:
                        matrix_S[i][j] = DTW_fast(VIS_list[i], AIS_list[j])
                        # print(f"[匹配] ID {cur_ID} <-> MMSI {cur_mmsi} | dis={dis:.2f}, pos_dis={pos_dis:.2f}, speed_diff={speed_diff:.2f}")
                    
                    else:
                        matrix_S[i][j] = 10000000
                        # print(f"[丢弃] ID {cur_ID} <-> MMSI {cur_mmsi} | dis={dis:.2f}, pos_dis={pos_dis:.2f}, speed_diff={speed_diff:.2f}")
                
                # 情况2: 绑定对 -> 极小值
                elif cur_IDmmsi in binIDmmsi:
                    matrix_S[i][j] = 0 - int(bin_las[bin_las['ID/mmsi'] == cur_IDmmsi]['match'].values) * 100
                    # print(f"极小值")

                # 情况3: 出现在绑定表中但不是绑定对 -> 极大值
                else:
                    matrix_S[i][j] = 10000000

        return matrix_S

    
    def data_filter(self, row_ind, col_ind, VIS_list, AIS_list):
        # 1.初始化
        matches = []
        # print("VIS_list", VIS_list)
        # print("AIS_list", AIS_list)
        # 2.删除过远或角度过大数据
        for row, col in zip(row_ind, col_ind):
            # 计算夹角
            _, _, theta = angle(VIS_list[row], AIS_list[col])

            # 计算距离
            x_VIS = VIS_list[row][-1][0]
            y_VIS = VIS_list[row][-1][1]
            x_AIS = AIS_list[col][-1][0]
            y_AIS = AIS_list[col][-1][1]
            dis   = (((x_VIS-x_AIS)**2+(y_VIS-y_AIS)**2)**0.5) * 0.5

            # 判断是否保存
            if dis < self.max_dis and (theta == 0 or theta < math.pi*(5/6)):
                # print(f"保存 (theta = {theta}")
                matches.append((row, col))
            else:
                reasons = []
                if dis >= self.max_dis:
                    reasons.append(f"距离过大: dis:{dis:.2f} >= {self.max_dis}")
                if theta >= math.pi * (5 / 6):
                    reasons.append(f"角度过大: {math.degrees(theta):.2f}度 >= {math.degrees(math.pi * (5/6)):.2f}度")
                # print(f"丢弃匹配对(VIS #{row}, AIS #{col})，原因{"; ".join(reasons)}")

        # print("data_filter input:", row_ind, col_ind)
        # print("data_filter output matches:", matches)

        return matches
    
    def save_data(self, mat_cur, bin_cur, mat_las, bin_las, mat_list,\
                  matches, AIS_MMSIlist, VIS_IDlist, AInf_list, VInf_list, timestamp):
        
        # 1.存储当前时刻匹配信息
        for i in range(len(matches)):
            v_loc, a_loc = matches[i][0],matches[i][1]
            ID           = int(VIS_IDlist[v_loc])
            MMSI         = int(AIS_MMSIlist[a_loc])
            ID_MMSI      = str(ID)+'/'+str(MMSI)

            lon          = AInf_list[a_loc][-1][1]
            lat          = AInf_list[a_loc][-1][2]
            speed        = AInf_list[a_loc][-1][3]
            course       = AInf_list[a_loc][-1][4]
            heading      = AInf_list[a_loc][-1][5]
            types        = AInf_list[a_loc][-1][6]
            time         = AInf_list[a_loc][-1][9]
            
            x1           = max(VInf_list[v_loc][-1][1],0)
            y1           = max(VInf_list[v_loc][-1][2],0)
            x2           = min(VInf_list[v_loc][-1][3],self.im_shape[0])
            y2           = min(VInf_list[v_loc][-1][4],self.im_shape[1])
            w            = abs(x2-x1)
            h            = abs(y2-y1)
            
            new_row = pd.DataFrame([{
                'ID': ID,
                'mmsi': MMSI,
                'lon': lon,
                'lat': lat,
                'speed': speed,
                'course': course,
                'heading': heading,
                'type': types,
                'x1': x1,
                'y1': y1,
                'w': w,
                'h': h,
                'timestamp': time
            }])

            # Concatenate the new row to the existing DataFrame
            mat_list = pd.concat([mat_list, new_row], ignore_index=True)
            # 情况1: 历史存在该匹配对match=match+1
            if ID_MMSI in mat_las['ID/mmsi'].values:
                match = mat_las[mat_las['ID/mmsi'] == ID_MMSI]['match'].values[0]+1
                new_row = pd.DataFrame([{
                    'ID/mmsi': str(ID) + '/' + str(MMSI),
                    'timestamp': time,
                    'match': match
                }])

                # Concatenate the new row to the existing DataFrame
                mat_cur = pd.concat([mat_cur, new_row], ignore_index=True)
            # 情况2: 历史不存在该匹配对match=1
            else:  
                # Create a new row as a DataFrame
                new_row = pd.DataFrame([{
                    'ID/mmsi': str(ID) + '/' + str(MMSI),
                    'timestamp': time,
                    'match': 1
                }])

                    # Concatenate the new row to the existing DataFrame
                mat_cur = pd.concat([mat_cur, new_row], ignore_index=True)

        
        # 情况3: 历史存在匹配对当前不存在(不是由于MMSI走出画面，且在特定时间内)match=match
        for ind, inf in bin_las.iterrows():
            ID_MMSI = inf['ID/mmsi']
            ID, MMSI = [int(x) for x in ID_MMSI.split('/')]
            time    = inf['timestamp']
            if MMSI in AIS_MMSIlist and ID_MMSI not in mat_cur['ID/mmsi'].values\
                                                and timestamp//1000-time < self.fog_num:
                new_row = pd.DataFrame([{
                    "ID/mmsi": ID_MMSI,
                    "timestamp": time,
                    "match": inf["match"]
                }])
                mat_cur = pd.concat([mat_cur, new_row], ignore_index=True)
        
        # 2.存储当前时刻绑定信息
        for ind, inf in mat_cur.iterrows():
                # 如果 inf["ID/mmsi"] 是 NaN
            if pd.isna(inf['ID/mmsi']):
                print("ID/mmsi is NaN")

                ID, MMSI = None, None  # 或者赋予合适的默认值
            else:
                # 否则继续拆分字符串
                ID, MMSI = [int(x) for x in inf['ID/mmsi'].split('/')]

            
            #ID, MMSI = [int(x) for x in inf['ID/mmsi'].split('/')]
            if inf['match'] > self.bin_num:
                # Create a new row as a DataFrame
                new_row = pd.DataFrame([{
                    'ID': ID,
                    'mmsi': MMSI,
                    'timestamp': int(inf['timestamp']),
                    'match': int(inf['match'])
                }])

                # Concatenate the new row to the existing DataFrame
                bin_cur = pd.concat([bin_cur, new_row], ignore_index=True)


        return mat_list, mat_cur, bin_cur
    
    def traj_match(self, AIS_list, AIS_MMSIlist, VIS_list, VIS_IDlist, AInf_list, VInf_list, timestamp):
        
        # 1.初始化
        mat_cur, bin_cur, mat_las, bin_las, mat_list = self.initialization(AIS_list, VIS_list)
        
        # 2.相似性度量
        # print("VIS_list:", VIS_list)
        # print("AIS_list:", AIS_list)
        matrix_S = self.cal_similarity(AIS_list, AIS_MMSIlist, VIS_list, VIS_IDlist, bin_las, timestamp)
        # print("matrix_S:", matrix_S)
        # 处理极端情况
        MAX_COST = 1e7
        if matrix_S.shape == (1, 1) and matrix_S[0, 0] >= MAX_COST:
            # print("匹配跳过原因单元素极大值")
            # print("matrix_S:\n", matrix_S)
            matches = []
        elif np.all(matrix_S >= MAX_COST):
            # print("匹配跳过原因全部元素为空或者均为极大值")
            # print("matrix_S:\n", matrix_S)
            matches = []
        else:
            # print("匈牙利最优匹配 matrix_S:", matrix_S)
            # 3.匈牙利最优匹配
            row_ind, col_ind = linear_sum_assignment(matrix_S)
        
            # 剔除极大值匹配对
            valid_pairs = [
                (r, c) for r, c in zip(row_ind, col_ind) if matrix_S[r, c] < MAX_COST
            ]
            if valid_pairs:
                row_ind, col_ind = zip(*valid_pairs)
                matches = self.data_filter(row_ind, col_ind, VIS_list, AIS_list)
                # print("matches:", matches)
            else:
                matches = []

        # # 处理极端情况只有一个元素且代价过大跳过匹配
        # if matrix_S.shape == (1, 1) and matrix_S[0, 0] >= 1e7:
        #     # print(f"极端情况单元素相似度矩阵且代价过大({matrix_S[0,0]})跳过匹配")
        #     matches = []
        # else:
        #     # 3.匈牙利最优匹配
        #     row_ind, col_ind = linear_sum_assignment(matrix_S)
        #     # print("row_ind", row_ind)
        #     # print("col_ind", col_ind)
        #     # 4.数据滤波
        #     matches = self.data_filter(row_ind, col_ind, VIS_list, AIS_list)
        #     # print("Final matching result:", matches)

        # 使用四舍五入将浮点数转为整数
        matrix_S = np.round(matrix_S).astype(int)
        matric = pd.DataFrame(matrix_S, columns=AIS_MMSIlist, index=VIS_IDlist)
        # print(matric)

        # 5.保存数据
        mat_list, mat_cur, bin_cur = \
            self.save_data(mat_cur, bin_cur, mat_las, bin_las, mat_list, matches, AIS_MMSIlist, VIS_IDlist, AInf_list, VInf_list, timestamp)
        
        # print("mat_list:", mat_list)
        return mat_list, mat_cur, bin_cur
    
    def fusion(self, AIS_vis, AIS_cur, Vis_tra, Vis_cur, timestamp):
        if timestamp % 1000 < self.t:
            # 1.信息分组提取
            # print("AIS_vis", AIS_vis)
            # print("AIS_cur", AIS_cur)
            AIS_list, AIS_MMSIlist, AInf_list = traj_group(AIS_vis, AIS_cur, 'AIS')
            # print("AIS_list",AIS_list)
            # print("AIS_MMSIlis",AIS_MMSIlist)
            VIS_list, VIS_IDlist, VInf_list = traj_group(Vis_tra, Vis_cur, 'VIS')
            #print("VIS_list",VIS_list)
            #print("VIS_IDlist",VIS_IDlist)

            # 2.轨迹匹配
            self.mat_list, self.mat_cur, self.bin_cur = self.traj_match(AIS_list, AIS_MMSIlist, VIS_list, VIS_IDlist, AInf_list, VInf_list, timestamp)

        return self.mat_list, self.bin_cur
    

        
