import torch
import time
print(torch.cuda.is_available())  # 应返回 True
print(torch.version.cuda)  # 应返回 12.6
print(torch.cuda.device_count())  # 应返回可用的 GPU 数量
print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "No GPU found")

timestamp0, time0 = int(round(time.time() * 1000)), time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
print(timestamp0, time0)



