FROM python:3.11-slim

WORKDIR /app

COPY . . 

RUN pip install --upgrade pip
RUN pip install -r requirements.txt

CMD ["python3", "main.py"]

# 创建镜像=============================
# 终端输入：docker build -t docker_data_collect .