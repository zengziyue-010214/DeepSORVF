import eventlet
eventlet.monkey_patch()

import argparse
import redis
import json
import os
from datetime import datetime
from flask import Flask, render_template, send_from_directory, jsonify
from flask_socketio import SocketIO

# ================== Flask & SocketIO ==================
app = Flask(__name__)
app.config["SECRET_KEY"] = "fusion_secret_key_2024"

socketio = SocketIO(
    app,
    cors_allowed_origins="*",
    async_mode="eventlet",
    logger=False,
    engineio_logger=False
)

# ================== Redis ==================
REDIS_HOST = "localhost"
REDIS_PORT = 6379
REDIS_CHANNEL = "fusion_channel"

r = redis.Redis(
    host=REDIS_HOST,
    port=REDIS_PORT,
    decode_responses=True
)

# ================== 存储与缓存策略 ==================
SAVE_DIR = "saved_data"
os.makedirs(SAVE_DIR, exist_ok=True)

log_data = []
MAX_CACHE_SIZE = 200
CACHE_TTL_SECONDS = 120   # 内存缓存最多保留 5 分钟
CLEAN_INTERVAL = 20        # 每 30 秒清理一次过期条目
SAVE_INTERVAL = 5          # 每 5 秒将脏数据落盘一次

_save_filename = None
_save_path = None
_dirty = False


def _init_save_path(dataset=""):
    """根据当前时间和数据集名称生成保存路径"""
    global _save_filename, _save_path
    ts = datetime.now().strftime("%Y%m%d_%H%M")
    if dataset:
        dataset = dataset.strip("/\\").replace("/", "-").replace("\\", "-")
        _save_filename = f"{ts}_{dataset}.json"
    else:
        _save_filename = f"fusion_log_{ts}.json"
    _save_path = os.path.join(SAVE_DIR, _save_filename)


# ================== 核心功能 ==================

def save_to_disk():
    """仅在 _dirty 标记为 True 时将 log_data 快照写入磁盘"""
    global _dirty
    if not _dirty:
        return
    try:
        snapshot = list(log_data)
        with open(_save_path, "w", encoding="utf-8") as f:
            json.dump(snapshot, f, ensure_ascii=False, indent=2)
        _dirty = False
    except Exception as e:
        print(f"[ERROR] 文件保存失败: {e}")


def periodic_saver():
    """定时落盘协程"""
    while True:
        eventlet.sleep(SAVE_INTERVAL)
        save_to_disk()


def redis_listener():
    """监听 Redis 频道，推送前端 + 写入内存缓存（使用阻塞式 listen）"""
    pubsub = r.pubsub()
    pubsub.subscribe(REDIS_CHANNEL)
    print(f"[Redis] 监听器已启动，频道: {REDIS_CHANNEL}")

    msg_count = 0
    for message in pubsub.listen():
        if message["type"] != "message":
            continue

        try:
            raw_data = json.loads(message["data"])
        except json.JSONDecodeError as e:
            print(f"[ERROR] JSON 解析失败: {e}")
            continue

        # 写入内存缓存
        entry = {
            "timestamp": datetime.now().isoformat(),
            "data": raw_data
        }
        log_data.append(entry)
        global _dirty
        _dirty = True

        # 实时推送到前端
        try:
            socketio.emit("fusion_update", raw_data)
        except Exception as e:
            print(f"[ERROR] SocketIO 推送失败: {e}")

        msg_count += 1
        if msg_count % 100 == 0:
            obs = len(raw_data.get("obstacles", []))
            print(f"[INFO] 累计接收 {msg_count} 条消息, 障碍物 {obs} 个, 缓存 {len(log_data)} 条")


def clean_log_cache():
    """定时清理过期缓存"""
    global log_data
    while True:
        eventlet.sleep(CLEAN_INTERVAL)
        now = datetime.now()

        log_data = [
            item for item in log_data
            if (now - datetime.fromisoformat(item["timestamp"])).total_seconds() <= CACHE_TTL_SECONDS
        ]

        if len(log_data) > MAX_CACHE_SIZE:
            log_data = log_data[-MAX_CACHE_SIZE:]

        if log_data:
            print(f"[CLEAN] 缓存清理完成，留存 {len(log_data)} 条")


# ================== Web 路由 ==================

@app.route("/")
def index():
    return render_template("index.html", saved_file=_save_filename)


@app.route("/saved_data/<path:filename>")
def download_saved_file(filename):
    return send_from_directory(SAVE_DIR, filename, as_attachment=True)


@app.route("/get_log/<path:filename>")
def get_log(filename):
    file_path = os.path.join(SAVE_DIR, filename)
    if not os.path.exists(file_path):
        return jsonify({"error": "file not found"}), 404
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return jsonify(data)


@app.route("/list_logs")
def list_logs():
    """列出所有已保存的日志文件"""
    files = []
    for fn in sorted(os.listdir(SAVE_DIR), reverse=True):
        if fn.endswith(".json"):
            fpath = os.path.join(SAVE_DIR, fn)
            size_kb = os.path.getsize(fpath) / 1024
            files.append({"filename": fn, "size_kb": round(size_kb, 1)})
    return jsonify(files)


# ================== 启动入口 ==================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DeepSORVF Web 可视化服务")
    parser.add_argument("--dataset", type=str, default="",
                        help="数据集名称（如 17.04.30-17.10.30），用于生成保存文件名")
    args = parser.parse_args()

    _init_save_path(args.dataset)
    socketio.start_background_task(redis_listener)
    eventlet.spawn(clean_log_cache)
    eventlet.spawn(periodic_saver)

    print("=" * 50)
    print("WEB 服务已启动: http://127.0.0.1:5000")
    print(f"实时数据将保存至: {_save_path}")
    print("=" * 50)

    try:
        socketio.run(app, host="0.0.0.0", port=5000, debug=False)
    except KeyboardInterrupt:
        save_to_disk()
        print("\n正在关闭服务...")
