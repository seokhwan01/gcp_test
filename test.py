import asyncio
import websockets
import base64
import json
import cv2
import numpy as np
import queue
import threading
import os
import time
from datetime import datetime

from flask import Flask, send_from_directory
from ultralytics import YOLO
import torch  # ✅ GPU / CUDA 확인용

# ------------------ Flask (웹 페이지) ------------------
app = Flask(__name__)

@app.route("/")
def index():
    return send_from_directory("templates", "video.html")


# ------------------ WebSocket + YOLO ------------------
clients = set()
frame_queue = queue.Queue()

# ✅ YOLO 모델 로드 + GPU/CPU 설정
print("🔧 YOLO 모델 로드 중...")
model = YOLO("best.pt")   # 🔥 너 모델 경로에 맞게

print("====== CUDA / GPU Debug Info ======")
print("🧩 PyTorch CUDA Available:", torch.cuda.is_available())
print("🖥️ GPU 개수:", torch.cuda.device_count())

if torch.cuda.is_available():
    gpu_name = torch.cuda.get_device_name(0)
    print(f"🔥 사용 중인 GPU: {gpu_name}")
    DEVICE = "cuda"
    model.to(DEVICE)
    print("➡️ YOLO 모델을 GPU(cuda)로 이동 완료")
else:
    print("⚠️ CUDA 사용 불가 → CPU로 동작합니다.")
    DEVICE = "cpu"
    model.to(DEVICE)

print("현재 YOLO 추론 디바이스:", DEVICE)
print("===================================")

# 중앙 ROI 기준 (0~1 비율)
CENTER_MIN = 0.4
CENTER_MAX = 0.6

# 트래킹 상태 관리용 딕셔너리
in_center_time = {}
best_frame = {}
best_score = {}
last_timestamp = {}
last_bbox = {}
saved_ids = set()

# 최신 GPS (sim 이벤트에서 갱신)
last_gps = {
    "lat": 37.12345,
    "lng": 127.98765,
}

os.makedirs("output", exist_ok=True)

# 🔁 메인 이벤트 루프를 워커에서 쓰기 위해 저장
loop: asyncio.AbstractEventLoop | None = None


async def broadcast(message: str):
    if clients:
        await asyncio.gather(*[client.send(message) for client in clients])


def yolo_worker():
    print("🚀 YOLO Worker 시작됨 (DEVICE =", DEVICE, ")")
    global loop

    while True:
        frame = frame_queue.get()
        try:
            raw_frame = frame.copy()
            h, w, _ = raw_frame.shape
            now = time.time()

            # HUD 텍스트 (시간 + GPS)
            time_text = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            gps_text = f"GPS: {last_gps['lat']:.5f}, {last_gps['lng']:.5f}"

            cv2.putText(raw_frame, time_text, (10, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 0), 3)
            cv2.putText(raw_frame, gps_text, (10, 90),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 0), 3)

            # 화면 표시용 복사본 (여기에 BBOX/ID/CONF 그림)
            frame_disp = raw_frame.copy()

            # 중앙 ROI 설정
            x_min = int(w * CENTER_MIN)
            x_max = int(w * CENTER_MAX)
            roi = raw_frame[:, x_min:x_max]

            # ✅ YOLO 추론 시에도 device 명시
            results = model.track(
                roi,
                persist=True,
                verbose=False,
                device=DEVICE
            )[0]

            if results.boxes is not None:
                for box in results.boxes:
                    if box.id is None:
                        continue

                    track_id = int(box.id[0])
                    conf = float(box.conf[0])

                    # 👉 로그 출력
                    print(f"🚗 차량 감지: id={track_id}, conf={conf:.3f}, device={DEVICE}")

                    # ROI → 전체 프레임 좌표 변환
                    rx1, ry1, rx2, ry2 = map(int, box.xyxy[0])
                    x1 = rx1 + x_min
                    x2 = rx2 + x_min
                    y1 = ry1
                    y2 = ry2

                    cx = (x1 + x2) / 2
                    cx_norm = cx / w
                    is_center = CENTER_MIN < cx_norm < CENTER_MAX

                    if track_id not in in_center_time:
                        in_center_time[track_id] = 0
                        best_score[track_id] = 0
                        last_timestamp[track_id] = now
                        last_bbox[track_id] = (x1, y1, x2, y2)

                    if is_center:
                        # 중앙에 있는 시간 누적
                        in_center_time[track_id] += now - last_timestamp[track_id]

                        # 더 좋은 confidence 나오면 RAW프레임 저장
                        if conf > best_score[track_id]:
                            best_score[track_id] = conf
                            best_frame[track_id] = raw_frame.copy()
                            last_bbox[track_id] = (x1, y1, x2, y2)

                        # 10초 이상 중앙에 머문 차량 → 자동 저장
                        if in_center_time[track_id] >= 10 and track_id not in saved_ids:
                            save_img = best_frame[track_id].copy()
                            bx1, by1, bx2, by2 = last_bbox[track_id]

                            cv2.rectangle(
                                save_img, (bx1, by1), (bx2, by2),
                                (0, 0, 255), 4
                            )

                            save_path = f"output/vehicle_{track_id}.jpg"
                            cv2.imwrite(save_path, save_img)
                            print(f"🚨 자동 신고용 이미지 저장됨: {save_path}")

                            saved_ids.add(track_id)
                            in_center_time[track_id] = 0
                            best_score[track_id] = 0

                    last_timestamp[track_id] = now

                    # 🔹 디버그용 BBOX + ID + CONF 그리기
                    color = (0, 0, 255) if is_center else (0, 255, 0)
                    cv2.rectangle(frame_disp, (x1, y1), (x2, y2), color, 3)

                    sec = int(in_center_time.get(track_id, 0))
                    text = f"ID:{track_id} {sec}s {conf:.2f}"
                    cv2.putText(
                        frame_disp, text, (x1, max(0, y1 - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2
                    )

            # 중앙 ROI 경계선도 그려주기
            cv2.line(frame_disp, (x_min, 0), (x_min, h), (255, 255, 0), 2)
            cv2.line(frame_disp, (x_max, 0), (x_max, h), (255, 255, 0), 2)

            # 🔸 디버그 영상 → JPEG → base64 → WebSocket broadcast
            ret, buf = cv2.imencode(".jpg", frame_disp)
            if ret:
                frame_b64 = base64.b64encode(buf).decode("ascii")
                msg = json.dumps({
                    "type": "video",
                    "frame": frame_b64
                })
                if loop is not None:
                    asyncio.run_coroutine_threadsafe(
                        broadcast(msg),
                        loop
                    )

        except Exception as e:
            print(f"❌ YOLO Worker 에러: {e}")
        finally:
            frame_queue.task_done()


# YOLO 워커 스레드 시작
threading.Thread(target=yolo_worker, daemon=True).start()


async def handler(websocket):
    print("🔌 Client Connected")
    clients.add(websocket)

    try:
        async for msg in websocket:
            data = json.loads(msg)
            t = data.get("type")

            # ----------------- route -----------------
            if t == "route":
                print("📍 route 수신")
                await broadcast(msg)
                await websocket.send(json.dumps({"type": "success", "status": "success"}))

            # ----------------- start -----------------
            elif t == "start":
                print("🚑 출발:", data)
                await broadcast(msg)

            # ----------------- sim -----------------
            elif t == "sim":
                lat = data.get("lat")
                lng = data.get("lng")
                if lat is not None and lng is not None:
                    last_gps["lat"] = float(lat)
                    last_gps["lng"] = float(lng)

                print("📡 위치:", data)
                await broadcast(msg)

            # ----------------- video -----------------
            elif t == "video":
                frame_b64 = data["frame"]
                img_data = base64.b64decode(frame_b64)
                np_arr = np.frombuffer(img_data, np.uint8)
                frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

                # YOLO용 큐에 프레임 넣기 (브로드캐스트는 yolo_worker가 함)
                frame_queue.put(frame)

            else:
                print("❓ 알 수 없는 type:", t)

    except websockets.exceptions.ConnectionClosed:
        print("❌ Client Disconnected")
    finally:
        clients.remove(websocket)


async def ws_main():
    global loop
    print("🌐 WebSocket Server running ws://0.0.0.0:5000")
    async with websockets.serve(handler, "0.0.0.0", 5000, ping_interval=None):
        loop = asyncio.get_running_loop()   # ✅ 워커에서 쓸 루프 저장
        await asyncio.Future()


def start_websocket_server():
    asyncio.run(ws_main())


if __name__ == "__main__":
    threading.Thread(target=start_websocket_server, daemon=True).start()

    print("🌍 HTTP Server running  http://0.0.0.0:8000")
    app.run(host="0.0.0.0", port=8000)
