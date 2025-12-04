FROM nvidia/cuda:12.2.0-runtime-ubuntu22.04

# 필수 OS 패키지 설치 (OpenCV 에러 방지)
RUN apt update && apt install -y \
    python3 python3-pip \
    libgl1-mesa-glx \
    libglib2.0-0

WORKDIR /app

# requirements 먼저 복사
COPY requirements.txt .

# 최신 pip + GPU PyTorch(CUDA 12.1) 설치
RUN pip3 install --upgrade pip \
 && pip3 install --no-cache-dir \
      torch==2.1.2+cu121 \
      torchvision==0.16.2+cu121 \
      torchaudio==2.1.2+cu121 \
      --index-url https://download.pytorch.org/whl/cu121

# 나머지 Python 패키지 설치
RUN pip3 install --no-cache-dir -r requirements.txt

# 전체 프로젝트 복사
COPY . .

# Flask + WebSocket 동시에 구동되는 test.py 실행
CMD ["python3", "test.py"]
