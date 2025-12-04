FROM nvidia/cuda:12.2.0-runtime-ubuntu22.04

# 기본 패키지 설치
RUN apt update && apt install -y python3 python3-pip libgl1-mesa-glx

WORKDIR /app

COPY requirements.txt .
RUN pip3 install --upgrade pip \
 && pip3 install --no-cache-dir torch==2.1.2+cu121 torchvision==0.16.2+cu121 torchaudio==2.1.2+cu121 \
       --index-url https://download.pytorch.org/whl/cu121 \
 && pip3 install --no-cache-dir -r requirements.txt

COPY . .

CMD ["python3", "test.py"]
