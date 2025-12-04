FROM nvidia/cuda:12.2.0-runtime-ubuntu22.04

# 기본 패키지 설치
RUN apt update && apt install -y python3 python3-pip libgl1-mesa-glx

# 작업 폴더
WORKDIR /app

# 파이썬 의존성 복사 및 설치
COPY requirements.txt .
RUN pip3 install --no-cache-dir -r requirements.txt

# 전체 프로젝트 복사
COPY . .

# Flask 서버 실행
CMD ["python3", "test.py"]
