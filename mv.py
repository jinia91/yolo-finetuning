import os
import random
import shutil

# 경로 설정
base_dir = "/Users/wonjin-choi/yolo-detection-train/passport.v1i.yolov11"
train_img_dir = os.path.join(base_dir, "train/images")
train_lbl_dir = os.path.join(base_dir, "train/labels")

val_img_dir = os.path.join(base_dir, "val/images")
val_lbl_dir = os.path.join(base_dir, "val/labels")

# val 디렉토리 없으면 생성
os.makedirs(val_img_dir, exist_ok=True)
os.makedirs(val_lbl_dir, exist_ok=True)

# train 이미지 리스트
images = [f for f in os.listdir(train_img_dir) if f.lower().endswith((".jpg", ".png", ".jpeg"))]

# 10% 샘플링
val_count = max(1, int(len(images) * 0.1))  # 최소 1개
val_samples = random.sample(images, val_count)

for img_file in val_samples:
    # 대응되는 라벨 파일명
    label_file = os.path.splitext(img_file)[0] + ".txt"

    # 소스 경로
    src_img = os.path.join(train_img_dir, img_file)
    src_lbl = os.path.join(train_lbl_dir, label_file)

    # 대상 경로
    dst_img = os.path.join(val_img_dir, img_file)
    dst_lbl = os.path.join(val_lbl_dir, label_file)

    # 파일 이동
    if os.path.exists(src_img):
        shutil.move(src_img, dst_img)
    if os.path.exists(src_lbl):
        shutil.move(src_lbl, dst_lbl)

print(f"총 {val_count}개의 샘플을 val 세트로 이동 완료했습니다.")