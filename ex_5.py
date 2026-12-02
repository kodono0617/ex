
import cv2
import numpy as np
from ultralytics import YOLO

# モデルの読み込み
person_model = YOLO("yolov8x.pt")
helmet_model = YOLO("best260408.pt")

# 動画ファイルを開く
video_path = "ex5-26.m4v"
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("動画を読み込めませんでした")
    exit()

frame_count = 0

# 青色の判定範囲
lower_blue = np.array([90, 30, 50])
upper_blue = np.array([140, 255, 255])

while cap.isOpened():

    success, frame = cap.read()

    if not success:
        break

    frame_count += 1

    # 人物検出
    person_results = person_model.predict(
        frame,
        classes=[0],
        conf=0.25,
        imgsz=1280,
        iou=0.5,
        verbose=False
    )

    # 人物の頭部付近の領域を記録
    head_regions = []

    for box in person_results[0].boxes:

        px1, py1, px2, py2 = map(int, box.xyxy[0])

        pw = px2 - px1
        ph = py2 - py1

        # 人物領域の上部35%を頭部候補とする
        head_x1 = px1 - int(pw * 0.1)
        head_y1 = py1 - int(ph * 0.1)
        head_x2 = px2 + int(pw * 0.1)
        head_y2 = py1 + int(ph * 0.32)

        head_regions.append(
            (head_x1, head_y1, head_x2, head_y2)
        )

    # ヘルメット検出
    helmet_results = helmet_model.predict(
        frame,
        conf=0.05,
        imgsz=1280,
        iou=0.3,
        verbose=False
    )

    # HSV色空間に変換
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    count = 0

    for box in helmet_results[0].boxes:

        x1, y1, x2, y2 = map(int, box.xyxy[0])

        width = x2 - x1
        height = y2 - y1
        area = width * height

        # 小さすぎる物体を除外
        if area < 225:
            continue

        # ヘルメット候補の中心座標
        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2

        # 人物の頭部付近にあるか確認
        is_head = False

        for hx1, hy1, hx2, hy2 in head_regions:

            if hx1 <= cx <= hx2 and hy1 <= cy <= hy2:
                is_head = True
                break

        # 頭部付近にない物体を除外
        if not is_head:
            continue

        # 検出領域の上半分を切り出す
        mid_y = (y1 + y2) // 2
        roi = hsv[y1:mid_y, x1:x2]

        if roi.size == 0:
            continue

        # 青色の画素を抽出
        mask = cv2.inRange(
            roi, lower_blue, upper_blue
        )

        # 青色の割合を計算
        blue_ratio = cv2.countNonZero(mask) / mask.size

        # 青色が6%以上の場合のみ採用
        if blue_ratio < 0.06:
            continue

        # 赤枠を描画
        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            (0, 0, 255),
            thickness=2
        )

        count += 1

    # 30フレームごとに検出数を表示
    if frame_count % 30 == 0:
        print(f"{frame_count}フレーム目: {count}個")

    # 結果を表示
    cv2.imshow("ex5", frame)

    # qキーで終了
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
