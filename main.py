from ultralytics import YOLOWorld

# โหลดโมเดล YOLO-World
model = YOLOWorld("yolov8s-world.pt")   # ใช้ world model
# ใส่ class ที่อยาก detect (สำคัญ!)
model.set_classes(["person", "glasses", "bottle", "cup", "chair", "table"])  # กำหนดคลาสที่ต้องการตรวจจับ
model.predict(source=0, show=True)  # ตรวจจับจากภาพ 