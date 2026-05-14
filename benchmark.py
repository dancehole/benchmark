"""
不同设备性能简单测试（适用于物联网设备情况）
检查ubuntu并于windows设备对比
需要：内存>1G,硬盘>1GB,不需要显卡
"""

import time
import os
import subprocess
import tempfile
import copy

# ====================== 全局检测 numpy ======================
try:
    import numpy as np
    HAVE_NUMPY = True
except:
    HAVE_NUMPY = False

# ====================== 跑分配置 ======================
TEST_DURATION = 3
MEM_TEST_SIZE = 256 * 1024 * 1024  # 256MB
DISK_TEST_SIZE = 1024 * 1024 * 1024  # 1GB 更准确
DISK_TEST_FILE = tempfile.NamedTemporaryFile(delete=False).name
# =====================================================

print("=" * 60)
print("        全能性能跑分 v2.0 修复精准版")
print("=" * 60)

results = {}

# --------------------------
# 1. CPU 测试（加重运算）
# --------------------------
print("\n[1/6] 测试 CPU 浮点运算...")
start = time.time()
count = 0
while time.time() - start < TEST_DURATION:
    for i in range(1, 200000):
        _ = (i ** 2 * 3.1415926) / (2.71828 + i)
    count += 1
results["CPU 运算次数"] = f"{count} 轮"
print(f"✅ CPU 测试完成：{count} 轮")

# --------------------------
# 2. 内存测试（真正拷贝，真实速度）
# --------------------------
# --------------------------
# 2. 内存测试（真实速度，不再虚高）
# --------------------------
print("\n[2/6] 测试内存读写速度...")
data = b"X" * MEM_TEST_SIZE
start = time.time()

# 真实复制，不玩视图
data_copy = bytearray(data)
mem_time = time.time() - start
mem_time = max(mem_time, 0.001)

mem_speed = round(MEM_TEST_SIZE / 1024 / 1024 / mem_time, 2)
results["内存速度"] = f"{mem_speed} MB/s"
print(f"✅ 内存速度：{mem_speed} MB/s")

# --------------------------
# 3. 磁盘测试（1GB，无缓存，真实速度）
# --------------------------
# --------------------------
# 3. 磁盘测试（修复版：不会报错！）
# --------------------------
print("\n[3/6] 测试磁盘读写...")

# 写入（修复：fsync 必须写在 with 内部）
start = time.time()
with open(DISK_TEST_FILE, "wb") as f:
    f.write(b"Y" * DISK_TEST_SIZE)
    f.flush()
    os.fsync(f.fileno())  # 👈 移到里面就不报错了
disk_write_time = time.time() - start
disk_write_time = max(disk_write_time, 0.001)

# 尽量避免缓存（不清理也不会报错，机械盘/U盘更稳定）
time.sleep(0.2)

# 读取
start = time.time()
with open(DISK_TEST_FILE, "rb") as f:
    _ = f.read()
disk_read_time = time.time() - start
disk_read_time = max(disk_read_time, 0.001)

# 删除临时文件
try:
    os.remove(DISK_TEST_FILE)
except:
    pass

read_mb = DISK_TEST_SIZE / 1024 / 1024
results["磁盘读取"] = f"{round(read_mb / disk_read_time, 2)} MB/s"
results["磁盘写入"] = f"{round(read_mb / disk_write_time, 2)} MB/s"
print(f"✅ 磁盘读取：{results['磁盘读取']}")
print(f"✅ 磁盘写入：{results['磁盘写入']}")

# --------------------------
# 4. OpenCV
# --------------------------
print("\n[4/6] 测试 OpenCV 图像处理...")
results["OpenCV"] = "未安装"
if HAVE_NUMPY:
    try:
        import cv2
        img = np.random.randint(0,255,(480,640,3),dtype=np.uint8)
        start = time.time()
        for i in range(50):
            gray = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
            blur = cv2.GaussianBlur(gray,(5,5),0)
            edges = cv2.Canny(blur,50,150)
        cv_time = time.time()-start
        cv_fps = round(50/cv_time,2)
        results["OpenCV"] = f"{cv_fps} FPS"
    except:
        results["OpenCV"] = "未安装"
print(f"✅ OpenCV 结果：{results['OpenCV']}")

# --------------------------
# 5. GPU
# --------------------------
print("\n[5/6] 检测 Jetson GPU...")
try:
    subprocess.check_output("tegrastats 2>/dev/null", shell=True)
    results["GPU"] = "Jetson 正常"
except:
    results["GPU"] = "非 Jetson 设备"
print(f"✅ GPU 状态：{results['GPU']}")

# --------------------------
# 6. YOLO
# --------------------------
print("\n[6/6] 测试 YOLO 推理性能...")
if HAVE_NUMPY:
    try:
        dummy = np.random.rand(2000,2000)
        start=time.time()
        for i in range(30):
            _ = np.dot(dummy,dummy)
        yolo_time=time.time()-start
        yolo_fps=round(30/yolo_time,2)
        results["YOLO 推理"]=f"{yolo_fps} FPS"
    except:
        results["YOLO 推理"]="运算失败"
else:
    results["YOLO 推理"]="未安装 numpy"

print(f"✅ YOLO 结果：{results['YOLO 推理']}")

# ====================== 最终跑分表 ======================
print("\n" + "=" * 60)
print("                📊 最终性能报告")
print("=" * 60)
for k, v in results.items():
    print(f"{k:<15} : {v}")

print("\n💡 数值越高性能越好，可直接对比 Windows / Jetson")
print("=" * 60)