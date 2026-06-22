"""
不同设备性能简单测试（适用于物联网设备情况）
检查ubuntu并于windows设备对比
需要：内存>1G,硬盘>1GB,不需要显卡

环境需求：pip install psutil numpy opencv-python
"""

import time
import os
import sys
import psutil
import tempfile
import platform

# ====================== 自动兼容配置 ======================
TEST_DURATION = 3
MEM_TEST_SIZE = 128 * 1024 * 1024
DISK_TEST_SIZE = 256 * 1024 * 1024
DISK_PATH = tempfile.gettempdir()
DISK_TEST_FILE = os.path.join(DISK_PATH, "benchmark_temp.tmp")

HAVE_NUMPY = False
try:
    import numpy as np
    HAVE_NUMPY = True
except:
    pass

# ====================== 工具函数 ======================
def get_size(bytes):
    gb = bytes / (1024**3)
    return f"{gb:.2f} GB"

# ====================== 设备信息 ======================
def get_device_info():
    info = {}
    info["系统"] = platform.system() + " " + platform.release()
    info["CPU 型号"] = platform.processor() or "未知"
    info["CPU 逻辑核"] = str(psutil.cpu_count(logical=True))
    info["总内存"] = get_size(psutil.virtual_memory().total)
    info["可用内存"] = get_size(psutil.virtual_memory().available)
    info["硬盘路径"] = "/"
    info["硬盘总容量"] = get_size(psutil.disk_usage("/").total)
    info["硬盘可用"] = get_size(psutil.disk_usage("/").free)

    # 检测 OpenCL 支持（集成显卡常用）
    ocl_support = "不支持"
    try:
        import cv2
        if cv2.ocl.haveOpenCL():
            ocl_support = "支持 (集成显卡可用)"
    except:
        pass
    info["OpenCL 加速"] = ocl_support

    is_jetson = False
    try:
        with open("/proc/device-tree/compatible", "r", encoding="utf-8") as f:
            if "jetson" in f.read().lower():
                is_jetson = True
    except:
        pass

    gpu_name = "无独立显卡"
    gpu_mem = "0"
    if is_jetson:
        gpu_name = "Jetson 集成GPU"
        try:
            import subprocess
            out = subprocess.check_output("tegrastats 2>/dev/null", shell=True).decode()
            gpu_mem = "已识别"
        except:
            pass
    info["显卡"] = gpu_name
    info["设备类型"] = "Jetson" if is_jetson else info["系统"]
    return info

# ====================== 1. CPU 测试 ======================
def test_cpu():
    start = time.time()
    count = 0
    while time.time() - start < TEST_DURATION:
        s = 0.0
        for i in range(1, 100000):
            s += (i * 3.1415926) / 2.71828
        count += 1
    return f"{count} 轮"

# ====================== 2. 内存测试 ======================
def test_mem():
    data = b"A" * MEM_TEST_SIZE
    start = time.time()
    copy = bytearray(data)
    t = max(time.time() - start, 0.001)
    speed = round(MEM_TEST_SIZE / 1024 / 1024 / t, 2)
    return f"{speed} MB/s"

# ====================== 3. 磁盘测试 ======================
def test_disk():
    try:
        start = time.time()
        with open(DISK_TEST_FILE, "wb") as f:
            f.write(b"Y" * DISK_TEST_SIZE)
            f.flush()
            os.fsync(f.fileno())
        write_t = max(time.time() - start, 0.001)

        time.sleep(0.1)

        start = time.time()
        with open(DISK_TEST_FILE, "rb") as f:
            f.read()
        read_t = max(time.time() - start, 0.001)

        os.remove(DISK_TEST_FILE)
        read = round(DISK_TEST_SIZE / 1024 / 1024 / read_t, 2)
        write = round(DISK_TEST_SIZE / 1024 / 1024 / write_t, 2)
        return f"{read} MB/s", f"{write} MB/s"
    except:
        return "错误", "错误"

# ====================== 4. OpenCV 测试 ======================
def test_opencv():
    if not HAVE_NUMPY:
        return "未安装 numpy"
    try:
        import cv2
        img = np.random.randint(0,255,(480,640,3), dtype=np.uint8)
        s = time.time()
        for _ in range(50):
            g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            b = cv2.GaussianBlur(g, (5,5), 0)
            cv2.Canny(b, 50, 150)
        t = max(time.time() - s, 0.001)
        return f"{round(50/t,2)} FPS"
    except:
        return "未安装"

# ====================== 5. GPU 推理（支持集成显卡 OpenCL） ======================
def test_gpu_yolo():
    if not HAVE_NUMPY:
        return "未安装 numpy"
    try:
        import cv2
        # 1. 检测 OpenCL 支持（集成显卡通常提供 OpenCL）
        if cv2.ocl.haveOpenCL():
            cv2.ocl.setUseOpenCL(True)
            # 创建随机图像并转为 UMat（OpenCL 内存对象）
            img = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
            uimg = cv2.UMat(img)
            s = time.time()
            for _ in range(50):
                g = cv2.cvtColor(uimg, cv2.COLOR_BGR2GRAY)
                b = cv2.GaussianBlur(g, (5, 5), 0)
                cv2.Canny(b, 50, 150)
            t = max(time.time() - s, 0.001)
            return f"{round(50/t, 2)} FPS (OpenCL集成GPU)"
        else:
            # 2. 无 OpenCL，检查是否为 Jetson 设备
            try:
                with open("/proc/device-tree/compatible", "r", encoding="utf-8") as f:
                    if "jetson" in f.read().lower():
                        dummy = np.random.rand(300, 300).astype(np.float32)
                        s = time.time()
                        for _ in range(10):
                            _ = dummy * dummy + dummy
                        t = max(time.time() - s, 0.001)
                        return f"{round(10/t, 2)} FPS (Jetson GPU模拟)"
            except:
                pass
            # 3. 纯 CPU 模拟
            dummy = np.random.rand(300, 300).astype(np.float32)
            s = time.time()
            for _ in range(10):
                _ = dummy * dummy + dummy
            t = max(time.time() - s, 0.001)
            return f"{round(10/t, 2)} FPS (CPU模拟)"
    except Exception as e:
        return f"测试失败: {str(e)}"

# ====================== 主程序 ======================
if __name__ == "__main__":
    print("=" * 60)
    print("             三设备全能跑分工具 v3.0 (集成GPU支持)")
    print("=" * 60)

    info = get_device_info()
    print("\n[ 设备概况 ]")
    for k, v in info.items():
        print(f"{k:<12} : {v}")

    print("\n[ 性能测试 ]")
    cpu = test_cpu()
    print(f"✅ CPU 运算完成")

    mem = test_mem()
    print(f"✅ 内存测试完成")

    disk_r, disk_w = test_disk()
    print(f"✅ 磁盘测试完成")

    cv = test_opencv()
    print(f"✅ OpenCV 测试完成")

    yolo = test_gpu_yolo()
    print(f"✅ GPU/推理测试完成")

    print("\n" + "=" * 60)
    print("                📊 最终性能报告")
    print("=" * 60)

    results = {
        "CPU 运算速度": cpu,
        "内存速度": mem,
        "磁盘读取": disk_r,
        "磁盘写入": disk_w,
        "OpenCV 图像处理": cv,
        "GPU/YOLO 推理": yolo,
        "当前设备": info["设备类型"],
        "显卡状态": info["显卡"],
        "OpenCL 支持": info["OpenCL 加速"],
    }

    for k, v in results.items():
        print(f"{k:<16} : {v}")

    print("\n💡 数值越高性能越好，三设备可直接对比")
    print("=" * 60)