import time
import subprocess
import GPUtil

# 设置目标 GPU（如 id=0）
target_gpu_id = 0

# 检测间隔时间（秒）
check_interval = 120  # 每60秒检查一次

# 等待显存空闲 > 10GB
while True:
    gpus = GPUtil.getGPUs()
    gpu = gpus[target_gpu_id]
    
    free_memory = gpu.memoryFree  # 单位：MB
    print(f"当前 GPU {target_gpu_id} 空闲显存: {free_memory} MB")
    
    if free_memory > 70 * 1024:  # 10GB = 10240 MB
        #subprocess.Popen(["python", "main.py","--sf", "2"])
        subprocess.Popen(["python", "main.py","--sf", "3"])
        #subprocess.Popen(["python", "main.py","--sf", "4"])
        break
    
    time.sleep(check_interval)
