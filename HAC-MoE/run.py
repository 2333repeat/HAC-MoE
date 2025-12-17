import subprocess

import os

# 定义要执行的命令列表
commands = [
    #["python", "main.py", "--sf", "2"],
    ["python", "main.py", "--sf", "3"],
    ["python", "main.py", "--sf", "4"]
]

# 按顺序执行命令
for cmd in commands:
    print(f"正在执行: {' '.join(cmd)}")
    result = subprocess.run(cmd)  # 不使用 shell=True，更安全
    
    if result.returncode != 0:
        print(f"❌ 命令执行失败: {' '.join(cmd)}")
        # break  # 可选：遇到错误是否停止
    else:
        print(f"✅ 命令成功完成: {' '.join(cmd)}\n")

print("所有任务执行完成。")