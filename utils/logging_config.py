import logging
import os
import sys


def get_logger(run_name=''):
    pid = os.getpid()
    logging.basicConfig(
        level=logging.INFO,  # 日志级别
        format=f'%(asctime)s - {run_name}[{pid}] - %(levelname)s - %(message)s',  # 格式
        datefmt='%Y-%m-%d %H:%M:%S',  # 时间格式
        handlers=[
            logging.FileHandler('shen2022.log'),  # 输出到文件
            logging.StreamHandler(sys.stdout)  # 输出到控制台
        ]
    )
    return logging
