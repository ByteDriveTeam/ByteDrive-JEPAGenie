"""将完整内存 HDF5 镜像一次写为磁盘文件。

模块: data/hdf5_io.py
依赖: pathlib, h5py 调用方
读取配置: —
对外接口: save_memory_hdf5
说明: 调用方负责先完成数据/属性构建以及随后关闭、发布；拒绝覆盖。
"""

from pathlib import Path


def save_memory_hdf5(file,path):
    """刷新内存结构，提取可独立读取的完整镜像，单次 write 写入新文件。"""
    file.flush()
    image=file.id.get_file_image()
    with Path(path).open('xb') as target:
        target.write(image)
