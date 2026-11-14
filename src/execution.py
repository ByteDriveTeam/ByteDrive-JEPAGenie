"""以有界独立进程执行回合任务，不传递仿真、OpenGL 或文件句柄。

模块: src/execution.py
依赖: 标准库
读取配置: 调用方传入 workers；默认值由统一配置管理
对外接口: episode_map(function, jobs, workers)
说明: 返回输入位置与结果，保持至多 workers 个在途任务；调用方按位置整理清单。
"""

from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
from multiprocessing import get_context


def episode_map(function,jobs,workers):
    """spawn 隔离各回合资源；异常停止提交新任务并回收全部进程。"""
    if type(workers) is not int or workers < 1:
        raise ValueError('episode workers 必须为正整数')
    if workers == 1:
        for index,job in enumerate(jobs):
            yield index,function(job)
        return
    source=iter(enumerate(jobs))
    with ProcessPoolExecutor(max_workers=workers,mp_context=get_context('spawn')) as executor:
        pending={}
        def submit_one():
            item=next(source,None)
            if item is not None:
                index,job=item;pending[executor.submit(function,job)]=index
        for _ in range(workers):
            submit_one()
        try:
            while pending:
                finished,_=wait(pending,return_when=FIRST_COMPLETED)
                for future in finished:
                    if future.exception() is not None:
                        future.result()
                for future in finished:
                    index=pending.pop(future)
                    yield index,future.result()
                    submit_one()
        finally:
            for future in pending:
                future.cancel()
