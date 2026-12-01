"""管理外部 RGB 进程的同步协议、超时、图像读回及资源回收。

模块: src/world3d/rgb_worker.py
依赖: numpy, Pillow, 标准库
读取配置: timeout_s（由后端传入）
对外接口: ExternalRGBWorker
"""

from collections import deque
import gzip
import json
from pathlib import Path
from queue import Empty, Queue
import subprocess
from tempfile import TemporaryDirectory
from threading import Thread
import numpy as np
from PIL import Image


class ExternalRGBWorker:
    """持有一个同步请求的后台进程，和每次请求复用的临时目录。"""
    engine='Blender'
    prefix='3DWS_BLENDER '

    def __init__(self,timeout_s):
        self.timeout_s=timeout_s
        self.gpu_info=None
        self.process=None
        self.temp=None
        self.active_scene=None
        self.version=None
        self._reader=None
        self._replies=Queue()
        self._log=deque(maxlen=16)

    def __enter__(self):
        return self

    def __exit__(self,*args):
        self.close()

    def _start(self):
        self._replies=Queue()
        self._log.clear()
        self.version=None
        self.temp=TemporaryDirectory(prefix='jepagenie-'+self.engine.lower()+'-')
        self.path=Path(self.temp.name)
        self.gpu_info=None
        try:
            args=self._command()
            self.process=subprocess.Popen(args,
                cwd=self.path,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                encoding='utf-8',errors='replace',creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            self._reader=Thread(target=self._read_output,args=(self.process.stdout,),daemon=True)
            self._reader.start()
            reply=self._reply()
            self.version=reply['version']
            self.gpu_info=reply.get('gpu')
        except BaseException:
            self.close()
            raise

    def _read_output(self,stream):
        try:
            for line in stream:
                if line.startswith(self.prefix):
                    self._replies.put(json.loads(line[len(self.prefix):]))
                else:
                    self._log.append(line.rstrip())
        finally:
            self._replies.put(None)

    def _reply(self):
        try:
            reply=self._replies.get(timeout=self.timeout_s)
        except Empty:
            raise TimeoutError(f'{self.engine} 后台渲染超时（{self.timeout_s} 秒）') from None
        if reply is None:
            raise RuntimeError(f'{self.engine} 后台进程退出\n'+'\n'.join(self._log))
        if 'error' in reply:
            raise RuntimeError(f'{self.engine} 后台渲染失败\n'+reply['error'])
        return reply

    def _request(self,kind,data):
        self._send_request(kind,data)
        return self._reply()

    def _send_request(self,kind,data):
        payload=json.dumps(data,separators=(',',':'),allow_nan=False).encode('utf-8')
        self._write_request(payload)
        try:
            self.process.stdin.write(kind+'\n')
            self.process.stdin.flush()
        except OSError:
            raise RuntimeError(f'{self.engine} 后台进程停止响应\n'+'\n'.join(self._log)) from None

    def render(self,scene,definition,frame,*,during_render=None):
        """同一进程只处理一个请求，可在等帧期间执行调用方的同帧工作。"""
        if self.process is None:
            self._start()
        try:
            if self.active_scene is not scene:
                self._request('scene',self._prepare_definition(definition()))
                self.active_scene=scene
            self._send_request('frame',self._prepare_frame(frame))
            if during_render is not None:
                during_render()
            reply=self._reply()
            if 'gpu' in reply:
                self.gpu_info=reply['gpu']
                actual=self.gpu_info['backend']
                if self.gpu_backend!='auto' and actual!=self.gpu_backend:
                    raise RuntimeError(f'{self.engine} 请求的 GPU 后端是 {self.gpu_backend}，实际为 {actual}')
            return self._read_images(frame)
        except BaseException:
            self.close()
            raise

    def _command(self):
        raise NotImplementedError

    def _prepare_definition(self,definition):
        return definition

    def _prepare_frame(self,frame):
        return frame

    def _write_request(self,payload):
        with gzip.open(self.path/'request.json.gz','wb',compresslevel=1) as stream:
            stream.write(payload)

    def _read_images(self,frame):
        images=[]
        for index,camera in enumerate(frame['cameras']):
            path=self.path/f'{index}.png'
            with Image.open(path) as image:
                if image.size!=(camera['width'],camera['height']):
                    raise RuntimeError(f'{self.engine} 返回意外图像尺寸: {image.size}')
                images.append(np.array(image.convert('RGB')))
            path.unlink()
        return images

    @property
    def attributes(self):
        if self.gpu_info is None:
            return {}
        name=self.engine.lower()
        return {name+'_version':self.version,name+'_gpu_backend':self.gpu_info['backend'],
                name+'_gpu_device':self.gpu_info['device']}

    def close(self):
        process=self.process
        if process is not None:
            try:
                try:
                    process.stdin.close()
                except OSError:
                    pass
                try:
                    process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            finally:
                if self._reader is not None:
                    self._reader.join()
                process.stdout.close()
                self.process=None
        self.active_scene=None
        if self.temp is not None:
            self.temp.cleanup()
            self.temp=None
