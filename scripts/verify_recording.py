"""逐值核对全模态和仅元数据回合，输出可复查的体积与接触统计。

模块: scripts/verify_recording.py
依赖: numpy, data, src.reconstruction, 标准库
读取配置: 记录中的配置
对外接口: verify_pair, main
"""

import argparse
import json
from pathlib import Path
import time
import numpy as np
from config import project_path
from data import EpisodeReader
from src.reconstruction import FrameResolver


def verify_pair(full,metadata):
    """所有保存数值和重建数组必须精确相同，NaN 在相同位置视为一致。"""
    result={'full':str(full),'metadata':str(metadata),'exact':True,'frames':0,'arrays':0,
            'max_contact_count':0,'side_force_nonzero_frames':0}
    started=time.perf_counter()
    with EpisodeReader(full) as recorded,EpisodeReader(metadata) as compact,FrameResolver(compact) as resolver:
        if recorded.length != compact.length:
            raise AssertionError('回合帧数不一致')
        for index in range(recorded.length):
            left,right=recorded.frame(index),compact.frame(index)
            for name in ('state','qacc','qacc_warmstart','bodies','contacts'):
                np.testing.assert_array_equal(left[name],right[name],err_msg=f'{index}/{name}')
            arrays,_,_=resolver.resolve(index)
            for name,value in arrays.items():
                stored=recorded.modality(index,name)
                if stored is None:
                    raise AssertionError(f'全模态记录缺失 {index}/{name}')
                np.testing.assert_array_equal(stored,value,err_msg=f'{index}/{name}')
                result['arrays']+=1
            result['frames']+=1
            result['max_contact_count']=max(result['max_contact_count'],len(left['contacts']))
            result['side_force_nonzero_frames']+=int(any(np.any(value) for name,value in arrays.items() if name.startswith('force/') and name != 'force/table'))
        result.update(full_bytes=recorded.path.stat().st_size,metadata_bytes=compact.path.stat().st_size,
                      asset_bytes=(recorded.path.parent/'assets'/(recorded.bundle_id+'.zip')).stat().st_size)
    result['comparison_and_reconstruction_s']=time.perf_counter()-started
    return result


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('full'); parser.add_argument('metadata'); parser.add_argument('--output',required=True)
    args=parser.parse_args(); result=verify_pair(project_path(args.full),project_path(args.metadata))
    path=project_path(args.output); path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
