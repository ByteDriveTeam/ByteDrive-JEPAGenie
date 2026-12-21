"""检查批量步进、跨任务调度和回合发布边界。"""

from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from config import load_config
from src.physics import Step
from src.world3d import collector


def test_mjwarp_rigid_batch_preserves_world_state_and_workspace(monkeypatch,tmp_path):
    wp=pytest.importorskip('warp')
    pytest.importorskip('mujoco_warp')
    from src.physics.cuda import CudaPhysics

    monkeypatch.setattr(wp.config,'kernel_cache_dir',str(tmp_path))
    backend=CudaPhysics({'batch_size':2},'cpu')
    try:
        requests=[]
        for lane in range(2):
            model=mujoco.MjModel.from_xml_string(f'''
                <mujoco><worldbody><geom type="plane" size="1 1 .05"/><body pos="{lane} 0 .049">
                    <freejoint/><geom size=".05" mass="1"/><site name="check"/>
                </body></worldbody></mujoco>''')
            bounds=(np.array([0]),np.array([-.5,-.5,0.]),np.array([.5,.5,2.]))
            requests.append(Step(model,mujoco.MjData(model),3,'rigid',lane,bounds,contacts=True))
        results=backend.step(requests)
        assert backend.peak_native_batch==2
        assert [(row.steps,row.reason) for row in results]==[(3,None),(0,'invalid_workspace')]
        assert requests[0].data.time==pytest.approx(.006)
        assert requests[1].data.time==0
        assert requests[1].data.qpos[0]==1
        geom,flex,_,_,force=results[0].contacts
        assert geom.shape==(1,2)
        assert (flex==-1).all() and force[0]>0
    finally:
        backend.clear()


def test_3d_cuda_batch_round_robins_tasks_and_discards_surplus(tmp_path,monkeypatch):
    cfg=load_config(overrides={'world3d':{
        'tasks':['cloth','box'],
        'quotas':{'expert':1,'expert_mixed':0,'expert_random':0,'random':0,'retries':2,'failure_limit':0}}})
    launched=[]
    saved=[]
    discarded=[]

    class Writer:
        closed=False

        def finish(self,status,result):
            saved.append(result['path'])
            self.closed=True

        def discard(self):
            discarded.append(self.path)
            self.closed=True

    def attempt(cfg,task,group,seed,path,capacity,**kwargs):
        launch=(task,path.name)
        launched.append(launch)
        yield launch
        writer=Writer()
        writer.path=path.name
        return writer,dict(status='success',simulated_frames=2,frames=2,path=path.name,
                           group=group,quota_eligible=True)

    def step(requests):
        assert [request[0] for request in requests]==['cloth','box','cloth','box']
        return [None]*len(requests)

    monkeypatch.setattr(collector,'_attempt_frames',attempt)
    monkeypatch.setattr(collector,'create_rgb_worker',lambda settings:None)
    backend=SimpleNamespace(batch_size=4,step=step,clear=lambda:None)
    reports=collector._collect_cuda(cfg,tmp_path,None,backend)
    assert saved==[path for _,path in launched[:2]]
    assert discarded==[path for _,path in reversed(launched[2:])]
    assert all(report['groups']['expert']['attempts']==1 for report in reports.values())
