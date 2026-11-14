"""验证基准残差、稀疏光流、误差界及自包含数值导出。

模块: tests/test_array_archive.py
依赖: pytest, numpy, mujoco, config, data, src, vis
读取配置: storage.numeric_export
对外接口: —
"""

from copy import deepcopy
import hashlib
import json
import struct
from pathlib import Path

import mujoco
import numpy as np
import pytest

from config import load_config,load_export_config
from data import ArrayArchiveReader,ArrayArchiveWriter,EpisodeReader
from data.array_codec import encode_array,decode_array,quantize
from src.physics import advance
from src.recording import collect
from src.reconstruction import FrameResolver
from src.scene import load_scene
from src.sensors import CameraSuite
from src.cli import main
from vis import export_episode


def header(packet):
    length=struct.unpack('<I',packet[4:8])[0]
    return json.loads(packet[12:12+length])


@pytest.mark.parametrize('dtype,shape',[
    ('float64',(2,19)),('float32',(5,7,3)),('int32',(13,17)),('uint8',(3,5,3)),
    ('bool',(3,7)),('float64',(0,21)),('float64',()),
])
def test_lossless_codec_restores_bits_dtype_shape(dtype,shape):
    values=np.asarray(np.random.default_rng(0).normal(size=shape)*10).astype(dtype)
    restored=decode_array(encode_array(values))
    assert restored.dtype == values.dtype and restored.shape == values.shape
    assert restored.tobytes() == values.tobytes()


def test_quantized_baseline_preserves_nan_without_double_rounding():
    step=.0001;base=np.full((96,128),1.300049,np.float32)
    values=base.copy();values[10:20,30:40]=1.250001
    base[0,0]=np.nan;values[0,0]=1.2;values[0,1]=np.nan
    qbase,_=quantize(base,step)
    packet=encode_array(values,step,qbase,'base')
    restored=decode_array(packet,lambda key:qbase)
    np.testing.assert_array_equal(np.isnan(restored),np.isnan(values))
    assert np.nanmax(np.abs(restored-values)) <= step/2+1e-7
    assert len(packet) < values.nbytes/20


def test_sparse_flow_zero_noise_and_explicit_dense_encoding():
    rng=np.random.default_rng(0)
    values=rng.uniform(-1e-7,1e-7,(512,512,2)).astype(np.float32)
    values[40:48,32:64]=[.83,-.31];values[0,0]=np.nan
    packet=encode_array(values,1/64);restored=decode_array(packet)
    assert header(packet)['mode'] in ('coo','runs') and len(packet) < values.nbytes/50
    assert np.nanmax(np.abs(restored-values)) <= 1/128+1e-7
    np.testing.assert_array_equal(restored[1:10],0)
    np.testing.assert_array_equal(np.isnan(restored),np.isnan(values))
    dense=rng.uniform(-400,400,(128,128,2)).astype(np.float32)
    encoded=encode_array(dense,1/64,encoding='dense')
    assert header(encoded)['mode'] == 'dense'
    assert np.max(np.abs(decode_array(encoded)-dense)) <= 1/128+1e-6


def test_extreme_values_fall_back_losslessly_and_corruption_is_detected():
    for values in (np.array([[1e30,-1e30]],np.float32),np.array([[np.inf,-np.inf,np.nan]],np.float32)):
        packet=encode_array(values,1/64)
        assert header(packet)['mode'] == 'lossless'
        assert decode_array(packet).tobytes() == values.tobytes()
    maximum=np.array([np.finfo(np.float32).max],np.float32)
    packet=encode_array(maximum,1e35)
    assert header(packet)['mode'] == 'lossless' and decode_array(packet).tobytes() == maximum.tobytes()
    packet=bytearray(encode_array(np.array([1.,2.])));packet[16]^=1
    with pytest.raises(ValueError,match='校验'):
        decode_array(packet)


def test_archive_deduplicates_baseline_and_preserves_physics_and_masks(tmp_path):
    settings=load_config()['storage']['numeric_export'];path=tmp_path/'arrays.h5'
    base=np.full((96,128),1.3,np.float32)
    depth=base.copy();depth[10:20,10:20]=1.25
    flow=np.zeros((96,128,2),np.float32);flow[10:20,10:20]=[.8,-.3]
    valid=np.ones((96,128),bool);visible=valid.copy();visible[:,80:]=False
    physics={'state':np.arange(15,dtype=np.float64),'qacc':np.array([1e-12,-1e5]),'contacts':np.empty((0,21))}
    arrays={'top/depth':depth,'top/flow':flow,'top/flow_valid':valid,'top/flow_visible':visible,
            'top/seg_instance':np.arange(96*128,dtype=np.int32).reshape(96,128)}
    with ArrayArchiveWriter(path,settings) as writer:
        for index in (0,10):
            writer.write(index,arrays,physics,{'action':'D'},{'top/depth':base})
        writer.write(20,{**arrays,'top/depth':depth+.1},physics,{'action':'A'},{'top/depth':base+.1})
    with ArrayArchiveReader(path) as reader:
        assert reader.indices == [0,10,20] and len(reader.file['baselines']) == 2
        assert reader.metadata(10)['action'] == 'D'
        for key,value in physics.items():
            assert reader.physics(0,key).tobytes() == value.tobytes()
        for key in ('top/flow_valid','top/flow_visible','top/seg_instance'):
            np.testing.assert_array_equal(reader.array(10,key),arrays[key])
        assert np.max(np.abs(reader.array(0,'top/depth')-depth)) <= settings['depth_step_m']/2+1e-7
    with pytest.raises(FileExistsError):
        ArrayArchiveWriter(path,settings)
    partial=tmp_path/'failed.h5'
    with pytest.raises(RuntimeError):
        with ArrayArchiveWriter(partial,settings):
            raise RuntimeError('interrupted')
    assert not partial.exists()
    with pytest.raises(ValueError,match='未完成'):
        ArrayArchiveReader(partial.with_suffix('.partial.h5'))


def test_baseline_cache_tracks_camera_and_preserves_normal_render():
    cfg=load_config(overrides={'cameras':{'overhead':{'width':96,'height':96},
        'tilted':{'width':48,'height':32,'position':[.4,-.5,1.2]}}})
    spec=load_scene(cfg,np.random.default_rng(0));model=spec.compile();data=mujoco.MjData(model);advance(model,data,300)
    with CameraSuite(model,cfg['cameras'],spec.entities) as cameras:
        before=cameras.render(data,{'depth','seg_instance','rgb'});groups=model.geom_group.copy()
        base=cameras.depth_baselines(data,['table','walls'])['overhead/depth']
        tilted=cameras.depth_baselines(data,['table','walls'])['tilted/depth']
        assert tilted.shape == (32,48)
        assert cameras.depth_baselines(data,['table','walls'])['overhead/depth'] is base
        np.testing.assert_array_equal(model.geom_group,groups)
        after=cameras.render(data,{'depth','seg_instance','rgb'})
        for key in before:
            np.testing.assert_array_equal(before[key],after[key])
        mask=before['overhead/seg_instance'] == 4
        assert mask.any() and np.nanmedian(base[mask]-before['overhead/depth'][mask]) > .02
        model.cam_pos[model.camera('overhead').id,2]+=.1;mujoco.mj_fwdPosition(model,data)
        moved=cameras.depth_baselines(data,['table','walls'])['overhead/depth']
        assert moved is not base and np.nanmedian(moved-base) == pytest.approx(.1,abs=1e-5)
        assert cameras.depth_baselines(data,['table','walls'])['tilted/depth'] is tilted
        model.geom_size[model.geom('wall_0').id,2]+=.01;mujoco.mj_fwdPosition(model,data)
        changed=cameras.depth_baselines(data,['table','walls'])['overhead/depth']
        assert changed is not moved and np.nanmax(np.abs(changed-moved)) > .001


def test_default_compact_export_and_cli_npy_compatibility(tmp_path,capsys):
    cfg=load_config(overrides={'simulation':{'duration_s':.1},'controller':{'mode':'random'},
        'storage':{'output':str(tmp_path/'source')},'cameras':{'overhead':{'width':64,'height':64}},
        'modalities':{name:{'enabled':False} for name in ('rgb','depth','flow','seg','cube_force','table_force')}})
    source=collect(cfg,progress=None)[0]['path'];before=hashlib.sha256(Path(source).read_bytes()).hexdigest()
    output=export_episode(source,tmp_path/'compact',indices=[0,-1],video=False)
    manifest=json.loads((output/'manifest.json').read_text(encoding='utf-8'))
    assert manifest['numeric_export']['path'] == 'arrays.h5' and not (output/'00000000').exists()
    with ArrayArchiveReader(output/'arrays.h5') as archive,EpisodeReader(source) as reader,FrameResolver(reader) as resolver:
        assert archive.description['entities'] == reader.description['entities']
        arrays,_,_=resolver.resolve(0)
        for name,value in arrays.items():
            actual=archive.array(0,name)
            if name.endswith('/depth'):
                np.testing.assert_allclose(actual,value,atol=.00005+1e-7,rtol=0,equal_nan=True)
            elif name.endswith('/rgb'):
                assert actual.dtype == np.uint8 and np.abs(actual.astype(int)-value.astype(int)).max() <= 2
            else:
                np.testing.assert_array_equal(actual,value)
        assert np.isnan(archive.array(3,'overhead/flow')).all() and not archive.array(3,'overhead/flow_valid').any()
        for name in ('state','qacc','qacc_warmstart','bodies','contacts'):
            np.testing.assert_array_equal(archive.physics(0,name),reader.frame(0)[name])
    assert hashlib.sha256(Path(source).read_bytes()).hexdigest() == before
    main(['export',source,'--output',str(tmp_path/'legacy'),'--no-video','--frames','0',
          '--modalities','depth','--array-format','npy'])
    assert (tmp_path/'legacy/00000000/overhead_depth.npy').exists() and (tmp_path/'legacy/00000000/overhead_depth.png').exists()
    capsys.readouterr()


def test_saved_numeric_settings_and_legacy_defaults():
    cfg=load_config();cfg['storage']['numeric_export']['depth_step_m']=.00001
    assert load_export_config(cfg)['storage']['numeric_export']['depth_step_m'] == .00001
    old=deepcopy(cfg);del old['storage']['numeric_export'];result=load_export_config(old)
    assert result['storage']['numeric_export'] == load_config()['storage']['numeric_export']
    assert {key:value for key,value in result['storage'].items() if key != 'numeric_export'} == old['storage']
    assert 'numeric_export' not in old['storage']
    del old['storage']['encoding_workers']
    assert load_export_config(old)['storage']['encoding_workers'] == cfg['storage']['encoding_workers']
    assert load_export_config(old,{'storage':{'encoding_workers':2}})['storage']['encoding_workers'] == 2
    assert 'encoding_workers' not in old['storage']
    for override in ({'depth_step_m':0},{'flow_step_px':-1},{'format':'unknown'}):
        with pytest.raises(ValueError):
            load_config(overrides={'storage':{'numeric_export':override}})


def test_archive_relative_paths_use_project_root(tmp_path,monkeypatch):
    import config
    settings=load_config()['storage']['numeric_export']
    monkeypatch.setattr(config,'ROOT',tmp_path)
    other=tmp_path/'other';other.mkdir();monkeypatch.chdir(other)
    with ArrayArchiveWriter('arrays.h5',settings) as writer:
        writer.write(0,{'mask':np.array([True,False])},{},{'time':0})
    assert (tmp_path/'arrays.h5').is_file() and not (other/'arrays.h5').exists()
    with ArrayArchiveReader('arrays.h5') as reader:
        np.testing.assert_array_equal(reader.array(0,'mask'),[True,False])


def test_rgb_uniform_quantization_covers_all_channel_values_without_spatial_filtering():
    ramp=np.arange(256,dtype=np.uint8).reshape(16,16)
    image=np.stack((ramp,np.flip(ramp,axis=0),255-ramp),axis=-1)
    for bits in range(1,9):
        packet=encode_array(image,rgb_bits=bits)
        restored=decode_array(packet)
        levels=(1 << bits)-1
        expected=np.rint(np.rint(image.astype(float)*levels/255)*255/levels).astype(np.uint8)
        np.testing.assert_array_equal(restored,expected)
        assert restored.dtype == np.uint8 and restored.shape == image.shape
        if bits == 6:
            assert np.abs(restored.astype(int)-image.astype(int)).max() == 2
            assert len(np.unique(restored[...,0])) == 64
            assert header(packet)['version'] == 2
        if bits == 8:
            assert header(packet)['version'] == 1 and packet == encode_array(image)
    # 相同颜色无论邻域如何，都映射到相同量化值，不发生空间混色。
    border=np.zeros((1,4,3),np.uint8);border[:,1::2]=[255,17,124]
    np.testing.assert_array_equal(decode_array(encode_array(border,rgb_bits=6))[:,0::2],0)


def test_rgb_archive_freezes_bitwidth_and_reads_old_lossless_version(tmp_path):
    cfg=load_config();settings=cfg['storage']['numeric_export']
    rng=np.random.default_rng(0);image=rng.integers(0,256,(31,33,3),dtype=np.uint8)
    path=tmp_path/'quantized.h5'
    with ArrayArchiveWriter(path,settings) as writer:
        writer.write(0,{'camera/rgb':image},{},{'time':0})
    settings['rgb_bits']=3
    with ArrayArchiveReader(path) as reader:
        assert reader.file.attrs['array_archive_version'] == 3
        assert reader.settings['rgb_bits'] == 6
        expected=np.rint(np.rint(image.astype(float)*63/255)*255/63).astype(np.uint8)
        np.testing.assert_array_equal(reader.array(0,'camera/rgb'),expected)
    old_settings=deepcopy(settings);del old_settings['rgb_bits']
    with ArrayArchiveWriter(tmp_path/'old.h5',old_settings) as writer:
        writer.write(0,{'camera/rgb':image},{},{})
    import h5py
    with h5py.File(tmp_path/'old.h5','r+') as file:
        file.attrs['array_archive_version']=1  # 旧包的无损编码仍可读取。
    with ArrayArchiveReader(tmp_path/'old.h5') as reader:
        assert reader.file.attrs['array_archive_version'] == 1
        np.testing.assert_array_equal(reader.array(0,'camera/rgb'),image)
    legacy=deepcopy(cfg);del legacy['storage']['numeric_export']['rgb_bits']
    assert load_export_config(legacy)['storage']['numeric_export']['rgb_bits'] == 6
    cfg['storage']['numeric_export']['rgb_bits']=8
    assert load_export_config(cfg)['storage']['numeric_export']['rgb_bits'] == 8


@pytest.mark.parametrize('bits',[0,9,6.5,True,'6'])
def test_rgb_bitwidth_rejects_invalid_configuration(bits):
    with pytest.raises(ValueError,match='rgb_bits'):
        load_config(overrides={'storage':{'numeric_export':{'rgb_bits':bits}}})
    with pytest.raises(ValueError,match='rgb_bits'):
        encode_array(np.zeros((1,1,3),np.uint8),rgb_bits=bits)


def test_encoded_copy_rejects_setting_changes_and_corruption_without_publication(tmp_path):
    import h5py
    source=tmp_path/'source.h5';settings=load_config()['storage']['numeric_export']
    physics={name:np.arange(3,dtype=np.float64) for name in ('state','qacc','qacc_warmstart','bodies','contacts')}
    with ArrayArchiveWriter(source,settings) as writer:
        writer.write(4,{'top/rgb':np.full((2,2,3),127,np.uint8)},physics,{})
    changed={**settings,'rgb_bits':8}
    target=tmp_path/'mismatch.h5'
    with ArrayArchiveReader(source) as reader:
        with pytest.raises(ValueError,match='设置不匹配'):
            with ArrayArchiveWriter(target,changed) as writer:
                writer.write_encoded(4,reader,['top/rgb'],{})
    assert not target.exists()
    with h5py.File(source,'r+') as file:
        dataset=file['frames/00000004/arrays/top/rgb']
        packet=dataset[:];packet[-1]^=1;dataset[:]=packet
    target=tmp_path/'corrupt.h5'
    with ArrayArchiveReader(source) as reader:
        with pytest.raises(ValueError,match='校验'):
            with ArrayArchiveWriter(target,settings) as writer:
                writer.write_encoded(4,reader,['top/rgb'],{})
    assert not target.exists()
