"""构建 ALOHA 双臂桌面、论文六项任务及多相机模型。

模块: src/world3d/scene.py
依赖: mujoco, numpy, config, src.scene, 标准库
读取配置: world3d, simulation
对外接口: build_scene, environment_lights, fit_workspace_camera, ARM_NAMES
"""

from functools import lru_cache
import hashlib
from itertools import product
from xml.etree.ElementTree import Element, SubElement, fromstring, tostring

import numpy as np
from config import project_path, world3d_workspace
from src.scene import SceneSpec, camera_frame

ARM_NAMES=('left','right')


def vector(values):
    """将三维向量或展开的索引写入 MJCF。"""
    return ' '.join(str(value) for value in values)


@lru_cache(maxsize=2)
def _robot_assets(path):
    xml=(path/'aloha.xml').read_bytes()
    model=fromstring(xml)
    assets={mesh.attrib['file']:(path/'assets'/mesh.attrib['file']).read_bytes()
            for mesh in model.findall('asset/mesh')}
    license_text=(path/'LICENSE').read_bytes()
    actuators=(path/'joint_position_actuators.xml').read_bytes()
    digest=hashlib.sha256(xml)
    digest.update(actuators)
    for name,value in sorted(assets.items()):
        digest.update(name.encode())
        digest.update(value)
    return xml,assets,license_text,actuators,digest.hexdigest()


def _geom(parent,name,kind,size,color,pos=(0,0,0),**kwargs):
    return SubElement(parent,'geom',name=name,type=kind,size=vector(size),rgba=vector(color),
                      pos=vector(pos),**kwargs)


def _body(world,name,pos,dynamic=True,**kwargs):
    parent=SubElement(world,'body',name=name,pos=vector(pos),**kwargs)
    if dynamic:
        SubElement(parent,'freejoint',name=name)
    return parent


def _site(parent,name,pos):
    SubElement(parent,'site',name=name,pos=vector(pos),size='0.002',group='5')


def _ring(parent,radius,wall,height,color,z,name):
    # 分段凸碰撞体为孔保留真实的可通行截面。
    for index,angle in enumerate(np.arange(12)*np.pi/6):
        offset=(radius+wall/2)*np.array([np.cos(angle),np.sin(angle)])
        geom=_geom(parent,f'{name}_{index}','box',(wall/2,(radius+wall)*0.28,height/2),color,
                   (*offset,z),euler=vector((0,0,angle)),density='450',friction='0.8 0.005 0.001')
        geom.set('condim','4')


def _flex(world,name,points,elements,color,dimension,radius):
    flex=SubElement(world,'flexcomp',name=name,type='direct',dim=str(dimension),radius=str(radius),
                    mass='0.035',rgba=vector(color),point=vector(points.ravel()),
                    element=vector(np.asarray(elements).ravel()))
    SubElement(flex,'contact',selfcollide='none',friction='0.9 0.005 0.001',condim='3')
    SubElement(flex,'edge',equality='true',damping='0.04')


def environment_lights(settings):
    """对两层全景环境光按八个立体角方向求积。"""
    index=np.arange(8)
    azimuth=index*np.pi/2+np.where(index>=4,np.pi/4,0)
    elevation=np.where(index<4,0.65,-0.45)
    directions=np.column_stack((np.cos(azimuth)*np.cos(elevation),
                                np.sin(azimuth)*np.cos(elevation),np.sin(elevation)))
    intensity=settings['light_intensity']*np.where(index<4,0.19,0.06)
    return directions,intensity,settings['light_fill']


def fit_workspace_camera(camera,workspace,margin):
    """保持安装位置，以任务盒的八角点求包含工作区的透视视角。"""
    center=np.mean(workspace,axis=0)
    rotation=camera_frame(camera['position'],center,camera['up'])
    corners=np.array(list(product(*zip(*workspace))))
    coordinates=(corners-np.asarray(camera['position']))@rotation
    forward=-coordinates[:,2]
    if np.any(forward<=0):
        raise ValueError('相机无法覆盖工作区：有角点位于相机平面上或后方')
    tangent=np.max(np.abs(coordinates[:,:2])/forward[:,None],axis=0)
    half_angle=np.arctan(max(tangent[1],tangent[0]*camera['height']/camera['width'])*(1+margin))
    return {**camera,'lookat':center.tolist(),'fovy':float(np.rad2deg(2*half_angle))}


def _add_objects(task,world,rng):
    offset=rng.uniform(-0.008,0.008,2)
    entities=[]
    data={}
    orange=(0.89,0.34,0.10,1)
    blue=(0.12,0.46,0.77,1)
    green=(0.16,0.58,0.29,1)
    if task == 'assembly':
        socket=_body(world,'socket',(-0.095+offset[0],offset[1],0.013))
        _geom(socket,'socket_base','cylinder',(0.037,0.012),blue,density='650')
        _ring(socket,0.016,0.012,0.036,blue,0.030,'socket')
        _site(socket,'socket_grasp',(-0.040,0,0.039))
        plug=_body(world,'plug',(0.10+offset[0],offset[1],0.032))
        _geom(plug,'plug_handle','box',(0.024,0.023,0.012),orange,(0,0,0.011),density='500')
        _geom(plug,'plug_peg','cylinder',(0.011,0.016),orange,(0,0,-0.015),density='500')
        _site(plug,'plug_grasp',(0,0,0.013))
        entities=['socket','plug']
    elif task == 'marker':
        cup=_body(world,'cup',(-0.13+offset[0],offset[1],0),False)
        _geom(cup,'cup_base','cylinder',(0.044,0.005),blue,(0,0,0.005))
        _ring(cup,0.016,0.013,0.058,blue,0.034,'cup')
        holder=_body(world,'holder',(0.12+offset[0],0.060+offset[1],0),False)
        _geom(holder,'holder_base','cylinder',(0.03,0.005),green,(0,0,0.005))
        _ring(holder,0.012,0.008,0.036,green,0.025,'holder')
        marker=_body(world,'marker',(-0.13+offset[0],offset[1],0.072))
        _geom(marker,'marker_shaft','cylinder',(0.007,0.060),orange,density='1150',friction='1 0.005 0.001')
        _site(marker,'marker_grasp',(0,0,0.048))
        _site(marker,'marker_handoff',(0,0,-0.004))
        entities=['cup','holder','marker']
    elif task == 'box':
        base=_body(world,'box',(offset[0],0.030+offset[1],0.023),False)
        _geom(base,'box_bin','box',(0.10,0.064,0.023),blue)
        lid=_body(base,'lid',(0,0.064,0.022),False)
        SubElement(lid,'joint',name='lid_hinge',type='hinge',axis='-1 0 0',
                   range='0 3.14159',damping='0.035',armature='0.003')
        _geom(lid,'lid_panel','box',(0.102,0.064,0.005),green,(0,-0.064,0.006),density='220')
        _site(lid,'lid_left',(-0.073,-0.113,0.010))
        _site(lid,'lid_right',(0.073,-0.113,0.010))
        entities=['box','lid']
    elif task == 'pusht':
        part=_body(world,'t_object',(-0.055+offset[0],-0.055+offset[1],0.017))
        _geom(part,'t_cross','box',(0.067,0.015,0.016),orange,(0,0.038,0),density='350')
        _geom(part,'t_stem','box',(0.015,0.041,0.016),orange,(0,-0.018,0),density='350')
        goal=np.array([0.055,-0.055])+offset
        data['goal_xy']=goal.tolist()
        data['goal_yaw']=float(rng.uniform(-0.14,0.14))
        entities=['t_object']
    elif task == 'cloth':
        nx,ny=9,7
        x,y=np.meshgrid(np.linspace(-0.103,0.103,nx),np.linspace(-0.074,0.074,ny))
        points=np.stack((x+offset[0],y+offset[1],0.006+0.007*np.cos(x*20)*np.cos(y*22)),axis=-1).reshape(-1,3)
        triangles=[]
        for row in range(ny-1):
            for column in range(nx-1):
                index=row*nx+column
                triangles.extend(((index,index+1,index+nx),(index+1,index+nx+1,index+nx)))
        _flex(world,'cloth',points,triangles,green,2,0.002)
        data.update(corners=[ny*nx-nx,ny*nx-1],fixed_corners=[0,nx-1],
                    original_edge=points[[ny*nx-nx,ny*nx-1],:2].tolist(),
                    fold_edge_y=float(-0.074+offset[1]),triangles=triangles,
                    fold_target=[[-0.103+offset[0],-0.074+offset[1]],
                                 [0.103+offset[0],offset[1]]])
        entities=['cloth_0','cloth_8','cloth_54','cloth_62']
    else:
        angle=np.linspace(-0.9,4.55,25)
        radius=np.linspace(0.070,0.038,len(angle))
        points=np.column_stack((radius*np.cos(angle)+offset[0],radius*np.sin(angle)+offset[1]-0.045,
                                0.007+0.002*np.cos(angle)))
        _flex(world,'rope',points,np.column_stack((np.arange(24),np.arange(1,25))),blue,1,0.0038)
        eye=_body(world,'eye',(0.11,0.078,0.036),False,euler='1.57079632679 0 0')
        _ring(eye,0.030,0.009,0.014,orange,0,'eye')
        _geom(eye,'eye_stand','box',(0.018,0.006,0.020),orange,(0,-0.027,0))
        data.update(rope_end=24,rope_fixed=0)
        entities=['eye','rope_0','rope_24']
    return entities,data


def build_scene(cfg,task,rng):
    """使用原版机器人 XML 资源，动态组装任务桌和传感器。"""
    settings=cfg['world3d']
    workspace=world3d_workspace(settings,task)
    path=project_path(settings['robot_assets'])
    xml,assets,license_text,actuator_xml,digest=_robot_assets(path)
    root=fromstring(xml)
    root.set('model','aloha_'+task)
    compiler=root.find('compiler')
    compiler.attrib.pop('meshdir',None)
    option=root.find('option')
    option.attrib.update(timestep=str(1/cfg['simulation']['physics_hz']),integrator='implicitfast',
                         gravity=vector(cfg['simulation']['gravity']),iterations=str(cfg['simulation']['solver_iterations']))
    world=root.find('worldbody')
    for camera in list(world.iter('camera')):
        for parent in world.iter():
            if camera in list(parent):
                parent.remove(camera)
                break
    for include in root.findall('include'):
        root.remove(include)
    for keyframe in root.findall('keyframe'):
        root.remove(keyframe)
    actuators=root.find('actuator')
    if actuators is not None:
        root.remove(actuators)
    actuators=fromstring(actuator_xml).find('actuator')
    gains=settings['servo']['position_gains']
    for actuator in actuators:
        joint=actuator.get('name').split('/')[-1]
        if joint!='gripper':
            index=('waist','shoulder','elbow','forearm_roll','wrist_angle','wrist_rotate').index(joint)
            actuator.set('kp',str(gains[index]))
    root.append(actuators)
    table=_body(world,'task_table',(0,0,-0.031),False)
    _geom(table,'worktop','box',(0.52,0.44,0.031),(0.48,0.49,0.52,1),friction='0.54 0.005 0.001')
    for axis,x,y,side in ((0,.52,0,1),(0,-.52,0,-1),(1,0,.44,1),(1,0,-.44,-1)):
        size=(.012,.44,.04) if axis==0 else (.52,.012,.04)
        _geom(world,f'perimeter_{axis}_{side}','box',size,(0,0,0,0),(x,y,.038),group='5')
    body_map={node.get('name'):node for node in world.iter('body')}
    visual=root.find('visual')
    if visual is None:
        visual=SubElement(root,'visual')
    headlight=visual.find('headlight')
    if headlight is None:
        headlight=SubElement(visual,'headlight')
    headlight.set('active','0')
    global_visual=visual.find('global')
    if global_visual is None:
        global_visual=SubElement(visual,'global')
    global_visual.set('offwidth',str(max((c['width'] for c in settings['cameras'].values()),default=1)))
    global_visual.set('offheight',str(max((c['height'] for c in settings['cameras'].values()),default=1)))
    directions,intensities,fill=environment_lights(settings)
    for index,(direction,intensity) in enumerate(zip(directions,intensities)):
        SubElement(world,'light',name=f'environment_{index}',type='directional',
                   dir=vector(-np.asarray(direction)),diffuse=vector([intensity]*3),
                   ambient=vector([fill/8]*3),specular='0.015 0.015 0.015',
                   castshadow='true' if index==1 else 'false')
    cameras={}
    for name,camera in settings['cameras'].items():
        if camera['mount']=='world' and camera.get('fit_workspace',False):
            camera=fit_workspace_camera(camera,workspace,settings['camera_workspace_margin'])
        cameras[name]=camera
        parent=world if camera['mount']=='world' else body_map[camera['mount']+'/gripper_link']
        rotation=camera_frame(camera['position'],camera['lookat'],camera['up'])
        SubElement(parent,'camera',name=name,pos=vector(camera['position']),
                   xyaxes=vector(rotation[:,:2].T.ravel()),fovy=str(camera['fovy']))
    for arm in ARM_NAMES:
        tip=body_map[arm+'/gripper_link']
        _site(tip,arm+'/interaction',(0.13,0,-0.003))
        if task=='pusht':
            _geom(tip,arm+'_push_pad','sphere',(0.013,),(0.37,0.24,0.14,1),(0.143,0,-0.010),
                  mass='0.001',friction='0.33 0.002 0.001')
        for node in tip.iter('geom'):
            if node.get('class')=='visual' and 'finger' in node.get('mesh',''):
                node.attrib.pop('material',None)
                node.set('rgba','0.43 0.21 0.12 1')
            if task in ('assembly','rope','marker') and ('collision' in node.get('class','')):
                # 抓持辅助替代夹爪网格的凸包接触，保留任务物体之间的真实碰撞。
                node.set('contype','0')
                node.set('conaffinity','0')
    object_names,task_data=_add_objects(task,world,rng)
    if task in ('cloth','rope'):
        equality=root.find('equality')
        nodes=task_data['corners'] if task=='cloth' else (task_data['rope_end'],task_data['rope_fixed'])
        for arm,index in zip(ARM_NAMES,nodes):
            SubElement(equality,'connect',name='grasp_'+arm,body1=arm+'/gripper_link',
                       body2=task+'_'+str(index),anchor='0.13 0 -.003',active='false',
                       solref='0.028 1',solimp='0.8 0.96 0.003')
    names=['task_table','left/base_link','right/base_link',*object_names]
    entities={name:{'id':index,'class_id':index,'class_name':name,
                    'role':'table' if index==1 else ('robot' if index in (2,3) else 'object')}
              for index,name in enumerate(names,1)}
    entities['task_table']['class_name']='table'
    point_cloud={'mode':'geometry','top_only_geoms':['worktop'],**settings.get('point_cloud',{})}
    if point_cloud['mode']=='depth' and not point_cloud['cameras']:
        point_cloud['cameras']=[name for name,camera in cameras.items() if camera['modalities']]
    description={'kind':'world3d','name':task,'workspace':workspace,'cameras':cameras,
                 'point_cloud':point_cloud,**task_data}
    files={**assets,'aloha-LICENSE.txt':license_text,'aloha-original.xml':xml,
           'joint_position_actuators.xml':actuator_xml}
    return SceneSpec(tostring(root,encoding='unicode'),entities,[],description,files,
                     randomization={'robot_assets_sha256':digest})
