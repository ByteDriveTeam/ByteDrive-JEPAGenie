"""构建 ALOHA 双臂桌面、论文六项任务及多相机模型。

模块: src/world3d/scene.py
依赖: mujoco, numpy, config, src.scene, 标准库
读取配置: world3d, simulation
对外接口: build_scene, environment_lights, fit_workspace_camera, ARM_NAMES
"""

from colorsys import hsv_to_rgb
from functools import lru_cache
import hashlib
from io import BytesIO
from itertools import product
from xml.etree.ElementTree import Element, SubElement, fromstring, tostring

import numpy as np
from PIL import Image
from config import project_path, world3d_workspace
from src.scene import SceneSpec, SurfaceSpec, camera_frame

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
    SubElement(flex,'contact',selfcollide='auto' if name=='cloth' else 'none',
               friction='0.9 0.005 0.001',condim='3')
    SubElement(flex,'edge',equality='true',damping='0.04')


def cloth_uv(mesh_size):
    """UV 固定在布料的静止网格上，随柔体顶点移动。"""
    nx,ny=mesh_size
    return np.stack(np.meshgrid(np.linspace(0,1,nx),np.linspace(0,1,ny)),axis=-1).reshape(-1,2)


@lru_cache(maxsize=1)
def _cloth_weave():
    axis=2*np.pi*32*np.arange(512)/512
    warp=np.sin(axis)[None,:]
    weft=np.sin(axis)[:,None]
    levels=np.rint(255*(.935+.042*warp*weft+.012*(warp+weft))).astype(np.uint8)
    texture=BytesIO()
    Image.fromarray(np.repeat(levels[:,:,None],3,axis=2)).save(texture,format='PNG')
    return texture.getvalue(),levels.mean()/255


def flex_base_color(model,index):
    """返回不含织纹细节的柔体基色，补回纹理反射率的平均值。"""
    rgba=model.flex_rgba[index].copy()
    material=model.flex_matid[index]
    if material>=0 and model.material(material).name=='world3d_cloth':
        rgba[:3]*=_cloth_weave()[1]
    return rgba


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
    """在八角点全部入镜的条件下选取更紧凑的相机朝向和视场。"""
    position=np.asarray(camera['position'])
    center=np.mean(workspace,axis=0)
    rotation=camera_frame(position,center,camera['up'])
    corners=np.array(list(product(*zip(*workspace))))
    relative=corners-position
    coordinates=relative@rotation
    forward=-coordinates[:,2]
    if np.any(forward<=0):
        raise ValueError('相机无法覆盖工作区：有角点位于相机平面上或后方')
    aspect=np.array([camera['width']/camera['height'],1.0])
    slopes=coordinates[:,:2]/forward[:,None]
    required=np.max(np.abs(slopes)/aspect)
    angles=np.arctan(slopes)
    # 在角度域居中，避免透视使近端角点占用过多边距。
    aim=np.tan((angles.min(axis=0)+angles.max(axis=0))*0.5)
    candidate=position+rotation@np.r_[aim,-1.0]
    centered=relative@camera_frame(position,candidate,camera['up'])
    if np.all(centered[:,2]<0):
        centered_required=np.max(np.abs(centered[:,:2]/centered[:,2,None])/aspect)
        if centered_required<required:
            center,required=candidate,centered_required
    half_angle=np.arctan(required*(1+margin))
    return {**camera,'lookat':center.tolist(),'fovy':float(np.rad2deg(2*half_angle))}


def _add_objects(task,world,rng,settings,cloth=None,*,box_hinge_friction_nm=None):
    limits=settings['tasks'][task]
    span=np.asarray(limits['xy_m'])
    offset=rng.uniform(-span,span)
    yaw=np.deg2rad(rng.uniform(-limits['yaw_deg'],limits['yaw_deg']))
    initial={'translation_xy_m':offset.tolist(),'yaw_rad':float(yaw)}
    c,s=np.cos(yaw),np.sin(yaw)
    rotation=np.array([[c,-s],[s,c]])
    rigid={'euler':vector((0,0,yaw))}
    hue=float(rng.random())
    palette=[]
    for shift in (0,1/3,2/3):
        saturation=rng.uniform(*settings['saturation'])
        brightness=rng.uniform(*settings['value'])
        palette.append((*hsv_to_rgb((hue+shift)%1,saturation,brightness),1))
    primary,secondary,accent=palette
    initial['rgba_palette']=[list(color) for color in palette]
    entities=[]
    data={}
    if task == 'assembly':
        socket=_body(world,'socket',(-0.095+offset[0],offset[1],0.013),**rigid)
        _geom(socket,'socket_base','cylinder',(0.037,0.012),secondary,density='650')
        _ring(socket,0.016,0.012,0.036,secondary,0.030,'socket')
        _geom(socket,'socket_handle','box',(.019,.014,.010),secondary,(-.042,0,.028),density='450')
        _site(socket,'socket_grasp',(-.046,0,.028))
        plug=_body(world,'plug',(0.10+offset[0],offset[1],0.032),**rigid)
        _geom(plug,'plug_handle','box',(0.024,0.023,0.012),primary,(0,0,0.011),density='500')
        _geom(plug,'plug_peg','cylinder',(0.011,0.016),primary,(0,0,-0.015),density='500')
        _site(plug,'plug_grasp',(0,0,0.013))
        entities=['socket','plug']
    elif task == 'marker':
        cup=_body(world,'cup',(-0.13+offset[0],offset[1],0),False,**rigid)
        _geom(cup,'cup_base','cylinder',(0.044,0.005),secondary,(0,0,0.005))
        _ring(cup,0.016,0.013,0.058,secondary,0.034,'cup')
        holder=_body(world,'holder',(0.12+offset[0],0.060+offset[1],0),False,**rigid)
        _geom(holder,'holder_base','cylinder',(0.03,0.005),accent,(0,0,0.005))
        _ring(holder,0.012,0.008,0.036,accent,0.025,'holder')
        marker=_body(world,'marker',(-0.13+offset[0],offset[1],0.072),**rigid)
        _geom(marker,'marker_shaft','cylinder',(0.007,0.060),primary,density='1150',friction='1 0.005 0.001')
        _site(marker,'marker_grasp',(0,0,0.048))
        _site(marker,'marker_handoff',(0,0,-0.004))
        entities=['cup','holder','marker']
    elif task == 'box':
        base=_body(world,'box',(offset[0],0.030+offset[1],0.023),False,**rigid)
        _geom(base,'box_bin','box',(0.10,0.064,0.023),secondary)
        lid=_body(base,'lid',(0,0.064,0.022),False)
        SubElement(lid,'joint',name='lid_hinge',type='hinge',axis='-1 0 0',
                   range='0 3.14159',damping='0.035',armature='0.003')
        if box_hinge_friction_nm is not None:
            lid.find('joint').set('frictionloss',str(box_hinge_friction_nm))
        _geom(lid,'lid_panel','box',(0.102,0.064,0.005),accent,(0,-0.064,0.006),density='220')
        _site(lid,'lid_left',(-0.073,-0.113,0.006))
        _site(lid,'lid_right',(0.073,-0.113,0.006))
        entities=['box','lid']
    elif task == 'pusht':
        part=_body(world,'t_object',(-0.055+offset[0],-0.055+offset[1],0.017),**rigid)
        _geom(part,'t_cross','box',(0.067,0.015,0.016),primary,(0,0.038,0),density='350')
        _geom(part,'t_stem','box',(0.015,0.041,0.016),primary,(0,-0.018,0),density='350')
        goal=np.array([0.055,-0.055])+offset
        data['goal_xy']=goal.tolist()
        delta=settings['pusht_goal_delta_deg']
        data['goal_yaw']=float(yaw+np.deg2rad(rng.uniform(-delta,delta)))
        entities=['t_object']
    elif task == 'cloth':
        nx,ny=cloth['mesh_size']
        width,depth=cloth['size_m']
        half_x,half_y=width/2,depth/2
        rows=np.linspace(-half_y,half_y,ny)
        x,y=np.meshgrid(np.linspace(-half_x,half_x,nx),rows)
        amplitude=float(rng.uniform(*cloth['wrinkle_height_m']))
        phase=float(rng.uniform(0,2*np.pi))
        dz=amplitude*(1+np.sin(np.linspace(0,3.6*np.pi,ny)+phase))
        dz-=dz.min()
        # 按高度差缩短水平投影，使褶皱沿行的弧长保持布料静止边长。
        pitch=rows[1]-rows[0]
        dz*=.95*pitch/max(.95*pitch,np.max(np.abs(np.diff(dz))))
        dr=np.sqrt(pitch*pitch-np.diff(dz)**2)
        compressed=np.r_[0,np.cumsum(dr)]
        compressed-=compressed[-1]/2
        xy=np.stack((x,y),axis=-1).reshape(-1,2)@rotation.T+offset
        points=np.column_stack((xy,np.full(nx*ny,0.003)))
        displacement=np.column_stack((np.repeat(compressed-rows,nx)[:,None]*rotation[:,1],np.repeat(dz,nx)))
        initial['cloth_wrinkle_height_m']=float(dz.max())
        initial['cloth_wrinkle_phase_rad']=phase
        triangles=[]
        for row in range(ny-1):
            for column in range(nx-1):
                index=row*nx+column
                triangles.extend(((index,index+1,index+nx),(index+1,index+nx+1,index+nx)))
        _flex(world,'cloth',points,triangles,accent,2,0.0015)
        edge=np.array([[-half_x,half_y],[half_x,half_y]])
        polygon=np.array([[-half_x,-half_y],[half_x,-half_y],[half_x,0],[-half_x,0]])
        unfolded=np.concatenate((polygon[:2],edge[::-1]))
        data.update(corners=[ny*nx-nx,ny*nx-1],fixed_corners=[0,nx-1],
                    cloth_size_m=[width,depth],
                    original_edge=(edge+offset).tolist(),
                    folded_edge=(edge+offset-[0,depth-.004]).tolist(),
                    fold_polygon=(polygon+offset).tolist(),
                    unfold_polygon=(unfolded+offset).tolist(),
                    cloth_initial_displacement=displacement.tolist(),
                    fold_edge_y=float(-half_y+offset[1]),triangles=triangles,
                    fold_target=(polygon[[0,2]]+offset).tolist())
        entities=[f'cloth_{index}' for index in (0,nx-1,ny*nx-nx,ny*nx-1)]
    else:
        angle=np.linspace(-0.9,4.55,25)
        radius=np.linspace(0.070,0.038,len(angle))
        xy=np.column_stack((radius*np.cos(angle),radius*np.sin(angle)))@rotation.T+offset+[0,-0.045]
        arch=rng.uniform(*settings['rope_arch_m'])
        z=0.007+arch*np.sin(np.linspace(0,np.pi,len(angle)))**2
        points=np.column_stack((xy,z))
        initial['rope_arch_m']=float(arch)
        _flex(world,'rope',points,np.column_stack((np.arange(24),np.arange(1,25))),secondary,1,0.0038)
        eye=_body(world,'eye',(0.11,0.078,0.036),False,euler='1.57079632679 0 0')
        _ring(eye,0.030,0.009,0.014,primary,0,'eye')
        _geom(eye,'eye_stand','box',(0.018,0.006,0.020),primary,(0,-0.027,0))
        data.update(rope_end=24,rope_fixed=0)
        entities=['eye','rope_0','rope_24']
    return entities,data,initial


def build_scene(cfg,task,rng):
    """使用原版机器人 XML 资源，动态组装任务桌和传感器。"""
    settings=cfg['world3d']
    workspace=world3d_workspace(settings,task)
    path=project_path(settings['robot_assets'])
    xml,assets,license_text,actuator_xml,digest=_robot_assets(path)
    root=fromstring(xml)
    root.set('model','aloha_'+task)
    asset=root.find('asset')
    arm_material=asset.find("material[@name='black']")
    if arm_material is not None:
        arm_material.attrib.update(specular='0.23',shininess='0.61')
    compiler=root.find('compiler')
    compiler.attrib.pop('meshdir',None)
    option=root.find('option')
    option.attrib.update(timestep=str(1/cfg['simulation']['physics_hz']),integrator='implicitfast',
                         gravity=vector(cfg['simulation']['gravity']),
                         iterations=str(settings['cloth']['solver_iterations'] if task=='cloth' else cfg['simulation']['solver_iterations']))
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
    surfaces=[]
    for arm in ARM_NAMES:
        tip=body_map[arm+'/gripper_link']
        _site(tip,arm+'/interaction',(0.13,0,-0.003))
        if task in ('pusht','box'):
            _geom(tip,arm+'_push_pad','sphere',(0.013,),(0.37,0.24,0.14,1),(0.143,0,-0.010),
                  mass='0.001',friction='0.33 0.002 0.001')
        for node in tip.iter('geom'):
            if node.get('class')=='visual' and 'finger' in node.get('mesh',''):
                node.attrib.pop('material',None)
                node.set('rgba','0.43 0.21 0.12 1')
            if task in ('assembly','rope','marker','cloth','box') and ('collision' in node.get('class','')):
                # 末端使用下方对置指腹的解析碰撞体，夹爪高模用于成像。
                node.set('contype','0')
                node.set('conaffinity','0')
        for finger,sign in zip(ARM_NAMES,(-1,1)):
            body=body_map[f'{arm}/{finger}_finger_link']
            if task!='pusht':
                for geom in body.findall('geom'):
                    geom.set('contype','0')
                    geom.set('conaffinity','0')
            name=f'{arm}_{finger}_pad'
            _geom(body,name,'box',(.007,.013,.0015),(.32,.16,.10,1),(.017,sign*.077,.020),
                  mass='0',group='2',condim='4',friction='1.6 0.005 0.0005',solref='0.008 1')
            if task=='pusht':
                # 保留推动工具及 ALOHA 原有碰撞。指腹框仅用来定义传感区域。
                body[-1].attrib.update(contype='0',conaffinity='0',rgba='0 0 0 0')
            surfaces.append(SurfaceSpec(name,'finger_contact',name,[0,0,.0015],[0,sign,0],
                                        [-sign,0,0],[0,0,1],[.026,.014],settings['finger_force_resolution']))
    object_names,task_data,initial=_add_objects(task,world,rng,settings['initial_randomization'],settings['cloth'],
                                               box_hinge_friction_nm=settings['box_hinge_friction_nm'])
    if task=='box':
        initial['box_lid_initial_rad']=settings['box_lid_initial_rad']
    names=['task_table','left/base_link','right/base_link',*object_names]
    entities={name:{'id':index,'class_id':index,'class_name':name,
                    'role':'table' if index==1 else ('robot' if index in (2,3) else 'object')}
              for index,name in enumerate(names,1)}
    entities['task_table']['class_name']='table'
    point_cloud={'mode':'geometry','top_only_geoms':['worktop'],**settings.get('point_cloud',{})}
    if point_cloud['mode']=='depth' and not point_cloud['cameras']:
        point_cloud['cameras']=[name for name,camera in cameras.items() if camera['modalities']]
    description={'kind':'world3d','name':task,'workspace':workspace,'cameras':cameras,'grasp_model':'contact',
                 'point_cloud':point_cloud,**task_data}
    files={**assets,'aloha-LICENSE.txt':license_text,'aloha-original.xml':xml,
           'joint_position_actuators.xml':actuator_xml}
    if task=='cloth':
        texture,mean=_cloth_weave()
        files['world3d-cloth-weave.png']=texture
        SubElement(asset,'texture',name='world3d_cloth_weave',type='2d',file='world3d-cloth-weave.png')
        SubElement(asset,'material',name='world3d_cloth',texture='world3d_cloth_weave',specular='0.06',shininess='0.24')
        flex=world.find("flexcomp[@name='cloth']")
        rgba=np.fromstring(flex.get('rgba'),sep=' ')
        rgba[:3]=np.minimum(rgba[:3]/mean,1.0)
        flex.attrib.update(material='world3d_cloth',rgba=vector(rgba),
                           texcoord=vector(cloth_uv(settings['cloth']['mesh_size']).ravel()))
    return SceneSpec(tostring(root,encoding='unicode'),entities,surfaces,description,files,
                     randomization={'robot_assets_sha256':digest,'initial_state':initial})
