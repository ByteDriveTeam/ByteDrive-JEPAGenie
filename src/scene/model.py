"""构建带接触对随机化的工作台，并定义可序列化的场景和传感面。

模块: src/scene/model.py
依赖: numpy, mujoco, src.scene.clutter, src.scene.sampling, 标准库
读取配置: scene, simulation, cameras, randomization, modalities
对外接口: SceneSpec, SurfaceSpec, load_scene, build_push_t, camera_frame
"""

from dataclasses import dataclass, field, asdict
import colorsys
import importlib
import math
from xml.etree.ElementTree import Element, SubElement, tostring
import numpy as np
import mujoco
from .clutter import add_clutter
from .sampling import sample_table_layout


def vector(values):
    """将数值序列写为可读且保留双精度的 MJCF 属性。"""
    return ' '.join(format(float(x), '.17g') for x in values)


def camera_frame(position, lookat, up):
    """返回相机本地到世界的旋转矩阵；相机沿本地 -Z 看向目标。"""
    z = np.asarray(position, float) - np.asarray(lookat, float)
    if np.linalg.norm(z) < 1e-12:
        raise ValueError('相机 position 与 lookat 不能相同')
    z /= np.linalg.norm(z)
    x = np.cross(np.asarray(up, float), z)
    if np.linalg.norm(x) < 1e-12:
        raise ValueError('相机 up 不能与视线平行')
    x /= np.linalg.norm(x)
    return np.column_stack((x, np.cross(z, x), z))


@dataclass
class SurfaceSpec:
    """矩形传感面：geom 局部坐标中的中心、U/V 轴、外法线和实际尺寸。"""
    name: str
    modality: str
    geom: str
    center: list
    u: list
    v: list
    normal: list
    size: list
    resolution: list
    sampler: str = 'box'


@dataclass
class SceneSpec:
    """外部场景工厂返回的完整定义；实体键为 body 名称。"""
    xml: str
    entities: dict
    surfaces: list[SurfaceSpec]
    task: dict
    assets: dict[str, bytes] = field(default_factory=dict)
    randomization: dict = field(default_factory=dict)
    sampler_plugin: str | None = None

    def compile(self):
        """从内存资产编译模型，显式指定不依赖 CWD 的资源。"""
        return mujoco.MjModel.from_xml_string(self.xml, assets=self.assets)

    def description(self):
        """返回不含二进制资源的 JSON 兼容描述。"""
        return {'entities': self.entities, 'surfaces': [asdict(s) for s in self.surfaces],
                'task': self.task, 'randomization': self.randomization,
                'sampler_plugin': self.sampler_plugin}


def load_factory(reference):
    """解析显式 module:factory；插件模块应可由项目解释器导入。"""
    module, separator, attribute = reference.partition(':')
    if not separator:
        raise ValueError(f'插件必须为 module:factory: {reference}')
    return getattr(importlib.import_module(module), attribute)


def load_scene(cfg, rng):
    """加载内置场景或外部工厂，并检查稳定实体和传感面定义。"""
    spec = build_push_t(cfg, rng) if cfg['scene']['provider'] == 'builtin' else load_factory(cfg['scene']['provider'])(cfg, rng)
    if not isinstance(spec, SceneSpec):
        raise TypeError('场景插件必须返回 SceneSpec')
    ids = [entity['id'] for entity in spec.entities.values()]
    if len(set(ids)) != len(ids) or any(not isinstance(i, int) or i <= 0 for i in ids):
        raise ValueError('实体 ID 必须为唯一正整数，0 留给背景')
    return spec


def build_push_t(cfg, rng):
    """生成每回合固定的随机摩擦、颜色、初始姿态和目标。"""
    sc, sim, rnd = cfg['scene'], cfg['simulation'], cfg['randomization']
    colors, friction = {}, {}
    for group, hsv in rnd['colors_hsv'].items():
        sample = [float(rng.uniform(*hsv[ch])) if rnd['colors_enabled'] else float(np.mean(hsv[ch])) for ch in ('h', 's', 'v')]
        colors[group] = list(colorsys.hsv_to_rgb(*sample)) + [1.0]
    for name, bounds in rnd['friction_ranges'].items():
        friction[name] = float(rng.uniform(*bounds)) if rnd['friction_enabled'] else float(np.mean(bounds))

    size, bar, height = sc['t_size'], sc['t_bar_width'], sc['object_height']
    half = sc['table_size'] / 2
    # 根坐标位于两个无重叠箱体组成的均匀 T 的质心。
    stem_length = size - bar
    bar_mass = sc['t_mass'] * size / (size + stem_length)
    stem_mass = sc['t_mass'] - bar_mass
    bar_y, stem_y = (size - bar)/2, -bar/2
    com_y = (bar_mass * bar_y + stem_mass * stem_y) / sc['t_mass']
    boxes = [([0, bar_y-com_y, 0], [size/2, bar/2, height/2]),
             ([0, stem_y-com_y, 0], [bar/2, stem_length/2, height/2])]
    yaw = float(rng.uniform(-math.pi, math.pi))
    if sc.get('sampling',{}).get('mode') == 'table':
        start,goal,pusher,rot = sample_table_layout(rng,yaw,boxes,sc)
    else:
        # 历史配置和显式 legacy 模式保持原来的随机顺序与中心短路径分布。
        angle = float(rng.uniform(-math.pi, math.pi))
        direction = np.array([math.cos(angle), math.sin(angle)])
        start = rng.uniform(-sc['initial_jitter'], sc['initial_jitter'], 2)
        goal = start + direction * rng.uniform(*sc['initial_distance'])
        rot = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
        local_back = rot.T @ (-direction)
        extent = max(float(np.dot(np.array(pos[:2]), local_back) + np.dot(np.array(sz[:2]), np.abs(local_back))) for pos, sz in boxes)
        pusher = start - direction * (extent + height/2 + cfg['controller']['approach_gap'])

    root = Element('mujoco', model='push_t')
    SubElement(root, 'compiler', angle='radian', autolimits='true')
    option = SubElement(root, 'option', timestep=str(1/sim['physics_hz']), gravity=vector(sim['gravity']),
                        integrator=sim['integrator'], solver='Newton', cone='elliptic',
                        iterations=str(sim['solver_iterations']), tolerance=str(sim['solver_tolerance']))
    SubElement(option, 'flag', sleep='disable')
    visual = SubElement(root, 'visual')
    SubElement(visual, 'global', offwidth=str(max(c['width'] for c in cfg['cameras'].values())),
               offheight=str(max(c['height'] for c in cfg['cameras'].values())))
    # MuJoCo 裁剪距离 = 配置的相对值 * stat.extent；固定 extent 以获得米制裁剪面。
    SubElement(root, 'statistic', extent='1', center='0 0 0')
    first_camera = next(iter(cfg['cameras'].values()))
    SubElement(visual, 'map', znear=str(first_camera['near']), zfar=str(first_camera['far']))
    default = SubElement(root, 'default')
    SubElement(default, 'geom', solref=vector(sc['contact_solref']), solimp=vector(sc['contact_solimp']),
               friction=vector([1, sc['torsional_friction'], sc['rolling_friction']]), condim='3')
    world = SubElement(root, 'worldbody')
    SubElement(world, 'light', name='key', pos='-0.4 -0.3 1.5', dir='0.2 0.2 -1', diffuse='0.8 0.8 0.8')
    SubElement(world, 'light', name='fill', pos='0.6 0.3 1.0', diffuse='0.4 0.4 0.4', castshadow='false')
    for name, camera in cfg['cameras'].items():
        frame = camera_frame(camera['position'], camera['lookat'], camera['up'])
        SubElement(world, 'camera', name=name, pos=vector(camera['position']),
                   xyaxes=vector(np.concatenate((frame[:,0], frame[:,1]))), fovy=str(camera['fovy']))

    table = SubElement(world, 'body', name='table')
    SubElement(table, 'geom', name='table_top', type='box', size=vector([half, half, sc['table_thickness']/2]),
               pos=vector([0, 0, -sc['table_thickness']/2]), rgba=vector(colors['table']))
    wall_names = []
    walls = SubElement(world, 'body', name='walls')
    for index, axis in enumerate([(1,0),(-1,0),(0,1),(0,-1)]):
        name = f'wall_{index}'; wall_names.append(name)
        x,y = axis
        SubElement(walls, 'geom', name=name, type='box', pos=vector([x*(half+sc['wall_thickness']/2),y*(half+sc['wall_thickness']/2),sc['wall_height']/2]),
                   size=vector([sc['wall_thickness']/2 if x else half, half if x else sc['wall_thickness']/2,sc['wall_height']/2]), rgba=vector(colors['walls']))
    target = SubElement(world, 'body', name='target', pos=vector([*goal, 0.0005]))
    # 环形标识用小球组成；均禁碰撞，仍参与实例分割。
    for i in range(32):
        theta = 2*math.pi*i/32
        SubElement(target, 'geom', name=f'target_{i}', type='sphere', size=str(sc['target_radius']*0.1),
                   pos=vector([sc['target_radius']*math.cos(theta),sc['target_radius']*math.sin(theta),0]),
                   rgba=vector(colors['target']), contype='0', conaffinity='0', group='1')
    t = SubElement(world, 'body', name='t', pos=vector([*start, height/2+sc['initial_clearance']]), euler=vector([0,0,yaw]))
    for axis, axis_name in [([1,0,0],'x'),([0,1,0],'y'),([0,0,1],'z')]:
        SubElement(t, 'joint', name=f't_{axis_name}', type='slide', axis=vector(axis))
    SubElement(t, 'joint', name='t_yaw', type='hinge', axis='0 0 1')
    for i, ((pos, sz), mass) in enumerate(zip(boxes, (bar_mass,stem_mass))):
        SubElement(t, 'geom', name=f't_{i}', type='box', pos=vector(pos), size=vector(sz), mass=str(mass), rgba=vector(colors['t']))
    cube = SubElement(world, 'body', name='pusher', pos=vector([*pusher, height/2+sc['initial_clearance']]))
    for axis, axis_name in [([1,0,0],'x'),([0,1,0],'y'),([0,0,1],'z')]:
        SubElement(cube, 'joint', name=f'pusher_{axis_name}', type='slide', axis=vector(axis))
    SubElement(cube, 'geom', name='pusher_geom', type='box', size=vector([height/2]*3), mass=str(sc['pusher_mass']), rgba=vector(colors['pusher']))
    actuators = SubElement(root, 'actuator')
    for axis in ('x','y'):
        SubElement(actuators, 'velocity', name=f'move_{axis}', joint=f'pusher_{axis}', kv=str(sc['actuator_gain']),
                   ctrlrange=vector([-sc['pusher_speed'],sc['pusher_speed']]), forcerange=vector([-sc['actuator_force_limit'],sc['actuator_force_limit']]))
    clutter_entities, clutter_objects = add_clutter(world, cfg, rng, start, goal, pusher, boxes, rot)
    contacts = SubElement(root, 'contact')
    pairs = [('table_top',f't_{i}','table_t') for i in range(2)]
    pairs += [('table_top','pusher_geom','table_pusher')]
    pairs += [('pusher_geom',f't_{i}','pusher_t') for i in range(2)]
    pairs += [(wall,obj,'wall_object') for wall in wall_names for obj in ('t_0','t_1','pusher_geom')]
    for g1,g2,group in pairs:
        mu = friction[group]
        SubElement(contacts, 'pair', geom1=g1, geom2=g2, condim='3',
                   friction=vector([mu,mu,sc['torsional_friction'],sc['rolling_friction'],sc['rolling_friction']]))
    for obj in clutter_objects:
        mu = obj['friction']
        for other in ('table_top', 't_0', 't_1', 'pusher_geom', *wall_names):
            SubElement(contacts, 'pair', geom1=obj['geom'], geom2=other, condim='3',
                       friction=vector([mu,mu,sc['torsional_friction'],sc['rolling_friction'],sc['rolling_friction']]))

    surfaces = [SurfaceSpec('table','table_force','table_top',[0,0,sc['table_thickness']/2],
                            [1,0,0],[0,1,0],[0,0,1],[sc['table_size']]*2,cfg['modalities']['table_force']['resolution'])]
    for name, normal, u in [('xp',[1,0,0],[0,1,0]),('xn',[-1,0,0],[0,-1,0]),
                            ('yp',[0,1,0],[-1,0,0]),('yn',[0,-1,0],[1,0,0])]:
        surfaces.append(SurfaceSpec(name,'cube_force','pusher_geom',(np.array(normal)*height/2).tolist(),
                                    u,[0,0,1],normal,[height,height],cfg['modalities']['cube_force']['resolution']))
    task = {'kind':'push_t','t_body':'t','pusher_body':'pusher','goal':goal.tolist(),
            't_boxes':[{'center':p,'half_size':s} for p,s in boxes], 'table_half':half,
            'pusher_half':height/2,'speed':sc['pusher_speed'],
            'clutter':[{'body':obj['name'],'radius':obj['bounding_radius']} for obj in clutter_objects]}
    return SceneSpec(tostring(root, encoding='unicode'),
                     {'table':{'id':1,'class_id':1,'class_name':'table'},'walls':{'id':2,'class_id':2,'class_name':'walls'},
                      'target':{'id':3,'class_id':3,'class_name':'target'},'t':{'id':4,'class_id':4,'class_name':'t'},
                      'pusher':{'id':5,'class_id':5,'class_name':'pusher'},**clutter_entities},
                     surfaces,task,randomization={'friction':friction,'rgba':colors,'t_yaw':yaw,
                                                  'start':start.tolist(),'pusher_start':pusher.tolist(),'goal':goal.tolist(),
                                                  'clutter':clutter_objects})
