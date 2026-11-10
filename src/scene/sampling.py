"""按真实二维轮廓采样全桌面任务和初始无重叠布局。

模块: src/scene/sampling.py
依赖: numpy
读取配置: scene.sampling, scene.table_size, scene.target_radius
对外接口: box_vertices, placement_bounds, sample_goal, sample_table_layout, overlaps_task
说明: 仅检查初始轮廓与边界，不保证未来通道畅通或目标可达。
"""

import numpy as np


def box_vertices(boxes, rotation):
    """返回局部矩形经平面旋转后的全部顶点，相对 T 质心。"""
    return np.concatenate([np.asarray(center[:2]) + np.asarray(size[:2])*[[1,1],[1,-1],[-1,1],[-1,-1]]
                           for center,size in boxes]) @ rotation.T


def placement_bounds(boxes, rotation, half_table, margin):
    """给出使 T 所有顶点位于桌内的质心逐轴范围。"""
    vertices = box_vertices(boxes,rotation)
    low = -half_table+margin-vertices.min(axis=0)
    high = half_table-margin-vertices.max(axis=0)
    if np.any(low >= high):
        raise ValueError('工作台没有容纳当前 T 轮廓和边界余量的区域')
    return low,high


def sample_goal(rng, center, rotation, boxes, scene):
    """在全桌面可放 T 且目标标识不越界的区域独立采样目标点。"""
    settings = scene['sampling']
    half = scene['table_size']/2
    low,high = placement_bounds(boxes,rotation,half,settings['boundary_margin'])
    marker_bound = half-settings['boundary_margin']-scene['target_radius']*1.1
    low,high = np.maximum(low,-marker_bound),np.minimum(high,marker_bound)
    if np.any(low >= high):
        raise ValueError('目标标识和 T 没有可用的桌内目标区域')
    for _ in range(settings['attempts']):
        goal = rng.uniform(low,high)
        if np.linalg.norm(goal-center) >= settings['minimum_goal_distance']:
            return goal
    raise ValueError('无法在全桌面范围内生成满足最小距离的目标点')


def _rectangle_overlap(a, a_size, a_rotation, b, b_size, b_rotation, gap):
    """分离轴检验两个二维旋转矩形；gap 为保守的初始间距。"""
    for axis in (*a_rotation.T,*b_rotation.T):
        extent_a = np.abs(a_rotation.T @ axis) @ a_size
        extent_b = np.abs(b_rotation.T @ axis) @ b_size
        if abs((a-b) @ axis) >= extent_a+extent_b+gap:
            return False
    return True


def overlaps_task(position, size, kind, rotation, start, t_rotation, boxes, pusher, pusher_half, gap):
    """检查球体/旋转方块与 T 和推块的二维初始轮廓，含间距。"""
    rectangles = [(start+np.asarray(center[:2]) @ t_rotation.T,np.asarray(half[:2]),t_rotation)
                  for center,half in boxes]
    rectangles.append((np.asarray(pusher),np.full(2,pusher_half),np.eye(2)))
    for center,half,axes in rectangles:
        if kind == 'sphere':
            local = (position-center) @ axes
            distance = np.linalg.norm(np.maximum(np.abs(local)-half,0))
            if distance < size+gap:
                return True
        elif _rectangle_overlap(position,np.full(2,size/2),rotation,center,half,axes,gap):
            return True
    return False


def sample_table_layout(rng, yaw, boxes, scene):
    """均匀覆盖当前朝向 T 的可放质心区域，再采样目标与推块。"""
    settings = scene['sampling']
    rotation = np.array([[np.cos(yaw),-np.sin(yaw)],[np.sin(yaw),np.cos(yaw)]])
    half = scene['table_size']/2
    low,high = placement_bounds(boxes,rotation,half,settings['boundary_margin'])
    start = rng.uniform(low,high)
    goal = sample_goal(rng,start,rotation,boxes,scene)
    pusher_half = scene['object_height']/2
    bound = half-settings['boundary_margin']-pusher_half
    vertices = box_vertices(boxes,rotation)
    near = rng.random() < settings['pusher_near_probability']
    for attempt in range(settings['attempts']):
        if near and attempt < settings['attempts']//2:
            angle = rng.uniform(-np.pi,np.pi)
            direction = np.array([np.cos(angle),np.sin(angle)])
            extent = np.max(vertices @ direction)
            gap = rng.uniform(*settings['pusher_gap'])
            pusher = start+direction*(extent+pusher_half*np.abs(direction).sum()+gap)
        else:
            pusher = rng.uniform(-bound,bound,2)
        if np.any(np.abs(pusher) > bound):
            continue
        # 推块只检查 T，不把自身加入 overlaps_task 的矩形列表。
        if any(_rectangle_overlap(pusher,np.full(2,pusher_half),np.eye(2),
                                  start+np.asarray(c[:2]) @ rotation.T,np.asarray(h[:2]),rotation,
                                  settings['pusher_gap'][0]) for c,h in boxes):
            continue
        return start,goal,pusher,rotation
    raise ValueError('无法生成与 T 无初始重叠且位于桌内的推块')
