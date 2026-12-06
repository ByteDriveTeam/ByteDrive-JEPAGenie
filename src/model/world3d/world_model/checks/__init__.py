"""检查预测器的历史网格和九组双臂条件是否匹配。"""

from config.checks.world3d_world_model import ACTION_CONDITION_DIM, HISTORY_FRAMES


def validate_inputs(history, actions, channels, size):
    expected = (HISTORY_FRAMES, channels, *size)
    if history.ndim != 6 or history.shape[1:] != expected or not history.is_floating_point():
        raise ValueError(f"history 需要浮点 [B,{','.join(map(str, expected))}]")
    if (actions.shape != (history.shape[0], HISTORY_FRAMES + 1, 2, ACTION_CONDITION_DIM)
            or actions.device != history.device or not actions.is_floating_point()):
        raise ValueError(f"actions 需要与 history 同设备的浮点 [B,{HISTORY_FRAMES + 1},2,{ACTION_CONDITION_DIM}]")
