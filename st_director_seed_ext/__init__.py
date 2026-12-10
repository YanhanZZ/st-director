"""SEED 侧的薄壳（只在 GPU 机器上 import）。

- `env_manager`：把我们的抽取环境包成 `EnvironmentManagerBase` 的子类
- `prepare_data`：把会话 / 轨迹 / skill 转成 SEED 要的 parquet

**这个包不在本地跑**（它 import `agent_system` / `pandas`）。本地能测的部分都在
`st_director/rl/` 里（`verl_adapter`、`seed_export`），这里只做接线。

注意：`env_manager` 用到 `agent_system`，所以这里**不能**在导入时就把它拉进来——
`prepare_data` 在没有 SEED 的机器上也要能用。靠 `__getattr__` 懒加载。
"""

from __future__ import annotations

__all__ = ["StDirectorSEEDEnvManager", "build_st_director_envs"]


def __getattr__(name: str):
    if name in __all__:
        from . import env_manager

        return getattr(env_manager, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
