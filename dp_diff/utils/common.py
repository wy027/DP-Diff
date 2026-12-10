import importlib
from typing import Any, Mapping


def get_obj_from_str(path: str) -> Any:
    module_name, object_name = path.rsplit(".", 1)
    return getattr(importlib.import_module(module_name), object_name)


def instantiate_from_config(config: Mapping[str, Any]) -> Any:
    if "target" not in config:
        raise KeyError("configuration is missing 'target'")
    return get_obj_from_str(config["target"])(**config.get("params", {}))
