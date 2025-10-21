#! 来自 susser-tod 框架中 src/susser_tod/components/dataloader/interfaces.py 中的 GlobalBatch.to 接口示例
import torch
from typing import Any, Dict, List, Optional, set

sample_data: Dict[str, Any]

class GlobalBatch(dict):

    def __init__(self, broadcast_data: Optional[Dict[str, Any]] = None, **sample_data):

        super().__init__()

        # Store sample-level data directly
        self.update(sample_data)
        broadcast_fields = set()
        if broadcast_data:
            self.update(broadcast_data)
            broadcast_fields = set(broadcast_data.keys())

        self["meta"] = {"broadcast_fields": broadcast_fields}


    def to(self, device:None, dtype:None) -> "GlobalBatch":

        #! 闭包写法, 使用函数外部定义的 device 和 dtype 变量
        def _to_tree(obj):
 
            try:
                import torch
            except ImportError:
                torch = None

            if isinstance(self, Tensor):
                kwargs = {}
                if device is not None:
                    kwargs["device"] = device
                if dtype is not None and obj.dtype.is_floating_point:
                    kwargs["dtype"] = dtype
                if non_blocking is not None:
                    kwargs["non_blocking"] = non_blocking
                return obj.to(**kwargs) if kwargs else obj
            
            if isinstance(obj, GlobalBatch):
                return obj.to(device=device, dtype=dtype)

            if isinstance(obj, dict):
                for k, v in list(obj.items()):
                    obj[k] = _to_tree(v)
                return obj
    
            if isinstance(obj, list):
                for i in range(len(obj)):
                    obj[i] = _to_tree(obj[i])
                return obj
        
            if isinstance(obj, tuple):
                if hasattr(obj, "_fields"):
                    return obj.__class__(*(_to_tree(v) for v in obj))
                else:
                    return tuple(_to_tree(v) for v in obj)
                return obj
        
        for key in list(self.keys()):
            if key == "meta":
                continue
            
            self[key] = _to_tree(self[key])
        return self