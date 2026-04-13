import torch
import gc

def clean_gpu_memory(devices=None):
    """
    尝试释放 PyTorch 占用的 GPU 显存。
    devices: list of GPU ids, 默认清理所有可见 GPU
    """
    if devices is None:
        devices = list(range(torch.cuda.device_count()))

    print(f"清理 GPU: {devices} 的显存...")
    for dev in devices:
        try:
            torch.cuda.set_device(dev)
            # 释放未使用的缓存
            torch.cuda.empty_cache()
            # 强制回收 Python 对象
            gc.collect()
            # 尝试清理 cuda context
            torch.cuda.reset_max_memory_allocated(dev)
            torch.cuda.reset_peak_memory_stats(dev)
            print(f"GPU {dev} 尝试清理完成")
        except Exception as e:
            print(f"GPU {dev} 清理失败: {e}")

if __name__ == "__main__":
    clean_gpu_memory()
