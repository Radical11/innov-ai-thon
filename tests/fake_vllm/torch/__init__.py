from types import SimpleNamespace

__version__ = "fake"
cuda = SimpleNamespace(device_count=lambda: 1, get_device_name=lambda i: "fake GPU")
