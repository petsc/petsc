import ctypes
import unittest


class DLDevice(ctypes.Structure):
    _fields_ = [('device_type', ctypes.c_int), ('device_id', ctypes.c_int)]


class DLDataType(ctypes.Structure):
    _fields_ = [
        ('code', ctypes.c_uint8),
        ('bits', ctypes.c_uint8),
        ('lanes', ctypes.c_uint16),
    ]


class DLTensor(ctypes.Structure):
    _fields_ = [
        ('data', ctypes.c_void_p),
        ('device', DLDevice),
        ('ndim', ctypes.c_int),
        ('dtype', DLDataType),
        ('shape', ctypes.POINTER(ctypes.c_int64)),
        ('strides', ctypes.POINTER(ctypes.c_int64)),
        ('byte_offset', ctypes.c_uint64),
    ]


class DLManagedTensor(ctypes.Structure):
    _fields_ = [
        ('dl_tensor', DLTensor),
        ('manager_ctx', ctypes.c_void_p),
        ('deleter', ctypes.c_void_p),
    ]


class DLPackVersion(ctypes.Structure):
    _fields_ = [('major', ctypes.c_uint32), ('minor', ctypes.c_uint32)]


class DLManagedTensorVersioned(ctypes.Structure):
    _fields_ = [
        ('version', DLPackVersion),
        ('manager_ctx', ctypes.c_void_p),
        ('deleter', ctypes.c_void_p),
        ('flags', ctypes.c_uint64),
        ('dl_tensor', DLTensor),
    ]


_get_pointer = ctypes.pythonapi.PyCapsule_GetPointer
_get_pointer.argtypes = [ctypes.py_object, ctypes.c_char_p]
_get_pointer.restype = ctypes.c_void_p
_is_valid = ctypes.pythonapi.PyCapsule_IsValid
_is_valid.argtypes = [ctypes.py_object, ctypes.c_char_p]
_is_valid.restype = ctypes.c_int
_set_name = ctypes.pythonapi.PyCapsule_SetName
_set_name.argtypes = [ctypes.py_object, ctypes.c_char_p]
_set_name.restype = ctypes.c_int

# PyCapsule_SetName() borrows these strings.
_names = (b'dltensor', b'dltensor_versioned')
_used_names = (b'used_dltensor', b'used_dltensor_versioned')


def get_managed_tensor(capsule):
    versioned = bool(_is_valid(capsule, _names[1]))
    struct = DLManagedTensorVersioned if versioned else DLManagedTensor
    address = _get_pointer(capsule, _names[versioned])
    return ctypes.cast(address, ctypes.POINTER(struct)).contents


def get_tensor(capsule):
    return get_managed_tensor(capsule).dl_tensor


def release_capsule(capsule):
    managed = get_managed_tensor(capsule)
    versioned = isinstance(managed, DLManagedTensorVersioned)
    address = _get_pointer(capsule, _names[versioned])
    _set_name(capsule, _used_names[versioned])
    if managed.deleter:
        # CFUNCTYPE releases the GIL, as a native DLPack consumer may do.
        ctypes.CFUNCTYPE(None, ctypes.c_void_p)(managed.deleter)(address)


def export_dlpack(array, *, stream=None, max_version=None):
    if max_version is None:
        return array.__dlpack__(stream=stream)
    try:
        return array.__dlpack__(stream=stream, max_version=max_version)
    except TypeError:
        raise unittest.SkipTest('Producer has no versioned DLPack support') from None


class DLPackProducer:
    def __init__(self, array):
        self.array = array
        self.stream = None
        self.max_version = None

    def __dlpack_device__(self):
        return self.array.__dlpack_device__()

    def __dlpack__(self, *, stream=None, max_version=None):
        self.stream = stream
        self.max_version = max_version
        try:
            return self.array.__dlpack__(stream=stream, max_version=max_version)
        except TypeError:
            return self.array.__dlpack__(stream=stream)
