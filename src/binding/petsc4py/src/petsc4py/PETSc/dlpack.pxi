# DLPack interface

# DLPack's binary layout uses fixed-width integers, independently of PetscInt.
from libc.stdint cimport int64_t, uint64_t, uint8_t, uint16_t, uint32_t

cdef extern from "Python.h":
    ctypedef void (*PyCapsule_Destructor)(object)
    bint PyCapsule_IsValid(object, const char*)
    void* PyCapsule_GetPointer(object, const char*) except? NULL
    int PyCapsule_SetName(object, const char*) except -1
    object PyCapsule_New(void*, const char*, PyCapsule_Destructor)
    int PyCapsule_CheckExact(object)

cdef extern from "<stdlib.h>" nogil:
    void free(void* ptr)
    void* malloc(size_t size)

cdef extern from "<petsc4py/numpy.h>":
    enum: NPY_INT64

cdef inline ndarray dlpack_empty_metadata(int ndim, int64_t** data):
    cdef npy_intp size = ndim
    cdef ndarray array = PyArray_EMPTY(1, &size, NPY_INT64, 0)
    data[0] = <int64_t*>PyArray_DATA(array)
    return array

cdef struct DLDataType:
    uint8_t code
    uint8_t bits
    uint16_t lanes

cdef enum PetscDLDeviceType:
    kDLCPU = <unsigned int>1
    kDLCUDA = <unsigned int>2
    kDLCUDAHost = <unsigned int>3
    # kDLOpenCL = <unsigned int>4
    # kDLVulkan = <unsigned int>7
    # kDLMetal = <unsigned int>8
    # kDLVPI = <unsigned int>9
    kDLROCM = <unsigned int>10
    kDLROCMHost = <unsigned int>11
    # kDLExtDev = <unsigned int>12
    kDLCUDAManaged = <unsigned int>13
    # kDLOneAPI = <unsigned int>14

ctypedef struct DLContext:
    PetscDLDeviceType device_type
    int device_id

cdef enum DLDataTypeCode:
    kDLInt = <unsigned int>0
    kDLUInt = <unsigned int>1
    kDLFloat = <unsigned int>2
    kDLComplex = <unsigned int>5

cdef struct DLTensor:
    void* data
    DLContext ctx
    int ndim
    DLDataType dtype
    int64_t* shape
    int64_t* strides
    uint64_t byte_offset

cdef inline void dlpack_dtype(DLDataType* dtype) except *:
    if 8 * sizeof(PetscScalar) > 255:
        raise ValueError('Unsupported PetscScalar type')
    if sizeof(PetscScalar) == sizeof(PetscReal):
        dtype.code = <uint8_t>DLDataTypeCode.kDLFloat
    elif sizeof(PetscScalar) == 2 * sizeof(PetscReal):
        dtype.code = <uint8_t>DLDataTypeCode.kDLComplex
    else:
        raise ValueError('Unsupported PetscScalar type')
    dtype.bits = <uint8_t>(8 * sizeof(PetscScalar))
    dtype.lanes = <uint16_t>1

cdef inline void dlpack_validate_dtype(DLDataType* dtype) except *:
    cdef DLDataType expected

    dlpack_dtype(&expected)
    if dtype.code != expected.code or dtype.bits != expected.bits or dtype.lanes != expected.lanes:
        raise TypeError('DLPack tensor dtype does not match PETSc ScalarType')


cdef inline object dlpack_validate_shape(
    int ndim,
    const int64_t* shape,
    const int64_t* strides,
    bint contiguous=True,
):
    cdef int64_t dim = 0
    cdef object size = 1
    cdef object stride = 1
    cdef bint c_contiguous = True
    cdef bint f_contiguous = True

    if ndim < 0:
        raise ValueError('DLPack tensor dimension must be non-negative')
    if ndim and shape == NULL:
        raise ValueError('DLPack tensor shape is missing')
    for i in range(ndim):
        dim = shape[i]
        if dim < 0:
            raise ValueError('DLPack tensor shape must be non-negative')
        size *= dim
    if contiguous and strides != NULL and size:
        for i in range(ndim - 1, -1, -1):
            if shape[i] > 1 and strides[i] != stride:
                c_contiguous = False
            stride *= shape[i]
        stride = 1
        for i in range(ndim):
            if shape[i] > 1 and strides[i] != stride:
                f_contiguous = False
            stride *= shape[i]
        if not c_contiguous and not f_contiguous:
            raise ValueError('DLPack tensor storage must be contiguous')
    return size


cdef inline object dlpack_validate_tensor(
    DLTensor* tensor,
    bint require_data,
    bint contiguous=True,
):
    cdef object size

    dlpack_validate_dtype(&tensor.dtype)
    size = dlpack_validate_shape(tensor.ndim, tensor.shape, tensor.strides, contiguous)
    if require_data and size and tensor.data == NULL:
        raise ValueError('DLPack tensor data is missing')
    return size


cdef inline tuple dlpack_get_device(PetscMemType mtype):
    cdef PetscDLDeviceType dltype
    cdef PetscDeviceContext dctx = NULL
    cdef PetscDevice device = NULL
    cdef PetscInt device_id = 0

    if mtype == PETSC_MEMTYPE_CUDA:
        dltype = kDLCUDA
    elif mtype == PETSC_MEMTYPE_HIP:
        dltype = kDLROCM
    else:
        return (kDLCPU, 0)
    CHKERR(PetscDeviceContextGetCurrentContext(&dctx))
    CHKERR(PetscDeviceContextGetDevice(dctx, &device))
    CHKERR(PetscDeviceGetDeviceId(device, &device_id))
    return (dltype, device_id)


cdef inline PetscDeviceContext dlpack_get_device_context(PetscDLDeviceType dltype, int device_id) except NULL:
    cdef PetscDeviceContext dctx = NULL
    cdef PetscDevice device = NULL
    cdef PetscDeviceType dtype = PETSC_DEVICE_HOST
    cdef PetscDeviceType expected = PETSC_DEVICE_HOST
    cdef PetscInt current_id = 0

    if dltype in (kDLCUDA, kDLCUDAManaged):
        expected = PETSC_DEVICE_CUDA
    elif dltype == kDLROCM:
        expected = PETSC_DEVICE_HIP
    else:
        raise BufferError('Unsupported DLPack device type')
    CHKERR(PetscDeviceContextGetCurrentContext(&dctx))
    CHKERR(PetscDeviceContextGetDeviceType(dctx, &dtype))
    if dtype != expected:
        raise BufferError('DLPack device does not match the current PETSc device context')
    CHKERR(PetscDeviceContextGetDevice(dctx, &device))
    CHKERR(PetscDeviceGetDeviceId(device, &current_id))
    if current_id != device_id:
        raise BufferError('DLPack device ID does not match the current PETSc device context')
    return dctx


cdef inline object dlpack_get_current_stream(PetscDLDeviceType dltype, int device_id):
    cdef PetscDeviceContext dctx = NULL
    cdef void* handle = NULL
    cdef Py_uintptr_t stream = 0

    if dltype in (kDLCPU, kDLCUDAHost, kDLROCMHost):
        return None
    dctx = dlpack_get_device_context(dltype, device_id)
    # Changing the stream type invalidates its handle until the context is set up.
    CHKERR(PetscDeviceContextSetUp(dctx))
    CHKERR(PetscDeviceContextGetStreamHandle(dctx, &handle))
    if handle == NULL:
        raise BufferError('PETSc device context has no stream handle')
    # PetscDeviceContextGetStreamHandle() returns the address of the native handle.
    stream = <Py_uintptr_t>(<void**>handle)[0]
    if dltype in (kDLCUDA, kDLCUDAManaged) and stream == 0:
        # DLPack encodes CUDA's legacy default stream as 1; ROCm uses 0 directly.
        stream = 1
    return stream


cdef inline PetscMemType dlpack_memtype(DLContext device) except *:
    if device.device_type in (kDLCPU, kDLCUDAHost, kDLROCMHost):
        return PETSC_MEMTYPE_HOST
    dlpack_get_device_context(device.device_type, device.device_id)
    if device.device_type in (kDLCUDA, kDLCUDAManaged):
        return PETSC_MEMTYPE_CUDA
    if device.device_type == kDLROCM:
        return PETSC_MEMTYPE_HIP
    raise BufferError('Unsupported DLPack device type')


cdef inline void dlpack_copy_shape_strides(
    int ndim,
    const int64_t* shape,
    const int64_t* strides,
    int64_t* shape_out,
    int64_t* strides_out,
) except *:
    cdef object stride = 1

    for i in range(ndim):
        shape_out[i] = shape[i]
    if strides != NULL:
        for i in range(ndim):
            strides_out[i] = strides[i]
    else:
        for i in range(ndim - 1, -1, -1):
            strides_out[i] = stride
            stride *= shape[i]


cdef inline bint dlpack_stream_sync_needed(PetscDLDeviceType device_type, object stream) except -1:
    if device_type in (kDLCPU, kDLCUDAHost, kDLROCMHost):
        if stream is not None:
            raise RuntimeError('DLPack on host memory only supports stream=None')
        return False
    if device_type not in (kDLCUDA, kDLCUDAManaged, kDLROCM):
        raise BufferError('Unsupported DLPack device type')
    if stream is None:
        return True
    if not hasattr(stream, '__index__'):
        raise TypeError('DLPack stream must be an integer or None')
    stream = stream.__index__()
    if stream < -1:
        raise ValueError('DLPack stream must be greater than or equal to -1')
    # The DLPack Python protocol reserves 1 and 2 for CUDA's legacy and
    # per-thread default streams. ROCm accepts 0 or a pointer greater than 2.
    if device_type in (kDLCUDA, kDLCUDAManaged) and stream == 0:
        raise ValueError('DLPack stream=0 is invalid for CUDA')
    if device_type == kDLROCM and stream in (1, 2):
        raise ValueError('DLPack stream=1 and stream=2 are invalid for ROCm')
    return stream != -1


cdef struct DLManagedTensor:
    DLTensor dl_tensor
    void* manager_ctx
    void (*manager_deleter)(DLManagedTensor*) noexcept nogil

cdef struct DLPackVersion:
    uint32_t major
    uint32_t minor

cdef struct DLManagedTensorVersioned:
    DLPackVersion version
    void* manager_ctx
    void (*manager_deleter)(DLManagedTensorVersioned*) noexcept nogil
    uint64_t flags
    DLTensor dl_tensor

cdef enum:
    DLPACK_FLAG_READ_ONLY = 1

cdef inline bint dlpack_versioned(object max_version) except -1:
    if max_version is None:
        return False
    if not isinstance(max_version, tuple) or len(max_version) != 2:
        raise TypeError('DLPack max_version must be a (major, minor) tuple')
    major, minor = max_version
    major, minor = major.__index__(), minor.__index__()
    if major < 0 or minor < 0:
        raise ValueError('DLPack version numbers must be non-negative')
    return major >= 1

cdef inline void dlpack_check_export(object obj, object dl_device, object copy) except *:
    if copy is True:
        raise BufferError('DLPack export cannot provide an explicit copy')
    if copy is not None and copy is not False:
        raise TypeError('DLPack copy must be a bool or None')
    if dl_device is not None and dl_device != obj.__dlpack_device__():
        raise BufferError('DLPack export cannot copy to a different device')

cdef DLTensor* dlpack_capsule_tensor(object capsule, bint readonly=False) except NULL:
    cdef DLManagedTensor* tensor = NULL
    cdef DLManagedTensorVersioned* versioned = NULL

    if PyCapsule_IsValid(capsule, 'dltensor'):
        tensor = <DLManagedTensor*>PyCapsule_GetPointer(capsule, 'dltensor')
        return &tensor.dl_tensor
    if PyCapsule_IsValid(capsule, 'dltensor_versioned'):
        versioned = <DLManagedTensorVersioned*>PyCapsule_GetPointer(capsule, 'dltensor_versioned')
        if versioned.version.major != 1:
            raise BufferError('Unsupported DLPack major version')
        if not readonly and versioned.flags & DLPACK_FLAG_READ_ONLY:
            raise BufferError('Cannot create a writable PETSc object from a read-only DLPack tensor')
        return &versioned.dl_tensor
    raise ValueError('Expected an unconsumed DLPack capsule')

cdef object dlpack_get_capsule(object tensor):
    if not PyCapsule_CheckExact(tensor):
        device = tensor.__dlpack_device__()
        stream = dlpack_get_current_stream(device[0], device[1])
        try:
            capsule = tensor.__dlpack__(stream=stream, max_version=(1, 0))
        except TypeError:
            capsule = tensor.__dlpack__(stream=stream)
        tensor = capsule
    return tensor

cdef void pycapsule_deleter(object dltensor) noexcept:
    cdef DLManagedTensor* dlm_tensor = NULL
    cdef DLManagedTensorVersioned* versioned = NULL
    # we do not call a used capsule's deleter
    if PyCapsule_IsValid(dltensor, b'dltensor'):
        dlm_tensor = <DLManagedTensor *>PyCapsule_GetPointer(dltensor, b'dltensor')
        if dlm_tensor.manager_deleter != NULL:
            dlm_tensor.manager_deleter(dlm_tensor)
    elif PyCapsule_IsValid(dltensor, b'dltensor_versioned'):
        versioned = <DLManagedTensorVersioned*>PyCapsule_GetPointer(dltensor, b'dltensor_versioned')
        if versioned.manager_deleter != NULL:
            versioned.manager_deleter(versioned)

cdef class _DLPackOwner:
    """Own a consumed tensor independently of its non-owning capsule."""

    cdef DLManagedTensor* tensor
    cdef DLManagedTensorVersioned* versioned

    cdef void take(self, object capsule) except *:
        cdef DLManagedTensor* tensor = NULL
        cdef DLManagedTensorVersioned* versioned = NULL

        if PyCapsule_IsValid(capsule, 'dltensor_versioned'):
            versioned = <DLManagedTensorVersioned*>PyCapsule_GetPointer(capsule, 'dltensor_versioned')
            PyCapsule_SetName(capsule, 'used_dltensor_versioned')
            self.versioned = versioned
        else:
            tensor = <DLManagedTensor*>PyCapsule_GetPointer(capsule, 'dltensor')
            PyCapsule_SetName(capsule, 'used_dltensor')
            self.tensor = tensor

    def __dealloc__(self):
        if self.tensor != NULL and self.tensor.manager_deleter != NULL:
            self.tensor.manager_deleter(self.tensor)
        if self.versioned != NULL and self.versioned.manager_deleter != NULL:
            self.versioned.manager_deleter(self.versioned)

cdef void dlpack_buffer_deleter(DLManagedTensor* tensor) noexcept nogil:
    # Native consumers may outlive the Python interpreter.
    if tensor.manager_ctx != NULL and Py_IsInitialized():
        Py_DecRef(<PyObject*>tensor.manager_ctx)
    free(tensor.dl_tensor.shape)
    free(tensor)

cdef void dlpack_versioned_buffer_deleter(DLManagedTensorVersioned* tensor) noexcept nogil:
    if tensor.manager_ctx != NULL and Py_IsInitialized():
        Py_DecRef(<PyObject*>tensor.manager_ctx)
    free(tensor.dl_tensor.shape)
    free(tensor)

cdef object dlpack_buffer_capsule(
    object owner,
    PetscScalar* data,
    object device,
    object shape,
    object strides,
    bint synchronize,
    bint readonly,
    bint versioned,
):
    cdef DLManagedTensor* tensor = NULL
    cdef DLManagedTensorVersioned* tensor_versioned = NULL
    cdef DLTensor* dl_tensor = NULL
    cdef int64_t* shape_strides = NULL
    cdef int ndim = len(shape)

    if synchronize:
        CHKERR(PetscDeviceContextSynchronize(dlpack_get_device_context(device[0], device[1])))
    if versioned:
        tensor_versioned = <DLManagedTensorVersioned*>malloc(sizeof(DLManagedTensorVersioned))
        if tensor_versioned == NULL:
            raise MemoryError
        dl_tensor = &tensor_versioned.dl_tensor
    else:
        tensor = <DLManagedTensor*>malloc(sizeof(DLManagedTensor))
        if tensor == NULL:
            raise MemoryError
        dl_tensor = &tensor.dl_tensor
    try:
        if ndim:
            shape_strides = <int64_t*>malloc(sizeof(int64_t) * 2 * ndim)
            if shape_strides == NULL:
                raise MemoryError
        for i in range(ndim):
            shape_strides[i] = shape[i]
            shape_strides[ndim + i] = strides[i]
            if not shape_strides[i]:
                data = NULL
        dl_tensor.data = data
        dl_tensor.ctx.device_type = device[0]
        dl_tensor.ctx.device_id = device[1]
        dl_tensor.ndim = ndim
        dl_tensor.shape = shape_strides
        dl_tensor.strides = shape_strides + ndim if ndim else NULL
        dl_tensor.byte_offset = 0
        dlpack_dtype(&dl_tensor.dtype)
        if versioned:
            tensor_versioned.version.major = 1
            tensor_versioned.version.minor = 0
            tensor_versioned.flags = DLPACK_FLAG_READ_ONLY if readonly else 0
            tensor_versioned.manager_ctx = NULL
            tensor_versioned.manager_deleter = dlpack_versioned_buffer_deleter
            capsule = PyCapsule_New(tensor_versioned, 'dltensor_versioned', pycapsule_deleter)
        else:
            tensor.manager_ctx = NULL
            tensor.manager_deleter = dlpack_buffer_deleter
            capsule = PyCapsule_New(tensor, 'dltensor', pycapsule_deleter)
    except BaseException:
        free(shape_strides)
        free(tensor)
        free(tensor_versioned)
        raise
    Py_INCREF(<PyObject*>owner)
    if versioned:
        tensor_versioned.manager_ctx = <void*>owner
    else:
        tensor.manager_ctx = <void*>owner
    return capsule

# --------------------------------------------------------------------
