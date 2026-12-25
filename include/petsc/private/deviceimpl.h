#pragma once

#include <petscdevice.h>
#include <petsc/private/petscimpl.h>
#include <petscpkg_version.h>

#if PetscDefined(HAVE_CUPM) || PetscDefined(CLANG_STATIC_ANALYZER)
PETSC_INTERN int PetscDeviceCUPMRuntimeArch; // The real CUDA/HIP arch the code is run with. For log view and error diagnosis
#endif

/* logging support */
PETSC_INTERN PetscLogEvent CUBLAS_HANDLE_CREATE;
PETSC_INTERN PetscLogEvent CUSOLVER_HANDLE_CREATE;
PETSC_INTERN PetscLogEvent CUSPARSE_HANDLE_CREATE;
PETSC_INTERN PetscLogEvent HIPSPARSE_HANDLE_CREATE;
PETSC_INTERN PetscLogEvent HIPSOLVER_HANDLE_CREATE;
PETSC_INTERN PetscLogEvent HIPBLAS_HANDLE_CREATE;

PETSC_INTERN PetscLogEvent DCONTEXT_Create;
PETSC_INTERN PetscLogEvent DCONTEXT_Destroy;
PETSC_INTERN PetscLogEvent DCONTEXT_ChangeStream;
PETSC_INTERN PetscLogEvent DCONTEXT_SetDevice;
PETSC_INTERN PetscLogEvent DCONTEXT_SetUp;
PETSC_INTERN PetscLogEvent DCONTEXT_Duplicate;
PETSC_INTERN PetscLogEvent DCONTEXT_QueryIdle;
PETSC_INTERN PetscLogEvent DCONTEXT_WaitForCtx;
PETSC_INTERN PetscLogEvent DCONTEXT_Fork;
PETSC_INTERN PetscLogEvent DCONTEXT_Join;
PETSC_INTERN PetscLogEvent DCONTEXT_Sync;
PETSC_INTERN PetscLogEvent DCONTEXT_Mark;

/* type cast macros for some additional type-safety in C++ land */
#if defined(__cplusplus)
  #define PetscStreamTypeCast(...)     static_cast<PetscStreamType>(__VA_ARGS__)
  #define PetscDeviceTypeCast(...)     static_cast<PetscDeviceType>(__VA_ARGS__)
  #define PetscDeviceInitTypeCast(...) static_cast<PetscDeviceInitType>(__VA_ARGS__)
#else
  #define PetscStreamTypeCast(...)     ((PetscStreamType)(__VA_ARGS__))
  #define PetscDeviceTypeCast(...)     ((PetscDeviceType)(__VA_ARGS__))
  #define PetscDeviceInitTypeCast(...) ((PetscDeviceInitType)(__VA_ARGS__))
#endif

#if PetscDefined(CLANG_STATIC_ANALYZER)
template <typename T>
extern void PetscValidDeviceType(T, int);
template <typename T, typename U>
extern void PetscCheckCompatibleDeviceTypes(T, int, U, int);
template <typename T>
extern void PetscValidDevice(T, int);
template <typename T>
extern void PetscValidDeviceAttribute(T, int);
template <typename T, typename U>
extern void PetscCheckCompatibleDevices(T, int, U, int);
template <typename T>
extern void PetscValidStreamType(T, int);
template <typename T>
extern void PetscValidDeviceContext(T, int);
template <typename T, typename U>
extern void PetscCheckCompatibleDeviceContexts(T, int, U, int);
#elif PetscDefined(DEVICELANGUAGE_CXX) && (PetscDefined(USE_DEBUG) || PetscDefined(DEVICE_KEEP_ERROR_CHECKING_MACROS))
  #define PetscValidDeviceType(dtype, argno) \
    do { \
      PetscDeviceType pvdt_dtype_ = PetscDeviceTypeCast(dtype); \
      int             pvdt_argno_ = (int)(argno); \
      PetscCheck(((int)pvdt_dtype_ >= (int)PETSC_DEVICE_HOST) && ((int)pvdt_dtype_ <= (int)PETSC_DEVICE_MAX), PETSC_COMM_SELF, PETSC_ERR_ARG_UNKNOWN_TYPE, "Unknown PetscDeviceType '%d': Argument #%d", pvdt_dtype_, pvdt_argno_); \
      if (PetscUnlikely(PetscDeviceConfiguredFor_Internal(pvdt_dtype_) == PETSC_FALSE)) { \
        PetscCheck((int)pvdt_dtype_ != (int)PETSC_DEVICE_MAX, PETSC_COMM_SELF, PETSC_ERR_ARG_INCOMP, "Invalid PetscDeviceType '%s': Argument #%d", PetscDeviceTypes[pvdt_dtype_], pvdt_argno_); \
        SETERRQ(PETSC_COMM_SELF, PETSC_ERR_SUP, \
                "Not configured for PetscDeviceType '%s': Argument #%d;" \
                " run configure --help %s for available options", \
                PetscDeviceTypes[pvdt_dtype_], pvdt_argno_, PetscDeviceTypes[pvdt_dtype_]); \
      } \
    } while (0)

  #define PetscCheckCompatibleDeviceTypes(dtype1, argno1, dtype2, argno2) \
    do { \
      PetscDeviceType pccdt_dtype1_ = PetscDeviceTypeCast(dtype1); \
      PetscDeviceType pccdt_dtype2_ = PetscDeviceTypeCast(dtype2); \
      PetscValidDeviceType(pccdt_dtype1_, 1); \
      PetscValidDeviceType(pccdt_dtype2_, 2); \
      PetscCheck(pccdt_dtype1_ == pccdt_dtype2_, PETSC_COMM_SELF, PETSC_ERR_ARG_NOTSAMETYPE, "PetscDeviceTypes are incompatible: Arguments #%d and #%d. Expected PetscDeviceType '%s' but have '%s' instead", argno1, argno2, PetscDeviceTypes[pccdt_dtype1_], PetscDeviceTypes[pccdt_dtype2_]); \
    } while (0)

  #define PetscValidDevice(dev, argno) \
    do { \
      PetscDevice pvd_dev_   = dev; \
      int         pvd_argno_ = (int)(argno); \
      PetscAssertPointer(pvd_dev_, pvd_argno_); \
      PetscValidDeviceType(pvd_dev_->type, pvd_argno_); \
      PetscCheck(pvd_dev_->id >= 0, PETSC_COMM_SELF, PETSC_ERR_PLIB, "Invalid PetscDevice: Argument #%d; id %" PetscInt_FMT " < 0", pvd_argno_, pvd_dev_->id); \
      PetscCheck(pvd_dev_->refcnt >= 0, PETSC_COMM_SELF, PETSC_ERR_PLIB, "Invalid PetscDevice: Argument #%d; negative reference count %" PetscInt_FMT, pvd_argno_, pvd_dev_->refcnt); \
    } while (0)

  #define PetscValidDeviceAttribute(dattr, argno) \
    do { \
      PetscDeviceAttribute pvda_attr_  = (dattr); \
      int                  pvda_argno_ = (int)(argno); \
      PetscCheck((((int)pvda_attr_) >= 0) && (pvda_attr_ <= PETSC_DEVICE_ATTR_MAX), PETSC_COMM_SELF, PETSC_ERR_ARG_UNKNOWN_TYPE, "Unknown PetscDeviceAttribute '%d': Argument #%d", (int)pvda_attr_, pvda_argno_); \
      PetscCheck(pvda_attr_ != PETSC_DEVICE_ATTR_MAX, PETSC_COMM_SELF, PETSC_ERR_ARG_INCOMP, "Invalid PetscDeviceAttribute '%s': Argument #%d", PetscDeviceAttributes[pvda_attr_], pvda_argno_); \
    } while (0)

  /*
  for now just checks strict equality, but this can be changed as some devices (i.e. kokkos and
  any cupm should be compatible once implemented)
*/
  #define PetscCheckCompatibleDevices(dev1, argno1, dev2, argno2) \
    do { \
      PetscDevice pccd_dev1_ = (dev1), pccd_dev2_ = (dev2); \
      int         pccd_argno1_ = (int)(argno1), pccd_argno2_ = (int)(argno2); \
      PetscValidDevice(pccd_dev1_, pccd_argno1_); \
      PetscValidDevice(pccd_dev2_, pccd_argno2_); \
      PetscCheckCompatibleDeviceTypes(pccd_dev1_->type, pccd_argno1_, pccd_dev2_->type, pccd_argno2_); \
    } while (0)

  #define PetscValidStreamType(stype, argno) \
    do { \
      PetscStreamType pvst_stype_ = PetscStreamTypeCast(stype); \
      int             pvst_argno_ = (int)(argno); \
      PetscCheck(((int)pvst_stype_ >= 0) && ((int)pvst_stype_ <= (int)PETSC_STREAM_MAX), PETSC_COMM_SELF, PETSC_ERR_ARG_UNKNOWN_TYPE, "Unknown PetscStreamType '%d': Argument #%d", pvst_stype_, pvst_argno_); \
      PetscCheck((int)pvst_stype_ != (int)PETSC_STREAM_MAX, PETSC_COMM_SELF, PETSC_ERR_ARG_INCOMP, "Invalid PetscStreamType '%s': Argument #%d", PetscStreamTypes[pvst_stype_], pvst_argno_); \
    } while (0)

  #define PetscValidDeviceContext(dctx, argno) \
    do { \
      PetscDeviceContext pvdc_dctx_  = dctx; \
      int                pvdc_argno_ = (int)(argno); \
      PetscCheck(pvdc_dctx_ != PetscDeviceContextDefault, PETSC_COMM_SELF, PETSC_ERR_ARG_WRONG, "Argument #%d does not accept PetscDeviceContextDefault; pass a concrete PetscDeviceContext", pvdc_argno_); \
      PetscValidHeaderSpecific(pvdc_dctx_, PETSC_DEVICE_CONTEXT_CLASSID, pvdc_argno_); \
      PetscValidStreamType(pvdc_dctx_->streamType, pvdc_argno_); \
      if (pvdc_dctx_->device != NULL) { \
        PetscValidDevice(pvdc_dctx_->device, pvdc_argno_); \
      } else { \
        PetscCheck(pvdc_dctx_->setup == PETSC_FALSE, PETSC_COMM_SELF, PETSC_ERR_ARG_WRONGSTATE, \
                   "Invalid PetscDeviceContext: Argument #%d; " \
                   "PetscDeviceContext is setup but has no PetscDevice", \
                   pvdc_argno_); \
      } \
      PetscCheck(((PetscObject)pvdc_dctx_)->id >= 1, PETSC_COMM_SELF, PETSC_ERR_PLIB, "Invalid PetscDeviceContext: Argument #%d; id %" PetscInt64_FMT " < 1", pvdc_argno_, ((PetscObject)pvdc_dctx_)->id); \
      PetscCheck(pvdc_dctx_->numChildren <= pvdc_dctx_->maxNumChildren, PETSC_COMM_SELF, PETSC_ERR_ARG_CORRUPT, "Invalid PetscDeviceContext: Argument #%d; number of children %" PetscInt_FMT " > max number of children %" PetscInt_FMT, pvdc_argno_, \
                 pvdc_dctx_->numChildren, pvdc_dctx_->maxNumChildren); \
    } while (0)

  #define PetscCheckCompatibleDeviceContexts(dctx1, argno1, dctx2, argno2) \
    do { \
      PetscDeviceContext pccdc_dctx1_ = (dctx1), pccdc_dctx2_ = (dctx2); \
      int                pccdc_argno1_ = (int)(argno1), pccdc_argno2_ = (int)(argno2); \
      PetscValidDeviceContext(pccdc_dctx1_, pccdc_argno1_); \
      PetscValidDeviceContext(pccdc_dctx2_, pccdc_argno2_); \
      if (pccdc_dctx1_->device != NULL && pccdc_dctx2_->device != NULL) PetscCheckCompatibleDevices(pccdc_dctx1_->device, pccdc_argno1_, pccdc_dctx2_->device, pccdc_argno2_); \
    } while (0)
#else /* PetscDefined(USE_DEBUG) */
  #define PetscValidDeviceType(dtype, argno)
  #define PetscCheckCompatibleDeviceTypes(dtype1, argno1, dtype2, argno2)
  #define PetscValidDeviceAttribute(dattr, argno)
  #define PetscValidDevice(dev, argno)
  #define PetscCheckCompatibleDevices(dev1, argno1, dev2, argno2)
  #define PetscValidStreamType(stype, argno)
  #define PetscValidDeviceContext(dctx, argno)
  #define PetscCheckCompatibleDeviceContexts(dctx1, argno1, dctx2, argno2) \
    do { \
    } while (0)
#endif /* PetscDefined(USE_DEBUG) */

/* if someone is ready to rock with more than 128 GPUs on hand then we're in real trouble */
#define PETSC_DEVICE_MAX_DEVICES 128

// If hwloc is not present, this macro will not be defined in petscpkg_version.h and block following will fail to compile
#if !defined(PETSC_PKG_HWLOC_VERSION_GE)
  #define PETSC_PKG_HWLOC_VERSION_GE(MAJ, MIN, PAT) 0
#endif

#if PetscDefined(HAVE_HWLOC) && PetscDefined(HAVE_CUPM) && PETSC_PKG_HWLOC_VERSION_GE(2, 0, 0)
  #define PETSC_DEVICE_TOPOLOGY_AWARE -2
  // help string and lower bound for the "-device_select" option, shared by device.cxx and impldevicebase.hpp
  #define PETSC_DEVICE_SELECT_HELP \
    "Which device to use. Pass " PetscStringize(PETSC_DECIDE) " to have PETSc decide, " PetscStringize(PETSC_DEVICE_TOPOLOGY_AWARE) " to use a topology-aware selection algorithm or (given they exist) [0-" PetscStringize(PETSC_DEVICE_MAX_DEVICES) ") for a specific device"
  #define PETSC_DEVICE_SELECT_LOWER_BOUND PETSC_DEVICE_TOPOLOGY_AWARE
#else
  #define PETSC_DEVICE_SELECT_HELP        "Which device to use. Pass " PetscStringize(PETSC_DECIDE) " to have PETSc decide or (given they exist) [0-" PetscStringize(PETSC_DEVICE_MAX_DEVICES) ") for a specific device"
  #define PETSC_DEVICE_SELECT_LOWER_BOUND PETSC_DECIDE
#endif

/*
  the configure-time default device type, used as the initial the value of
  PETSC_DEVICE_DEFAULT() as well as what it is restored to during PetscFinalize()
*/
#if PetscDefined(HAVE_HIP)
  #define PETSC_DEVICE_HARDWARE_DEFAULT_TYPE PETSC_DEVICE_HIP
#elif PetscDefined(HAVE_CUDA)
  #define PETSC_DEVICE_HARDWARE_DEFAULT_TYPE PETSC_DEVICE_CUDA
#elif PetscDefined(HAVE_SYCL)
  #define PETSC_DEVICE_HARDWARE_DEFAULT_TYPE PETSC_DEVICE_SYCL
#else
  #define PETSC_DEVICE_HARDWARE_DEFAULT_TYPE PETSC_DEVICE_HOST
#endif

#define PETSC_DEVICE_CONTEXT_DEFAULT_DEVICE_TYPE PETSC_DEVICE_HARDWARE_DEFAULT_TYPE
#define PETSC_DEVICE_CONTEXT_DEFAULT_STREAM_TYPE PETSC_STREAM_DEFAULT

typedef struct _DeviceOps *DeviceOps;
struct _DeviceOps {
  /* the creation routine for the corresponding PetscDeviceContext, this is NOT intended
   * to be called by the PetscDevice itself */
  PetscErrorCode (*createcontext)(PetscDeviceContext);
  PetscErrorCode (*configure)(PetscDevice);
  PetscErrorCode (*view)(PetscDevice, PetscViewer);
  PetscErrorCode (*getattribute)(PetscDevice, PetscDeviceAttribute, void *);
};

struct _n_PetscDevice {
  struct _DeviceOps ops[1];
  void             *data;     /* placeholder */
  PetscInt          refcnt;   /* reference count for the device */
  PetscInt          id;       /* unique id per created PetscDevice */
  PetscInt          deviceId; /* the id of the underlying device, i.e. the return of
                               * cudaGetDevice() for example */
  PetscDeviceType   type;     /* type of device */
};

typedef struct _n_PetscEvent *PetscEvent;
struct _n_PetscEvent {
  PetscDeviceType  dtype;      // this cannot change for the lifetime of the event
  PetscObjectId    dctx_id;    // id of last dctx to record this event
  PetscObjectState dctx_state; // state of last dctx to record this event
  void            *data;       // event handle
  PetscErrorCode (*destroy)(PetscEvent);
};

typedef struct _DeviceContextOps *DeviceContextOps;
struct _DeviceContextOps {
  PetscErrorCode (*destroy)(PetscDeviceContext);
  PetscErrorCode (*changestreamtype)(PetscDeviceContext, PetscStreamType);
  PetscErrorCode (*setup)(PetscDeviceContext);
  PetscErrorCode (*query)(PetscDeviceContext, PetscBool *);
  PetscErrorCode (*waitforcontext)(PetscDeviceContext, PetscDeviceContext);
  PetscErrorCode (*synchronize)(PetscDeviceContext);
  PetscErrorCode (*getblashandle)(PetscDeviceContext, void *);
  PetscErrorCode (*getsolverhandle)(PetscDeviceContext, void *);
  PetscErrorCode (*getsparsehandle)(PetscDeviceContext, void *);
  PetscErrorCode (*getstreamhandle)(PetscDeviceContext, void **);
  PetscErrorCode (*begintimer)(PetscDeviceContext);
  PetscErrorCode (*endtimer)(PetscDeviceContext, PetscLogDouble *);
  PetscErrorCode (*getpower)(PetscDeviceContext, PetscLogDouble *);
  PetscErrorCode (*beginenergymeter)(PetscDeviceContext);
  PetscErrorCode (*endenergymeter)(PetscDeviceContext, PetscLogDouble *);
  PetscErrorCode (*memalloc)(PetscDeviceContext, PetscBool, PetscMemType, size_t, size_t, void **);                             // optional
  PetscErrorCode (*memfree)(PetscDeviceContext, PetscMemType, void **);                                                         // optional
  PetscErrorCode (*memcopy)(PetscDeviceContext, void *PETSC_RESTRICT, const void *PETSC_RESTRICT, size_t, PetscDeviceCopyMode); // optional
  PetscErrorCode (*memset)(PetscDeviceContext, PetscMemType, void *, PetscInt, size_t);                                         // optional
  PetscErrorCode (*createevent)(PetscDeviceContext, PetscEvent);                                                                // optional
  PetscErrorCode (*recordevent)(PetscDeviceContext, PetscEvent);                                                                // optional
  PetscErrorCode (*waitforevent)(PetscDeviceContext, PetscEvent);                                                               // optional
  PetscErrorCode (*delay)(PetscDeviceContext, PetscReal);                                                                       // optional
};

struct _p_PetscDeviceContext {
  PETSCHEADER(struct _DeviceContextOps);
  PetscDevice     device;         /* the device this context stems from */
  void           *data;           /* solver contexts, event, stream */
  PetscObjectId  *childIDs;       /* array containing ids of contexts currently forked from this one */
  PetscInt        numChildren;    /* how many children does this context expect to destroy */
  PetscInt        maxNumChildren; /* how many children can this context have room for without realloc'ing */
  PetscStreamType streamType;     /* how should this contexts stream behave around other streams? */
  PetscBool       setup;
  PetscBool       usersetdevice;
};

// ===================================================================================
//                            PetscDevice Internal Functions
// ===================================================================================
PETSC_INTERN PetscErrorCode                PetscDeviceInitializeFromOptions_Internal(MPI_Comm);
PETSC_SINGLE_LIBRARY_INTERN PetscErrorCode PetscDeviceGetDefaultForType_Internal(PetscDeviceType, PetscDevice *);

static inline PetscErrorCode PetscDeviceReference_Internal(PetscDevice device)
{
  PetscFunctionBegin;
  if (PetscDefined(DEVICELANGUAGE_CXX)) ++device->refcnt;
  PetscFunctionReturn(PETSC_SUCCESS);
}

#if PetscDefined(DEVICELANGUAGE_CXX)
static inline PetscErrorCode PetscDeviceDereference_Internal(PetscDevice device)
{
  PetscFunctionBegin;
  --device->refcnt;
  PetscAssert(device->refcnt >= 0, PETSC_COMM_SELF, PETSC_ERR_ARG_CORRUPT, "PetscDevice has negative reference count %" PetscInt_FMT, device->refcnt);
  PetscFunctionReturn(PETSC_SUCCESS);
}

static inline PetscErrorCode PetscDeviceCheckDeviceCount_Internal(PetscInt count)
{
  PetscFunctionBegin;
  PetscAssert(count < PETSC_DEVICE_MAX_DEVICES, PETSC_COMM_SELF, PETSC_ERR_ARG_SIZ, "Detected %" PetscInt_FMT " devices, which is larger than maximum supported number of devices %d", count, PETSC_DEVICE_MAX_DEVICES);
  PetscFunctionReturn(PETSC_SUCCESS);
}
#endif /* PETSC_DEVICELANGUAGE_CXX for PetscDevice Internal Functions */

/* More general form of PetscDeviceDefaultType_Internal(), as it calls the former using
 * the automatically selected default PetscDeviceType */
#define PetscDeviceGetDefault_Internal(device) PetscDeviceGetDefaultForType_Internal(PETSC_DEVICE_DEFAULT(), device)

static inline PETSC_CONSTEXPR_14 PetscBool PetscDeviceConfiguredFor_Internal(PetscDeviceType type)
{
  switch (type) {
  case PETSC_DEVICE_HOST:
    return PETSC_TRUE;
    /* casts are needed in C++ */
  case PETSC_DEVICE_CUDA:
    return (PetscBool)PetscDefined(HAVE_CUDA);
  case PETSC_DEVICE_HIP:
    return (PetscBool)PetscDefined(HAVE_HIP);
  case PETSC_DEVICE_SYCL:
    return (PetscBool)PetscDefined(HAVE_SYCL);
  case PETSC_DEVICE_MAX:
    return PETSC_FALSE;
    /* Do not add default case! Will make compiler warn on new additions to PetscDeviceType! */
  }
  PetscUnreachable();
  return PETSC_FALSE;
}

// ===================================================================================
//                     PetscDeviceContext Internal Functions
// ===================================================================================
// Validate a public argument without initializing the default context.
#if PetscDefined(USE_DEBUG) || PetscDefined(DEVICE_KEEP_ERROR_CHECKING_MACROS) || PetscDefined(CLANG_STATIC_ANALYZER)
  #define PetscValidDeviceContextOrDefault(dctx, argno) \
    do { \
      PetscDeviceContext pvdcod_dctx_ = (dctx); \
      if (pvdcod_dctx_ != PetscDeviceContextDefault) PetscValidDeviceContext(pvdcod_dctx_, argno); \
    } while (0)
#else
  #define PetscValidDeviceContextOrDefault(dctx, argno)
#endif

static inline PetscErrorCode PetscDeviceContextResolveDefault_Private(PetscDeviceContext *dctx)
{
  PetscFunctionBegin;
  if (*dctx == PetscDeviceContextDefault) PetscCall(PetscDeviceContextGetDefaultContext(dctx));
  PetscFunctionReturn(PETSC_SUCCESS);
}

#if PetscDefined(DEVICELANGUAGE_CXX)
static inline PetscErrorCode PetscDeviceContextGetBLASHandle_Internal(PetscDeviceContext dctx, void *handle)
{
  PetscFunctionBegin;
  /* we do error checking here as this routine is an entry-point */
  PetscValidDeviceContext(dctx, 1);
  PetscUseTypeMethod(dctx, getblashandle, handle);
  PetscFunctionReturn(PETSC_SUCCESS);
}

static inline PetscErrorCode PetscDeviceContextGetSOLVERHandle_Internal(PetscDeviceContext dctx, void *handle)
{
  PetscFunctionBegin;
  /* we do error checking here as this routine is an entry-point */
  PetscValidDeviceContext(dctx, 1);
  PetscUseTypeMethod(dctx, getsolverhandle, handle);
  PetscFunctionReturn(PETSC_SUCCESS);
}

static inline PetscErrorCode PetscDeviceContextGetSPARSEHandle_Internal(PetscDeviceContext dctx, void *handle)
{
  PetscFunctionBegin;
  /* we do error checking here as this routine is an entry-point */
  PetscValidDeviceContext(dctx, 1);
  PetscUseTypeMethod(dctx, getsparsehandle, handle);
  PetscFunctionReturn(PETSC_SUCCESS);
}

static inline PetscErrorCode PetscDeviceContextGetStreamHandle_Internal(PetscDeviceContext dctx, void **handle)
{
  PetscFunctionBegin;
  /* we do error checking here as this routine is an entry-point */
  PetscValidDeviceContext(dctx, 1);
  PetscAssertPointer(handle, 2);
  PetscUseTypeMethod(dctx, getstreamhandle, handle);
  PetscFunctionReturn(PETSC_SUCCESS);
}

static inline PetscErrorCode PetscDeviceContextBeginTimer_Internal(PetscDeviceContext dctx)
{
  PetscFunctionBegin;
  /* we do error checking here as this routine is an entry-point */
  PetscValidDeviceContext(dctx, 1);
  PetscUseTypeMethod(dctx, begintimer);
  PetscFunctionReturn(PETSC_SUCCESS);
}

static inline PetscErrorCode PetscDeviceContextEndTimer_Internal(PetscDeviceContext dctx, PetscLogDouble *elapsed)
{
  PetscFunctionBegin;
  /* we do error checking here as this routine is an entry-point */
  PetscValidDeviceContext(dctx, 1);
  PetscAssertPointer(elapsed, 2);
  PetscUseTypeMethod(dctx, endtimer, elapsed);
  PetscFunctionReturn(PETSC_SUCCESS);
}

  #if PetscDefined(HAVE_NVML)
static inline PetscErrorCode PetscDeviceContextGetPower_Internal(PetscDeviceContext dctx, PetscLogDouble *power)
{
  PetscFunctionBegin;
  PetscValidDeviceContext(dctx, 1);
  PetscAssertPointer(power, 2);
  PetscUseTypeMethod(dctx, getpower, power);
  PetscFunctionReturn(PETSC_SUCCESS);
}
  #endif

static inline PetscErrorCode PetscDeviceContextBeginEnergyMeter_Internal(PetscDeviceContext dctx)
{
  PetscFunctionBegin;
  /* we do error checking here as this routine is an entry-point */
  PetscValidDeviceContext(dctx, 1);
  PetscUseTypeMethod(dctx, beginenergymeter);
  PetscFunctionReturn(PETSC_SUCCESS);
}

static inline PetscErrorCode PetscDeviceContextEndEnergyMeter_Internal(PetscDeviceContext dctx, PetscLogDouble *energy)
{
  PetscFunctionBegin;
  /* we do error checking here as this routine is an entry-point */
  PetscValidDeviceContext(dctx, 1);
  PetscAssertPointer(energy, 2);
  PetscUseTypeMethod(dctx, endenergymeter, energy);
  PetscFunctionReturn(PETSC_SUCCESS);
}
#endif /* PETSC_DEVICELANGUAGE_CXX for PetscDeviceContext Internal Functions */

/* note, only does assertion checking in debug mode */
static inline PetscErrorCode PetscDeviceContextGetCurrentContextAssertType_Internal(PetscDeviceContext *dctx, PetscDeviceType type)
{
  PetscFunctionBegin;
  PetscCall(PetscDeviceContextGetCurrentContext(dctx));
  if (PetscDefined(USE_DEBUG)) {
    PetscDeviceType dtype;

    PetscValidDeviceType(type, 2);
    PetscCall(PetscDeviceContextGetDeviceType(*dctx, &dtype));
    PetscCheckCompatibleDeviceTypes(dtype, 1, type, 2);
  } else (void)type;
  PetscFunctionReturn(PETSC_SUCCESS);
}

PETSC_INTERN PetscErrorCode PetscDeviceGetAllocationAlignment_Private(size_t, size_t, PetscBool, size_t *);
#if PetscDefined(DEVICELANGUAGE_CXX)
PETSC_INTERN PetscErrorCode PetscDeviceContextRecordMemoryAccess_Private(PetscDeviceContext, PetscObjectId);
#endif

/* Experimental API -- it will eventually become public */
PETSC_EXTERN PetscErrorCode PetscDeviceRegisterMemory(const void *PETSC_RESTRICT, PetscMemType, size_t);
PETSC_EXTERN PetscErrorCode PetscDeviceGetAttribute(PetscDevice, PetscDeviceAttribute, void *);
#if PetscDefined(DEVICELANGUAGE_CXX)
PETSC_EXTERN PetscErrorCode PetscDeviceContextMarkIntentFromID(PetscDeviceContext, PetscObjectId, PetscMemoryAccessMode, const char name[]);
#endif
// Used for testing purposes, internal use ONLY
PETSC_EXTERN PetscErrorCode PetscGetMarkedObjectMap_Internal(size_t *, PetscObjectId **, PetscMemoryAccessMode **, size_t **, PetscEvent ***);
PETSC_EXTERN PetscErrorCode PetscRestoreMarkedObjectMap_Internal(size_t, PetscObjectId **, PetscMemoryAccessMode **, size_t **, PetscEvent ***);
#if PetscDefined(DEVICELANGUAGE_CXX) && defined(__cplusplus)
namespace
{

inline PetscErrorCode PetscDeviceContextMarkIntentFromID(PetscDeviceContext dctx, PetscObject obj, PetscMemoryAccessMode mode, const char name[])
{
  PetscFunctionBegin;
  PetscCall(PetscDeviceContextMarkIntentFromID(dctx, obj->id, mode, name));
  PetscFunctionReturn(PETSC_SUCCESS);
}

} // anonymous namespace
#endif

PETSC_INTERN PetscErrorCode PetscDeviceContextCreate_HOST(PetscDeviceContext);
#if PetscDefined(HAVE_CUDA)
PETSC_INTERN PetscErrorCode PetscDeviceContextCreate_CUDA(PetscDeviceContext);
#endif
#if PetscDefined(HAVE_HIP)
PETSC_INTERN PetscErrorCode PetscDeviceContextCreate_HIP(PetscDeviceContext);
#endif
#if PetscDefined(HAVE_SYCL)
PETSC_INTERN PetscErrorCode PetscDeviceContextCreate_SYCL(PetscDeviceContext);
#endif

static inline PetscErrorCode PetscDeviceContextSynchronizeIfWithBarrier_Internal(PetscDeviceContext dctx)
{
  PetscStreamType stream_type;

  PetscFunctionBegin;
  PetscCall(PetscDeviceContextGetStreamType(dctx, &stream_type));
  if (stream_type == PETSC_STREAM_DEFAULT_WITH_BARRIER || stream_type == PETSC_STREAM_NONBLOCKING_WITH_BARRIER) PetscCall(PetscDeviceContextSynchronize(dctx));
  PetscFunctionReturn(PETSC_SUCCESS);
}

#if PetscDefined(HAVE_NVML)

  #define PetscCallNVML(...) \
    do { \
      nvmlReturn_t nvmlerr = __VA_ARGS__; \
      PetscCheck(nvmlerr == NVML_SUCCESS, PETSC_COMM_SELF, PETSC_ERR_LIB, "Error in %s, error string: %s", __func__, nvmlErrorString(nvmlerr)); \
    } while (0)

#endif
