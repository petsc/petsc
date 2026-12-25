/*
     Provides the interface functions for vector operations that do NOT have PetscScalar/PetscReal in the signature
   These are the vector functions the user calls.
*/
#include <petsc/private/vecimpl.h> /*I  "petscvec.h"   I*/
#include <petsc/private/deviceimpl.h>

/* Logging support */
PetscClassId  VEC_CLASSID;
PetscLogEvent VEC_View, VEC_Max, VEC_Min, VEC_Dot, VEC_MDot, VEC_TDot;
PetscLogEvent VEC_Norm, VEC_Normalize, VEC_Scale, VEC_Shift, VEC_Copy, VEC_Set, VEC_AXPY, VEC_AYPX, VEC_WAXPY;
PetscLogEvent VEC_MTDot, VEC_MAXPY, VEC_Swap, VEC_AssemblyBegin, VEC_ScatterBegin, VEC_ScatterEnd;
PetscLogEvent VEC_AssemblyEnd, VEC_PointwiseMult, VEC_PointwiseDivide, VEC_Reciprocal, VEC_SetValues, VEC_Load, VEC_SetPreallocateCOO, VEC_SetValuesCOO;
PetscLogEvent VEC_SetRandom, VEC_ReduceArithmetic, VEC_ReduceCommunication, VEC_ReduceBegin, VEC_ReduceEnd, VEC_Ops;
PetscLogEvent VEC_DotNorm2, VEC_AXPBYPCZ;
PetscLogEvent VEC_ViennaCLCopyFromGPU, VEC_ViennaCLCopyToGPU;
PetscLogEvent VEC_CUDACopyFromGPU, VEC_CUDACopyToGPU;
PetscLogEvent VEC_HIPCopyFromGPU, VEC_HIPCopyToGPU;

/*@
  VecStashGetInfo - Gets how many values are currently in the vector stash, i.e. need
  to be communicated to other processors during the `VecAssemblyBegin()`/`VecAssemblyEnd()` process

  Not Collective

  Input Parameter:
. vec - the vector

  Output Parameters:
+ nstash    - the size of the stash
. reallocs  - the number of additional mallocs incurred in building the stash
. bnstash   - the size of the block stash
- breallocs - the number of additional mallocs incurred in building the block stash (from `VecSetValuesBlocked()`)

  Level: advanced

.seealso: [](ch_vectors), `Vec`, `VecAssemblyBegin()`, `VecAssemblyEnd()`, `VecStashSetInitialSize()`, `VecStashView()`
@*/
PetscErrorCode VecStashGetInfo(Vec vec, PetscInt *nstash, PetscInt *reallocs, PetscInt *bnstash, PetscInt *breallocs)
{
  PetscFunctionBegin;
  PetscCall(VecStashGetInfo_Private(&vec->stash, nstash, reallocs));
  PetscCall(VecStashGetInfo_Private(&vec->bstash, bnstash, breallocs));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  VecSetLocalToGlobalMapping - Sets a local numbering to global numbering used
  by the routine `VecSetValuesLocal()` to allow users to insert vector entries
  using a local (per-processor) numbering.

  Logically Collective

  Input Parameters:
+ x       - vector
- mapping - mapping created with `ISLocalToGlobalMappingCreate()` or `ISLocalToGlobalMappingCreateIS()`

  Level: intermediate

  Notes:
  All vectors obtained with `VecDuplicate()` from this vector inherit the same mapping.

  Vectors obtained with `DMCreateGlobaVector()` will often have this attribute attached to the vector so this call is not needed

.seealso: [](ch_vectors), `Vec`, `VecAssemblyBegin()`, `VecAssemblyEnd()`, `VecSetValues()`, `VecSetValuesLocal()`,
           `VecGetLocalToGlobalMapping()`, `VecSetValuesBlockedLocal()`
@*/
PetscErrorCode VecSetLocalToGlobalMapping(Vec x, ISLocalToGlobalMapping mapping)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(x, VEC_CLASSID, 1);
  if (mapping != NULL) PetscValidHeaderSpecific(mapping, IS_LTOGM_CLASSID, 2);
  if (x->ops->setlocaltoglobalmapping != NULL) PetscUseTypeMethod(x, setlocaltoglobalmapping, mapping);
  else PetscCall(PetscLayoutSetISLocalToGlobalMapping(x->map, mapping));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  VecGetLocalToGlobalMapping - Gets the local-to-global numbering set by `VecSetLocalToGlobalMapping()`

  Not Collective

  Input Parameter:
. X - the vector

  Output Parameter:
. mapping - the mapping

  Level: advanced

.seealso: [](ch_vectors), `Vec`, `VecSetValuesLocal()`, `VecSetLocalToGlobalMapping()`
@*/
PetscErrorCode VecGetLocalToGlobalMapping(Vec X, ISLocalToGlobalMapping *mapping)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(X, VEC_CLASSID, 1);
  PetscValidType(X, 1);
  PetscAssertPointer(mapping, 2);
  if (X->ops->getlocaltoglobalmapping != NULL) PetscUseTypeMethod(X, getlocaltoglobalmapping, mapping);
  else *mapping = X->map->mapping;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  VecAssemblyBegin - Begins assembling the vector; that is ensuring all the vector's entries are stored on the correct MPI process. This routine should
  be called after completing all calls to `VecSetValues()`.

  Collective

  Input Parameter:
. vec - the vector

  Level: beginner

.seealso: [](ch_vectors), `Vec`, `VecAssemblyEnd()`, `VecSetValues()`
@*/
PetscErrorCode VecAssemblyBegin(Vec vec)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(vec, VEC_CLASSID, 1);
  PetscValidType(vec, 1);
  PetscCall(PetscOptionsDeprecatedNoObject(PetscObjectComm((PetscObject)vec), ((PetscObject)vec)->prefix, "-vec_view_stash", "-vec_stash_view", "3.26", NULL));
  PetscCall(VecStashViewFromOptions(vec, NULL, "-vec_stash_view"));
  PetscCall(PetscLogEventBegin(VEC_AssemblyBegin, vec, 0, 0, 0));
  PetscTryTypeMethod(vec, assemblybegin);
  PetscCall(PetscLogEventEnd(VEC_AssemblyBegin, vec, 0, 0, 0));
  PetscCall(PetscObjectStateIncrease((PetscObject)vec));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  VecAssemblyEnd - Completes assembling the vector.  This routine should be called after `VecAssemblyBegin()`.

  Collective

  Input Parameter:
. vec - the vector

  Options Database Keys:
+ -vec_view viewer_specification       - Call `VecView()` at the conclusion of `VecAssemblyEnd()`. See `PetscOptionsCreateViewer()` for the values of `viewer_specification`.
- -vec_stash_view viewer_specification - Call `VecStashView()` during `VecAssemblyBegin()`. See `PetscOptionsCreateViewer()` for the values of `viewer_specification`.

  Level: beginner

.seealso: [](ch_vectors), `Vec`, `VecAssemblyBegin()`, `VecSetValues()`, `VecView()`, `VecStashView()`, `VecViewFromOptions()`, `VecStashViewFromOptions()`,
          `PetscObjectViewFromOptions()`
@*/
PetscErrorCode VecAssemblyEnd(Vec vec)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(vec, VEC_CLASSID, 1);
  PetscCall(PetscLogEventBegin(VEC_AssemblyEnd, vec, 0, 0, 0));
  PetscValidType(vec, 1);
  PetscTryTypeMethod(vec, assemblyend);
  PetscCall(PetscLogEventEnd(VEC_AssemblyEnd, vec, 0, 0, 0));
  PetscCall(VecViewFromOptions(vec, NULL, "-vec_view"));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  VecSetPreallocationCOO - set preallocation for a vector using a coordinate format of the entries with global indices

  Collective

  Input Parameters:
+ x     - vector being preallocated
. ncoo  - number of entries
- coo_i - entry indices

  Level: beginner

  Notes:
  This and `VecSetValuesCOO()` provide an alternative API to using `VecSetValues()` to provide vector values.

  This API is particularly efficient for use on GPUs.

  The preallocation is stored in `x` and reused by every later `VecSetValuesCOO()` on `x`; each distinct vector needs its own preallocation.
  Both this routine and `VecSetValuesCOO()` do work proportional to the local size of `x` in addition to `ncoo`, even when `ncoo` is small.
  The interface is therefore most efficient when the COO entries cover most of the local portion of the vector and the vector is assembled repeatedly.

  Entries can be repeated, see `VecSetValuesCOO()`. Negative indices are not allowed unless vector option `VEC_IGNORE_NEGATIVE_INDICES` is set,
  in which case they, along with the corresponding entries in `VecSetValuesCOO()`, are ignored. If vector option `VEC_NO_OFF_PROC_ENTRIES` is set,
  remote entries are ignored, otherwise, they will be properly added or inserted to the vector.

  `coo_i` may be freed immediately after calling this function.

  An alternative, when only accumulating off-process contributions into their owning MPI processes, is to create a `PetscSF` once with
  `PetscSFSetGraphLayout()` and use `PetscSFReduceBegin()` and `PetscSFReduceEnd()`, whose cost scales with the number of off-process contributions.

.seealso: [](ch_vectors), `Vec`, `VecSetValuesCOO()`, `VecSetPreallocationCOOLocal()`, `PetscSFReduceBegin()`, `PetscSFReduceEnd()`
@*/
PetscErrorCode VecSetPreallocationCOO(Vec x, PetscCount ncoo, const PetscInt coo_i[])
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(x, VEC_CLASSID, 1);
  PetscValidType(x, 1);
  if (ncoo) PetscAssertPointer(coo_i, 3);
  PetscCall(PetscLogEventBegin(VEC_SetPreallocateCOO, x, 0, 0, 0));
  PetscCall(PetscLayoutSetUp(x->map));
  if (x->ops->setpreallocationcoo != NULL) {
    PetscUseTypeMethod(x, setpreallocationcoo, ncoo, coo_i);
  } else {
    PetscInt ncoo_i;
    IS       is_coo_i;

    PetscCall(PetscIntCast(ncoo, &ncoo_i));
    PetscCall(ISCreateGeneral(PETSC_COMM_SELF, ncoo_i, coo_i, PETSC_COPY_VALUES, &is_coo_i));
    PetscCall(PetscObjectCompose((PetscObject)x, "__PETSc_coo_i", (PetscObject)is_coo_i));
    PetscCall(ISDestroy(&is_coo_i));
  }
  PetscCall(PetscLogEventEnd(VEC_SetPreallocateCOO, x, 0, 0, 0));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  VecSetPreallocationCOOLocal - set preallocation for vectors using a coordinate format of the entries with local indices

  Collective

  Input Parameters:
+ x     - vector being preallocated
. ncoo  - number of entries
- coo_i - row indices (local numbering; may be modified)

  Level: beginner

  Notes:
  This and `VecSetValuesCOO()` provide an alternative API to using `VecSetValuesLocal()` to provide vector values.

  This API is particularly efficient for use on GPUs.

  The local indices are translated using the local to global mapping, thus `VecSetLocalToGlobalMapping()` must have been
  called prior to this function.

  The indices coo_i may be modified within this function. They might be translated to corresponding global
  indices, but the caller should not rely on them having any specific value after this function returns. The arrays
  can be freed or reused immediately after this function returns.

  Entries can be repeated. Negative indices and remote indices might be allowed. see `VecSetPreallocationCOO()`.

.seealso: [](ch_vectors), `Vec`, `VecSetPreallocationCOO()`, `VecSetValuesCOO()`
@*/
PetscErrorCode VecSetPreallocationCOOLocal(Vec x, PetscCount ncoo, PetscInt coo_i[])
{
  PetscInt               ncoo_i;
  ISLocalToGlobalMapping ltog;

  PetscFunctionBegin;
  PetscValidHeaderSpecific(x, VEC_CLASSID, 1);
  PetscValidType(x, 1);
  if (ncoo) PetscAssertPointer(coo_i, 3);
  PetscCall(PetscIntCast(ncoo, &ncoo_i));
  PetscCall(PetscLayoutSetUp(x->map));
  PetscCall(VecGetLocalToGlobalMapping(x, &ltog));
  if (ltog != NULL) PetscCall(ISLocalToGlobalMappingApply(ltog, ncoo_i, coo_i, coo_i));
  PetscCall(VecSetPreallocationCOO(x, ncoo, coo_i));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  VecSetValuesCOO - set values at once in a vector preallocated using `VecSetPreallocationCOO()`

  Collective

  Input Parameters:
+ x     - vector being set
. coo_v - the value array
- imode - the insert mode

  Level: beginner

  Note:
  This and `VecSetPreallocationCOO() or ``VecSetPreallocationCOOLocal()` provide an alternative API to using `VecSetValues()` to provide vector values.

  This API is particularly efficient for use on GPUs.

  The values must follow the order of the indices prescribed with `VecSetPreallocationCOO()` or `VecSetPreallocationCOOLocal()`.
  When repeated entries are specified in the COO indices the `coo_v` values are first properly summed, regardless of the value of `imode`.
  The imode flag indicates if `coo_v` must be added to the current values of the vector (`ADD_VALUES`) or overwritten (`INSERT_VALUES`).
  With `INSERT_VALUES`, every locally owned entry is overwritten; entries not referenced by any COO index are set to zero.
  `VecAssemblyBegin()` and `VecAssemblyEnd()` do not need to be called after this routine. It automatically handles the assembly process.

.seealso: [](ch_vectors), `Vec`, `VecSetPreallocationCOO()`, `VecSetPreallocationCOOLocal()`, `VecSetValues()`
@*/
PetscErrorCode VecSetValuesCOO(Vec x, const PetscScalar coo_v[], InsertMode imode)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(x, VEC_CLASSID, 1);
  PetscValidType(x, 1);
  PetscValidLogicalCollectiveEnum(x, imode, 3);
  PetscCall(PetscLogEventBegin(VEC_SetValuesCOO, x, 0, 0, 0));
  if (x->ops->setvaluescoo != NULL) {
    PetscUseTypeMethod(x, setvaluescoo, coo_v, imode);
    PetscCall(PetscObjectStateIncrease((PetscObject)x));
  } else {
    IS              is_coo_i;
    const PetscInt *coo_i;
    PetscInt        ncoo;
    PetscMemType    mtype;

    PetscCall(PetscGetMemType(coo_v, &mtype));
    PetscCheck(mtype == PETSC_MEMTYPE_HOST, PetscObjectComm((PetscObject)x), PETSC_ERR_ARG_WRONG, "The basic VecSetValuesCOO() only supports v[] on host");
    PetscCall(PetscObjectQuery((PetscObject)x, "__PETSc_coo_i", (PetscObject *)&is_coo_i));
    PetscCheck(is_coo_i != NULL, PetscObjectComm((PetscObject)x), PETSC_ERR_COR, "Missing coo_i IS");
    PetscCall(ISGetLocalSize(is_coo_i, &ncoo));
    PetscCall(ISGetIndices(is_coo_i, &coo_i));
    if (imode != ADD_VALUES) PetscCall(VecZeroEntries(x));
    PetscCall(VecSetValues(x, ncoo, coo_i, coo_v, ADD_VALUES));
    PetscCall(ISRestoreIndices(is_coo_i, &coo_i));
    PetscCall(VecAssemblyBegin(x));
    PetscCall(VecAssemblyEnd(x));
  }
  PetscCall(PetscLogEventEnd(VEC_SetValuesCOO, x, 0, 0, 0));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode VecPointwiseApply_Private(Vec w, Vec x, Vec y, PetscDeviceContext dctx, PetscLogEvent event, const char async_name[], PetscErrorCode (*const pointwise_op)(Vec, Vec, Vec))
{
  PetscErrorCode (*async_fn)(Vec, Vec, Vec, PetscDeviceContext) = NULL;

  PetscFunctionBegin;
  PetscValidHeaderSpecific(w, VEC_CLASSID, 1);
  PetscValidHeaderSpecific(x, VEC_CLASSID, 2);
  PetscValidHeaderSpecific(y, VEC_CLASSID, 3);
  PetscValidType(w, 1);
  PetscValidType(x, 2);
  PetscValidType(y, 3);
  PetscCheckSameComm(x, 2, y, 3);
  PetscCheckSameComm(y, 3, w, 1);
  VecCheckSameSize(w, 1, x, 2);
  VecCheckSameSize(w, 1, y, 3);
  VecCheckAssembled(x);
  VecCheckAssembled(y);
  PetscCall(VecSetErrorIfLocked(w, 1));
  PetscValidFunction(pointwise_op, 5);

  if (dctx != NULL) PetscCall(PetscObjectQueryFunction((PetscObject)w, async_name, &async_fn));
  if (event) PetscCall(PetscLogEventBegin(event, x, y, w, 0));
  if (async_fn != NULL) PetscCall((*async_fn)(w, x, y, dctx));
  else PetscCall((*pointwise_op)(w, x, y));
  if (event) PetscCall(PetscLogEventEnd(event, x, y, w, 0));
  PetscCall(PetscObjectStateIncrease((PetscObject)w));
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode VecPointwiseMaxAsync_Private(Vec w, Vec x, Vec y, PetscDeviceContext dctx)
{
  PetscFunctionBegin;
  // REVIEW ME: no log event?
  PetscCall(VecPointwiseApply_Private(w, x, y, dctx, 0, VecAsyncFnName(PointwiseMax), w->ops->pointwisemax));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  VecPointwiseMax - Computes the component-wise maximum `w[i] = max(x[i], y[i])`.

  Logically Collective

  Input Parameters:
+ x - the first input vector
- y - the second input vector

  Output Parameter:
. w - the result

  Level: advanced

  Notes:
  Any subset of the `x`, `y`, and `w` may be the same vector.

  For complex numbers compares only the real part

.seealso: [](ch_vectors), `Vec`, `VecPointwiseDivide()`, `VecPointwiseMult()`, `VecPointwiseMin()`, `VecPointwiseMaxAbs()`, `VecMaxPointwiseDivide()`
@*/
PetscErrorCode VecPointwiseMax(Vec w, Vec x, Vec y)
{
  PetscFunctionBegin;
  PetscCall(VecPointwiseMaxAsync_Private(w, x, y, NULL));
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode VecPointwiseMinAsync_Private(Vec w, Vec x, Vec y, PetscDeviceContext dctx)
{
  PetscFunctionBegin;
  // REVIEW ME: no log event?
  PetscCall(VecPointwiseApply_Private(w, x, y, dctx, 0, VecAsyncFnName(PointwiseMin), w->ops->pointwisemin));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  VecPointwiseMin - Computes the component-wise minimum `w[i] = min(x[i], y[i])`.

  Logically Collective

  Input Parameters:
+ x - the first input vector
- y - the second input vector

  Output Parameter:
. w - the result

  Level: advanced

  Notes:
  Any subset of the `x`, `y`, and `w` may be the same vector.

  For complex numbers compares only the real part

.seealso: [](ch_vectors), `Vec`, `VecPointwiseDivide()`, `VecPointwiseMult()`, `VecPointwiseMaxAbs()`, `VecMaxPointwiseDivide()`
@*/
PetscErrorCode VecPointwiseMin(Vec w, Vec x, Vec y)
{
  PetscFunctionBegin;
  PetscCall(VecPointwiseMinAsync_Private(w, x, y, NULL));
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode VecPointwiseMaxAbsAsync_Private(Vec w, Vec x, Vec y, PetscDeviceContext dctx)
{
  PetscFunctionBegin;
  // REVIEW ME: no log event?
  PetscCall(VecPointwiseApply_Private(w, x, y, dctx, 0, VecAsyncFnName(PointwiseMaxAbs), w->ops->pointwisemaxabs));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  VecPointwiseMaxAbs - Computes the component-wise maximum of the absolute values `w[i] = max(abs(x[i]), abs(y[i]))`.

  Logically Collective

  Input Parameters:
+ x - the first input vector
- y - the second input vector

  Output Parameter:
. w - the result

  Level: advanced

  Notes:
  Any subset of the `x`, `y`, and `w` may be the same vector.

.seealso: [](ch_vectors), `Vec`, `VecPointwiseDivide()`, `VecPointwiseMult()`, `VecPointwiseMin()`, `VecPointwiseMax()`, `VecMaxPointwiseDivide()`
@*/
PetscErrorCode VecPointwiseMaxAbs(Vec w, Vec x, Vec y)
{
  PetscFunctionBegin;
  PetscCall(VecPointwiseMaxAbsAsync_Private(w, x, y, NULL));
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode VecPointwiseDivideAsync_Private(Vec w, Vec x, Vec y, PetscDeviceContext dctx)
{
  PetscFunctionBegin;
  PetscCall(VecPointwiseApply_Private(w, x, y, dctx, VEC_PointwiseDivide, VecAsyncFnName(PointwiseDivide), w->ops->pointwisedivide));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  VecPointwiseDivide - Computes the component-wise division `w[i] = x[i] / y[i]`.

  Logically Collective

  Input Parameters:
+ x - the numerator vector
- y - the denominator vector

  Output Parameter:
. w - the result

  Level: advanced

  Notes:
  Any subset of the `x`, `y`, and `w` may be the same vector.

  If a particular `y[i]` is zero and `x[i]` is also zero, `w[i]` is set to one. If instead `x[i]` is not zero, then `w[i]` is zero.

.seealso: [](ch_vectors), `Vec`, `VecPointwiseMult()`, `VecPointwiseMax()`, `VecPointwiseMin()`, `VecPointwiseMaxAbs()`, `VecMaxPointwiseDivide()`
@*/
PetscErrorCode VecPointwiseDivide(Vec w, Vec x, Vec y)
{
  PetscFunctionBegin;
  PetscCall(VecPointwiseDivideAsync_Private(w, x, y, NULL));
  PetscFunctionReturn(PETSC_SUCCESS);
}

#define VEC_POINTWISE_SIGN_LOOP(y, x, n, func) \
  PetscPragmaSIMD \
  for (PetscInt i = 0; i < (n); i++) (y)[i] = func(PetscRealPart((x)[i]))

#define VEC_POINTWISE_SIGN_DISPATCH(y, x, n, sign_type) \
  do { \
    switch (sign_type) { \
    case VEC_SIGN_ZERO_TO_ZERO: \
      VEC_POINTWISE_SIGN_LOOP(y, x, n, VecSignZeroToZero_Private); \
      break; \
    case VEC_SIGN_ZERO_TO_SIGNED_ZERO: \
      VEC_POINTWISE_SIGN_LOOP(y, x, n, VecSignZeroToSignedZero_Private); \
      break; \
    case VEC_SIGN_ZERO_TO_SIGNED_UNIT: \
      VEC_POINTWISE_SIGN_LOOP(y, x, n, VecSignZeroToSignedUnit_Private); \
      break; \
    default: \
      PetscUnreachable(); \
    } \
  } while (0)

PetscErrorCode VecPointwiseSignAsync_Private(Vec y, Vec x, VecSignMode sign_type, PetscDeviceContext dctx)
{
  PetscOffloadMask mask;
  PetscBool        is_host;
  PetscErrorCode (*async_fn)(Vec, Vec, VecSignMode, PetscDeviceContext) = NULL;

  PetscFunctionBegin;
  PetscValidHeaderSpecific(y, VEC_CLASSID, 1);
  PetscValidHeaderSpecific(x, VEC_CLASSID, 2);
  PetscValidType(y, 1);
  PetscValidType(x, 2);
  VecCheckSameSize(y, 1, x, 2);
  VecCheckAssembled(x);
  VecCheckAssembled(y);
  PetscCall(VecSetErrorIfLocked(y, 1));

  PetscCall(VecGetOffloadMask(x, &mask));
  is_host = PetscOffloadHost(mask) == PETSC_TRUE ? PETSC_TRUE : PETSC_FALSE;
  if (is_host == PETSC_FALSE) PetscCall(PetscObjectQueryFunction((PetscObject)y, VEC_ASYNC_FN_NAME("PointwiseSign"), &async_fn));
  if (async_fn != NULL) PetscCall((*async_fn)(y, x, sign_type, dctx));
  else {
    PetscInt n;

    PetscCall(VecGetLocalSize(y, &n));
    if (y == x) {
      PetscScalar *_y;

      PetscCall(VecGetArray(y, &_y));
      VEC_POINTWISE_SIGN_DISPATCH(_y, _y, n, sign_type);
      PetscCall(VecRestoreArray(y, &_y));
    } else {
      PetscScalar       *_y;
      const PetscScalar *_x;

      PetscCall(VecGetArrayWrite(y, &_y));
      PetscCall(VecGetArrayRead(x, &_x));
      VEC_POINTWISE_SIGN_DISPATCH(_y, _x, n, sign_type);
      PetscCall(VecRestoreArrayRead(x, &_x));
      PetscCall(VecRestoreArrayWrite(y, &_y));
    }
  }
  PetscCall(PetscObjectStateIncrease((PetscObject)y));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  VecPointwiseSign - Computes the component-wise sign `y[i] = sign(x[i])`.

  Logically Collective

  Input Parameters:
+ x         - the input vector
- sign_type - `VecSignMode` indicating how the function should map zero values.

  Output Parameter:
. y - the sign vector of `x`

  Level: beginner

.seealso: [](ch_vectors), `Vec`, `VecSignMode`
@*/
PetscErrorCode VecPointwiseSign(Vec y, Vec x, VecSignMode sign_type)
{
  PetscFunctionBegin;
  PetscCall(VecPointwiseSignAsync_Private(y, x, sign_type, NULL));
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode VecPointwiseMultAsync_Private(Vec w, Vec x, Vec y, PetscDeviceContext dctx)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(w, VEC_CLASSID, 1);
  PetscCall(VecPointwiseApply_Private(w, x, y, dctx, VEC_PointwiseMult, VecAsyncFnName(PointwiseMult), w->ops->pointwisemult));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  VecPointwiseMult - Computes the component-wise multiplication `w[i] = x[i] * y[i]`.

  Logically Collective

  Input Parameters:
+ x - the first vector
- y - the second vector

  Output Parameter:
. w - the result

  Level: advanced

  Note:
  Any subset of the `x`, `y`, and `w` may be the same vector.

.seealso: [](ch_vectors), `Vec`, `VecPointwiseDivide()`, `VecPointwiseMax()`, `VecPointwiseMin()`, `VecPointwiseMaxAbs()`, `VecMaxPointwiseDivide()`
@*/
PetscErrorCode VecPointwiseMult(Vec w, Vec x, Vec y)
{
  PetscFunctionBegin;
  PetscCall(VecPointwiseMultAsync_Private(w, x, y, NULL));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  VecDuplicate - Creates a new vector of the same type as an existing vector.

  Collective

  Input Parameter:
. v - a vector to mimic

  Output Parameter:
. newv - location to put new vector

  Level: beginner

  Notes:
  `VecDuplicate()` DOES NOT COPY the vector entries, but rather allocates storage
  for the new vector.  Use `VecCopy()` to copy a vector.

  PETSc `Vec` always have all zero entries when created with `VecDuplicate()` until routines such as `VecSet()` or `VecSetValues()`
  are used to change the values. There is no reason to call `VecZeroEntries()` after creation.

  Use `VecDestroy()` to free the space. Use `VecDuplicateVecs()` to get several
  vectors.

.seealso: [](ch_vectors), `Vec`, `VecDestroy()`, `VecDuplicateVecs()`, `VecCreate()`, `VecCopy()`
@*/
PetscErrorCode VecDuplicate(Vec v, Vec *newv)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(v, VEC_CLASSID, 1);
  PetscAssertPointer(newv, 2);
  PetscValidType(v, 1);
  PetscUseTypeMethod(v, duplicate, newv);
#if PetscDefined(HAVE_DEVICE)
  if (v->boundtocpu == PETSC_TRUE && v->bindingpropagates == PETSC_TRUE) {
    PetscCall(VecSetBindingPropagates(*newv, PETSC_TRUE));
    PetscCall(VecBindToCPU(*newv, PETSC_TRUE));
  }
#endif
  PetscCall(PetscObjectStateIncrease((PetscObject)*newv));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  VecDestroy - Destroys a vector.

  Collective

  Input Parameter:
. v - the vector

  Level: beginner

.seealso: [](ch_vectors), `Vec`, `VecCreate()`, `VecDuplicate()`, `VecDestroyVecs()`
@*/
PetscErrorCode VecDestroy(Vec *v)
{
  PetscFunctionBegin;
  PetscAssertPointer(v, 1);
  if (*v == NULL) PetscFunctionReturn(PETSC_SUCCESS);
  PetscValidHeaderSpecific(*v, VEC_CLASSID, 1);
  if (--((PetscObject)*v)->refct > 0) {
    *v = NULL;
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  PetscCall(PetscObjectSAWsViewOff((PetscObject)*v));
  /* destroy the internal part */
  PetscTryTypeMethod(*v, destroy);
  PetscCall(PetscFree((*v)->defaultrandtype));
  /* destroy the external/common part */
  PetscCall(PetscLayoutDestroy(&(*v)->map));
  PetscCall(PetscHeaderDestroy(v));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  VecDuplicateVecs - Creates several vectors of the same type as an existing vector.

  Collective

  Input Parameters:
+ m - the number of vectors to obtain
- v - a vector to mimic

  Output Parameter:
. V - location to put pointer to array of vectors

  Level: intermediate

  Notes:
  Use `VecDestroyVecs()` to free the space. Use `VecDuplicate()` to form a single
  vector.

  PETSc `Vec` always have all zero entries when created with `VecDuplicateVecs()` until routines such as `VecSet()` or `VecSetValues()`
  are used to change the values. There is no reason to call `VecZeroEntries()` after creation.

  Some implementations ensure that the arrays accessed by each vector are contiguous in memory. Certain `VecMDot()` and `VecMAXPY()`
  implementations utilize this property to use BLAS 2 operations for higher efficiency. This is especially useful in `KSPGMRES`, see
  `KSPGMRESSetPreAllocateVectors()`.

  Fortran Note:
.vb
  Vec, pointer :: V(:)
.ve

.seealso: [](ch_vectors), `Vec`, [](ch_fortran), `VecDestroyVecs()`, `VecDuplicate()`, `VecCreate()`, `VecMDot()`, `VecMAXPY()`, `KSPGMRES`,
          `KSPGMRESSetPreAllocateVectors()`
@*/
PetscErrorCode VecDuplicateVecs(Vec v, PetscInt m, Vec *V[])
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(v, VEC_CLASSID, 1);
  PetscAssertPointer(V, 3);
  PetscValidType(v, 1);
  PetscUseTypeMethod(v, duplicatevecs, m, V);
#if PetscDefined(HAVE_VIENNACL) || PetscDefined(HAVE_CUDA) || PetscDefined(HAVE_HIP)
  if (v->boundtocpu == PETSC_TRUE && v->bindingpropagates == PETSC_TRUE) {
    for (PetscInt i = 0; i < m; i++) {
      /* Since ops->duplicatevecs might itself propagate the value of boundtocpu,
       * avoid unnecessary overhead by only calling VecBindToCPU() if the vector isn't already bound. */
      if ((*V)[i]->boundtocpu == PETSC_FALSE) {
        PetscCall(VecSetBindingPropagates((*V)[i], PETSC_TRUE));
        PetscCall(VecBindToCPU((*V)[i], PETSC_TRUE));
      }
    }
  }
#endif
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  VecDestroyVecs - Frees a block of vectors obtained with `VecDuplicateVecs()`.

  Collective

  Input Parameters:
+ m  - the number of vectors previously obtained, if zero no vectors are destroyed
- vv - pointer to pointer to array of vector pointers, if `NULL` no vectors are destroyed

  Level: intermediate

.seealso: [](ch_vectors), `Vec`, [](ch_fortran), `VecDuplicateVecs()`
@*/
PetscErrorCode VecDestroyVecs(PetscInt m, Vec *vv[])
{
  PetscFunctionBegin;
  PetscAssertPointer(vv, 2);
  PetscCheck(m >= 0, PETSC_COMM_SELF, PETSC_ERR_ARG_OUTOFRANGE, "Trying to destroy negative number of vectors %" PetscInt_FMT, m);
  if (!m || *vv == NULL) {
    *vv = NULL;
    PetscFunctionReturn(PETSC_SUCCESS);
  }
  PetscValidHeaderSpecific(**vv, VEC_CLASSID, 2);
  PetscValidType(**vv, 2);
  PetscCall((*(**vv)->ops->destroyvecs)(m, *vv));
  *vv = NULL;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  VecViewFromOptions - View a vector based on values in the options database

  Collective

  Input Parameters:
+ A    - the vector
. obj  - optional object that provides the options prefix for this viewing, use `NULL` to use the prefix of `A`
- name - command line option

  Options Database Key:
. -name viewer_specification - See `PetscOptionsCreateViewer()` for the values of `viewer_specification`

  Level: intermediate

  Note:
  This checks the options database, creates the viewer on-the-fly, uses it and then destroys it. Hence it should not be called in heavily used routines,
  rather `PetscOptionsCreateViewer()` should be used to construct the viewer once which can then be utilized in the heavily used routine.

.seealso: [](ch_vectors), `Vec`, `VecView()`, `PetscObjectViewFromOptions()`, `PetscOptionsCreateViewer()`, `VecCreate()`
@*/
PetscErrorCode VecViewFromOptions(Vec A, PeOp PetscObject obj, const char name[])
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(A, VEC_CLASSID, 1);
  PetscCall(PetscObjectViewFromOptions((PetscObject)A, obj, name));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  VecView - Views a vector object.

  Collective

  Input Parameters:
+ vec    - the vector
- viewer - an optional `PetscViewer` visualization context

  Options Database Key:
. -vec_view viewer_specification - Call `VecView()` at the conclusion of `VecAssemblyEnd()`. See `PetscOptionsCreateViewer()` for the values of `viewer_specification`.

  Level: beginner

  Notes:
  The available visualization contexts include
+     `PETSC_VIEWER_STDOUT_SELF` - for sequential vectors
.     `PETSC_VIEWER_STDOUT_WORLD` - for parallel vectors created on `PETSC_COMM_WORLD`
-     `PETSC_VIEWER_STDOUT`_(comm) - for parallel vectors created on MPI communicator comm

  You can change the format the vector is printed using the
  option `PetscViewerPushFormat()`.

  The user can open alternative viewers with
+    `PetscViewerASCIIOpen()` - Outputs vector to a specified file
.    `PetscViewerBinaryOpen()` - Outputs vector in binary to a
  specified file; corresponding input uses `VecLoad()`
.    `PetscViewerDrawOpen()` - Outputs vector to an X window display
.    `PetscViewerSocketOpen()` - Outputs vector to Socket viewer
-    `PetscViewerHDF5Open()` - Outputs vector to HDF5 file viewer

  The user can call `PetscViewerPushFormat()` to specify the output
  format of ASCII printed objects (when using `PETSC_VIEWER_STDOUT_SELF`,
  `PETSC_VIEWER_STDOUT_WORLD` and `PetscViewerASCIIOpen()`).  Available formats include
+    `PETSC_VIEWER_DEFAULT` - default, prints vector contents
.    `PETSC_VIEWER_ASCII_MATLAB` - prints vector contents in MATLAB format
.    `PETSC_VIEWER_ASCII_INDEX` - prints vector contents, including indices of vector elements
-    `PETSC_VIEWER_ASCII_COMMON` - prints vector contents, using a
  format common among all vector types

  `VecViewFromOptions()` provides an alternative to this routine that only views the vector if the requested value
  is provided in the options database.

  You can pass any number of vector objects, or other PETSc objects to the same viewer.

  In the debugger you can do call `VecView`(v,0) to display the vector. (The same holds for any PETSc object viewer).

  Notes for binary viewer:
  If you pass multiple vectors to a binary viewer you can read them back in the same order
  with `VecLoad()`.

  If the blocksize of the vector is greater than one then you must provide a unique prefix to
  the vector with `PetscObjectSetOptionsPrefix`((`PetscObject`)vec,"uniqueprefix"); BEFORE calling `VecView()` on the
  vector to be stored and then set that same unique prefix on the vector that you pass to `VecLoad()`. The blocksize
  information is stored in an ASCII file with the same name as the binary file plus a ".info" appended to the
  filename. If you copy the binary file, make sure you copy the associated .info file with it.

  See the manual page for `VecLoad()` on the exact format the binary viewer stores
  the values in the file.

  Notes for HDF5 Viewer:
  The name of the `Vec` (given with `PetscObjectSetName()` is the name that is used
  for the object in the HDF5 file. If you wish to store the same Vec into multiple
  datasets in the same file (typically with different values), you must change its
  name each time before calling the `VecView()`. To load the same vector,
  the name of the Vec object passed to `VecLoad()` must be the same.

  If the block size of the vector is greater than 1 then it is used as the first dimension in the HDF5 array.
  If the function `PetscViewerHDF5SetBaseDimension2()`is called then even if the block size is one it will
  be used as the first dimension in the HDF5 array (that is the HDF5 array will always be two dimensional)
  See also `PetscViewerHDF5SetTimestep()` which adds an additional complication to reading and writing `Vec`
  with the HDF5 viewer.

.seealso: [](ch_vectors), `Vec`, `VecViewFromOptions()`, `PetscViewerASCIIOpen()`, `PetscViewerDrawOpen()`, `PetscDrawLGCreate()`,
          `PetscViewerSocketOpen()`, `PetscViewerBinaryOpen()`, `VecLoad()`, `PetscViewerCreate()`,
          `PetscRealView()`, `PetscScalarView()`, `PetscIntView()`, `PetscViewerHDF5SetTimestep()`, `PetscOptionsCreateViewer()`
@*/
PetscErrorCode VecView(Vec vec, PetscViewer viewer)
{
  PetscBool         isascii;
  PetscViewerFormat format;
  PetscMPIInt       size;

  PetscFunctionBegin;
  PetscValidHeaderSpecific(vec, VEC_CLASSID, 1);
  PetscValidType(vec, 1);
  VecCheckAssembled(vec);
  if (viewer == NULL) PetscCall(PetscViewerASCIIGetStdout(PetscObjectComm((PetscObject)vec), &viewer));
  PetscValidHeaderSpecific(viewer, PETSC_VIEWER_CLASSID, 2);
  PetscCall(PetscViewerGetFormat(viewer, &format));
  PetscCallMPI(MPI_Comm_size(PetscObjectComm((PetscObject)vec), &size));
  if (size == 1 && format == PETSC_VIEWER_LOAD_BALANCE) PetscFunctionReturn(PETSC_SUCCESS);

  PetscCheck(!vec->stash.n && !vec->bstash.n, PETSC_COMM_SELF, PETSC_ERR_ARG_WRONGSTATE, "Must call VecAssemblyBegin/End() before viewing this vector");

  PetscCall(PetscObjectTypeCompare((PetscObject)viewer, PETSCVIEWERASCII, &isascii));
  if (isascii == PETSC_TRUE) {
    PetscInt rows, bs;

    PetscCall(PetscObjectPrintClassNamePrefixType((PetscObject)vec, viewer));
    if (format == PETSC_VIEWER_ASCII_INFO || format == PETSC_VIEWER_ASCII_INFO_DETAIL) {
      PetscCall(PetscViewerASCIIPushTab(viewer));
      PetscCall(VecGetSize(vec, &rows));
      PetscCall(VecGetBlockSize(vec, &bs));
      if (bs != 1) {
        PetscCall(PetscViewerASCIIPrintf(viewer, "length=%" PetscInt_FMT ", bs=%" PetscInt_FMT "\n", rows, bs));
      } else {
        PetscCall(PetscViewerASCIIPrintf(viewer, "length=%" PetscInt_FMT "\n", rows));
      }
      PetscCall(PetscViewerASCIIPopTab(viewer));
    }
  }
  PetscCall(VecLockReadPush(vec));
  PetscCall(PetscLogEventBegin(VEC_View, vec, viewer, 0, 0));
  if ((format == PETSC_VIEWER_NATIVE || format == PETSC_VIEWER_LOAD_BALANCE) && vec->ops->viewnative != NULL) {
    PetscUseTypeMethod(vec, viewnative, viewer);
  } else {
    PetscUseTypeMethod(vec, view, viewer);
  }
  PetscCall(VecLockReadPop(vec));
  PetscCall(PetscLogEventEnd(VEC_View, vec, viewer, 0, 0));
  PetscFunctionReturn(PETSC_SUCCESS);
}

#if PetscDefined(USE_DEBUG)
  #include <../src/sys/totalview/tv_data_display.h>
PETSC_UNUSED static int TV_display_type(const struct _p_Vec *v)
{
  const PetscScalar *values;
  char               type[32];

  TV_add_row("Local rows", "int", &v->map->n);
  TV_add_row("Global rows", "int", &v->map->N);
  TV_add_row("Typename", TV_ascii_string_type, ((PetscObject)v)->type_name);
  PetscCall(VecGetArrayRead((Vec)v, &values));
  PetscCall(PetscSNPrintf(type, 32, "double[%" PetscInt_FMT "]", v->map->n));
  TV_add_row("values", type, values);
  PetscCall(VecRestoreArrayRead((Vec)v, &values));
  return TV_format_OK;
}
#endif

/*@
  VecViewNative - Views a vector object with the original type specific viewer

  Collective

  Input Parameters:
+ vec    - the vector
- viewer - an optional `PetscViewer` visualization context

  Level: developer

  Note:
  This can be used with, for example, vectors obtained with `DMCreateGlobalVector()` for a `DMDA` to display the vector
  in the PETSc storage format (each MPI process values follow the previous MPI processes) instead of the "natural" grid
  ordering.

.seealso: [](ch_vectors), `Vec`, `PetscViewerASCIIOpen()`, `PetscViewerDrawOpen()`, `PetscDrawLGCreate()`, `VecView()`,
          `PetscViewerSocketOpen()`, `PetscViewerBinaryOpen()`, `VecLoad()`, `PetscViewerCreate()`,
          `PetscRealView()`, `PetscScalarView()`, `PetscIntView()`, `PetscViewerHDF5SetTimestep()`
@*/
PetscErrorCode VecViewNative(Vec vec, PetscViewer viewer)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(vec, VEC_CLASSID, 1);
  PetscValidType(vec, 1);
  if (viewer == NULL) PetscCall(PetscViewerASCIIGetStdout(PetscObjectComm((PetscObject)vec), &viewer));
  PetscValidHeaderSpecific(viewer, PETSC_VIEWER_CLASSID, 2);
  PetscUseTypeMethod(vec, viewnative, viewer);
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  VecGetSize - Returns the global number of elements of the vector.

  Not Collective

  Input Parameter:
. x - the vector

  Output Parameter:
. size - the global length of the vector

  Level: beginner

.seealso: [](ch_vectors), `Vec`, `VecGetLocalSize()`
@*/
PetscErrorCode VecGetSize(Vec x, PetscInt *size)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(x, VEC_CLASSID, 1);
  PetscAssertPointer(size, 2);
  PetscValidType(x, 1);
  PetscUseTypeMethod(x, getsize, size);
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  VecGetLocalSize - Returns the number of elements of the vector stored
  in local memory (that is on this MPI process)

  Not Collective

  Input Parameter:
. x - the vector

  Output Parameter:
. size - the length of the local piece of the vector

  Level: beginner

.seealso: [](ch_vectors), `Vec`, `VecGetSize()`
@*/
PetscErrorCode VecGetLocalSize(Vec x, PetscInt *size)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(x, VEC_CLASSID, 1);
  PetscAssertPointer(size, 2);
  PetscValidType(x, 1);
  PetscUseTypeMethod(x, getlocalsize, size);
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  VecGetOwnershipRange - Returns the range of indices owned by
  this process. The vector is laid out with the
  first `n1` elements on the first processor, next `n2` elements on the
  second, etc.  For certain parallel layouts this range may not be
  well defined.

  Not Collective

  Input Parameter:
. x - the vector

  Output Parameters:
+ low  - the first local element, pass in `NULL` if not interested
- high - one more than the last local element, pass in `NULL` if not interested

  Level: beginner

  Notes:
  If the `Vec` was obtained from a `DM` with `DMCreateGlobalVector()`, then the range values are determined by the specific `DM`.

  If the `Vec` was created directly the range values are determined by the local size passed to `VecSetSizes()` or `VecCreateMPI()`.
  If `PETSC_DECIDE` was passed as the local size, then the vector uses default values for the range using `PetscSplitOwnership()`.

  The high argument is one more than the last element stored locally.

  For certain `DM`, such as `DMDA`, it is better to use `DM` specific routines, such as `DMDAGetGhostCorners()`, to determine
  the local values in the vector.

.seealso: [](ch_vectors), `Vec`, `MatGetOwnershipRange()`, `MatGetOwnershipRanges()`, `VecGetOwnershipRanges()`, `PetscSplitOwnership()`,
          `VecSetSizes()`, `VecCreateMPI()`, `PetscLayout`, `DMDAGetGhostCorners()`, `DM`
@*/
PetscErrorCode VecGetOwnershipRange(Vec x, PetscInt *low, PetscInt *high)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(x, VEC_CLASSID, 1);
  PetscValidType(x, 1);
  if (low != NULL) PetscAssertPointer(low, 2);
  if (high != NULL) PetscAssertPointer(high, 3);
  if (low != NULL) *low = x->map->rstart;
  if (high != NULL) *high = x->map->rend;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  VecGetOwnershipRanges - Returns the range of indices owned by EACH processor,
  The vector is laid out with the
  first `n1` elements on the first processor, next `n2` elements on the
  second, etc.  For certain parallel layouts this range may not be
  well defined.

  Not Collective

  Input Parameter:
. x - the vector

  Output Parameter:
. ranges - array of length `size` + 1 with the start and end+1 for each process

  Level: beginner

  Notes:
  If the `Vec` was obtained from a `DM` with `DMCreateGlobalVector()`, then the range values are determined by the specific `DM`.

  If the `Vec` was created directly the range values are determined by the local size passed to `VecSetSizes()` or `VecCreateMPI()`.
  If `PETSC_DECIDE` was passed as the local size, then the vector uses default values for the range using `PetscSplitOwnership()`.

  The high argument is one more than the last element stored locally.

  For certain `DM`, such as `DMDA`, it is better to use `DM` specific routines, such as `DMDAGetGhostCorners()`, to determine
  the local values in the vector.

  The high argument is one more than the last element stored locally.

  If `ranges` are used after all vectors that share the ranges has been destroyed, then the program will crash accessing `ranges`.

  Fortran Note:
  The argument `ranges` must be declared as
.vb
  PetscInt, pointer :: ranges(:)
.ve
  and you have to return it with a call to `VecRestoreOwnershipRanges()` when no longer needed

.seealso: [](ch_vectors), `Vec`, `MatGetOwnershipRange()`, `MatGetOwnershipRanges()`, `VecGetOwnershipRange()`, `PetscSplitOwnership()`,
          `VecSetSizes()`, `VecCreateMPI()`, `PetscLayout`, `DMDAGetGhostCorners()`, `DM`
@*/
PetscErrorCode VecGetOwnershipRanges(Vec x, const PetscInt *ranges[])
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(x, VEC_CLASSID, 1);
  PetscValidType(x, 1);
  PetscCall(PetscLayoutGetRanges(x->map, ranges));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  VecSetOption - Sets an option for controlling a vector's behavior with `VecSetValues()` and related routines

  Collective

  Input Parameters:
+ x    - the vector
. op   - the `VecOption`
- flag - turn the option on or off

  Level: intermediate

.seealso: [](ch_vectors), `Vec`, `VecSetValues()`, `VecOption`, `MatSetOption()`
@*/
PetscErrorCode VecSetOption(Vec x, VecOption op, PetscBool flag)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(x, VEC_CLASSID, 1);
  PetscValidType(x, 1);
  PetscTryTypeMethod(x, setoption, op, flag);
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* Default routines for obtaining and releasing; */
/* may be used by any implementation */
PetscErrorCode VecDuplicateVecs_Default(Vec w, PetscInt m, Vec *V[])
{
  PetscFunctionBegin;
  PetscCheck(m > 0, PETSC_COMM_SELF, PETSC_ERR_ARG_OUTOFRANGE, "m must be > 0: m = %" PetscInt_FMT, m);
  PetscCall(PetscMalloc1(m, V));
  for (PetscInt i = 0; i < m; i++) PetscCall(VecDuplicate(w, *V + i));
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode VecDestroyVecs_Default(PetscInt m, Vec v[])
{
  PetscFunctionBegin;
  PetscAssertPointer(v, 2);
  for (PetscInt i = 0; i < m; i++) PetscCall(VecDestroy(&v[i]));
  PetscCall(PetscFree(v));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  VecResetArray - Resets a vector to use its default memory. Call this
  after the use of `VecPlaceArray()`.

  Not Collective

  Input Parameter:
. vec - the vector

  Level: developer

.seealso: [](ch_vectors), `Vec`, `VecGetArray()`, `VecRestoreArray()`, `VecReplaceArray()`, `VecPlaceArray()`
@*/
PetscErrorCode VecResetArray(Vec vec)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(vec, VEC_CLASSID, 1);
  PetscValidType(vec, 1);
  PetscUseTypeMethod(vec, resetarray);
  PetscCall(PetscObjectStateIncrease((PetscObject)vec));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  VecLoad - Loads a vector that has been stored in binary or HDF5 format
  with `VecView()`.

  Collective

  Input Parameters:
+ vec    - the newly loaded vector, this needs to have been created with `VecCreate()` or
           some related function before the call to `VecLoad()`.
- viewer - binary file viewer, obtained from `PetscViewerBinaryOpen()` or
           HDF5 file viewer, obtained from `PetscViewerHDF5Open()`

  Level: intermediate

  Notes:
  Defaults to the standard `VECSEQ` or `VECMPI`, if you want some other type of `Vec` call `VecSetFromOptions()`
  before calling this.

  The input file must contain the full global vector, as
  written by the routine `VecView()`.

  If the type or size of `vec` is not set before a call to `VecLoad()`, PETSc
  sets the type and the local and global sizes based on the vector it is reading in. If type and/or
  sizes are already set, then the same are used.

  If using the binary viewer and the blocksize of the vector is greater than one then you must provide a unique prefix to
  the vector with `PetscObjectSetOptionsPrefix`((`PetscObject`)vec,"uniqueprefix"); BEFORE calling `VecView()` on the
  vector to be stored and then set that same unique prefix on the vector that you pass to VecLoad(). The blocksize
  information is stored in an ASCII file with the same name as the binary file plus a ".info" appended to the
  filename. If you copy the binary file, make sure you copy the associated .info file with it.

  If using HDF5, you must assign the `Vec` the same name as was used in the Vec
  that was stored in the file using `PetscObjectSetName()`. Otherwise you will
  get the error message: "Cannot H5DOpen2() with `Vec` name NAMEOFOBJECT".

  If the HDF5 file contains a two dimensional array the first dimension is treated as the block size
  in loading the vector. Hence, for example, using MATLAB notation h5create('vector.dat','/Test_Vec',[27 1]);
  will load a vector of size 27 and block size 27 thus resulting in all 27 entries being on the first process of
  vectors communicator and the rest of the processes having zero entries

  Notes for advanced users when using the binary viewer:
  Most users should not need to know the details of the binary storage
  format, since `VecLoad()` and `VecView()` completely hide these details.
  But for anyone who's interested, the standard binary vector storage
  format is
.vb
     PetscInt    VEC_FILE_CLASSID
     PetscInt    number of rows
     PetscScalar *values of all entries
.ve

  In addition, PETSc automatically uses byte swapping to work on all machines; the files
  are written ALWAYS using big-endian ordering. On small-endian machines the numbers
  are converted to the small-endian format when they are read in from the file.
  See PetscBinaryRead() and PetscBinaryWrite() to see how this may be done.

.seealso: [](ch_vectors), `Vec`, `PetscViewerBinaryOpen()`, `VecView()`, `MatLoad()`
@*/
PetscErrorCode VecLoad(Vec vec, PetscViewer viewer)
{
  PetscViewerFormat format;

  PetscFunctionBegin;
  PetscValidHeaderSpecific(vec, VEC_CLASSID, 1);
  PetscValidHeaderSpecific(viewer, PETSC_VIEWER_CLASSID, 2);
  PetscCheckSameComm(vec, 1, viewer, 2);

  PetscCall(VecSetErrorIfLocked(vec, 1));
  if (((PetscObject)vec)->type_name == NULL && vec->ops->create == NULL) PetscCall(VecSetType(vec, VECSTANDARD));
  PetscCall(PetscLogEventBegin(VEC_Load, viewer, 0, 0, 0));
  PetscCall(PetscViewerGetFormat(viewer, &format));
  if (format == PETSC_VIEWER_NATIVE && vec->ops->loadnative != NULL) {
    PetscUseTypeMethod(vec, loadnative, viewer);
  } else {
    PetscUseTypeMethod(vec, load, viewer);
  }
  PetscCall(PetscLogEventEnd(VEC_Load, viewer, 0, 0, 0));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  VecReciprocal - Replaces each component of a vector by its reciprocal.

  Logically Collective

  Input Parameter:
. vec - the vector

  Output Parameter:
. vec - the vector reciprocal

  Level: intermediate

  Note:
  Vector entries with value 0.0 are not changed

.seealso: [](ch_vectors), `Vec`, `VecLog()`, `VecExp()`, `VecSqrtAbs()`
@*/
PetscErrorCode VecReciprocal(Vec vec)
{
  PetscFunctionBegin;
  PetscCall(VecReciprocalAsync_Private(vec, NULL));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  VecSetOperation - Allows the user to override a particular vector operation.

  Logically Collective; No Fortran Support

  Input Parameters:
+ vec - The vector to modify
. op  - The name of the operation
- f   - The function that provides the operation.

  Level: advanced

  Example Usage:
.vb
  // some new VecView() implementation, must have the same signature as the function it seeks
  // to replace
  PetscErrorCode UserVecView(Vec x, PetscViewer viewer)
  {
    PetscFunctionBeginUser;
    // ...
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  // Create a VECMPI which has a pre-defined VecView() implementation
  VecCreateMPI(comm, n, N, &x);
  // Calls the VECMPI implementation for VecView()
  VecView(x, viewer);

  VecSetOperation(x, VECOP_VIEW, (PetscErrorCodeFn *)UserVecView);
  // Now calls UserVecView()
  VecView(x, viewer);
.ve

  Notes:
  `f` may be `NULL` to remove the operation from `vec`. Depending on the operation this may be
  allowed, however some always expect a valid function. In these cases an error will be raised
  when calling the interface routine in question.

  See `VecOperation` for an up-to-date list of override-able operations. The operations listed
  there have the form `VECOP_<OPERATION>`, where `<OPERATION>` is the suffix (in all capital
  letters) of the public interface routine (e.g., `VecView()` -> `VECOP_VIEW`).

  Overriding a particular `Vec`'s operation has no affect on any other `Vec`s past, present,
  or future. The user should also note that overriding a method is "destructive"; the previous
  method is not retained in any way.

  Each function MUST return `PETSC_SUCCESS` on success and
  nonzero on failure.

.seealso: [](ch_vectors), `Vec`, `VecCreate()`, `VecGetOperation()`, `MatSetOperation()`, `MatShellSetOperation()`
@*/
PetscErrorCode VecSetOperation(Vec vec, VecOperation op, PetscErrorCodeFn *f)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(vec, VEC_CLASSID, 1);
  if (op == VECOP_VIEW && vec->ops->viewnative == NULL) {
    vec->ops->viewnative = vec->ops->view;
  } else if (op == VECOP_LOAD && vec->ops->loadnative == NULL) {
    vec->ops->loadnative = vec->ops->load;
  }
  ((PetscErrorCodeFn **)vec->ops)[(int)op] = f;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  VecStashSetInitialSize - sets the sizes of the vec-stash, that is
  used during the assembly process to store values that belong to
  other processors.

  Not Collective, different processes can have different size stashes

  Input Parameters:
+ vec   - the vector
. size  - the initial size of the stash.
- bsize - the initial size of the block-stash(if used).

  Options Database Keys:
+ -vecstash_initial_size size or size0,size1,...,sizep-1           - set initial size
- -vecstash_block_initial_size bsize or bsize0,bsize1,...,bsizep-1 - set initial block size

  Level: intermediate

  Notes:
  The block-stash is used for values set with `VecSetValuesBlocked()` while
  the stash is used for values set with `VecSetValues()`

  Run with the option -info and look for output of the form
  VecAssemblyBegin_MPIXXX:Stash has MM entries, uses nn mallocs.
  to determine the appropriate value, MM, to use for size and
  VecAssemblyBegin_MPIXXX:Block-Stash has BMM entries, uses nn mallocs.
  to determine the value, BMM to use for bsize

  PETSc attempts to smartly manage the stash size so there is little likelihood setting a
  a specific value here will affect performance

.seealso: [](ch_vectors), `Vec`, `VecSetBlockSize()`, `VecSetValues()`, `VecSetValuesBlocked()`, `VecStashView()`
@*/
PetscErrorCode VecStashSetInitialSize(Vec vec, PetscInt size, PetscInt bsize)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(vec, VEC_CLASSID, 1);
  PetscCall(VecStashSetInitialSize_Private(&vec->stash, size));
  PetscCall(VecStashSetInitialSize_Private(&vec->bstash, bsize));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  VecSetRandom - Sets all components of a vector to random numbers.

  Logically Collective

  Input Parameters:
+ x    - the vector
- rctx - the random number context, formed by `PetscRandomCreate()`, or use `NULL` and it will create one internally.

  Output Parameter:
. x - the vector

  Example of Usage:
.vb
     PetscRandomCreate(PETSC_COMM_WORLD,&rctx);
     VecSetRandom(x,rctx);
     PetscRandomDestroy(&rctx);
.ve

  Level: intermediate

.seealso: [](ch_vectors), `Vec`, `VecSet()`, `VecSetValues()`, `PetscRandomCreate()`, `PetscRandomDestroy()`
@*/
PetscErrorCode VecSetRandom(Vec x, PetscRandom rctx)
{
  PetscRandom randObj = NULL;

  PetscFunctionBegin;
  PetscValidHeaderSpecific(x, VEC_CLASSID, 1);
  if (rctx != NULL) PetscValidHeaderSpecific(rctx, PETSC_RANDOM_CLASSID, 2);
  PetscValidType(x, 1);
  VecCheckAssembled(x);
  PetscCall(VecSetErrorIfLocked(x, 1));

  if (rctx == NULL) {
    PetscCall(PetscRandomCreate(PetscObjectComm((PetscObject)x), &randObj));
    PetscCall(PetscRandomSetType(randObj, x->defaultrandtype));
    PetscCall(PetscRandomSetFromOptions(randObj));
    rctx = randObj;
  }

  PetscCall(PetscLogEventBegin(VEC_SetRandom, x, rctx, 0, 0));
  PetscUseTypeMethod(x, setrandom, rctx);
  PetscCall(PetscLogEventEnd(VEC_SetRandom, x, rctx, 0, 0));

  PetscCall(PetscRandomDestroy(&randObj));
  PetscCall(PetscObjectStateIncrease((PetscObject)x));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  VecSetRandomGaussian - Fills a vector with Gaussian random values of the given mean and standard deviation.

  Collective

  Input Parameters:
+ v       - the vector to fill
. rng     - PETSc random number generator
. mean    - desired mean of the Gaussian samples
- std_dev - desired standard deviation

  Level: advanced

  Note:
  For complex builds where `PetscScalar` is complex the imaginary part of all the vector entries is zero

  Developer Note:
  Uses the Box-Muller transform to generate normally distributed random numbers
  from uniform random numbers. Handles edge cases where uniform random values
  approach 0 or 1.

.seealso: [](ch_vectors), [](ch_da), `PetscDA`, `PetscRandom`, `PetscRandomSetInterval()`, `VecSetRandom()`
@*/
PetscErrorCode VecSetRandomGaussian(Vec v, PetscRandom rng, PetscReal mean, PetscReal std_dev)
{
  PetscInt        n;
  PetscScalar    *array;
  PetscReal       u1, u2;
  PetscReal       gauss_sample1, gauss_sample2, magnitude, theta;
  const PetscReal min_uniform     = PETSC_MACHINE_EPSILON;
  const PetscInt  max_retry_count = 100;

  PetscFunctionBegin;
  PetscValidHeaderSpecific(v, VEC_CLASSID, 1);
  PetscValidHeaderSpecific(rng, PETSC_RANDOM_CLASSID, 2);
  PetscValidLogicalCollectiveReal(v, mean, 3);
  PetscValidLogicalCollectiveReal(v, std_dev, 4);
  PetscCheck(PetscIsInfOrNanReal(mean) == PETSC_FALSE, PETSC_COMM_SELF, PETSC_ERR_ARG_OUTOFRANGE, "Mean must be a finite real number");
  PetscCheck(std_dev >= 0.0, PETSC_COMM_SELF, PETSC_ERR_ARG_OUTOFRANGE, "Standard deviation must be non-negative, got %g", (double)std_dev);
  PetscCheck(PetscIsInfOrNanReal(std_dev) == PETSC_FALSE, PETSC_COMM_SELF, PETSC_ERR_ARG_OUTOFRANGE, "Standard deviation must be a finite real number");

  PetscCall(VecGetLocalSize(v, &n));
  if (n == 0) PetscFunctionReturn(PETSC_SUCCESS);

  if (std_dev == 0.0) {
    PetscCall(VecSet(v, mean));
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  PetscCall(VecGetArrayWrite(v, &array));

  /*
    Generate Gaussian-distributed random values using the Box-Muller transform.
    This transform converts pairs of uniform random variables U1, U2 ~ Uniform(0,1)
    into pairs of independent standard normal variables Z0, Z1 ~ N(0,1):
      Z0 = sqrt(-2 * ln(U1)) * cos(2pi * U2)
      Z1 = sqrt(-2 * ln(U1)) * sin(2pi * U2)
    Then scale and shift to get desired mean and standard deviation.
  */
  for (PetscInt i = 0; i < n; i += 2) {
    PetscInt retry_count = 0;

    /*
      Generate U1 and ensure it's not too close to 0 to avoid log(0) singularity.
      Add retry limit to prevent infinite loops in case of RNG failure.
    */
    do {
      PetscCall(PetscRandomGetValueReal(rng, &u1));
      retry_count++;
      PetscCheck(retry_count < max_retry_count, PETSC_COMM_SELF, PETSC_ERR_LIB, "Random number generator failed to produce valid values after %" PetscInt_FMT " attempts", (PetscInt)max_retry_count);
    } while (u1 < min_uniform);

    PetscCall(PetscRandomGetValueReal(rng, &u2));

    /*
      Apply Box-Muller transform:
      - magnitude: sqrt(-2 * ln(U1)) represents the radial distance from origin
      - theta: 2pi * U2 represents the angle uniformly distributed on [0, 2pi]
      - Converting from polar to Cartesian coordinates yields two independent samples
    */
    magnitude     = PetscSqrtReal(-2.0 * PetscLogReal(u1));
    theta         = 2.0 * PETSC_PI * u2;
    gauss_sample1 = magnitude * PetscCosReal(theta);
    gauss_sample2 = magnitude * PetscSinReal(theta);

    /* Scale and shift to achieve desired mean and standard deviation */
    array[i] = mean + std_dev * gauss_sample1;
    if (i + 1 < n) array[i + 1] = mean + std_dev * gauss_sample2;
  }

  PetscCall(VecRestoreArrayWrite(v, &array));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  VecZeroEntries - puts a `0.0` in each element of a vector

  Logically Collective

  Input Parameter:
. vec - The vector

  Level: beginner

  Note:
  If the norm of the vector is known to be zero then this skips the unneeded zeroing process

.seealso: [](ch_vectors), `Vec`, `VecCreate()`, `VecSetOptionsPrefix()`, `VecSet()`, `VecSetValues()`
@*/
PetscErrorCode VecZeroEntries(Vec vec)
{
  PetscFunctionBegin;
  PetscCall(VecSet(vec, 0));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*
  VecSetTypeFromOptions_Private - Sets the type of vector from user options. Defaults to a PETSc sequential vector on one
  processor and a PETSc MPI vector on more than one processor.

  Collective

  Input Parameter:
. vec - The vector

  Level: intermediate

.seealso: [](ch_vectors), `Vec`, `VecSetFromOptions()`, `VecSetType()`
*/
static PetscErrorCode VecSetTypeFromOptions_Private(Vec vec, PetscOptionItems PetscOptionsObject)
{
  PetscBool   opt;
  VecType     defaultType;
  char        typeName[256];
  PetscMPIInt size;

  PetscFunctionBegin;
  if (((PetscObject)vec)->type_name != NULL) defaultType = ((PetscObject)vec)->type_name;
  else {
    PetscCallMPI(MPI_Comm_size(PetscObjectComm((PetscObject)vec), &size));
    if (size > 1) defaultType = VECMPI;
    else defaultType = VECSEQ;
  }

  PetscCall(VecRegisterAll());
  PetscCall(PetscOptionsFList("-vec_type", "Vector type", "VecSetType", VecList, defaultType, typeName, sizeof(typeName), &opt));
  if (opt == PETSC_TRUE) PetscCall(VecSetType(vec, typeName));
  else PetscCall(VecSetType(vec, defaultType));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  VecSetFromOptions - Configures the vector from the options database.

  Collective

  Input Parameter:
. vec - The vector

  Options Database Key:
. -vec_type type - set the vector type, see `VecType`

  Level: beginner

  Notes:
  To see all options, run your program with the -help option.

  Must be called after `VecCreate()` but before the vector is used.

.seealso: [](ch_vectors), `Vec`, `VecCreate()`, `VecSetOptionsPrefix()`, `VecType`
@*/
PetscErrorCode VecSetFromOptions(Vec vec)
{
  PetscBool flg;
  PetscInt  bind_below = 0;

  PetscFunctionBegin;
  PetscValidHeaderSpecific(vec, VEC_CLASSID, 1);

  PetscObjectOptionsBegin((PetscObject)vec);
  /* Handle vector type options */
  PetscCall(VecSetTypeFromOptions_Private(vec, PetscOptionsObject));

  /* Handle specific vector options */
  PetscTryTypeMethod(vec, setfromoptions, PetscOptionsObject);

  /* Bind to CPU if below a user-specified size threshold.
   * This perhaps belongs in the options for the GPU Vec types, but VecBindToCPU() does nothing when called on non-GPU types,
   * and putting it here makes is more maintainable than duplicating this for all. */
  PetscCall(PetscOptionsInt("-vec_bind_below", "Set the size threshold (in local entries) below which the Vec is bound to the CPU", "VecBindToCPU", bind_below, &bind_below, &flg));
  if (flg == PETSC_TRUE && vec->map->n < bind_below) PetscCall(VecBindToCPU(vec, PETSC_TRUE));

  /* process any options handlers added with PetscObjectAddOptionsHandler() */
  PetscCall(PetscObjectProcessOptionsHandlers((PetscObject)vec, PetscOptionsObject));
  PetscOptionsEnd();
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  VecSetSizes - Sets the local and global sizes, and checks to determine compatibility of the sizes

  Collective

  Input Parameters:
+ v - the vector
. n - the local size (or `PETSC_DECIDE` to have it set)
- N - the global size (or `PETSC_DETERMINE` to have it set)

  Level: intermediate

  Notes:
  `N` cannot be `PETSC_DETERMINE` if `n` is `PETSC_DECIDE`

  If one processor calls this with `N` of `PETSC_DETERMINE` then all processors must, otherwise the program will hang.

  If `n` is not `PETSC_DECIDE`, then the value determines the `PetscLayout` of the vector and the ranges returned by
  `VecGetOwnershipRange()` and `VecGetOwnershipRanges()`

.seealso: [](ch_vectors), `Vec`, `VecCreate()`, `VecCreateSeq()`, `VecCreateMPI()`, `VecGetSize()`, `PetscSplitOwnership()`, `PetscLayout`,
          `VecGetOwnershipRange()`, `VecGetOwnershipRanges()`, `MatSetSizes()`
@*/
PetscErrorCode VecSetSizes(Vec v, PetscInt n, PetscInt N)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(v, VEC_CLASSID, 1);
  if (N >= 0) {
    PetscValidLogicalCollectiveInt(v, N, 3);
    PetscCheck(n <= N, PETSC_COMM_SELF, PETSC_ERR_ARG_INCOMP, "Local size %" PetscInt_FMT " cannot be larger than global size %" PetscInt_FMT, n, N);
  }
  PetscCheck(!(v->map->n >= 0 || v->map->N >= 0) || !(v->map->n != n || v->map->N != N), PETSC_COMM_SELF, PETSC_ERR_SUP, "Cannot change/reset vector sizes to %" PetscInt_FMT " local %" PetscInt_FMT " global after previously setting them to %" PetscInt_FMT " local %" PetscInt_FMT " global", n, N,
             v->map->n, v->map->N);
  v->map->n = n;
  v->map->N = N;
  PetscTryTypeMethod(v, create);
  v->ops->create = NULL;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  VecSetBlockSize - Sets the block size for future calls to `VecSetValuesBlocked()`
  and `VecSetValuesBlockedLocal()`.

  Logically Collective

  Input Parameters:
+ v  - the vector
- bs - the blocksize

  Level: advanced

  Note:
  All vectors obtained by `VecDuplicate()` inherit the same blocksize.

  Vectors obtained with `DMCreateGlobalVector()` and `DMCreateLocalVector()` generally already have a blocksize set based on the state of the `DM`

.seealso: [](ch_vectors), `Vec`, `VecSetValuesBlocked()`, `VecSetLocalToGlobalMapping()`, `VecGetBlockSize()`
@*/
PetscErrorCode VecSetBlockSize(Vec v, PetscInt bs)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(v, VEC_CLASSID, 1);
  PetscValidLogicalCollectiveInt(v, bs, 2);
  PetscCall(PetscLayoutSetBlockSize(v->map, bs));
  v->bstash.bs = bs; /* use the same blocksize for the vec's block-stash */
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  VecGetBlockSize - Gets the blocksize for the vector, i.e. what is used for `VecSetValuesBlocked()`
  and `VecSetValuesBlockedLocal()`.

  Not Collective

  Input Parameter:
. v - the vector

  Output Parameter:
. bs - the blocksize

  Level: advanced

  Note:
  All vectors obtained by `VecDuplicate()` inherit the same blocksize.

.seealso: [](ch_vectors), `Vec`, `VecSetValuesBlocked()`, `VecSetLocalToGlobalMapping()`, `VecSetBlockSize()`
@*/
PetscErrorCode VecGetBlockSize(Vec v, PetscInt *bs)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(v, VEC_CLASSID, 1);
  PetscAssertPointer(bs, 2);
  PetscCall(PetscLayoutGetBlockSize(v->map, bs));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  VecSetOptionsPrefix - Sets the prefix used for searching for all
  `Vec` options in the database.

  Logically Collective

  Input Parameters:
+ v      - the `Vec` context
- prefix - the prefix to prepend to all option names

  Level: advanced

  Note:
  A hyphen (-) must NOT be given at the beginning of the prefix name.
  The first character of all runtime options is AUTOMATICALLY the hyphen.

.seealso: [](ch_vectors), `Vec`, `VecSetFromOptions()`
@*/
PetscErrorCode VecSetOptionsPrefix(Vec v, const char prefix[])
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(v, VEC_CLASSID, 1);
  PetscCall(PetscObjectSetOptionsPrefix((PetscObject)v, prefix));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  VecAppendOptionsPrefix - Appends to the prefix used for searching for all
  `Vec` options in the database.

  Logically Collective

  Input Parameters:
+ v      - the `Vec` context
- prefix - the prefix to prepend to all option names

  Level: advanced

  Note:
  A hyphen (-) must NOT be given at the beginning of the prefix name.
  The first character of all runtime options is AUTOMATICALLY the hyphen.

.seealso: [](ch_vectors), `Vec`, `VecGetOptionsPrefix()`
@*/
PetscErrorCode VecAppendOptionsPrefix(Vec v, const char prefix[])
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(v, VEC_CLASSID, 1);
  PetscCall(PetscObjectAppendOptionsPrefix((PetscObject)v, prefix));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  VecGetOptionsPrefix - Sets the prefix used for searching for all
  Vec options in the database.

  Not Collective

  Input Parameter:
. v - the `Vec` context

  Output Parameter:
. prefix - pointer to the prefix string used

  Level: advanced

.seealso: [](ch_vectors), `Vec`, `VecAppendOptionsPrefix()`
@*/
PetscErrorCode VecGetOptionsPrefix(Vec v, const char *prefix[])
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(v, VEC_CLASSID, 1);
  PetscCall(PetscObjectGetOptionsPrefix((PetscObject)v, prefix));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  VecGetState - Gets a snapshot of the state of a `Vec`

  Not Collective

  Input Parameter:
. v - the vector

  Output Parameter:
. state - the vector state

  Level: developer

  Note:
  The snapshot includes the vector object id and state. Use `VecStateCompare()` to determine whether two snapshots are the same, or `VecStateCompareUpdate()` to compare and update a saved snapshot.

.seealso: [](ch_vectors), `Vec`, `VecState`, `VecStateCompare()`, `VecStateCompareUpdate()`, `VecStateInvalidate()`, `PetscObjectStateGet()`, `PetscObjectGetId()`
@*/
PetscErrorCode VecGetState(Vec v, VecState *state)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(v, VEC_CLASSID, 1);
  PetscAssertPointer(state, 2);
  state->id    = ((PetscObject)v)->id;
  state->state = ((PetscObject)v)->state;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  VecStateCompare - Compares two vector state snapshots

  Not Collective

  Input Parameters:
+ state1 - the first vector state
- state2 - the second vector state

  Output Parameter:
. same - `PETSC_TRUE` if the vector object id and state are the same, `PETSC_FALSE` otherwise

  Level: developer

.seealso: [](ch_vectors), `Vec`, `VecState`, `VecGetState()`, `VecStateCompareUpdate()`, `VecStateInvalidate()`
@*/
PetscErrorCode VecStateCompare(VecState state1, VecState state2, PetscBool *same)
{
  PetscFunctionBegin;
  PetscAssertPointer(same, 3);
  *same = (PetscBool)(state1.id == state2.id && state1.state == state2.state);
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  VecStateCompareUpdate - Compares a vector with a state snapshot, then updates the snapshot

  Not Collective

  Input Parameter:
. v - the vector

  Input/Output Parameter:
. state - the vector state snapshot to compare with and update

  Output Parameter:
. same - `PETSC_TRUE` if the vector state matched the snapshot before it was updated, `PETSC_FALSE` otherwise

  Level: developer

.seealso: [](ch_vectors), `Vec`, `VecState`, `VecGetState()`, `VecStateCompare()`, `VecStateInvalidate()`
@*/
PetscErrorCode VecStateCompareUpdate(Vec v, VecState *state, PetscBool *same)
{
  VecState current;

  PetscFunctionBegin;
  PetscValidHeaderSpecific(v, VEC_CLASSID, 1);
  PetscAssertPointer(state, 2);
  PetscAssertPointer(same, 3);
  PetscCall(VecGetState(v, &current));
  PetscCall(VecStateCompare(current, *state, same));
  *state = current;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  VecSetUp - Sets up the internal vector data structures for the later use.

  Collective

  Input Parameter:
. v - the `Vec` context

  Level: advanced

  Notes:
  For basic use of the `Vec` classes the user need not explicitly call
  `VecSetUp()`, since these actions will happen automatically.

.seealso: [](ch_vectors), `Vec`, `VecCreate()`, `VecDestroy()`
@*/
PetscErrorCode VecSetUp(Vec v)
{
  PetscMPIInt size;

  PetscFunctionBegin;
  PetscValidHeaderSpecific(v, VEC_CLASSID, 1);
  PetscCheck(v->map->n >= 0 || v->map->N >= 0, PETSC_COMM_SELF, PETSC_ERR_ARG_WRONGSTATE, "Sizes not set");
  if (((PetscObject)v)->type_name == NULL) {
    PetscCallMPI(MPI_Comm_size(PetscObjectComm((PetscObject)v), &size));
    if (size == 1) PetscCall(VecSetType(v, VECSEQ));
    else PetscCall(VecSetType(v, VECMPI));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*
    These currently expose the PetscScalar/PetscReal in updating the
    cached norm. If we push those down into the implementation these
    will become independent of PetscScalar/PetscReal
*/

PetscErrorCode VecCopyAsync_Private(Vec x, Vec y, PetscDeviceContext dctx)
{
  PetscBool flgs[4];
  PetscReal norms[4] = {0.0, 0.0, 0.0, 0.0};

  PetscFunctionBegin;
  PetscValidHeaderSpecific(x, VEC_CLASSID, 1);
  PetscValidHeaderSpecific(y, VEC_CLASSID, 2);
  PetscValidType(x, 1);
  PetscValidType(y, 2);
  if (x == y) PetscFunctionReturn(PETSC_SUCCESS);
  VecCheckSameLocalSize(x, 1, y, 2);
  VecCheckAssembled(x);
  PetscCall(VecSetErrorIfLocked(y, 2));

#if !PetscDefined(USE_MIXED_PRECISION)
  for (PetscInt i = 0; i < 4; i++) PetscCall(PetscObjectComposedDataGetReal((PetscObject)x, NormIds[i], norms[i], flgs[i]));
#endif

  PetscCall(PetscLogEventBegin(VEC_Copy, x, y, 0, 0));
#if PetscDefined(USE_MIXED_PRECISION)
  extern PetscErrorCode VecGetArray(Vec, double **);
  extern PetscErrorCode VecRestoreArray(Vec, double **);
  extern PetscErrorCode VecGetArray(Vec, float **);
  extern PetscErrorCode VecRestoreArray(Vec, float **);
  extern PetscErrorCode VecGetArrayRead(Vec, const double **);
  extern PetscErrorCode VecRestoreArrayRead(Vec, const double **);
  extern PetscErrorCode VecGetArrayRead(Vec, const float **);
  extern PetscErrorCode VecRestoreArrayRead(Vec, const float **);
  if ((((PetscObject)x)->precision == PETSC_PRECISION_SINGLE) && (((PetscObject)y)->precision == PETSC_PRECISION_DOUBLE)) {
    PetscInt     i, n;
    const float *xx;
    double      *yy;
    PetscCall(VecGetArrayRead(x, &xx));
    PetscCall(VecGetArray(y, &yy));
    PetscCall(VecGetLocalSize(x, &n));
    for (i = 0; i < n; i++) yy[i] = xx[i];
    PetscCall(VecRestoreArrayRead(x, &xx));
    PetscCall(VecRestoreArray(y, &yy));
  } else if ((((PetscObject)x)->precision == PETSC_PRECISION_DOUBLE) && (((PetscObject)y)->precision == PETSC_PRECISION_SINGLE)) {
    PetscInt      i, n;
    float        *yy;
    const double *xx;
    PetscCall(VecGetArrayRead(x, &xx));
    PetscCall(VecGetArray(y, &yy));
    PetscCall(VecGetLocalSize(x, &n));
    for (i = 0; i < n; i++) yy[i] = (float)xx[i];
    PetscCall(VecRestoreArrayRead(x, &xx));
    PetscCall(VecRestoreArray(y, &yy));
  } else PetscUseTypeMethod(x, copy, y);
#else
  VecMethodDispatch(x, dctx, VecAsyncFnName(Copy), copy, (Vec, Vec, PetscDeviceContext), y);
#endif

  PetscCall(PetscObjectStateIncrease((PetscObject)y));
#if !PetscDefined(USE_MIXED_PRECISION)
  for (PetscInt i = 0; i < 4; i++) {
    if (flgs[i] == PETSC_TRUE) PetscCall(PetscObjectComposedDataSetReal((PetscObject)y, NormIds[i], norms[i]));
  }
#endif

  PetscCall(PetscLogEventEnd(VEC_Copy, x, y, 0, 0));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  VecCopy - Copies a vector `y = x`

  Logically Collective

  Input Parameter:
. x - the vector

  Output Parameter:
. y - the copy

  Level: beginner

  Note:
  For default parallel PETSc vectors, both `x` and `y` must be distributed in
  the same manner; local copies are done.

  Developer Notes:
  `PetscCheckSameTypeAndComm`(x,1,y,2) is not used on these vectors because we allow one
  of the vectors to be sequential and one to be parallel so long as both have the same
  local sizes. This is used in some internal functions in PETSc.

.seealso: [](ch_vectors), `Vec`, `VecDuplicate()`
@*/
PetscErrorCode VecCopy(Vec x, Vec y)
{
  PetscFunctionBegin;
  PetscCall(VecCopyAsync_Private(x, y, NULL));
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode VecSwapAsync_Private(Vec x, Vec y, PetscDeviceContext dctx)
{
  PetscReal normxs[4], normys[4];
  PetscBool flgxs[4], flgys[4];

  PetscFunctionBegin;
  PetscValidHeaderSpecific(x, VEC_CLASSID, 1);
  PetscValidHeaderSpecific(y, VEC_CLASSID, 2);
  PetscValidType(x, 1);
  PetscValidType(y, 2);
  PetscCheckSameComm(x, 1, y, 2);
  VecCheckSameSize(x, 1, y, 2);
  VecCheckAssembled(x);
  VecCheckAssembled(y);
  PetscCall(VecSetErrorIfLocked(x, 1));
  PetscCall(VecSetErrorIfLocked(y, 2));

  for (PetscInt i = 0; i < 4; i++) {
    PetscCall(PetscObjectComposedDataGetReal((PetscObject)x, NormIds[i], normxs[i], flgxs[i]));
    PetscCall(PetscObjectComposedDataGetReal((PetscObject)y, NormIds[i], normys[i], flgys[i]));
  }

  PetscCall(PetscLogEventBegin(VEC_Swap, x, y, 0, 0));
  VecMethodDispatch(x, dctx, VecAsyncFnName(Swap), swap, (Vec, Vec, PetscDeviceContext), y);
  PetscCall(PetscLogEventEnd(VEC_Swap, x, y, 0, 0));

  PetscCall(PetscObjectStateIncrease((PetscObject)x));
  PetscCall(PetscObjectStateIncrease((PetscObject)y));
  for (PetscInt i = 0; i < 4; i++) {
    if (flgxs[i] == PETSC_TRUE) PetscCall(PetscObjectComposedDataSetReal((PetscObject)y, NormIds[i], normxs[i]));
    if (flgys[i] == PETSC_TRUE) PetscCall(PetscObjectComposedDataSetReal((PetscObject)x, NormIds[i], normys[i]));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}
/*@
  VecSwap - Swaps the values between two vectors, `x` and `y`.

  Logically Collective

  Input Parameters:
+ x - the first vector
- y - the second vector

  Level: advanced

.seealso: [](ch_vectors), `Vec`, `VecSet()`
@*/
PetscErrorCode VecSwap(Vec x, Vec y)
{
  PetscFunctionBegin;
  PetscCall(VecSwapAsync_Private(x, y, NULL));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  VecStashViewFromOptions - Processes command line options to determine if/how a `VecStash` object is to be viewed.

  Collective

  Input Parameters:
+ obj  - the `Vec` containing a stash
. bobj - optional other object that provides the options prefix, pass `NULL` to use the options prefix of `obj`
- name - option to activate viewing

  Options Database Key:
. -name viewer_specification - See `PetscOptionsCreateViewer()` for the values of `viewer_specification`

  Level: intermediate

  Note:
  This checks the options database, creates the viewer on-the-fly, uses it and then destroys it. Hence it should not be called in heavily used routines,
  rather `PetscOptionsCreateViewer()` should be used to construct the viewer once which can then be utilized in the heavily used routine.

  Developer Notes:
  This cannot use `PetscObjectViewFromOptions()` because it takes a `Vec` as an argument but does not use `VecView()`

.seealso: [](ch_vectors), `Vec`, `VecStashView()`, `VecStashSetInitialSize()`, `PetscOptionsCreateViewer()`
@*/
PetscErrorCode VecStashViewFromOptions(Vec obj, PetscObject bobj, const char name[])
{
  PetscViewer       viewer;
  PetscBool         flg;
  PetscViewerFormat format;
  char             *prefix;

  PetscFunctionBegin;
  prefix = bobj != NULL ? bobj->prefix : ((PetscObject)obj)->prefix;
  PetscCall(PetscOptionsCreateViewer(PetscObjectComm((PetscObject)obj), ((PetscObject)obj)->options, prefix, name, &viewer, &format, &flg));
  if (flg == PETSC_TRUE) {
    PetscCall(PetscViewerPushFormat(viewer, format));
    PetscCall(VecStashView(obj, viewer));
    PetscCall(PetscViewerPopFormat(viewer));
    PetscCall(PetscViewerDestroy(&viewer));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  VecStashView - Prints the entries in the vector stash and block stash.

  Collective

  Input Parameters:
+ v      - the vector
- viewer - the viewer

  Level: advanced

.seealso: [](ch_vectors), `Vec`, `VecSetBlockSize()`, `VecSetValues()`, `VecSetValuesBlocked()`
@*/
PetscErrorCode VecStashView(Vec v, PetscViewer viewer)
{
  PetscMPIInt rank;
  PetscInt    i;
  PetscBool   match;
  VecStash   *s;
  PetscScalar val;

  PetscFunctionBegin;
  PetscValidHeaderSpecific(v, VEC_CLASSID, 1);
  PetscValidHeaderSpecific(viewer, PETSC_VIEWER_CLASSID, 2);
  PetscCheckSameComm(v, 1, viewer, 2);

  PetscCall(PetscObjectTypeCompare((PetscObject)viewer, PETSCVIEWERASCII, &match));
  PetscCheck(match == PETSC_TRUE, PETSC_COMM_SELF, PETSC_ERR_SUP, "Stash viewer only works with ASCII viewer not %s", ((PetscObject)v)->type_name);
  PetscCall(PetscViewerASCIIUseTabs(viewer, PETSC_FALSE));
  PetscCallMPI(MPI_Comm_rank(PetscObjectComm((PetscObject)v), &rank));
  s = &v->bstash;

  /* print block stash */
  PetscCall(PetscViewerASCIIPushSynchronized(viewer));
  PetscCall(PetscViewerASCIISynchronizedPrintf(viewer, "[%d]Vector Block stash size %" PetscInt_FMT " block size %" PetscInt_FMT "\n", rank, s->n, s->bs));
  for (i = 0; i < s->n; i++) {
    PetscCall(PetscViewerASCIISynchronizedPrintf(viewer, "[%d] Element %" PetscInt_FMT " ", rank, s->idx[i]));
    for (PetscInt j = 0; j < s->bs; j++) {
      val = s->array[i * s->bs + j];
#if PetscDefined(USE_COMPLEX)
      PetscCall(PetscViewerASCIISynchronizedPrintf(viewer, "(%18.16e %18.16e) ", (double)PetscRealPart(val), (double)PetscImaginaryPart(val)));
#else
      PetscCall(PetscViewerASCIISynchronizedPrintf(viewer, "%18.16e ", (double)val));
#endif
    }
    PetscCall(PetscViewerASCIISynchronizedPrintf(viewer, "\n"));
  }
  PetscCall(PetscViewerFlush(viewer));

  s = &v->stash;

  /* print basic stash */
  PetscCall(PetscViewerASCIISynchronizedPrintf(viewer, "[%d]Vector stash size %" PetscInt_FMT "\n", rank, s->n));
  for (i = 0; i < s->n; i++) {
    val = s->array[i];
#if PetscDefined(USE_COMPLEX)
    PetscCall(PetscViewerASCIISynchronizedPrintf(viewer, "[%d] Element %" PetscInt_FMT " (%18.16e %18.16e) ", rank, s->idx[i], (double)PetscRealPart(val), (double)PetscImaginaryPart(val)));
#else
    PetscCall(PetscViewerASCIISynchronizedPrintf(viewer, "[%d] Element %" PetscInt_FMT " %18.16e\n", rank, s->idx[i], (double)val));
#endif
  }
  PetscCall(PetscViewerFlush(viewer));
  PetscCall(PetscViewerASCIIPopSynchronized(viewer));
  PetscCall(PetscViewerASCIIUseTabs(viewer, PETSC_TRUE));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  PetscOptionsGetVec - Gets a `Vec` from the options database as an array of real values

  Collective

  Input Parameters:
+ options - the options database, or `NULL` for the default global one
. prefix  - an option prefix, or `NULL`
- key     - the option name (must include the leading `-`)

  Output Parameters:
+ v   - the vector to fill in on option match; unchanged if the option is not found
- set - `PETSC_TRUE` if the option was found (may be `NULL`)

  Level: intermediate

  Note:
  The option value is read as an array of `PetscReal` of length equal to the global size of `v`; each MPI process
  copies the entries corresponding to its local ownership range into `v`.

.seealso: `Vec`, `PetscOptionsGetRealArray()`, `PetscOptionsGetInt()`, `PetscOptionsGetReal()`, `VecView()`
@*/
PetscErrorCode PetscOptionsGetVec(PetscOptions options, const char prefix[], const char key[], Vec v, PetscBool *set)
{
  PetscInt     i, N, rstart, rend;
  PetscScalar *xx;
  PetscReal   *xreal;
  PetscBool    iset;

  PetscFunctionBegin;
  PetscCall(VecGetOwnershipRange(v, &rstart, &rend));
  PetscCall(VecGetSize(v, &N));
  PetscCall(PetscCalloc1(N, &xreal));
  PetscCall(PetscOptionsGetRealArray(options, prefix, key, xreal, &N, &iset));
  if (iset == PETSC_TRUE) {
    PetscCall(VecGetArray(v, &xx));
    for (i = rstart; i < rend; i++) xx[i - rstart] = xreal[i];
    PetscCall(VecRestoreArray(v, &xx));
  }
  PetscCall(PetscFree(xreal));
  if (set != NULL) *set = iset;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  VecGetLayout - get `PetscLayout` describing a vector layout

  Not Collective

  Input Parameter:
. x - the vector

  Output Parameter:
. map - the layout

  Level: developer

  Note:
  The layout determines what vector elements are contained on each MPI process

.seealso: [](ch_vectors), `PetscLayout`, `Vec`, `VecGetSize()`, `VecGetOwnershipRange()`, `VecGetOwnershipRanges()`
@*/
PetscErrorCode VecGetLayout(Vec x, PetscLayout *map)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(x, VEC_CLASSID, 1);
  PetscAssertPointer(map, 2);
  *map = x->map;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  VecSetLayout - set `PetscLayout` describing vector layout

  Not Collective

  Input Parameters:
+ x   - the vector
- map - the layout

  Level: developer

  Note:
  It is normally only valid to replace the layout with a layout known to be equivalent.

.seealso: [](ch_vectors), `Vec`, `PetscLayout`, `VecGetLayout()`, `VecGetSize()`, `VecGetOwnershipRange()`, `VecGetOwnershipRanges()`
@*/
PetscErrorCode VecSetLayout(Vec x, PetscLayout map)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(x, VEC_CLASSID, 1);
  PetscCall(PetscLayoutReference(map, &x->map));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  VecFlag - set infinity into the local part of the vector on any subset of MPI processes

  Logically Collective

  Input Parameters:
+ xin - the vector, can be `NULL` but only if on all processes
- flg - indicates if this processes portion of the vector should be set to infinity

  Level: developer

  Note:
  This removes the values from the vector norm cache for all processes by calling `PetscObjectIncrease()`.

  This is used for any subset of MPI processes to indicate an failure in a solver, after the next use of `VecNorm()` if
  `KSPCheckNorm()` detects an infinity and at least one of the MPI processes has a not converged reason then the `KSP`
  object collectively is labeled as not converged.

.seealso: [](ch_vectors), `Vec`, `PetscLayout`, `VecGetLayout()`, `VecGetSize()`, `VecGetOwnershipRange()`, `VecGetOwnershipRanges()`, `MatFlag()`
@*/
PetscErrorCode VecFlag(Vec xin, PetscInt flg)
{
  // MSVC gives "divide by zero" error at compile time - so declare as volatile to skip this check.
  volatile PetscReal one = 1.0, zero = 0.0;
  PetscScalar        inf;

  PetscFunctionBegin;
  if (xin == NULL) PetscFunctionReturn(PETSC_SUCCESS);
  PetscValidHeaderSpecific(xin, VEC_CLASSID, 1);
  PetscCall(PetscObjectStateIncrease((PetscObject)xin));
  if (flg) {
    PetscCall(PetscFPTrapPush(PETSC_FP_TRAP_OFF));
    inf = one / zero;
    PetscCall(PetscFPTrapPop());
    if (xin->ops->set != NULL) PetscUseTypeMethod(xin, set, inf);
    else {
      PetscInt     n;
      PetscScalar *xx;

      PetscCall(VecGetLocalSize(xin, &n));
      PetscCall(VecGetArrayWrite(xin, &xx));
      for (PetscInt i = 0; i < n; ++i) xx[i] = inf;
      PetscCall(VecRestoreArrayWrite(xin, &xx));
    }
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  VecBindToCPU - marks a vector to temporarily stay on the CPU and perform computations on the CPU

  Logically collective

  Input Parameters:
+ v   - the vector
- flg - bind to the CPU if value of `PETSC_TRUE`

  Level: intermediate

.seealso: [](ch_vectors), `Vec`, `VecBoundToCPU()`
@*/
PetscErrorCode VecBindToCPU(Vec v, PetscBool flg)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(v, VEC_CLASSID, 1);
  PetscValidLogicalCollectiveBool(v, flg, 2);
#if PetscDefined(HAVE_DEVICE)
  if (v->boundtocpu == flg) PetscFunctionReturn(PETSC_SUCCESS);
  v->boundtocpu = flg;
  PetscTryTypeMethod(v, bindtocpu, flg);
#endif
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  VecBoundToCPU - query if a vector is bound to the CPU

  Not collective

  Input Parameter:
. v - the vector

  Output Parameter:
. flg - the logical flag

  Level: intermediate

.seealso: [](ch_vectors), `Vec`, `VecBindToCPU()`
@*/
PetscErrorCode VecBoundToCPU(Vec v, PetscBool *flg)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(v, VEC_CLASSID, 1);
  PetscAssertPointer(flg, 2);
#if PetscDefined(HAVE_DEVICE)
  *flg = v->boundtocpu;
#else
  *flg = PETSC_TRUE;
#endif
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  VecSetBindingPropagates - Sets whether the state of being bound to the CPU for a GPU vector type propagates to child and some other associated objects

  Input Parameters:
+ v   - the vector
- flg - flag indicating whether the boundtocpu flag should be propagated

  Level: developer

  Notes:
  If the value of flg is set to true, then `VecDuplicate()` and `VecDuplicateVecs()` will bind created vectors to GPU if the input vector is bound to the CPU.
  The created vectors will also have their bindingpropagates flag set to true.

  Developer Notes:
  If a `DMDA` has the `-dm_bind_below option` set to true, then vectors created by `DMCreateGlobalVector()` will have `VecSetBindingPropagates()` called on them to
  set their bindingpropagates flag to true.

.seealso: [](ch_vectors), `Vec`, `MatSetBindingPropagates()`, `VecGetBindingPropagates()`
@*/
PetscErrorCode VecSetBindingPropagates(Vec v, PetscBool flg)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(v, VEC_CLASSID, 1);
#if PetscDefined(HAVE_VIENNACL) || PetscDefined(HAVE_CUDA) || PetscDefined(HAVE_HIP)
  v->bindingpropagates = flg;
#endif
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  VecGetBindingPropagates - Gets whether the state of being bound to the CPU for a GPU vector type propagates to child and some other associated objects

  Input Parameter:
. v - the vector

  Output Parameter:
. flg - flag indicating whether the boundtocpu flag will be propagated

  Level: developer

.seealso: [](ch_vectors), `Vec`, `VecSetBindingPropagates()`
@*/
PetscErrorCode VecGetBindingPropagates(Vec v, PetscBool *flg)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(v, VEC_CLASSID, 1);
  PetscAssertPointer(flg, 2);
#if PetscDefined(HAVE_VIENNACL) || PetscDefined(HAVE_CUDA) || PetscDefined(HAVE_HIP)
  *flg = v->bindingpropagates;
#else
  *flg = PETSC_FALSE;
#endif
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  VecSetPinnedMemoryMin - Set the minimum data size for which pinned memory will be used for host (CPU) allocations.

  Logically Collective

  Input Parameters:
+ v      - the vector
- mbytes - minimum data size in bytes

  Options Database Key:
. -vec_pinned_memory_min size - minimum size (in bytes) for an allocation to use pinned memory on host.

  Level: developer

  Note:
  Specifying -1 ensures that pinned memory will never be used.

.seealso: [](ch_vectors), `Vec`, `VecGetPinnedMemoryMin()`
@*/
PetscErrorCode VecSetPinnedMemoryMin(Vec v, size_t mbytes)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(v, VEC_CLASSID, 1);
#if PetscDefined(HAVE_DEVICE)
  v->minimum_bytes_pinned_memory = mbytes;
#endif
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  VecGetPinnedMemoryMin - Get the minimum data size for which pinned memory will be used for host (CPU) allocations.

  Logically Collective

  Input Parameter:
. v - the vector

  Output Parameter:
. mbytes - minimum data size in bytes

  Level: developer

.seealso: [](ch_vectors), `Vec`, `VecSetPinnedMemoryMin()`
@*/
PetscErrorCode VecGetPinnedMemoryMin(Vec v, size_t *mbytes)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(v, VEC_CLASSID, 1);
  PetscAssertPointer(mbytes, 2);
#if PetscDefined(HAVE_DEVICE)
  *mbytes = v->minimum_bytes_pinned_memory;
#endif
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  VecGetOffloadMask - Get the offload mask of a `Vec`

  Not Collective

  Input Parameter:
. v - the vector

  Output Parameter:
. mask - corresponding `PetscOffloadMask` enum value.

  Level: intermediate

.seealso: [](ch_vectors), `Vec`, `VecCreateSeqCUDA()`, `VecCreateSeqViennaCL()`, `VecGetArray()`, `VecGetType()`
@*/
PetscErrorCode VecGetOffloadMask(Vec v, PetscOffloadMask *mask)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(v, VEC_CLASSID, 1);
  PetscAssertPointer(mask, 2);
  *mask = v->offloadmask;
  PetscFunctionReturn(PETSC_SUCCESS);
}

#if !PetscDefined(HAVE_VIENNACL)
PETSC_EXTERN PetscErrorCode VecViennaCLGetCLContext(Vec v, PETSC_UINTPTR_T *ctx)
{
  SETERRQ(PETSC_COMM_SELF, PETSC_ERR_LIB, "PETSc must be configured with --with-opencl to get a Vec's cl_context");
}

PETSC_EXTERN PetscErrorCode VecViennaCLGetCLQueue(Vec v, PETSC_UINTPTR_T *queue)
{
  SETERRQ(PETSC_COMM_SELF, PETSC_ERR_LIB, "PETSc must be configured with --with-opencl to get a Vec's cl_command_queue");
}

PETSC_EXTERN PetscErrorCode VecViennaCLGetCLMem(Vec v, PETSC_UINTPTR_T *queue)
{
  SETERRQ(PETSC_COMM_SELF, PETSC_ERR_LIB, "PETSc must be configured with --with-opencl to get a Vec's cl_mem");
}

PETSC_EXTERN PetscErrorCode VecViennaCLGetCLMemRead(Vec v, PETSC_UINTPTR_T *queue)
{
  SETERRQ(PETSC_COMM_SELF, PETSC_ERR_LIB, "PETSc must be configured with --with-opencl to get a Vec's cl_mem");
}

PETSC_EXTERN PetscErrorCode VecViennaCLGetCLMemWrite(Vec v, PETSC_UINTPTR_T *queue)
{
  SETERRQ(PETSC_COMM_SELF, PETSC_ERR_LIB, "PETSc must be configured with --with-opencl to get a Vec's cl_mem");
}

PETSC_EXTERN PetscErrorCode VecViennaCLRestoreCLMemWrite(Vec v)
{
  SETERRQ(PETSC_COMM_SELF, PETSC_ERR_LIB, "PETSc must be configured with --with-opencl to restore a Vec's cl_mem");
}
#endif

static PetscErrorCode VecErrorWeightedNorms_Basic(Vec U, Vec Y, Vec E, NormType wnormtype, PetscReal atol, Vec vatol, PetscReal rtol, Vec vrtol, PetscReal ignore_max, PetscReal *norm, PetscInt *norm_loc, PetscReal *norma, PetscInt *norma_loc, PetscReal *normr, PetscInt *normr_loc)
{
  const PetscScalar *u, *y;
  const PetscScalar *atola = NULL, *rtola = NULL, *erra = NULL;
  PetscInt           n, n_loc = 0, na_loc = 0, nr_loc = 0;
  PetscReal          nrm = 0, nrma = 0, nrmr = 0, err_loc[6];

  PetscFunctionBegin;
#define SkipSmallValue(a, b, tol) \
  if (PetscAbsScalar(a) < (tol) || PetscAbsScalar(b) < (tol)) continue

  PetscCall(VecGetLocalSize(U, &n));
  PetscCall(VecGetArrayRead(U, &u));
  PetscCall(VecGetArrayRead(Y, &y));
  if (E != NULL) PetscCall(VecGetArrayRead(E, &erra));
  if (vatol != NULL) PetscCall(VecGetArrayRead(vatol, &atola));
  if (vrtol != NULL) PetscCall(VecGetArrayRead(vrtol, &rtola));
  for (PetscInt i = 0; i < n; i++) {
    PetscReal err, tol, tola, tolr;

    SkipSmallValue(y[i], u[i], ignore_max);
    atol = atola != NULL ? PetscRealPart(atola[i]) : atol;
    rtol = rtola != NULL ? PetscRealPart(rtola[i]) : rtol;
    err  = erra != NULL ? PetscAbsScalar(erra[i]) : PetscAbsScalar(y[i] - u[i]);
    tola = atol;
    tolr = rtol * PetscMax(PetscAbsScalar(u[i]), PetscAbsScalar(y[i]));
    tol  = tola + tolr;
    if (tola > 0.) {
      if (wnormtype == NORM_INFINITY) nrma = PetscMax(nrma, err / tola);
      else nrma += PetscSqr(err / tola);
      na_loc++;
    }
    if (tolr > 0.) {
      if (wnormtype == NORM_INFINITY) nrmr = PetscMax(nrmr, err / tolr);
      else nrmr += PetscSqr(err / tolr);
      nr_loc++;
    }
    if (tol > 0.) {
      if (wnormtype == NORM_INFINITY) nrm = PetscMax(nrm, err / tol);
      else nrm += PetscSqr(err / tol);
      n_loc++;
    }
  }
  if (E != NULL) PetscCall(VecRestoreArrayRead(E, &erra));
  if (vatol != NULL) PetscCall(VecRestoreArrayRead(vatol, &atola));
  if (vrtol != NULL) PetscCall(VecRestoreArrayRead(vrtol, &rtola));
  PetscCall(VecRestoreArrayRead(U, &u));
  PetscCall(VecRestoreArrayRead(Y, &y));
#undef SkipSmallValue

  err_loc[0] = nrm;
  err_loc[1] = nrma;
  err_loc[2] = nrmr;
  err_loc[3] = (PetscReal)n_loc;
  err_loc[4] = (PetscReal)na_loc;
  err_loc[5] = (PetscReal)nr_loc;
  if (wnormtype == NORM_2) {
    PetscCallMPI(MPIU_Allreduce(MPI_IN_PLACE, err_loc, 6, MPIU_REAL, MPIU_SUM, PetscObjectComm((PetscObject)U)));
  } else {
    PetscCallMPI(MPIU_Allreduce(MPI_IN_PLACE, err_loc, 3, MPIU_REAL, MPIU_MAX, PetscObjectComm((PetscObject)U)));
    PetscCallMPI(MPIU_Allreduce(MPI_IN_PLACE, err_loc + 3, 3, MPIU_REAL, MPIU_SUM, PetscObjectComm((PetscObject)U)));
  }
  if (wnormtype == NORM_2) {
    *norm  = PetscSqrtReal(err_loc[0]);
    *norma = PetscSqrtReal(err_loc[1]);
    *normr = PetscSqrtReal(err_loc[2]);
  } else {
    *norm  = err_loc[0];
    *norma = err_loc[1];
    *normr = err_loc[2];
  }
  *norm_loc  = (PetscInt)err_loc[3];
  *norma_loc = (PetscInt)err_loc[4];
  *normr_loc = (PetscInt)err_loc[5];
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  VecErrorWeightedNorms - compute a weighted norm of the difference between two vectors

  Collective

  Input Parameters:
+ U          - first vector to be compared
. Y          - second vector to be compared
. E          - optional third vector representing the error (if not provided, the error is ||U-Y||)
. wnormtype  - norm type
. atol       - scalar for absolute tolerance
. vatol      - vector representing per-entry absolute tolerances (can be ``NULL``)
. rtol       - scalar for relative tolerance
. vrtol      - vector representing per-entry relative tolerances (can be ``NULL``)
- ignore_max - ignore values smaller than this value in absolute terms.

  Output Parameters:
+ norm      - weighted norm
. norm_loc  - number of vector locations used for the weighted norm
. norma     - weighted norm based on the absolute tolerance
. norma_loc - number of vector locations used for the absolute weighted norm
. normr     - weighted norm based on the relative tolerance
- normr_loc - number of vector locations used for the relative weighted norm

  Level: developer

  Notes:
  This is primarily used for computing weighted local truncation errors in ``TS``.

.seealso: [](ch_vectors), `Vec`, `NormType`, `TSErrorWeightedNorm()`, `TSErrorWeightedENorm()`
@*/
PetscErrorCode VecErrorWeightedNorms(Vec U, Vec Y, Vec E, NormType wnormtype, PetscReal atol, Vec vatol, PetscReal rtol, Vec vrtol, PetscReal ignore_max, PetscReal *norm, PetscInt *norm_loc, PetscReal *norma, PetscInt *norma_loc, PetscReal *normr, PetscInt *normr_loc)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(U, VEC_CLASSID, 1);
  PetscValidType(U, 1);
  PetscValidHeaderSpecific(Y, VEC_CLASSID, 2);
  PetscValidType(Y, 2);
  if (E != NULL) {
    PetscValidHeaderSpecific(E, VEC_CLASSID, 3);
    PetscValidType(E, 3);
  }
  PetscValidLogicalCollectiveEnum(U, wnormtype, 4);
  PetscValidLogicalCollectiveReal(U, atol, 5);
  if (vatol != NULL) {
    PetscValidHeaderSpecific(vatol, VEC_CLASSID, 6);
    PetscValidType(vatol, 6);
  }
  PetscValidLogicalCollectiveReal(U, rtol, 7);
  if (vrtol != NULL) {
    PetscValidHeaderSpecific(vrtol, VEC_CLASSID, 8);
    PetscValidType(vrtol, 8);
  }
  PetscValidLogicalCollectiveReal(U, ignore_max, 9);
  PetscAssertPointer(norm, 10);
  PetscAssertPointer(norm_loc, 11);
  PetscAssertPointer(norma, 12);
  PetscAssertPointer(norma_loc, 13);
  PetscAssertPointer(normr, 14);
  PetscAssertPointer(normr_loc, 15);
  PetscCheck(wnormtype == NORM_2 || wnormtype == NORM_INFINITY, PetscObjectComm((PetscObject)U), PETSC_ERR_SUP, "No support for norm type %s", NormTypes[wnormtype]);

  /* There are potentially 5 vectors involved, some of them may happen to be of different type or bound to cpu.
     Here we check that they all implement the same operation and call it if so.
     Otherwise, we call the _Basic implementation that always works (provided VecGetArrayRead is implemented). */
  PetscBool sameop = (PetscBool)(U->ops->errorwnorm != NULL && U->ops->errorwnorm == Y->ops->errorwnorm);
  if (sameop == PETSC_TRUE && E != NULL) sameop = (PetscBool)(U->ops->errorwnorm == E->ops->errorwnorm);
  if (sameop == PETSC_TRUE && vatol != NULL) sameop = (PetscBool)(U->ops->errorwnorm == vatol->ops->errorwnorm);
  if (sameop == PETSC_TRUE && vrtol != NULL) sameop = (PetscBool)(U->ops->errorwnorm == vrtol->ops->errorwnorm);
  if (sameop == PETSC_TRUE) PetscUseTypeMethod(U, errorwnorm, Y, E, wnormtype, atol, vatol, rtol, vrtol, ignore_max, norm, norm_loc, norma, norma_loc, normr, normr_loc);
  else PetscCall(VecErrorWeightedNorms_Basic(U, Y, E, wnormtype, atol, vatol, rtol, vrtol, ignore_max, norm, norm_loc, norma, norma_loc, normr, normr_loc));
  PetscFunctionReturn(PETSC_SUCCESS);
}
