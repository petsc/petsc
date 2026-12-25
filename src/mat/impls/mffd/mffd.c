#include <../src/mat/impls/shell/shell.h> /*I  "petscmat.h"   I*/
#include <../src/mat/impls/mffd/mffdimpl.h>

PetscFunctionList MatMFFDList              = NULL;
PetscBool         MatMFFDRegisterAllCalled = PETSC_FALSE;

PetscClassId  MATMFFD_CLASSID;
PetscLogEvent MATMFFD_Mult;

static PetscBool         MatMFFDPackageInitialized = PETSC_FALSE;
static const char *const MatMFFDStencils[]         = {"forward", "centered", "MatMFFDStencil", "MATMFFD_STENCIL_", NULL};

/*@
  MatMFFDFinalizePackage - This function destroys everything in the `MATMFFD` package. It is
  called from `PetscFinalize()`.

  Level: developer

.seealso: [](ch_matrices), `Mat`, `MATMFFD`, `PetscFinalize()`, `MatCreateMFFD()`, `MatCreateSNESMF()`
@*/
PetscErrorCode MatMFFDFinalizePackage(void)
{
  PetscFunctionBegin;
  PetscCall(PetscFunctionListDestroy(&MatMFFDList));
  MatMFFDPackageInitialized = PETSC_FALSE;
  MatMFFDRegisterAllCalled  = PETSC_FALSE;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  MatMFFDInitializePackage - This function initializes everything in the `MATMFFD` package. It is called
  from `MatInitializePackage()`.

  Level: developer

.seealso: [](ch_matrices), `Mat`, `MATMFFD`, `PetscInitialize()`
@*/
PetscErrorCode MatMFFDInitializePackage(void)
{
  char      logList[256];
  PetscBool opt, pkg;

  PetscFunctionBegin;
  if (MatMFFDPackageInitialized == PETSC_TRUE) PetscFunctionReturn(PETSC_SUCCESS);
  MatMFFDPackageInitialized = PETSC_TRUE;
  /* Register Classes */
  PetscCall(PetscClassIdRegister("MatMFFD", &MATMFFD_CLASSID));
  /* Register Constructors */
  PetscCall(MatMFFDRegisterAll());
  /* Register Events */
  PetscCall(PetscLogEventRegister("MatMult MF", MATMFFD_CLASSID, &MATMFFD_Mult));
  /* Process Info */
  {
    PetscClassId classids[1];

    classids[0] = MATMFFD_CLASSID;
    PetscCall(PetscInfoProcessClass("matmffd", 1, classids));
  }
  /* Process summary exclusions */
  PetscCall(PetscOptionsGetString(NULL, NULL, "-log_exclude", logList, sizeof(logList), &opt));
  if (opt == PETSC_TRUE) {
    PetscCall(PetscStrInList("matmffd", logList, ',', &pkg));
    if (pkg == PETSC_TRUE) PetscCall(PetscLogEventExcludeClass(MATMFFD_CLASSID));
  }
  /* Register package finalizer */
  PetscCall(PetscRegisterFinalize(MatMFFDFinalizePackage));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatMFFDSetType_MFFD(Mat mat, MatMFFDType ftype)
{
  MatMFFD   ctx;
  PetscBool match;
  PetscErrorCode (*r)(MatMFFD);

  PetscFunctionBegin;
  PetscValidHeaderSpecific(mat, MAT_CLASSID, 1);
  PetscAssertPointer(ftype, 2);
  PetscCall(MatShellGetContext(mat, &ctx));

  /* already set, so just return */
  PetscCall(PetscObjectTypeCompare((PetscObject)ctx, ftype, &match));
  if (match == PETSC_TRUE) PetscFunctionReturn(PETSC_SUCCESS);

  PetscCall(PetscFunctionListFind(MatMFFDList, ftype, &r));
  PetscCheck(r != NULL, PetscObjectComm((PetscObject)mat), PETSC_ERR_ARG_UNKNOWN_TYPE, "Unknown MatMFFD type %s given", ftype);

  PetscTryTypeMethod(ctx, destroy);
  PetscCall(PetscMemzero(ctx->ops, sizeof(struct _MFOps)));
  ctx->hctx  = NULL;
  ctx->count = 0;

  PetscCall((*r)(ctx));
  PetscCall(PetscObjectChangeTypeName((PetscObject)ctx, ftype));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  MatMFFDSetType - Sets the method that is used to compute the
  differencing parameter for finite difference matrix-free formulations.

  Input Parameters:
+ mat   - the "matrix-free" matrix created via `MatCreateSNESMF()`, or `MatCreateMFFD()`
          or `MatSetType`(mat,`MATMFFD`);
- ftype - the type requested, either `MATMFFD_WP` or `MATMFFD_DS`

  Level: advanced

  Note:
  For example, such routines can compute `h` for use in
  Jacobian-vector products of the form
.vb

                        F(x+ha) - F(x)
          F'(u)a  ~=  ----------------
                              h
.ve

.seealso: [](ch_matrices), `Mat`, `MATMFFD`, `MATMFFD_WP`, `MATMFFD_DS`, `MatCreateSNESMF()`, `MatMFFDRegister()`, `MatMFFDSetFunction()`, `MatCreateMFFD()`
@*/
PetscErrorCode MatMFFDSetType(Mat mat, MatMFFDType ftype)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(mat, MAT_CLASSID, 1);
  PetscAssertPointer(ftype, 2);
  PetscTryMethod(mat, "MatMFFDSetType_C", (Mat, MatMFFDType), (mat, ftype));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatGetDiagonal_MFFD(Mat, Vec);

typedef PetscErrorCode (*FCN1)(void *, Vec); /* force argument to next function to not be extern C*/
static PetscErrorCode MatMFFDSetFunctioniBase_MFFD(Mat mat, FCN1 func)
{
  MatMFFD ctx;

  PetscFunctionBegin;
  PetscCall(MatShellGetContext(mat, &ctx));
  ctx->funcisetbase = func;
  PetscFunctionReturn(PETSC_SUCCESS);
}

typedef PetscErrorCode (*FCN2)(void *, PetscInt, Vec, PetscScalar *); /* force argument to next function to not be extern C*/
static PetscErrorCode MatMFFDSetFunctioni_MFFD(Mat mat, FCN2 funci)
{
  MatMFFD ctx;

  PetscFunctionBegin;
  if (funci != NULL) {
    PetscBool congruent;

    PetscCall(MatHasCongruentLayouts(mat, &congruent));
    PetscCheck(congruent == PETSC_TRUE, PetscObjectComm((PetscObject)mat), PETSC_ERR_SUP, "MATMFFD diagonal extraction requires congruent row and column layouts");
  }
  PetscCall(MatShellGetContext(mat, &ctx));
  ctx->funci = funci;
  PetscCall(MatShellSetOperation(mat, MATOP_GET_DIAGONAL, funci != NULL ? (PetscErrorCodeFn *)MatGetDiagonal_MFFD : NULL));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatMFFDGetH_MFFD(Mat mat, PetscScalar *h)
{
  MatMFFD ctx;

  PetscFunctionBegin;
  PetscCall(MatShellGetContext(mat, &ctx));
  *h = ctx->currenth;
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatMFFDResetHHistory_MFFD(Mat J)
{
  MatMFFD ctx;

  PetscFunctionBegin;
  PetscCall(MatShellGetContext(J, &ctx));
  ctx->ncurrenth = 0;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  MatMFFDRegister - Adds a method to the `MATMFFD` registry.

  Not Collective, No Fortran Support

  Input Parameters:
+ sname    - name of a new user-defined compute-h module
- function - routine to create method context

  Level: developer

  Note:
  `MatMFFDRegister()` may be called multiple times to add several user-defined solvers.

  Example Usage:
.vb
   MatMFFDRegister("my_h", MyHCreate);
.ve

  Select the method with `MatMFFDSetType`(mat, "my_h") or at runtime with the option
  `-mat_mffd_type my_h`

.seealso: [](ch_matrices), `Mat`, `MATMFFD`, `MatMFFDRegisterAll()`, `MatMFFDSetType()`
 @*/
PetscErrorCode MatMFFDRegister(const char sname[], PetscErrorCode (*function)(MatMFFD))
{
  PetscFunctionBegin;
  PetscCall(MatInitializePackage());
  PetscCall(PetscFunctionListAdd(&MatMFFDList, sname, function));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatDestroy_MFFD(Mat mat)
{
  MatMFFD ctx;

  PetscFunctionBegin;
  PetscCall(MatShellGetContext(mat, &ctx));
  PetscCall(VecDestroy(&ctx->w));
  PetscCall(VecDestroy(&ctx->weights));
  PetscCall(VecDestroy(&ctx->scaled_u));
  PetscCall(VecDestroy(&ctx->fminus));
  PetscCall(VecDestroy(&ctx->current_u));
  PetscCall(VecDestroy(&ctx->current_f));
  PetscTryTypeMethod(ctx, destroy);
  PetscCall(PetscHeaderDestroy(&ctx));

  PetscCall(PetscObjectComposeFunction((PetscObject)mat, "MatMFFDSetBase_C", NULL));
  PetscCall(PetscObjectComposeFunction((PetscObject)mat, "MatMFFDSetFunctioniBase_C", NULL));
  PetscCall(PetscObjectComposeFunction((PetscObject)mat, "MatMFFDSetFunctioni_C", NULL));
  PetscCall(PetscObjectComposeFunction((PetscObject)mat, "MatMFFDSetFunction_C", NULL));
  PetscCall(PetscObjectComposeFunction((PetscObject)mat, "MatMFFDSetFunctionError_C", NULL));
  PetscCall(PetscObjectComposeFunction((PetscObject)mat, "MatMFFDSetCheckh_C", NULL));
  PetscCall(PetscObjectComposeFunction((PetscObject)mat, "MatMFFDSetPeriod_C", NULL));
  PetscCall(PetscObjectComposeFunction((PetscObject)mat, "MatMFFDSetStencil_C", NULL));
  PetscCall(PetscObjectComposeFunction((PetscObject)mat, "MatMFFDSetVariableScale_C", NULL));
  PetscCall(PetscObjectComposeFunction((PetscObject)mat, "MatMFFDResetHHistory_C", NULL));
  PetscCall(PetscObjectComposeFunction((PetscObject)mat, "MatMFFDSetHHistory_C", NULL));
  PetscCall(PetscObjectComposeFunction((PetscObject)mat, "MatMFFDGetHHistory_C", NULL));
  PetscCall(PetscObjectComposeFunction((PetscObject)mat, "MatMFFDSetType_C", NULL));
  PetscCall(PetscObjectComposeFunction((PetscObject)mat, "MatMFFDGetH_C", NULL));
  PetscCall(PetscObjectComposeFunction((PetscObject)mat, "MatSNESMFSetReuseBase_C", NULL));
  PetscCall(PetscObjectComposeFunction((PetscObject)mat, "MatSNESMFGetReuseBase_C", NULL));
  PetscCall(PetscObjectComposeFunction((PetscObject)mat, "MatShellSetContext_C", NULL));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*
   MatMFFDView_MFFD - Views matrix-free parameters.

*/
static PetscErrorCode MatView_MFFD(Mat J, PetscViewer viewer)
{
  MatMFFD     ctx;
  PetscBool   isascii, viewbase, viewfunction;
  const char *prefix;

  PetscFunctionBegin;
  PetscCall(MatShellGetContext(J, &ctx));
  PetscCall(PetscObjectTypeCompare((PetscObject)viewer, PETSCVIEWERASCII, &isascii));
  if (isascii == PETSC_TRUE) {
    PetscCall(PetscViewerASCIIPrintf(viewer, "Matrix-free approximation:\n"));
    PetscCall(PetscViewerASCIIPushTab(viewer));
    PetscCall(PetscViewerASCIIPrintf(viewer, "Differencing stencil: %s\n", MatMFFDStencils[ctx->stencil]));
    PetscCall(PetscViewerASCIIPrintf(viewer, "err=%g (relative error in function evaluation)\n", (double)ctx->error_rel));
    if (((PetscObject)ctx)->type_name == NULL) {
      PetscCall(PetscViewerASCIIPrintf(viewer, "The compute h routine has not yet been set\n"));
    } else {
      PetscCall(PetscViewerASCIIPrintf(viewer, "Using %s compute h routine\n", ((PetscObject)ctx)->type_name));
    }
    if (ctx->weights != NULL) PetscCall(PetscViewerASCIIPrintf(viewer, "Variable scaling: %s\n", ctx->ops->compute == MatMFFDCompute_DS ? "active" : "inactive (requires DS)"));
#if PetscDefined(USE_COMPLEX)
    if (ctx->usecomplex == PETSC_TRUE) PetscCall(PetscViewerASCIIPrintf(viewer, "Using Lyness complex number trick to compute the matrix-vector product\n"));
#endif
    PetscTryTypeMethod(ctx, view, viewer);
    PetscCall(PetscObjectGetOptionsPrefix((PetscObject)J, &prefix));

    PetscCall(PetscOptionsHasName(((PetscObject)J)->options, prefix, "-mat_mffd_view_base", &viewbase));
    if (viewbase == PETSC_TRUE) {
      PetscCall(PetscViewerASCIIPrintf(viewer, "Base:\n"));
      PetscCall(VecView(ctx->current_u, viewer));
    }
    PetscCall(PetscOptionsHasName(((PetscObject)J)->options, prefix, "-mat_mffd_view_function", &viewfunction));
    if (viewfunction == PETSC_TRUE && ctx->current_f_state != MATMFFD_F_INVALID) {
      PetscCall(PetscViewerASCIIPrintf(viewer, "Function:\n"));
      PetscCall(VecView(ctx->current_f, viewer));
    }
    PetscCall(PetscViewerASCIIPopTab(viewer));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

PETSC_SINGLE_LIBRARY_VISIBILITY_INTERNAL PetscErrorCode MatCreateVecs_MFFD(Mat J, Vec *right, Vec *left)
{
  MatMFFD ctx;
  Vec     u, f;

  PetscFunctionBegin;
  PetscCall(MatShellGetContext(J, &ctx));
  u = ctx->current_u;
  f = ctx->current_f;
  if (left != NULL && f == NULL && u != NULL) {
    PetscBool congruent;

    PetscCall(MatHasCongruentLayouts(J, &congruent));
    if (congruent == PETSC_TRUE) f = u;
  }
  if (right != NULL && u != NULL) PetscCall(VecDuplicate(u, right));
  if (left != NULL && f != NULL) PetscCall(VecDuplicate(f, left));
  if ((right != NULL && u == NULL) || (left != NULL && f == NULL)) PetscCall(MatCreateVecs_Default(J, u != NULL ? NULL : right, f != NULL ? NULL : left));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*
   MatAssemblyEnd_MFFD() resets the differencing history at the start of a new linear solve.
   MatAssemblyEnd_SNESMF_Private() calls this routine directly from the SNES library.
   Call MatAssemblyEnd_Shell() to reset shell transformations. MatAssemblyEnd() would dispatch back to this operation.
*/
PETSC_SINGLE_LIBRARY_VISIBILITY_INTERNAL PetscErrorCode MatAssemblyEnd_MFFD(Mat J, MatAssemblyType mt)
{
  MatMFFD ctx;

  PetscFunctionBegin;
  PetscCall(MatAssemblyEnd_Shell(J, mt));
  PetscCall(MatMFFDResetHHistory(J));
  PetscCall(MatShellGetContext(J, &ctx));
  if (ctx->current_f_state == MATMFFD_F_COMPUTED) ctx->current_f_state = MATMFFD_F_INVALID;
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatMFFDCheckPositivity_Private(Vec, Vec, PetscScalar *, PetscBool);

static PetscErrorCode MatMFFDCheckCentered_Private(MatMFFD ctx)
{
  MPI_Comm comm = PetscObjectComm((PetscObject)ctx);

  PetscFunctionBegin;
  PetscCheck(!PetscDefined(USE_COMPLEX), comm, PETSC_ERR_SUP, "Centered differencing requires real scalars");
  PetscCheck(ctx->ops->compute == MatMFFDCompute_WP, comm, PETSC_ERR_SUP, "Centered differencing requires the built-in WP method");
  PetscCheck(ctx->recomputeperiod == 1, comm, PETSC_ERR_SUP, "Centered differencing requires -mat_mffd_period 1");
  PetscCheck(ctx->checkh == NULL || ctx->checkh == MatMFFDCheckPositivity, comm, PETSC_ERR_SUP, "Centered differencing only supports MatMFFDCheckPositivity() as a step check");
  PetscCheck(ctx->error_rel > 0 && PetscIsInfOrNanReal(ctx->error_rel) == PETSC_FALSE, comm, PETSC_ERR_ARG_OUTOFRANGE, "Centered differencing requires a positive finite function error estimate");
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatMult_MFFD(Mat mat, Vec a, Vec y)
{
  MatMFFD          ctx;
  MatNullSpace     nullsp;
  PetscScalar      h;
  Vec              w, U, F;
  MatMFFDDirection direction;
  PetscBool        centered;

  PetscFunctionBegin;
  PetscCall(MatShellGetContext(mat, &ctx));
  PetscCheck(ctx->func != NULL, PetscObjectComm((PetscObject)mat), PETSC_ERR_ARG_WRONGSTATE, "Requires calling MatMFFDSetFunction() first");
  PetscCheck(ctx->current_u != NULL, PetscObjectComm((PetscObject)mat), PETSC_ERR_ARG_WRONGSTATE, "MatMFFDSetBase() has not been called, this is often caused by forgetting to call MatAssemblyBegin/End on the first Mat in the SNES compute function");
  if (((PetscObject)ctx)->type_name == NULL) PetscCall(MatSetFromOptions_MFFD(mat, NULL));
  centered = (PetscBool)(ctx->stencil == MATMFFD_STENCIL_CENTERED);
  if (centered == PETSC_TRUE) {
    PetscCall(MatMFFDCheckCentered_Private(ctx));
    if (ctx->checkdomainerror != NULL) PetscCall((*ctx->checkdomainerror)(ctx, NULL, PETSC_FALSE));
  }

  /* We log matrix-free matrix-vector products separately, so that we can
     separate the performance monitoring from the cases that use conventional
     storage.  We may eventually modify event logging to associate events
     with particular objects, hence alleviating the more general problem. */
  PetscCall(PetscLogEventBegin(MATMFFD_Mult, a, y, 0, 0));

  w = ctx->w;
  U = ctx->current_u;
  PetscUseTypeMethod(ctx, compute, U, a, &h, &direction);
  if (direction != MATMFFD_DIRECTION_VALID) {
    if (direction == MATMFFD_DIRECTION_ZERO) PetscCall(VecSet(y, 0.0));
    else {
      // Propagate a failed inner solve to the outer Krylov method.
      PetscCheck(mat->erroriffailure == PETSC_FALSE, PetscObjectComm((PetscObject)mat), PETSC_ERR_FP, "Nonfinite differencing direction");
      PetscCall(VecFlag(y, PETSC_TRUE));
    }
    PetscCall(PetscLogEventEnd(MATMFFD_Mult, a, y, 0, 0));
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  if (centered == PETSC_TRUE) {
    PetscCheck(PetscIsInfOrNanScalar(h) == PETSC_FALSE && PetscRealPart(h) > 0.0, PetscObjectComm((PetscObject)mat), PETSC_ERR_FP, "The centered half-width must be finite and positive");
    if (ctx->checkh != NULL) PetscCall(MatMFFDCheckPositivity_Private(U, a, &h, PETSC_TRUE));
  } else {
    if (ctx->checkh != NULL && (ctx->usecomplex == PETSC_FALSE || ctx->checkh != MatMFFDCheckPositivity)) PetscCall((*ctx->checkh)(ctx->checkhctx, U, a, &h));
    PetscCheck(PetscIsInfOrNanScalar(h) == PETSC_FALSE && h != 0.0, PetscObjectComm((PetscObject)mat), PETSC_ERR_FP, "The differencing parameter h must be finite and nonzero");
    PetscCheck(ctx->usecomplex == PETSC_FALSE || PetscImaginaryPart(h) == 0.0, PetscObjectComm((PetscObject)mat), PETSC_ERR_FP, "Complex-step differencing requires a real differencing parameter h");
  }

  // Record the attempted step before evaluating the function.
  ctx->currenth = h;
  if (PetscDefined(USE_COMPLEX)) PetscCall(PetscInfo(mat, "Current differencing parameter: %g + %g i\n", (double)PetscRealPart(h), (double)PetscImaginaryPart(h)));
  else PetscCall(PetscInfo(mat, "Current differencing parameter: %15.12e\n", (double)PetscRealPart(h)));
  if (ctx->historyh != NULL && ctx->ncurrenth < ctx->maxcurrenth) ctx->historyh[ctx->ncurrenth++] = h;

  if (centered == PETSC_TRUE) {
    PetscBool domainerror = PETSC_FALSE;

    if (ctx->fminus == NULL) PetscCall(VecDuplicate(y, &ctx->fminus));
    for (PetscInt i = 0; i < 2; ++i) {
      Vec f = i ? ctx->fminus : y;

      PetscCall(VecWAXPY(w, i ? -h : h, a, U));
      PetscCall((*ctx->func)(ctx->funcctx, w, f));
      if (ctx->checkdomainerror != NULL) PetscCall((*ctx->checkdomainerror)(ctx, &domainerror, (PetscBool)i));
    }
    if (domainerror == PETSC_TRUE) {
      // Do not subtract flagged infinities or pass them to the null-space projection.
      PetscCall(VecFlag(y, PETSC_TRUE));
      PetscCall(PetscLogEventEnd(MATMFFD_Mult, a, y, 0, 0));
      PetscFunctionReturn(PETSC_SUCCESS);
    }
    F = ctx->fminus;
  } else {
#if PetscDefined(USE_COMPLEX)
    if (ctx->usecomplex == PETSC_TRUE) h = PETSC_i * h;
#endif

    PetscCall(VecWAXPY(w, h, a, U));
    if (ctx->current_f == NULL) {
      PetscCall(VecDuplicate(y, &ctx->current_f));
      PetscCall(MatMFFDInheritVecType(mat, ctx->current_f));
    }
    F = ctx->current_f;
    if (ctx->current_f_state == MATMFFD_F_INVALID) {
      PetscCall((*ctx->func)(ctx->funcctx, U, F));
      ctx->current_f_state = MATMFFD_F_COMPUTED;
    }
    PetscCall((*ctx->func)(ctx->funcctx, w, y));
  }

#if PetscDefined(USE_COMPLEX)
  if (ctx->usecomplex == PETSC_TRUE) {
    PetscCall(VecImaginaryPart(y));
    h = PetscImaginaryPart(h);
  } else {
    PetscCall(VecAXPY(y, -1.0, F));
  }
#else
  PetscCall(VecAXPY(y, -1.0, F));
#endif
  PetscCall(VecScale(y, (centered == PETSC_TRUE ? 0.5 : 1.0) / h));
  // Remove the component of the finite difference error in the left null space.
  PetscCall(MatGetTransposeNullSpace(mat, &nullsp));
  PetscCall(MatNullSpaceRemove(nullsp, y));

  PetscCall(PetscLogEventEnd(MATMFFD_Mult, a, y, 0, 0));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*
  MatGetDiagonal_MFFD - Gets the diagonal for a matrix-free matrix

        y ~= (F(u + ha) - F(u))/h,
  where F = nonlinear function, as set by SNESSetFunction()
        u = current iterate
        h = difference interval
*/
static PetscErrorCode MatGetDiagonal_MFFD(Mat mat, Vec a)
{
  MatMFFD     ctx;
  PetscScalar h, *aa, *ww, v;
  PetscReal   epsilon = PETSC_SQRT_MACHINE_EPSILON, umin = 100.0 * PETSC_SQRT_MACHINE_EPSILON;
  Vec         w, U;
  PetscInt    i, rstart, rend;
  PetscLayout layout;
  PetscBool   congruent;

  PetscFunctionBegin;
  PetscCall(MatShellGetContext(mat, &ctx));
  PetscCheck(ctx->func != NULL, PETSC_COMM_SELF, PETSC_ERR_ARG_WRONGSTATE, "Requires calling MatMFFDSetFunction() first");
  PetscCheck(ctx->funci != NULL, PETSC_COMM_SELF, PETSC_ERR_ARG_WRONGSTATE, "Requires calling MatMFFDSetFunctioni() first");
  PetscCheck(ctx->current_u != NULL, PetscObjectComm((PetscObject)mat), PETSC_ERR_ARG_WRONGSTATE, "Requires calling MatMFFDSetBase() first");
  w = ctx->w;
  U = ctx->current_u;
  PetscCall(VecGetLayout(a, &layout));
  PetscCall(PetscLayoutCompare(mat->rmap, layout, &congruent));
  PetscCheck(congruent == PETSC_TRUE, PetscObjectComm((PetscObject)mat), PETSC_ERR_ARG_INCOMP, "The diagonal vector must have the matrix row layout");
  PetscCall((*ctx->func)(ctx->funcctx, U, a));
  if (ctx->funcisetbase != NULL) PetscCall((*ctx->funcisetbase)(ctx->funcctx, U));
  PetscCall(VecCopy(U, w));

  PetscCall(VecGetOwnershipRange(a, &rstart, &rend));
  PetscCall(VecGetArray(a, &aa));
  for (i = rstart; i < rend; i++) {
    PetscCall(VecGetArray(w, &ww));
    h = ww[i - rstart];
    if (h == 0.0) h = 1.0;
    if (PetscAbsScalar(h) < umin && PetscRealPart(h) >= 0.0) h = umin;
    else if (PetscRealPart(h) < 0.0 && PetscAbsScalar(h) < umin) h = -umin;
    h *= epsilon;

    ww[i - rstart] += h;
    PetscCall(VecRestoreArray(w, &ww));
    PetscCall((*ctx->funci)(ctx->funcctx, i, w, &v));
    aa[i - rstart] = (v - aa[i - rstart]) / h;

    PetscCall(VecGetArray(w, &ww));
    ww[i - rstart] -= h;
    PetscCall(VecRestoreArray(w, &ww));
  }
  PetscCall(VecRestoreArray(a, &aa));
  PetscFunctionReturn(PETSC_SUCCESS);
}

PETSC_SINGLE_LIBRARY_VISIBILITY_INTERNAL PetscErrorCode MatMFFDSetBase_MFFD(Mat J, Vec U, Vec F)
{
  MatMFFD     ctx;
  PetscLayout layout;
  PetscBool   congruent;

  PetscFunctionBegin;
  MatCheckPreallocated(J, 1);
  PetscCall(VecGetLayout(U, &layout));
  PetscCall(PetscLayoutCompare(J->cmap, layout, &congruent));
  PetscCheck(congruent == PETSC_TRUE, PetscObjectComm((PetscObject)J), PETSC_ERR_ARG_INCOMP, "The base vector must have the matrix column layout");
  if (F != NULL) {
    PetscCall(VecGetLayout(F, &layout));
    PetscCall(PetscLayoutCompare(J->rmap, layout, &congruent));
    PetscCheck(congruent == PETSC_TRUE, PetscObjectComm((PetscObject)J), PETSC_ERR_ARG_INCOMP, "The function value vector must have the matrix row layout");
  }
  PetscCall(MatShellGetContext(J, &ctx));
  PetscCall(MatMFFDResetHHistory(J));
  ctx->count = 0;
  if (ctx->current_u == NULL) {
    PetscCall(VecDuplicate(U, &ctx->current_u));
    PetscCall(VecLockReadPush(ctx->current_u));
  }
  PetscCall(VecLockReadPop(ctx->current_u));
  PetscCall(VecCopy(U, ctx->current_u));
  PetscCall(VecLockReadPush(ctx->current_u));
  if (F != NULL) {
    PetscCall(MatMFFDInheritVecType(J, F));
    PetscCall(PetscObjectReference((PetscObject)F));
    PetscCall(VecDestroy(&ctx->current_f));
    ctx->current_f = F;
  } else if (ctx->current_f_state == MATMFFD_F_AUTOMATIC || ctx->current_f_state == MATMFFD_F_PROVIDED) PetscCall(VecDestroy(&ctx->current_f));
  ctx->current_f_state = F != NULL ? MATMFFD_F_PROVIDED : MATMFFD_F_INVALID;
  if (ctx->w == NULL) PetscCall(VecDuplicate(ctx->current_u, &ctx->w));
  J->assembled = PETSC_TRUE;
  PetscFunctionReturn(PETSC_SUCCESS);
}

typedef PetscErrorCode (*FCN3)(void *, Vec, Vec, PetscScalar *); /* force argument to next function to not be extern C*/
static PetscErrorCode MatMFFDSetCheckh_MFFD(Mat J, FCN3 fun, void *ectx)
{
  MatMFFD ctx;

  PetscFunctionBegin;
  PetscCall(MatShellGetContext(J, &ctx));
  ctx->checkh    = fun;
  ctx->checkhctx = ectx;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  MatMFFDSetOptionsPrefix - Sets the prefix used for searching for all
  `MATMFFD` options in the database.

  Collective

  Input Parameters:
+ mat    - the `MATMFFD` context
- prefix - the prefix to prepend to all option names

  Note:
  A hyphen (-) must NOT be given at the beginning of the prefix name.
  The first character of all runtime options is AUTOMATICALLY the hyphen.

  Level: advanced

.seealso: [](ch_matrices), `Mat`, `MATMFFD`, `MatSetFromOptions()`, `MatCreateSNESMF()`, `MatCreateMFFD()`
@*/
PetscErrorCode MatMFFDSetOptionsPrefix(Mat mat, const char prefix[])
{
  MatMFFD mfctx;

  PetscFunctionBegin;
  PetscValidHeaderSpecific(mat, MAT_CLASSID, 1);
  PetscCall(MatShellGetContext(mat, &mfctx));
  PetscValidHeaderSpecific(mfctx, MATMFFD_CLASSID, 1);
  PetscCall(PetscObjectSetOptionsPrefix((PetscObject)mfctx, prefix));
  PetscFunctionReturn(PETSC_SUCCESS);
}

// MatMult_MFFD() and SNES need a fixed operator type. MatSetFromOptions() honors -mat_type even on a typed matrix.
PetscErrorCode MatSetFromOptions_MFFD(Mat mat, PetscOptionItems dummy)
{
  MatMFFD     mfctx;
  MatMFFDType def;
  PetscEnum   stencil;
  PetscInt    period;
  PetscBool   flg;
  char        ftype[256];

  PetscFunctionBegin;
  PetscCall(MatShellGetContext(mat, &mfctx));
  PetscValidHeaderSpecific(mfctx, MATMFFD_CLASSID, 1);
  PetscObjectOptionsBegin((PetscObject)mfctx);
  def = ((PetscObject)mfctx)->type_name != NULL ? ((PetscObject)mfctx)->type_name : MATMFFD_WP;
  PetscCall(PetscOptionsFList("-mat_mffd_type", "Matrix free type", "MatMFFDSetType", MatMFFDList, def, ftype, sizeof(ftype), &flg));
  if (flg == PETSC_TRUE) PetscCall(MatMFFDSetType(mat, ftype));
  else if (((PetscObject)mfctx)->type_name == NULL) PetscCall(MatMFFDSetType(mat, def));

  PetscCall(PetscOptionsEnum("-mat_mffd_stencil", "Differencing stencil", "MatMFFDSetStencil", MatMFFDStencils, (PetscEnum)mfctx->stencil, &stencil, &flg));
  if (flg == PETSC_TRUE) PetscCall(MatMFFDSetStencil(mat, (MatMFFDStencil)stencil));
  PetscCall(PetscOptionsReal("-mat_mffd_err", "set sqrt relative error in function", "MatMFFDSetFunctionError", mfctx->error_rel, &mfctx->error_rel, NULL));
  PetscCall(PetscOptionsInt("-mat_mffd_period", "how often h is recomputed", "MatMFFDSetPeriod", mfctx->recomputeperiod, &period, &flg));
  if (flg == PETSC_TRUE) PetscCall(MatMFFDSetPeriod(mat, period));

  flg = PETSC_FALSE;
  PetscCall(PetscOptionsBool("-mat_mffd_check_positivity", "Keep the real part of each perturbed point nonnegative", "MatMFFDCheckPositivity", flg, &flg, NULL));
#if PetscDefined(USE_COMPLEX)
  PetscCall(PetscOptionsBool("-mat_mffd_complex", "Use Lyness complex number trick to compute the matrix-vector product", "None", mfctx->usecomplex, &mfctx->usecomplex, NULL));
#endif
  if (flg == PETSC_TRUE && mfctx->usecomplex == PETSC_FALSE) PetscCall(MatMFFDSetCheckh(mat, MatMFFDCheckPositivity, NULL));
  PetscTryTypeMethod(mfctx, setfromoptions, PetscOptionsObject);
  PetscOptionsEnd();
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatMFFDSetStencil_MFFD(Mat mat, MatMFFDStencil stencil)
{
  MatMFFD ctx;

  PetscFunctionBegin;
  PetscCall(MatShellGetContext(mat, &ctx));
  if (ctx->stencil != stencil) {
    ctx->stencil = stencil;
    ctx->count   = 0;
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatMFFDSetVariableScale_MFFD(Mat mat, Vec s)
{
  MatMFFD ctx;

  PetscFunctionBegin;
  PetscCall(MatShellGetContext(mat, &ctx));
  if (s == NULL) {
    PetscCall(VecDestroy(&ctx->weights));
    PetscCall(VecDestroy(&ctx->scaled_u));
  } else {
    Vec                weights;
    PetscLayout        layout;
    PetscBool          congruent, valid = PETSC_TRUE;
    PetscInt           n;
    const PetscScalar *a;

    MatCheckPreallocated(mat, 1);
    PetscCall(VecGetLayout(s, &layout));
    PetscCall(PetscLayoutCompare(mat->cmap, layout, &congruent));
    PetscCheck(congruent == PETSC_TRUE, PetscObjectComm((PetscObject)mat), PETSC_ERR_ARG_INCOMP, "The variable scale must have the matrix column layout");
    PetscCall(VecGetLocalSize(s, &n));
    PetscCall(VecGetArrayRead(s, &a));
    for (PetscInt i = 0; i < n; ++i) {
      const PetscReal value = PetscRealPart(a[i]);

      // Check for reciprocal overflow before dividing, even with floating-point traps enabled.
      if (PetscIsInfOrNanReal(value) == PETSC_TRUE || PetscImaginaryPart(a[i]) != 0.0 || value <= 0.0 || (value < 1.0 && value * PETSC_MAX_REAL < 1.0)) {
        valid = PETSC_FALSE;
        break;
      }
    }
    PetscCall(VecRestoreArrayRead(s, &a));
    PetscCallMPI(MPIU_Allreduce(MPI_IN_PLACE, &valid, 1, MPI_C_BOOL, MPI_LAND, PetscObjectComm((PetscObject)mat)));
    PetscCheck(valid == PETSC_TRUE, PetscObjectComm((PetscObject)mat), PETSC_ERR_ARG_OUTOFRANGE, "Variable scales must be finite positive real numbers with finite reciprocals");
    PetscCall(VecDuplicate(s, &weights));
    PetscCall(VecCopy(s, weights));
    PetscCall(VecReciprocal(weights));
    PetscCall(VecDestroy(&ctx->weights));
    ctx->weights = weights;
  }
  if (ctx->ops->compute == MatMFFDCompute_DS) ctx->count = 0;
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatMFFDSetPeriod_MFFD(Mat mat, PetscInt period)
{
  MatMFFD ctx;

  PetscFunctionBegin;
  PetscCheck(period > 0, PetscObjectComm((PetscObject)mat), PETSC_ERR_ARG_OUTOFRANGE, "Recomputation period must be positive, got %" PetscInt_FMT, period);
  PetscCall(MatShellGetContext(mat, &ctx));
  ctx->recomputeperiod = period;
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatMFFDSetFunction_MFFD(Mat mat, MatMFFDFn *func, void *funcctx)
{
  MatMFFD ctx;

  PetscFunctionBegin;
  PetscCall(MatShellGetContext(mat, &ctx));
  ctx->func    = func;
  ctx->funcctx = funcctx;
  if (ctx->current_f_state == MATMFFD_F_AUTOMATIC) PetscCall(VecDestroy(&ctx->current_f));
  if (ctx->current_f_state != MATMFFD_F_PROVIDED) ctx->current_f_state = MATMFFD_F_INVALID;
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatMFFDSetFunctionError_MFFD(Mat mat, PetscReal error)
{
  PetscFunctionBegin;
  if (error != (PetscReal)PETSC_DEFAULT) {
    MatMFFD ctx;

    PetscCall(MatShellGetContext(mat, &ctx));
    ctx->error_rel = error;
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatMFFDSetHHistory_MFFD(Mat J, PetscScalar history[], PetscInt nhistory)
{
  MatMFFD ctx;

  PetscFunctionBegin;
  PetscCall(MatShellGetContext(J, &ctx));
  ctx->historyh    = history;
  ctx->maxcurrenth = nhistory;
  ctx->ncurrenth   = 0;
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatMFFDGetHHistory_MFFD(Mat J, const PetscScalar *history[], PetscInt *nhistory)
{
  MatMFFD ctx;

  PetscFunctionBegin;
  PetscCall(MatShellGetContext(J, &ctx));
  if (history != NULL) *history = ctx->historyh;
  if (nhistory != NULL) *nhistory = ctx->ncurrenth;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*MC
  MATMFFD - "mffd" - A matrix-free matrix type.

  Level: advanced

  Developer Notes:
  This is implemented on top of `MATSHELL` to get support for scaling and shifting without requiring duplicate code

  Users should not call `MATSHELL` operations on this matrix type.

.seealso: [](ch_matrices), `Mat`, `MatCreateMFFD()`, `MatCreateSNESMF()`, `MatMFFDSetFunction()`, `MatMFFDSetType()`, `MatMFFDSetStencil()`,
          `MatMFFDSetFunctionError()`, `MatMFFDDSSetUtypical()`, `MatMFFDSetVariableScale()`,
          `MatMFFDSetHHistory()`, `MatMFFDGetHHistory()`, `MatMFFDResetHHistory()`,
          `MatMFFDGetH()`
M*/
PETSC_EXTERN PetscErrorCode MatCreate_MFFD(Mat A)
{
  MatMFFD mfctx;

  PetscFunctionBegin;
  PetscCall(MatMFFDInitializePackage());

  PetscCall(PetscHeaderCreate(mfctx, MATMFFD_CLASSID, "MatMFFD", "Matrix-free Finite Differencing", "Mat", PetscObjectComm((PetscObject)A), NULL, NULL));

  mfctx->error_rel                = PETSC_SQRT_MACHINE_EPSILON;
  mfctx->recomputeperiod          = 1;
  mfctx->stencil                  = MATMFFD_STENCIL_FORWARD;
  mfctx->count                    = 0;
  mfctx->currenth                 = 0.0;
  mfctx->historyh                 = NULL;
  mfctx->ncurrenth                = 0;
  mfctx->maxcurrenth              = 0;
  ((PetscObject)mfctx)->type_name = NULL;

  // MatSetFromOptions_MFFD() selects the default method if MatMFFDSetType() has not set one.
  mfctx->hctx = NULL;

  mfctx->func    = NULL;
  mfctx->funcctx = NULL;
  mfctx->w       = NULL;
  mfctx->mat     = A;

  PetscCall(MatSetType(A, MATSHELL));
  A->ops->duplicate = NULL;
  A->ops->copy      = NULL;
  PetscCall(MatShellSetContext(A, mfctx));
  PetscCall(MatShellSetOperation(A, MATOP_MULT, (PetscErrorCodeFn *)MatMult_MFFD));
  PetscCall(MatShellSetOperation(A, MATOP_CREATE_VECS, (PetscErrorCodeFn *)MatCreateVecs_MFFD));
  PetscCall(MatShellSetOperation(A, MATOP_DESTROY, (PetscErrorCodeFn *)MatDestroy_MFFD));
  PetscCall(MatShellSetOperation(A, MATOP_VIEW, (PetscErrorCodeFn *)MatView_MFFD));
  PetscCall(MatShellSetOperation(A, MATOP_ASSEMBLY_END, (PetscErrorCodeFn *)MatAssemblyEnd_MFFD));
  PetscCall(MatShellSetOperation(A, MATOP_SET_FROM_OPTIONS, (PetscErrorCodeFn *)MatSetFromOptions_MFFD));
  PetscCall(PetscObjectComposeFunction((PetscObject)A, "MatShellSetContext_C", MatShellSetContext_Immutable));
  PetscCall(PetscObjectComposeFunction((PetscObject)A, "MatShellSetContextDestroy_C", MatShellSetContextDestroy_Immutable));
  PetscCall(PetscObjectComposeFunction((PetscObject)A, "MatShellSetManageScalingShifts_C", MatShellSetManageScalingShifts_Immutable));

  PetscCall(PetscObjectComposeFunction((PetscObject)A, "MatMFFDSetBase_C", MatMFFDSetBase_MFFD));
  PetscCall(PetscObjectComposeFunction((PetscObject)A, "MatMFFDSetFunctioniBase_C", MatMFFDSetFunctioniBase_MFFD));
  PetscCall(PetscObjectComposeFunction((PetscObject)A, "MatMFFDSetFunctioni_C", MatMFFDSetFunctioni_MFFD));
  PetscCall(PetscObjectComposeFunction((PetscObject)A, "MatMFFDSetFunction_C", MatMFFDSetFunction_MFFD));
  PetscCall(PetscObjectComposeFunction((PetscObject)A, "MatMFFDSetCheckh_C", MatMFFDSetCheckh_MFFD));
  PetscCall(PetscObjectComposeFunction((PetscObject)A, "MatMFFDSetPeriod_C", MatMFFDSetPeriod_MFFD));
  PetscCall(PetscObjectComposeFunction((PetscObject)A, "MatMFFDSetStencil_C", MatMFFDSetStencil_MFFD));
  PetscCall(PetscObjectComposeFunction((PetscObject)A, "MatMFFDSetVariableScale_C", MatMFFDSetVariableScale_MFFD));
  PetscCall(PetscObjectComposeFunction((PetscObject)A, "MatMFFDSetFunctionError_C", MatMFFDSetFunctionError_MFFD));
  PetscCall(PetscObjectComposeFunction((PetscObject)A, "MatMFFDResetHHistory_C", MatMFFDResetHHistory_MFFD));
  PetscCall(PetscObjectComposeFunction((PetscObject)A, "MatMFFDSetHHistory_C", MatMFFDSetHHistory_MFFD));
  PetscCall(PetscObjectComposeFunction((PetscObject)A, "MatMFFDGetHHistory_C", MatMFFDGetHHistory_MFFD));
  PetscCall(PetscObjectComposeFunction((PetscObject)A, "MatMFFDSetType_C", MatMFFDSetType_MFFD));
  PetscCall(PetscObjectComposeFunction((PetscObject)A, "MatMFFDGetH_C", MatMFFDGetH_MFFD));
  PetscCall(PetscObjectChangeTypeName((PetscObject)A, MATMFFD));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  MatCreateMFFD - Creates a matrix-free matrix of type `MATMFFD` that uses finite differences on a provided function to
  approximate Jacobian-vector products. See also `MatCreateSNESMF()`

  Collective

  Input Parameters:
+ comm - MPI communicator
. m    - number of local rows (or `PETSC_DECIDE` to have calculated if `M` is given)
         This value should be the same as the local size used in creating the
         y vector for the matrix-vector product y = Ax.
. n    - This value should be the same as the local size used in creating the
         x vector for the matrix-vector product y = Ax. (or `PETSC_DECIDE` to have
         calculated if `N` is given) For square matrices `n` is almost always `m`.
. M    - number of global rows (or `PETSC_DETERMINE` to have calculated if `m` is given)
- N    - number of global columns (or `PETSC_DETERMINE` to have calculated if `n` is given)

  Output Parameter:
. J - the matrix-free matrix

  Options Database Keys:
+ -mat_mffd_type (wp|ds)                  - select `MATMFFD_WP` (default) or `MATMFFD_DS`
. -mat_mffd_stencil (forward|centered)    - select the differencing stencil, see `MatMFFDSetStencil()`
. -mat_mffd_err error_rel                 - square root of estimated relative error in function evaluation
. -mat_mffd_period period                 - how often h is recomputed, defaults to 1, every time
. -mat_mffd_check_positivity (true|false) - keep the real part of each perturbed point nonnegative, ignored with `-mat_mffd_complex true`
. -mat_mffd_utypical utypical             - typical magnitude of the base vector components for `MATMFFD_DS` (default 1.0)
. -mat_mffd_complex (true|false)          - use the Lyness complex-step approximation (requires complex scalars)
. -snes_mf (true|false)                   - use the finite difference based matrix-free matrix with `SNESSolve()` with no preconditioner by default
- -snes_mf_operator (true|false)          - use the finite difference based matrix-free matrix with `SNESSolve()` but construct a preconditioner
                                            using the matrix passed as `pmat` to `SNESSetJacobian()`.

  Level: advanced

  Notes:
  Use `MatMFFDSetFunction()` to provide the function that will be differenced to compute the matrix-vector product.

  `MatCreateVecs()` duplicates the base vector for the right vector and the function vector for the left vector.
  If the function vector is unavailable and the row and column layouts are congruent, it duplicates the base vector for both.
  For any vector it cannot obtain this way, `MatCreateVecs()` uses the corresponding matrix layout and the default vector type.

  By default, the matrix approximates the Jacobian-vector product as $F'(u)a \approx [F(u + ha) - F(u)]/h$.
  Use `MatMFFDSetStencil()` to select a centered difference and `MatMFFDSetType()` to select the method
  that computes $h$ (default `MATMFFD_WP`).

  With `-mat_mffd_complex true`, the matrix approximates $F'(u)a$ by $\operatorname{Im} F(u + i h a)/h$.
  Use real vectors $u$ and $a$ and a function $F$ that is analytic near $u$ and real for real arguments.
  The step $h$ must be real and nonzero so that the perturbation $i h a$ is purely imaginary.

  To have `SNES` use the matrix-free finite difference matrix-vector product and not provide a separate matrix
  from which to compute the preconditioner (the `pmat` argument `SNESSetJacobian()`), then simply call `SNESSetJacobian()`
  with `NULL` for the matrices and `MatMFFDComputeJacobian()`. Or use the options database option `-snes_mf`

  Use `MatMFFDSetFunctionError()` to set the square root of the relative error in function evaluations.
  For `MATMFFD_DS`, use `MatMFFDDSSetUtypical()` to set a common magnitude or `MatMFFDSetVariableScale()` to specify one per variable.

  Use `MATSHELL` or `MatCreateShell()` to provide your own custom matrix-vector operation.

.seealso: [](ch_matrices), `Mat`, `MATMFFD`, `MatDestroy()`, `MatCreateVecs()`, `MatMFFDSetFunctionError()`, `MatMFFDDSSetUtypical()`, `MatMFFDSetFunction()`,
          `MatMFFDSetHHistory()`, `MatMFFDGetHHistory()`, `MatMFFDResetHHistory()`, `MatCreateSNESMF()`, `MatCreateShell()`, `MATSHELL`,
          `MatMFFDGetH()`, `MatMFFDRegister()`, `MatMFFDComputeJacobian()`, `MatMFFDSetType()`, `MatMFFDSetStencil()`, `MATMFFD_WP`, `MATMFFD_DS`
@*/
PetscErrorCode MatCreateMFFD(MPI_Comm comm, PetscInt m, PetscInt n, PetscInt M, PetscInt N, Mat *J)
{
  PetscFunctionBegin;
  PetscCall(MatCreate(comm, J));
  PetscCall(MatSetSizes(*J, m, n, M, N));
  PetscCall(MatSetType(*J, MATMFFD));
  PetscCall(MatSetUp(*J));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  MatMFFDGetH - Gets the last differencing step used by a `MATMFFD` matrix

  Not Collective

  Input Parameters:
. mat - the `MATMFFD` matrix

  Output Parameter:
. h - the differencing step size, or the positive half-width for centered differencing

  Level: advanced

.seealso: [](ch_matrices), `Mat`, `MATMFFD`, `MatCreateSNESMF()`, `MatMFFDSetHHistory()`, `MatMFFDGetHHistory()`, `MatCreateMFFD()`, `MatMFFDResetHHistory()`
@*/
PetscErrorCode MatMFFDGetH(Mat mat, PetscScalar *h)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(mat, MAT_CLASSID, 1);
  PetscAssertPointer(h, 2);
  PetscUseMethod(mat, "MatMFFDGetH_C", (Mat, PetscScalar *), (mat, h));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  MatMFFDSetFunction - Sets the function used in applying the matrix-free `MATMFFD` matrix.

  Logically Collective

  Input Parameters:
+ mat     - the matrix-free matrix `MATMFFD` created via `MatCreateSNESMF()` or `MatCreateMFFD()`
. func    - the function to use, or `NULL` to remove the current function
- funcctx - optional function context passed to function

  Level: advanced

  Notes:
  Calling `MatMFFDSetFunction()` leaves the base point unchanged and invalidates any base function value
  computed by `MATMFFD` or automatically reused from `SNES`. The next `MatMult()` that needs this value
  evaluates `func` at the base point.

  If you supplied the value with `MatMFFDSetBase()` or forced reuse of the `SNES` residual with
  `MatSNESMFSetReuseBase()`, the matrix retains that value. You must keep it consistent with `func` and `funcctx`.

  `MatCreateSNESMF()` selects the differencing function from `SNES`. Use `MatMFFDSetFunction()` to
  override that choice. Call `MatAssemblyBegin()` and `MatAssemblyEnd()` on the matrix in your Jacobian
  routine so that `SNES` can update the base point.

.seealso: [](ch_matrices), `Mat`, `MATMFFD`, `MatMFFDFn`, `MatCreateSNESMF()`, `MatMFFDGetH()`, `MatCreateMFFD()`,
          `MatMFFDSetBase()`, `MatSNESMFSetReuseBase()`, `MatMFFDSetHHistory()`, `MatMFFDResetHHistory()`, `SNESSetFunction()`
@*/
PetscErrorCode MatMFFDSetFunction(Mat mat, MatMFFDFn *func, void *funcctx)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(mat, MAT_CLASSID, 1);
  PetscTryMethod(mat, "MatMFFDSetFunction_C", (Mat, MatMFFDFn *, void *), (mat, func, funcctx));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  MatMFFDSetFunctioni - Sets the function that evaluates a single component for `MatGetDiagonal()` on a `MATMFFD` matrix

  Collective

  Input Parameters:
+ mat   - the matrix-free matrix `MATMFFD`
- funci - the component function, or `NULL` to remove the current component function and disable `MatGetDiagonal()`

  Level: advanced

  Notes:
  Set the matrix sizes before registering a component function. The row and column layouts must be congruent.
  The base vector passed to `MatMFFDSetBase()` and the diagonal vector passed to `MatGetDiagonal()`
  must have this same layout.

  Passing `NULL` requires no layout checks and leaves the callback set by `MatMFFDSetFunctioniBase()` unchanged.

  `MatGetDiagonal()` calls `funci` once for each locally owned global row index. The callback must not make MPI calls.
  Use `MatMFFDSetFunctioniBase()` for any communication needed before the local loop.

  Call `MatAssemblyBegin()` and `MatAssemblyEnd()` on the matrix-free matrix in your Jacobian evaluation routine.

.seealso: [](ch_matrices), `Mat`, `MATMFFD`, `MatMFFDiFn`, `MatMFFDSetFunction()`, `MatMFFDSetFunctioniBase()`, `MatMFFDSetBase()`, `MatGetDiagonal()`, `MatHasCongruentLayouts()`
@*/
PetscErrorCode MatMFFDSetFunctioni(Mat mat, MatMFFDiFn *funci)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(mat, MAT_CLASSID, 1);
  PetscTryMethod(mat, "MatMFFDSetFunctioni_C", (Mat, MatMFFDiFn *), (mat, funci));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  MatMFFDSetFunctioniBase - Sets an optional function that receives the base vector before component evaluations on a `MATMFFD` matrix

  Logically Collective

  Input Parameters:
+ mat  - the `MATMFFD` matrix-free matrix
- func - the function to use, or `NULL` to remove the current function

  Level: advanced

  Notes:
  If you use this you MUST call `MatAssemblyBegin()` and `MatAssemblyEnd()` on the matrix-free
  matrix inside your compute Jacobian routine.

  If `func` is provided, `MatGetDiagonal()` calls it once with the base vector before the local loop over
  components. The component function set with `MatMFFDSetFunctioni()` is required.

.seealso: [](ch_matrices), `Mat`, `MATMFFD`, `MatMFFDiBaseFn`, `MatMFFDSetFunctioni()`, `MatMFFDSetFunction()`, `MatGetDiagonal()`
@*/
PetscErrorCode MatMFFDSetFunctioniBase(Mat mat, MatMFFDiBaseFn *func)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(mat, MAT_CLASSID, 1);
  PetscTryMethod(mat, "MatMFFDSetFunctioniBase_C", (Mat, MatMFFDiBaseFn *), (mat, func));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  MatMFFDSetStencil - Selects the finite difference stencil for `MatMult()` on a `MATMFFD` matrix

  Logically Collective

  Input Parameters:
+ mat     - the `MATMFFD` matrix
- stencil - `MATMFFD_STENCIL_FORWARD` (default) or `MATMFFD_STENCIL_CENTERED`

  Options Database Key:
. -mat_mffd_stencil (forward|centered) - select the finite difference stencil

  Level: advanced

  Notes:
  Forward differencing uses $[F(u+ha)-F(u)]/h$ and can reuse $F(u)$.
  Centered differencing uses $[F(u+ha)-F(u-ha)]/(2h)$ for every nonzero direction $a$.
  It evaluates the function twice and leaves any stored value of $F(u)$ available for subsequent forward differences.
  Keep the function and its data fixed between evaluations.

  Centered differencing requires real scalars, the built-in `MATMFFD_WP` method and a recomputation period of one.
  The only supported step check is `MatMFFDCheckPositivity()`, which limits both perturbations.
  `MatMult()` checks these requirements after selecting the differencing method.

.seealso: [](ch_matrices), `MATMFFD`, `MatMFFDStencil`, `MatMFFDSetType()`, `MatMFFDSetPeriod()`, `MatMFFDSetFunctionError()`, `MatMFFDGetH()`
@*/
PetscErrorCode MatMFFDSetStencil(Mat mat, MatMFFDStencil stencil)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(mat, MAT_CLASSID, 1);
  PetscValidLogicalCollectiveEnum(mat, stencil, 2);
  PetscCheck(stencil == MATMFFD_STENCIL_FORWARD || stencil == MATMFFD_STENCIL_CENTERED, PetscObjectComm((PetscObject)mat), PETSC_ERR_ARG_OUTOFRANGE, "Unknown differencing stencil %d", (int)stencil);
  PetscTryMethod(mat, "MatMFFDSetStencil_C", (Mat, MatMFFDStencil), (mat, stencil));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  MatMFFDSetVariableScale - Sets typical variable magnitudes for computing the differencing step with `MATMFFD_DS`

  Collective

  Input Parameters:
+ mat - the `MATMFFD` matrix
- s   - typical magnitudes in the units of the variables, or `NULL` to clear them

  Level: advanced

  Notes:
  The vector `s` must have the matrix column layout and be compatible with the base vector for `VecPointwiseMult()`.
  Each entry must be finite, real and strictly positive, with a finite reciprocal.
  The matrix stores a copy of the reciprocals, so you may modify or destroy `s` after this call.

  With $D = \operatorname{diag}(1/s_i)$, `MATMFFD_DS` computes the step from $Du$ and $Da$ using a typical magnitude of one.
  The step check and the function evaluation still use the original coordinates.

  A scale vector takes precedence over `MatMFFDDSSetUtypical()` and `-mat_mffd_utypical`, even when all entries are one.
  Pass `NULL` to disable variable scaling and use the configured scalar magnitude again.
  Setting or clearing the scale forces the next DS product to recompute the step without discarding the base function value or step history.
  The scale persists across calls to `MatMFFDSetType()`. Only the built-in `MATMFFD_DS` method uses it.

.seealso: [](ch_matrices), `MATMFFD`, `MATMFFD_DS`, `MatMFFDDSSetUtypical()`, `MatMFFDSetBase()`, `MatMFFDSetCheckh()`, `MatMFFDSetPeriod()`
@*/
PetscErrorCode MatMFFDSetVariableScale(Mat mat, Vec s)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(mat, MAT_CLASSID, 1);
  if (s != NULL) {
    PetscValidHeaderSpecific(s, VEC_CLASSID, 2);
    PetscCheckSameComm(mat, 1, s, 2);
  }
  PetscTryMethod(mat, "MatMFFDSetVariableScale_C", (Mat, Vec), (mat, s));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  MatMFFDSetPeriod - Sets how often the step-size `h` is recomputed for a `MATMFFD` matrix, by default it is every time

  Logically Collective

  Input Parameters:
+ mat    - the `MATMFFD` matrix-free matrix
- period - positive integer, 1 for every product, 2 for every second product, etc.

  Options Database Key:
. -mat_mffd_period period - Sets how often `h` is recomputed

  Level: advanced

.seealso: [](ch_matrices), `Mat`, `MATMFFD`, `MatCreateSNESMF()`, `MatMFFDGetH()`,
          `MatMFFDSetHHistory()`, `MatMFFDResetHHistory()`
@*/
PetscErrorCode MatMFFDSetPeriod(Mat mat, PetscInt period)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(mat, MAT_CLASSID, 1);
  PetscValidLogicalCollectiveInt(mat, period, 2);
  PetscTryMethod(mat, "MatMFFDSetPeriod_C", (Mat, PetscInt), (mat, period));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  MatMFFDSetFunctionError - Sets the square root of the relative error in function evaluations for a `MATMFFD` matrix

  Logically Collective

  Input Parameters:
+ mat   - the `MATMFFD` matrix-free matrix
- error - square root of the relative error in function evaluations (defaults to `PETSC_SQRT_MACHINE_EPSILON`)

  Options Database Key:
. -mat_mffd_err error_rel - square root of the relative error in function evaluations

  Level: advanced

  Note:
  See `MATMFFD_WP` (the default) and `MATMFFD_DS` for the formulas that use this value to compute the differencing parameter `h`.

.seealso: [](ch_matrices), `Mat`, `MATMFFD`, `MatCreateSNESMF()`, `MatMFFDGetH()`, `MatCreateMFFD()`,
          `MatMFFDSetHHistory()`, `MatMFFDResetHHistory()`
@*/
PetscErrorCode MatMFFDSetFunctionError(Mat mat, PetscReal error)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(mat, MAT_CLASSID, 1);
  PetscValidLogicalCollectiveReal(mat, error, 2);
  PetscTryMethod(mat, "MatMFFDSetFunctionError_C", (Mat, PetscReal), (mat, error));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  MatMFFDSetHHistory - Sets an array to record the differencing parameters used by `MatMult()` on a `MATMFFD` matrix

  Logically Collective

  Input Parameters:
+ J        - the `MATMFFD` matrix-free matrix
. history  - caller-owned array to store the steps, or `NULL` to disable recording
- nhistory - capacity of `history`, or zero to disable recording

  Level: advanced

  Notes:
  Keep the array allocated until the next call to `MatMFFDSetHHistory()` or until the matrix is destroyed.
  Once the array is full, subsequent steps are discarded until the history is reset.

  Setting the array resets the history counter without changing the value returned by `MatMFFDGetH()`.
  Use `MatMFFDResetHHistory()` to restart recording in the same array.

.seealso: [](ch_matrices), `Mat`, `MATMFFD`, `MatMFFDGetH()`, `MatCreateSNESMF()`,
          `MatMFFDGetHHistory()`, `MatMFFDResetHHistory()`, `MatMFFDSetFunctionError()`
@*/
PetscErrorCode MatMFFDSetHHistory(Mat J, PetscScalar history[], PetscInt nhistory)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(J, MAT_CLASSID, 1);
  if (history != NULL) PetscAssertPointer(history, 2);
  PetscValidLogicalCollectiveInt(J, nhistory, 3);
  PetscCheck(nhistory >= 0, PetscObjectComm((PetscObject)J), PETSC_ERR_ARG_OUTOFRANGE, "The number of differencing steps to record must be nonnegative, not %" PetscInt_FMT, nhistory);
  PetscUseMethod(J, "MatMFFDSetHHistory_C", (Mat, PetscScalar[], PetscInt), (J, history, nhistory));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  MatMFFDGetHHistory - Gets the differencing steps recorded by `MatMult()` on a `MATMFFD` matrix

  Not Collective

  Input Parameter:
. J - the `MATMFFD` matrix

  Output Parameters:
+ history  - [optional] read-only pointer to the array supplied to `MatMFFDSetHHistory()`, or `NULL` if no array is set
- nhistory - [optional] number of steps recorded in the array since the last reset

  Level: advanced

  Notes:
  `MatMult()` records the step before evaluating the function, even if the function reports a domain error.
  A centered difference records one positive half-width for the two evaluations.

  The caller of `MatMFFDSetHHistory()` owns the array. The returned pointer is borrowed until the array is
  replaced or the matrix is destroyed. Only the first `nhistory` entries are valid.

  `MatMFFDResetHHistory()`, `MatMFFDSetBase()`, and `MatAssemblyEnd()` reset the count to zero.
  Subsequent calls to `MatMult()` overwrite the array starting at the first entry.

.seealso: [](ch_matrices), `Mat`, `MATMFFD`, `MatMFFDSetHHistory()`, `MatMFFDResetHHistory()`, `MatMFFDGetH()`
@*/
PetscErrorCode MatMFFDGetHHistory(Mat J, const PetscScalar *history[], PetscInt *nhistory)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(J, MAT_CLASSID, 1);
  if (history != NULL) PetscAssertPointer(history, 2);
  if (nhistory != NULL) PetscAssertPointer(nhistory, 3);
  PetscUseMethod(J, "MatMFFDGetHHistory_C", (Mat, const PetscScalar *[], PetscInt *), (J, history, nhistory));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  MatMFFDResetHHistory - Restarts recording of differencing parameters for a `MATMFFD` matrix

  Logically Collective

  Input Parameter:
. J - the matrix-free matrix context

  Level: advanced

  Notes:
  The next recorded step overwrites the first entry of the array supplied to `MatMFFDSetHHistory()`.
  Resetting the history leaves the current step and the cached function value at the base point unchanged.

  `MatMFFDSetBase()` and `MatAssemblyEnd()` also reset the history.

.seealso: [](ch_matrices), `Mat`, `MATMFFD`, `MatMFFDGetH()`, `MatCreateSNESMF()`,
          `MatMFFDSetHHistory()`, `MatMFFDGetHHistory()`, `MatMFFDSetFunctionError()`
@*/
PetscErrorCode MatMFFDResetHHistory(Mat J)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(J, MAT_CLASSID, 1);
  PetscTryMethod(J, "MatMFFDResetHHistory_C", (Mat), (J));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  MatMFFDSetBase - Sets the base point `U` for Jacobian-vector products with a `MATMFFD` matrix

  Logically Collective

  Input Parameters:
+ J - the `MATMFFD` matrix
. U - the base point, with the column layout of `J`
- F - (optional) function value at `U` with the row layout of `J`, or `NULL` to have `MATMFFD` compute it

  Level: advanced

  Notes:
  This routine stores a copy of the base point, so you may modify or destroy `U` after this call.

  If `F` is `NULL`, `MatMult()` evaluates the function at `U` the first time it needs the value and
  caches it for subsequent products. Calling `MatAssemblyBegin()` and `MatAssemblyEnd()` invalidates
  this cache even if `U` is unchanged. Use assembly to signal a change in the function context.
  The next `MatMult()` that needs the value recomputes it.

  If you supply `F`, the matrix retains a reference to it until you set a new base or destroy the matrix.
  You may release your reference with `VecDestroy()`. Ordinary forward differencing uses the values in `F`
  directly, and assembly does not update them. You must ensure that these values remain consistent with
  the saved base point and the function set with `MatMFFDSetFunction()`.

  Centered and complex-step differencing neither use nor update the supplied `F`.

.seealso: [](ch_matrices), `Mat`, `MATMFFD`, `MatMult()`, `MatMFFDSetFunction()`, `MatCreateSNESMF()`
@*/
PetscErrorCode MatMFFDSetBase(Mat J, Vec U, Vec F)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(J, MAT_CLASSID, 1);
  PetscValidHeaderSpecific(U, VEC_CLASSID, 2);
  if (F != NULL) PetscValidHeaderSpecific(F, VEC_CLASSID, 3);
  PetscTryMethod(J, "MatMFFDSetBase_C", (Mat, Vec, Vec), (J, U, F));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  MatMFFDSetCheckh - Sets a function that checks and optionally adjusts the differencing parameter `h` for a `MATMFFD` matrix

  Logically Collective

  Input Parameters:
+ J   - the `MATMFFD` matrix
. fun - the function that checks `h`, see `MatMFFDCheckhFn`
- ctx - any context needed by the function

  Options Database Keys:
. -mat_mffd_check_positivity (true|false) - keep the real part of each perturbed point nonnegative

  Level: advanced

  Notes:
  `MatMult()` calls `fun` after the differencing method computes `h`. The adjusted step must be finite and nonzero.

  With `MATMFFD_STENCIL_CENTERED`, only `MatMFFDCheckPositivity()` is supported. It checks both endpoints.

  With `-mat_mffd_complex true`, `MatMult()` skips `MatMFFDCheckPositivity()` but calls other check functions before
  multiplying `h` by the imaginary unit. The adjusted step must be real so that the perturbation is purely imaginary.

.seealso: [](ch_matrices), `Mat`, `MATMFFD`, `MatMFFDCheckhFn`, `MatMFFDCheckPositivity()`
@*/
PetscErrorCode MatMFFDSetCheckh(Mat J, MatMFFDCheckhFn *fun, PetscCtx ctx)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(J, MAT_CLASSID, 1);
  PetscTryMethod(J, "MatMFFDSetCheckh_C", (Mat, MatMFFDCheckhFn *, void *), (J, fun, ctx));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  MatMFFDCheckPositivity - Reduces the magnitude of `h` if needed to keep the real part of each entry of $U + h \, a$ nonnegative

  Collective

  Input Parameters:
+ dummy - context variable (unused)
. U     - base vector with nonnegative real part
- a     - direction vector

  Input/Output Parameter:
. h - proposed differencing step on input, adjusted step on output

  Options Database Keys:
. -mat_mffd_check_positivity (true|false) - select this check for `MATMFFD`, ignored with `-mat_mffd_complex true`

  Level: advanced

  Notes:
  Pass this function to `MatMFFDSetCheckh()` to limit the step without changing its sign or complex phase.
  The step is unchanged unless a component would decrease to zero or below. In that case, this routine
  uses 99% of the step to the first such boundary to prevent roundoff from making the component negative.
  If no nonzero step in the proposed direction is feasible, this routine returns an error.

  When this check is selected with `MATMFFD_STENCIL_CENTERED`, `MatMult()` uses the same shortened half-width
  for $U+h\,a$ and $U-h\,a$. A zero component of $U$ requires the corresponding component of $a$ to be zero.

  With `-mat_mffd_complex true`, the perturbation is purely imaginary for real inputs, so `MatMult()` skips this check.

.seealso: [](ch_matrices), `Mat`, `MATMFFD`, `MatMFFDSetCheckh()`
@*/
PetscErrorCode MatMFFDCheckPositivity(void *dummy, Vec U, Vec a, PetscScalar *h)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(U, VEC_CLASSID, 2);
  PetscValidHeaderSpecific(a, VEC_CLASSID, 3);
  PetscCheckSameComm(U, 2, a, 3);
  VecCheckSameSize(U, 2, a, 3);
  PetscAssertPointer(h, 4);
  PetscCall(MatMFFDCheckPositivity_Private(U, a, h, PETSC_FALSE));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatMFFDCheckPositivity_Private(Vec U, Vec a, PetscScalar *h, PetscBool centered)
{
  PetscReal          hmag, limit;
  PetscScalar        phase;
  const PetscScalar *u_vec, *a_vec;
  PetscInt           n;
  MPI_Comm           comm;

  PetscFunctionBegin;
  PetscCall(PetscObjectGetComm((PetscObject)U, &comm));
  hmag = PetscAbsScalar(*h);
  PetscCheck(PetscIsInfOrNanReal(hmag) == PETSC_FALSE && hmag > 0.0, comm, PETSC_ERR_FP, "The differencing parameter h must be finite and nonzero");
  phase = *h / hmag;
  limit = hmag;
  PetscCall(VecGetArrayRead(U, &u_vec));
  PetscCall(VecGetArrayRead(a, &a_vec));
  PetscCall(VecGetLocalSize(U, &n));
  for (PetscInt i = 0; i < n; i++) {
    const PetscReal u = PetscRealPart(u_vec[i]), d = centered == PETSC_TRUE ? PetscAbsScalar(a_vec[i]) : -PetscRealPart(phase * a_vec[i]);

    if (u < 0.0) {
      limit = -1.0;
      break;
    }
    // For d < 1, test the proposed step first to avoid overflow in u/d.
    if (d > 0.0 && (d >= 1.0 || u <= hmag * d)) {
      const PetscReal bound = u / d;

      if (bound <= hmag) limit = PetscMin(limit, PetscRealConstant(0.99) * bound);
    }
  }
  PetscCall(VecRestoreArrayRead(U, &u_vec));
  PetscCall(VecRestoreArrayRead(a, &a_vec));
  PetscCallMPI(MPIU_Allreduce(MPI_IN_PLACE, &limit, 1, MPIU_REAL, MPIU_MIN, comm));
  PetscCheck(limit >= 0.0, comm, PETSC_ERR_ARG_OUTOFRANGE, "The real part of the base vector must be nonnegative");
  PetscCheck(limit > 0.0, comm, PETSC_ERR_ARG_OUTOFRANGE, "No nonzero step in the proposed direction keeps the real part of the perturbed vector nonnegative");
  if (limit < hmag) {
    PetscCall(PetscInfo(U, "Reducing the magnitude of h from %g to %g to preserve nonnegativity\n", (double)hmag, (double)limit));
    *h = phase * limit;
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}
