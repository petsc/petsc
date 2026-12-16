/*
  Implements the DS PETSc approach for computing the h
  parameter used with the finite difference based matrix-free
  Jacobian-vector products.

  To make your own: clone this file and modify for your needs.

  Mandatory functions:
  -------------------
      MatMFFDCompute_  - for a given point and direction computes h

      MatCreateMFFD _ - fills in the MatMFFD data structure
                           for this particular implementation

   Optional functions:
   -------------------
      MatMFFDView_ - prints information about the parameters being used.
                       This is called when SNESView() or -snes_view is used.

      MatMFFDSetFromOptions_ - checks the options database for options that
                               apply to this method.

      MatMFFDDestroy_ - frees any space allocated by the routines above

*/

/*
    This include file defines the data structure  MatMFFD that
   includes information about the computation of h. It is shared by
   all implementations that people provide
*/
#include <petsc/private/matimpl.h>
#include <../src/mat/impls/mffd/mffdimpl.h> /*I  "petscmat.h"   I*/

/*
      The  method has one parameter that is used to
   "cutoff" very small values. This is stored in a data structure
   that is only visible to this file. If your method has no parameters
   it can omit this, if it has several simply reorganize the data structure.
   The data structure is "hung-off" the MatMFFD data structure in
   the void *hctx; field.
*/
typedef struct {
  PetscReal utypical; /* typical magnitude of the components of U */
} MatMFFD_DS;

static PetscErrorCode MatMFFDCompute_DS(MatMFFD ctx, Vec U, Vec a, PetscScalar *h, MatMFFDDirection *direction)
{
  MatMFFD_DS *hctx = (MatMFFD_DS *)ctx->hctx;
  PetscReal   nrm, sum, utypical = hctx->utypical;
  PetscScalar dot;

  PetscFunctionBegin;
  *direction = MATMFFD_DIRECTION_VALID;
  if (!(ctx->count % ctx->recomputeperiod)) {
    /*
     This algorithm requires 2 norms and 1 inner product. Rather than
     use directly the VecNorm() and VecDot() routines (and thus have
     three separate collective operations, we use the VecxxxBegin/End() routines
    */
    PetscCall(VecDotBegin(U, a, &dot));
    PetscCall(VecNormBegin(a, NORM_1, &sum));
    PetscCall(VecNormBegin(a, NORM_2, &nrm));
    PetscCall(VecDotEnd(U, a, &dot));
    PetscCall(VecNormEnd(a, NORM_1, &sum));
    PetscCall(VecNormEnd(a, NORM_2, &nrm));

    *direction = MatMFFDClassifyDirection(nrm);
    if (*direction != MATMFFD_DIRECTION_VALID) PetscFunctionReturn(PETSC_SUCCESS);

    /*
      Safeguard for step sizes that are "too small"
    */
    if (PetscAbsScalar(dot) < utypical * sum) dot = PetscRealPart(dot) < 0.0 ? -utypical * sum : utypical * sum;
    *h = dot * ctx->error_rel / (nrm * nrm);
    PetscCheck(!PetscIsInfOrNanScalar(*h), PETSC_COMM_SELF, PETSC_ERR_PLIB, "Differencing parameter is not a number sum = %g dot = %g norm = %g", (double)sum, (double)PetscRealPart(dot), (double)nrm);
  } else *h = ctx->currenth;
  ctx->count++;
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatMFFDView_DS(MatMFFD ctx, PetscViewer viewer)
{
  MatMFFD_DS *hctx = (MatMFFD_DS *)ctx->hctx;
  PetscBool   isascii;

  PetscFunctionBegin;
  /*
     Currently this only handles the ascii file viewers, others
     could be added, but for this type of object other viewers
     make less sense
  */
  PetscCall(PetscObjectTypeCompare((PetscObject)viewer, PETSCVIEWERASCII, &isascii));
  if (isascii == PETSC_TRUE) PetscCall(PetscViewerASCIIPrintf(viewer, "    utypical=%g (typical magnitude of the base vector components)\n", (double)hctx->utypical));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatMFFDSetFromOptions_DS(MatMFFD ctx, PetscOptionItems PetscOptionsObject)
{
  MatMFFD_DS *hctx = (MatMFFD_DS *)ctx->hctx;

  PetscFunctionBegin;
  PetscOptionsHeadBegin(PetscOptionsObject, "Finite difference matrix-free parameters");
  PetscCall(PetscOptionsDeprecated("-mat_mffd_umin", "-mat_mffd_utypical", "3.27", NULL));
  PetscCall(PetscOptionsReal("-mat_mffd_utypical", "Typical magnitude of the base vector components", "MatMFFDDSSetUtypical", hctx->utypical, &hctx->utypical, NULL));
  PetscOptionsHeadEnd();
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatMFFDDestroy_DS(MatMFFD ctx)
{
  PetscFunctionBegin;
  PetscCall(PetscObjectComposeFunction((PetscObject)ctx->mat, "MatMFFDDSSetUtypical_C", NULL));
  PetscCall(PetscFree(ctx->hctx));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatMFFDDSSetUtypical_DS(Mat mat, PetscReal utypical)
{
  MatMFFD     ctx = NULL;
  MatMFFD_DS *hctx;

  PetscFunctionBegin;
  PetscCall(MatShellGetContext(mat, &ctx));
  PetscCheck(ctx != NULL, PETSC_COMM_SELF, PETSC_ERR_ARG_WRONG, "MatMFFDDSSetUtypical() attached to non-shell matrix");
  hctx           = (MatMFFD_DS *)ctx->hctx;
  hctx->utypical = utypical;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  MatMFFDDSSetUtypical - Sets the typical component magnitude used by `MATMFFD_DS` to compute the differencing parameter $h$.

  Logically Collective

  Input Parameters:
+ A        - the `MATMFFD` matrix
- utypical - typical magnitude of the components of the base vector, defaults to 1.0

  Options Database Key:
. -mat_mffd_utypical utypical - set the typical component magnitude

  Level: advanced

  Notes:
  Set the type to `MATMFFD_DS` with `MatMFFDSetType()` before calling this routine.

  Choose `utypical` according to the scale of the problem. The default assumes that the components
  are of order one. The precision enters the step through the relative error in function evaluations,
  whose square root defaults to `PETSC_SQRT_MACHINE_EPSILON`. See `MATMFFD_DS` for the formula.

.seealso: `MATMFFD`, `MATMFFD_DS`, `MatMFFDSetType()`, `MatMFFDSetFunctionError()`, `MatCreateSNESMF()`
@*/
PetscErrorCode MatMFFDDSSetUtypical(Mat A, PetscReal utypical)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(A, MAT_CLASSID, 1);
  PetscValidLogicalCollectiveReal(A, utypical, 2);
  PetscTryMethod(A, "MatMFFDDSSetUtypical_C", (Mat, PetscReal), (A, utypical));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*MC
   MATMFFD_DS - Computes the differencing parameter $h$ for matrix-free Jacobian-vector products with `MatMult()`.

   Options Database Key:
.  -mat_mffd_utypical utypical - typical magnitude of the base vector components (default 1.0), see `MatMFFDDSSetUtypical()`

   Level: intermediate

   Notes:
   For a real base vector $u$ and a nonzero real direction $a$, the step is

   $$
   h = e_{\mathrm{rel}} \operatorname{sign}(u^T a) \frac{\max(|u^T a|, u_{\mathrm{typ}} \|a\|_1)}{\|a\|_2^2},
   $$

   where $\operatorname{sign}(0) = 1$ and $e_{\mathrm{rel}}$ is the square root of the relative error in function evaluations.
   The term $u_{\mathrm{typ}} \|a\|_1$ prevents a vanishing step when $a$ is nearly orthogonal to $u$.

   Brown and Saad {cite}`brownsaad:90` (pp. 468-469) extend the coordinate differencing rule of Dennis and Schnabel
   {cite}`dennis:83` to arbitrary directions. `MATMFFD_DS` uses the same typical magnitude $u_{\mathrm{typ}}$ for every component of $u$.

   The two norms and the inner product normally share one global reduction. With thread safety enabled,
   PETSc computes them separately. See `MATMFFD_WP` for a method that can reuse cached norms.

.seealso: `MATMFFD`, `MATMFFD_WP`, `MatCreateMFFD()`, `MatCreateSNESMF()`, `MatMFFDDSSetUtypical()`
M*/
PETSC_EXTERN PetscErrorCode MatCreateMFFD_DS(MatMFFD ctx)
{
  MatMFFD_DS *hctx;

  PetscFunctionBegin;
  /* allocate my own private data structure */
  PetscCall(PetscNew(&hctx));
  ctx->hctx      = (void *)hctx;
  hctx->utypical = 1.0;

  /* set the functions I am providing */
  ctx->ops->compute        = MatMFFDCompute_DS;
  ctx->ops->destroy        = MatMFFDDestroy_DS;
  ctx->ops->view           = MatMFFDView_DS;
  ctx->ops->setfromoptions = MatMFFDSetFromOptions_DS;

  PetscCall(PetscObjectComposeFunction((PetscObject)ctx->mat, "MatMFFDDSSetUtypical_C", MatMFFDDSSetUtypical_DS));
  PetscFunctionReturn(PETSC_SUCCESS);
}
