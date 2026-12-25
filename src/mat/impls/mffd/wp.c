/*MC
   MATMFFD_WP - Implements an approach for computing the differencing parameter
   $h$ used with the finite difference based matrix-free Jacobian {cite}`pw98`.

   Let $\delta$ be the square root of the relative error in the function, set by `MatMFFDSetFunctionError()`.
   The default forward difference uses $h = \delta \sqrt{1 + \|u\|_2} / \|a\|_2$.
   The centered difference uses the NITSOL second-order half-width
   $h = \sqrt[3]{(1 + \|u\|_2)\delta^2} / \|a\|_2$, with $\delta^2$ in place of machine precision.

   Options Database Key:
.   -mat_mffd_compute_normu (true|false) - recompute the norm of u every time, see `MatMFFDWPSetComputeNormU()`

   Level: intermediate

   Notes:
   By default, `MATMFFD_WP` computes $\|u\|$ once per base point. Subsequent steps require no global
   reduction when `VecNorm()` can reuse a cached value for $\|a\|$. This can occur with left-preconditioned
   `KSPGMRES`, which passes a normalized Krylov vector to `MatMult()`.

.seealso: `MATMFFD`, `MATMFFD_DS`, `MatMFFDSetStencil()`, `MatCreateMFFD()`, `MatCreateSNESMF()`, `MatMFFDWPSetComputeNormU()`
M*/

/*
    This include file defines the data structure  MatMFFD that
   includes information about the computation of h. It is shared by
   all implementations that people provide.

   See snesmfjdef.c for  a full set of comments on the routines below.
*/
#include <petsc/private/matimpl.h>
#include <../src/mat/impls/mffd/mffdimpl.h> /*I  "petscmat.h"   I*/

typedef struct {
  PetscReal normUfact; /* previous 1.0 + || U || */
  PetscBool computenormU;
} MatMFFD_WP;

/*
     MatMFFDCompute_WP - code for
   computing h with matrix-free finite differences.

  Input Parameters:
+   ctx - the matrix-free context
.   U - the location at which you want the Jacobian
-   a - the direction you want the derivative

  Output Parameters:
+   h         - the differencing step for a valid direction
-   direction - status of the direction when computing a new step
*/
PetscErrorCode MatMFFDCompute_WP(MatMFFD ctx, Vec U, Vec a, PetscScalar *h, MatMFFDDirection *direction)
{
  MatMFFD_WP *hctx = (MatMFFD_WP *)ctx->hctx;
  PetscReal   normU, norma;

  PetscFunctionBegin;
  *direction = MATMFFD_DIRECTION_VALID;
  if (!(ctx->count % ctx->recomputeperiod)) {
    if (hctx->computenormU == PETSC_TRUE || ctx->count == 0) {
      PetscCall(VecNorm(U, NORM_2, &normU));
      hctx->normUfact = 1.0 + normU;
    }
    PetscCall(VecNorm(a, NORM_2, &norma));
    *direction = MatMFFDClassifyDirection(norma);
    if (*direction != MATMFFD_DIRECTION_VALID) PetscFunctionReturn(PETSC_SUCCESS);
    if (ctx->stencil == MATMFFD_STENCIL_CENTERED) {
      // Take cube roots before multiplying to avoid overflow or underflow in error_rel squared.
      const PetscReal d = PetscCbrtReal(ctx->error_rel);

      *h = PetscCbrtReal(hctx->normUfact) * (d * d) / norma;
    } else *h = ctx->error_rel * PetscSqrtReal(hctx->normUfact) / norma;
  } else *h = ctx->currenth;
  ctx->count++;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*
   MatMFFDView_WP - Prints information about this particular
     method for computing h. Note that this does not print the general
     information about the matrix-free, that is printed by the calling
     routine.

  Input Parameters:
+   ctx - the matrix-free context
-   viewer - the PETSc viewer

*/
static PetscErrorCode MatMFFDView_WP(MatMFFD ctx, PetscViewer viewer)
{
  MatMFFD_WP *hctx = (MatMFFD_WP *)ctx->hctx;
  PetscBool   isascii;

  PetscFunctionBegin;
  PetscCall(PetscObjectTypeCompare((PetscObject)viewer, PETSCVIEWERASCII, &isascii));
  if (isascii == PETSC_TRUE) {
    if (hctx->computenormU == PETSC_TRUE) {
      PetscCall(PetscViewerASCIIPrintf(viewer, "    Computes normU\n"));
    } else {
      PetscCall(PetscViewerASCIIPrintf(viewer, "    Does not compute normU\n"));
    }
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*
   MatMFFDSetFromOptions_WP - Looks in the options database for
     any options appropriate for this method

  Input Parameter:
.  ctx - the matrix-free context

*/
static PetscErrorCode MatMFFDSetFromOptions_WP(MatMFFD ctx, PetscOptionItems PetscOptionsObject)
{
  MatMFFD_WP *hctx = (MatMFFD_WP *)ctx->hctx;

  PetscFunctionBegin;
  PetscOptionsHeadBegin(PetscOptionsObject, "Walker-Pernice options");
  PetscCall(PetscOptionsBool("-mat_mffd_compute_normu", "Compute the norm of u", "MatMFFDWPSetComputeNormU", hctx->computenormU, &hctx->computenormU, NULL));
  PetscOptionsHeadEnd();
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatMFFDDestroy_WP(MatMFFD ctx)
{
  PetscFunctionBegin;
  PetscCall(PetscObjectComposeFunction((PetscObject)ctx->mat, "MatMFFDWPSetComputeNormU_C", NULL));
  PetscCall(PetscFree(ctx->hctx));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatMFFDWPSetComputeNormU_P(Mat mat, PetscBool flag)
{
  MatMFFD     ctx;
  MatMFFD_WP *hctx;

  PetscFunctionBegin;
  PetscCall(MatShellGetContext(mat, &ctx));
  hctx               = (MatMFFD_WP *)ctx->hctx;
  hctx->computenormU = flag;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  MatMFFDWPSetComputeNormU - Sets whether the Walker-Pernice method recomputes the norm of the base vector each time it computes `h`

  Logically Collective

  Input Parameters:
+ A    - the `MATMFFD` matrix
- flag - `PETSC_TRUE` to recompute $\|U\|$ each time, `PETSC_FALSE` to reuse it for the same base vector (default)

  Options Database Key:
. -mat_mffd_compute_normu (true|false) - recompute the norm of the base vector each time (default false)

  Level: advanced

  Note:
  See the manual page for `MATMFFD_WP` for a complete description of the
  algorithm used to compute h.

.seealso: `MATMFFD_WP`, `MATMFFD`, `MatMFFDSetFunctionError()`, `MatCreateSNESMF()`
@*/
PetscErrorCode MatMFFDWPSetComputeNormU(Mat A, PetscBool flag)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(A, MAT_CLASSID, 1);
  PetscTryMethod(A, "MatMFFDWPSetComputeNormU_C", (Mat, PetscBool), (A, flag));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*
     MatCreateMFFD_WP - Standard PETSc code for
   computing h with matrix-free finite differences.

   Input Parameter:
.  ctx - the matrix-free context created by MatCreateMFFD()

*/
PETSC_EXTERN PetscErrorCode MatCreateMFFD_WP(MatMFFD ctx)
{
  MatMFFD_WP *hctx;

  PetscFunctionBegin;
  /* allocate my own private data structure */
  PetscCall(PetscNew(&hctx));
  ctx->hctx          = (void *)hctx;
  hctx->computenormU = PETSC_FALSE;

  /* set the functions I am providing */
  ctx->ops->compute        = MatMFFDCompute_WP;
  ctx->ops->destroy        = MatMFFDDestroy_WP;
  ctx->ops->view           = MatMFFDView_WP;
  ctx->ops->setfromoptions = MatMFFDSetFromOptions_WP;

  PetscCall(PetscObjectComposeFunction((PetscObject)ctx->mat, "MatMFFDWPSetComputeNormU_C", MatMFFDWPSetComputeNormU_P));
  PetscFunctionReturn(PETSC_SUCCESS);
}
