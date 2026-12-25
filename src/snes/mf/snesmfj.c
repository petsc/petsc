#include <petsc/private/snesimpl.h> /*I  "petscsnes.h" I*/
#include <petscdm.h>                /*I  "petscdm.h"   I*/
#include <../src/mat/impls/mffd/mffdimpl.h>
#include <petsc/private/matimpl.h>

/*@
  MatMFFDComputeJacobian - Tells the matrix-free Jacobian object the new location at which
  Jacobian matrix-vector products will be computed at, i.e. J(x) * a. The x is obtained
  from the `SNES` object (using `SNESGetSolution()`).

  Collective

  Input Parameters:
+ snes  - the nonlinear solver context
. x     - the point at which the Jacobian-vector products will be performed
. jac   - the matrix-free Jacobian object of `MatType` `MATMFFD`, likely obtained with `MatCreateSNESMF()`
. B     - either the same as `jac` or another matrix type (ignored)
- dummy - the application context (ignored)

  Options Database Key:
. -snes_mf (true|false) - use the matrix created with `MatCreateSNESMF()` to set up the Jacobian at each Newton iteration

  Level: developer

  Notes:
  If `MatMFFDSetBase()` is ever called on `jac` then this routine will NO longer get
  the `x` from the `SNES` object and `MatMFFDSetBase()` must from that point on be used to
  change the base vector `x`.

  This can be passed into `SNESSetJacobian()` as the Jacobian evaluation function argument
  when using a completely matrix-free solver,
  that is the B matrix is also the same matrix operator. This is used when you select
  -snes_mf but rarely used directly by users. (All this routine does is call `MatAssemblyBegin/End()` on
  the `Mat` `jac`.)

.seealso: [](ch_snes), `MatMFFDGetH()`, `MatCreateSNESMF()`, `MatMFFDSetBase()`, `MatCreateMFFD()`, `MATMFFD`,
          `MatMFFDSetHHistory()`, `MatMFFDSetFunctionError()`, `SNESSetJacobian()`
@*/
PetscErrorCode MatMFFDComputeJacobian(SNES snes, Vec x, Mat jac, Mat B, void *dummy)
{
  PetscFunctionBegin;
  PetscCall(MatAssemblyBegin(jac, MAT_FINAL_ASSEMBLY));
  PetscCall(MatAssemblyEnd(jac, MAT_FINAL_ASSEMBLY));
  PetscFunctionReturn(PETSC_SUCCESS);
}

PETSC_SINGLE_LIBRARY_VISIBILITY_INTERNAL PetscErrorCode MatAssemblyEnd_MFFD(Mat, MatAssemblyType);
PETSC_SINGLE_LIBRARY_VISIBILITY_INTERNAL PetscErrorCode MatCreateVecs_MFFD(Mat, Vec *, Vec *);
PETSC_SINGLE_LIBRARY_VISIBILITY_INTERNAL PetscErrorCode MatMFFDSetBase_MFFD(Mat, Vec, Vec);

/*@
  MatSNESMFGetSNES - returns the `SNES` associated with a matrix created with `MatCreateSNESMF()`

  Not Collective

  Input Parameter:
. J - the matrix

  Output Parameter:
. snes - the `SNES` object

  Level: advanced

.seealso: [](ch_snes), `Mat`, `SNES`, `MatCreateSNESMF()`
@*/
PetscErrorCode MatSNESMFGetSNES(Mat J, SNES *snes)
{
  MatMFFD j;

  PetscFunctionBegin;
  PetscCall(MatShellGetContext(J, &j));
  *snes = (SNES)j->ctx;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*
  Update the base point from the current SNES solution.
  MatSNESMFSetReuseBase() allows the caller to force reuse of the
  SNES residual even when a different function is used for differencing.
*/
static PetscErrorCode MatAssemblyEnd_SNESMF_Private(Mat J, MatAssemblyType mt, PetscBool force)
{
  MatMFFD   j;
  SNES      snes;
  Vec       u, f = NULL;
  PetscBool reuse = force;

  PetscFunctionBegin;
  PetscCall(MatAssemblyEnd_MFFD(J, mt));
  PetscCall(MatShellGetContext(J, &j));
  snes = (SNES)j->ctx;
  PetscCall(SNESGetSolution(snes, &u));
  // The SNES residual may differ from the value of the differencing function at the base point.
  if (force == PETSC_FALSE && j->func == (MatMFFDFn *)SNESComputeFunction && j->funcctx == snes) {
    DM     dm;
    DMSNES dms;

    PetscCall(SNESGetDM(snes, &dm));
    PetscCall(DMGetDMSNES(dm, &dms));
    if (dms->ops->computemffunction == NULL) reuse = PETSC_TRUE;
  }
  if (reuse == PETSC_TRUE) PetscCall(SNESGetFunction(snes, &f, NULL, NULL));
  PetscCall(MatMFFDSetBase_MFFD(J, u, f));
  if (f != NULL && force == PETSC_FALSE) j->current_f_state = MATMFFD_F_AUTOMATIC;
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatAssemblyEnd_SNESMF(Mat J, MatAssemblyType mt)
{
  PetscFunctionBegin;
  PetscCall(MatAssemblyEnd_SNESMF_Private(J, mt, PETSC_FALSE));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatAssemblyEnd_SNESMF_UseBase(Mat J, MatAssemblyType mt)
{
  PetscFunctionBegin;
  PetscCall(MatAssemblyEnd_SNESMF_Private(J, mt, PETSC_TRUE));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatCreateVecs_SNESMF(Mat J, Vec *right, Vec *left)
{
  SNES snes;
  Vec  u, f;

  PetscFunctionBegin;
  PetscCall(MatSNESMFGetSNES(J, &snes));
  PetscCall(SNESGetSolution(snes, &u));
  PetscCall(SNESGetFunction(snes, &f, NULL, NULL));
  if (right != NULL) PetscCall(VecDuplicate(u != NULL ? u : f, right));
  if (left != NULL) PetscCall(VecDuplicate(f, left));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatMFFDSetBase_SNESMF(Mat J, Vec U, Vec F)
{
  PetscFunctionBegin;
  PetscCall(MatMFFDSetBase_MFFD(J, U, F));
  // An explicit base permanently disables automatic base updates from SNES.
  J->ops->assemblyend = MatAssemblyEnd_MFFD;
  J->ops->getvecs     = MatCreateVecs_MFFD;
  PetscCall(PetscObjectComposeFunction((PetscObject)J, "MatMFFDSetBase_C", MatMFFDSetBase_MFFD));
  PetscCall(PetscObjectComposeFunction((PetscObject)J, "MatSNESMFSetReuseBase_C", NULL));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatSNESMFSetReuseBase_SNESMF(Mat J, PetscBool use)
{
  PetscFunctionBegin;
  if (use == PETSC_TRUE) {
    J->ops->assemblyend = MatAssemblyEnd_SNESMF_UseBase;
  } else {
    J->ops->assemblyend = MatAssemblyEnd_SNESMF;
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  MatSNESMFSetReuseBase - Sets whether to force reuse of the `SNES` residual at the base point for matrix-free differencing

  Logically Collective

  Input Parameters:
+ J   - the matrix created with `MatCreateSNESMF()`
- use - `PETSC_TRUE` to force reuse of the `SNES` residual, `PETSC_FALSE` for automatic selection (default)

  Level: advanced

  Notes:
  By default, assembly reuses the residual when the differencing function is `SNESComputeFunction()`
  with the same `SNES` context that created `J` and the `DM` has no separate matrix-free function.
  Calling `MatMFFDSetFunction()` after assembly cancels this automatic reuse until the next assembly.

  With `use` set to `PETSC_TRUE`, ordinary forward differencing uses the quotient $[G(u + h a) - F(u)]/h$,
  where $G$ is the differencing function and $F(u)$ is the `SNES` residual. The caller must ensure that
  $G(u) = F(u)$, even after a call to `MatMFFDSetFunction()`.

  Centered and complex-step differencing do not use the base residual in the quotient.

  After an explicit call to `MatMFFDSetBase()`, this routine has no effect. The caller controls both
  the base point and the optional function value at that point.

  Developer Notes:
  This was provided for the MOOSE team who desired to have a `SNESSetFunction()` function that could change configurations (similar to variable
  switching) to contacts while the function provided to `MatMFFDSetFunction()` cannot. Except for the possibility of changing the configuration
  both functions compute the same mathematical function so the differencing makes sense.

.seealso: [](ch_snes), `SNES`, `MATMFFD`, `MatMFFDSetBase()`, `MatMFFDSetFunction()`, `SNESSetFunction()`, `MatCreateSNESMF()`, `MatSNESMFGetReuseBase()`
@*/
PetscErrorCode MatSNESMFSetReuseBase(Mat J, PetscBool use)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(J, MAT_CLASSID, 1);
  PetscTryMethod(J, "MatSNESMFSetReuseBase_C", (Mat, PetscBool), (J, use));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatSNESMFGetReuseBase_SNESMF(Mat J, PetscBool *use)
{
  PetscFunctionBegin;
  if (J->ops->assemblyend == MatAssemblyEnd_SNESMF_UseBase) *use = PETSC_TRUE;
  else *use = PETSC_FALSE;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  MatSNESMFGetReuseBase - Determines whether matrix-free differencing forces reuse of the `SNES` residual at the base point

  Logically Collective

  Input Parameter:
. J - the matrix created with `MatCreateSNESMF()`

  Output Parameter:
. use - `PETSC_TRUE` if `MatSNESMFSetReuseBase()` forces reuse of the `SNES` residual, `PETSC_FALSE` otherwise

  Level: advanced

  Note:
  This routine returns `PETSC_FALSE` both for automatic selection, which may reuse the `SNES` residual,
  and after an explicit call to `MatMFFDSetBase()`.

.seealso: [](ch_snes), `Mat`, `SNES`, `MatSNESMFSetReuseBase()`, `MatMFFDSetBase()`, `MatCreateSNESMF()`
@*/
PetscErrorCode MatSNESMFGetReuseBase(Mat J, PetscBool *use)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(J, MAT_CLASSID, 1);
  PetscUseMethod(J, "MatSNESMFGetReuseBase_C", (Mat, PetscBool *), (J, use));
  PetscFunctionReturn(PETSC_SUCCESS);
}

// A NULL flag starts a product. Save each endpoint's error before the next evaluation can clear it.
static PetscErrorCode MatMFFDCheckDomainError_SNESMF(MatMFFD mf, PetscBool *domainerror, PetscBool last)
{
  SNES snes = (SNES)mf->ctx;

  PetscFunctionBegin;
  if (domainerror != NULL && snes->functiondomainerror == PETSC_TRUE) *domainerror = PETSC_TRUE;
  if (last == PETSC_TRUE) {
    PetscCallMPI(MPIU_Allreduce(MPI_IN_PLACE, domainerror, 1, MPI_C_BOOL, MPI_LOR, PetscObjectComm((PetscObject)snes)));
    snes->functiondomainerror = *domainerror;
  } else snes->functiondomainerror = PETSC_FALSE;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  MatCreateSNESMF - Creates a finite differencing based matrix-free matrix context for use with
  a `SNES` solver.  This matrix can be used as the Jacobian argument for
  the routine `SNESSetJacobian()`. See `MatCreateMFFD()` for details on how
  the finite difference computation is done.

  Collective

  Input Parameters:
. snes - the `SNES` context

  Output Parameter:
. J - the matrix-free matrix which is of type `MATMFFD`

  Level: advanced

  Notes:
  You can call `SNESSetJacobian()` with `MatMFFDComputeJacobian()` if you are not using a different
  matrix to construct the preconditioner.

  If you wish to provide a different function to do differencing on to compute the matrix-free operator than
  that provided to `SNESSetFunction()` then call `MatMFFDSetFunction()` with your function after this call.

  Assembly updates the base point from the current `SNES` solution. `MatSNESMFSetReuseBase()` controls
  whether to force reuse of the `SNES` residual at that point.

  With `MATMFFD_STENCIL_CENTERED`, `MatMult()` evaluates both endpoints without using the base residual.
  It uses one additional reduction to detect a domain error at either endpoint on any rank.
  In that case, `MatMult()` flags the product and retains the attempted half-width in the step history.
  Keep `snes` alive for these products even if you supply a different function and an explicit base.

  `MatCreateVecs()` duplicates the `SNES` solution for the right vector and the residual for the left vector.
  If the solution has not been set, it duplicates the residual for both vectors.

  Calling `MatMFFDSetBase()` explicitly disables automatic base updates for the rest of the matrix's
  lifetime. Use `MatMFFDSetBase()` for all subsequent updates. `MatSNESMFSetReuseBase()` has no effect
  once the base has been set explicitly. `MatCreateVecs()` then uses the vectors described in `MatCreateMFFD()`.

  Using a different function for the differencing will not work if you are using non-linear left preconditioning.

  This uses finite-differencing to apply the operator. To create a matrix-free `Mat` whose matrix-vector operator you
  provide with your own function use `MatCreateShell()`.

  Developer Note:
  This function should really be called `MatCreateSNESMFFD()` in correspondence to `MatCreateMFFD()` to clearly indicate
  that this is for using finite differences to apply the operator matrix-free.

.seealso: [](ch_snes), `SNES`, `MATMFFD`, `MatDestroy()`, `MatCreateVecs()`, `MatMFFDSetFunction()`, `MatMFFDSetFunctionError()`, `MatMFFDDSSetUtypical()`,
          `MatMFFDSetHHistory()`, `MatMFFDResetHHistory()`, `MatCreateMFFD()`, `MatCreateShell()`,
          `MatMFFDGetH()`, `MatMFFDRegister()`, `MatMFFDComputeJacobian()`, `MatSNESMFSetReuseBase()`, `MatSNESMFGetReuseBase()`
@*/
PetscErrorCode MatCreateSNESMF(SNES snes, Mat *J)
{
  PetscInt n, N;
  MatMFFD  mf;
  Vec      f = snes->vec_func;

  PetscFunctionBegin;
  if (f == NULL) {
    PetscCheck(snes->dm != NULL, PetscObjectComm((PetscObject)snes), PETSC_ERR_ARG_WRONGSTATE, "Must call SNESSetFunction() or SNESSetDM() first");
    PetscCall(DMGetGlobalVector(snes->dm, &f));
  }
  PetscCall(VecGetLocalSize(f, &n));
  PetscCall(VecGetSize(f, &N));
  PetscCall(MatCreateMFFD(PetscObjectComm((PetscObject)snes), n, n, N, N, J));
  PetscCall(MatMFFDInheritVecType(*J, f));
  if (snes->vec_func == NULL) PetscCall(DMRestoreGlobalVector(snes->dm, &f));
  PetscCall(MatShellGetContext(*J, &mf));
  mf->ctx              = snes;
  mf->checkdomainerror = MatMFFDCheckDomainError_SNESMF;

  if (snes->npc != NULL && snes->npcside == PC_LEFT) {
    PetscCall(MatMFFDSetFunction(*J, (PetscErrorCode (*)(void *, Vec, Vec))SNESComputeFunctionDefaultNPC, snes));
  } else {
    DM     dm;
    DMSNES dms;

    PetscCall(SNESGetDM(snes, &dm));
    PetscCall(DMGetDMSNES(dm, &dms));
    PetscCall(MatMFFDSetFunction(*J, (PetscErrorCode (*)(void *, Vec, Vec))(dms->ops->computemffunction != NULL ? SNESComputeMFFunction : SNESComputeFunction), snes));
  }
  (*J)->ops->assemblyend = MatAssemblyEnd_SNESMF;
  (*J)->ops->getvecs     = MatCreateVecs_SNESMF;

  PetscCall(PetscObjectComposeFunction((PetscObject)*J, "MatMFFDSetBase_C", MatMFFDSetBase_SNESMF));
  PetscCall(PetscObjectComposeFunction((PetscObject)*J, "MatSNESMFSetReuseBase_C", MatSNESMFSetReuseBase_SNESMF));
  PetscCall(PetscObjectComposeFunction((PetscObject)*J, "MatSNESMFGetReuseBase_C", MatSNESMFGetReuseBase_SNESMF));
  PetscFunctionReturn(PETSC_SUCCESS);
}
