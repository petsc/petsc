static char help[] = "Solves u`` + u^{2} = f with Newton-like methods. Using\n\
 matrix-free techniques with user-provided explicit matrix for computing the preconditioner.\n\n";

#include <petscsnes.h>

extern PetscErrorCode FormJacobian(SNES, Vec, Mat, Mat, void *);
extern PetscErrorCode FormJacobianNoMatrix(SNES, Vec, Mat, Mat, void *);
extern PetscErrorCode FormFunction(SNES, Vec, Vec, void *);
extern PetscErrorCode FormFunctioni(void *, PetscInt, Vec, PetscScalar *);
extern PetscErrorCode OtherFunctionForDifferencing(void *, Vec, Vec);
extern PetscErrorCode FormInitialGuess(SNES, Vec);
extern PetscErrorCode Monitor(SNES, PetscInt, PetscReal, void *);

typedef struct {
  PetscViewer viewer;
} MonitorCtx;

typedef struct {
  PetscBool variant;
} AppCtx;

int main(int argc, char **argv)
{
  SNES        snes;                /* SNES context */
  SNESType    type = SNESNEWTONLS; /* default nonlinear solution method */
  Vec         x, r, F, U;          /* vectors */
  Mat         J, B;                /* Jacobian matrix-free, explicit preconditioner */
  AppCtx      user;                /* user-defined work context */
  PetscScalar h, xp  = 0.0, v;
  PetscInt    its, n = 5, i;
  PetscBool   puremf = PETSC_FALSE;

  PetscFunctionBeginUser;
  PetscCall(PetscInitialize(&argc, &argv, NULL, help));
  PetscCall(PetscOptionsGetInt(NULL, NULL, "-n", &n, NULL));
  PetscCall(PetscOptionsHasName(NULL, NULL, "-variant", &user.variant));
  h = 1.0 / (n - 1);

  /* Set up data structures */
  PetscCall(VecCreateSeq(PETSC_COMM_SELF, n, &x));
  PetscCall(PetscObjectSetName((PetscObject)x, "Approximate Solution"));
  PetscCall(VecDuplicate(x, &r));
  PetscCall(VecDuplicate(x, &F));
  PetscCall(VecDuplicate(x, &U));
  PetscCall(PetscObjectSetName((PetscObject)U, "Exact Solution"));

  /* create explicit matrix preconditioner */
  PetscCall(MatCreateSeqAIJ(PETSC_COMM_SELF, n, n, 3, NULL, &B));

  /* Store right-hand side of PDE and exact solution */
  for (i = 0; i < n; i++) {
    v = 6.0 * xp + PetscPowScalar(xp + 1.e-12, 6.0); /* +1.e-12 is to prevent 0^6 */
    PetscCall(VecSetValues(F, 1, &i, &v, INSERT_VALUES));
    v = xp * xp * xp;
    PetscCall(VecSetValues(U, 1, &i, &v, INSERT_VALUES));
    xp += h;
  }

  /* Create nonlinear solver */
  PetscCall(SNESCreate(PETSC_COMM_WORLD, &snes));
  PetscCall(SNESSetType(snes, type));
  if (user.variant == PETSC_FALSE) {
    Vec       nest, right, left;
    PetscBool seq;

    // Before the first solve, only the nested residual is available.
    PetscCall(VecCreateNest(PETSC_COMM_SELF, 1, NULL, &r, &nest));
    PetscCall(SNESSetFunction(snes, nest, NULL, NULL));
    PetscCall(MatCreateSNESMF(snes, &J));
    PetscCall(MatCreateVecs(J, &right, NULL));
    PetscCall(VecCopy(nest, right));
    PetscCall(VecDestroy(&right));
    // Assembly sets the base without reusing the SNES residual for differencing.
    PetscCall(SNESSetSolution(snes, x));
    PetscCall(MatMFFDSetFunction(J, OtherFunctionForDifferencing, F));
    PetscCall(MatMFFDComputeJacobian(snes, x, J, J, NULL));
    PetscCall(MatCreateVecs(J, &right, &left));
    PetscCall(PetscObjectTypeCompare((PetscObject)right, VECSEQ, &seq));
    PetscCheck(seq == PETSC_TRUE, PETSC_COMM_SELF, PETSC_ERR_PLIB, "Expected the SNES solution vector type");
    PetscCall(VecCopy(nest, left));
    PetscCall(VecDestroy(&right));
    PetscCall(VecDestroy(&left));
    PetscCall(MatMFFDSetBase(J, x, NULL));
    PetscCall(MatCreateVecs(J, NULL, &left));
    PetscCall(PetscObjectTypeCompare((PetscObject)left, VECSEQ, &seq));
    PetscCheck(seq == PETSC_TRUE, PETSC_COMM_SELF, PETSC_ERR_PLIB, "Expected the explicit base vector type");
    PetscCall(VecDestroy(&left));
    PetscCall(MatDestroy(&J));
    PetscCall(VecDestroy(&nest));
  }

  /* Set various routines and options */
  PetscCall(SNESSetFunction(snes, r, FormFunction, F));
  if (user.variant == PETSC_TRUE) {
    /* this approach is not normally needed, one should use the MatCreateSNESMF() below usually */
    PetscCall(MatCreateMFFD(PETSC_COMM_WORLD, n, n, n, n, &J));
    PetscCall(MatMFFDSetFunction(J, (PetscErrorCode (*)(void *, Vec, Vec))SNESComputeFunction, snes));
    PetscCall(MatMFFDSetFunctioni(J, FormFunctioni));
    /* Use the matrix-free operator for both the Jacobian used to define the linear system and used to define the preconditioner */
    /* This tests MatGetDiagonal() for MATMFFD */
    PetscCall(PetscOptionsHasName(NULL, NULL, "-puremf", &puremf));
  } else {
    VecType   vtype;
    PetscBool same;

    /* create matrix-free matrix for Jacobian */
    PetscCall(MatCreateSNESMF(snes, &J));
    PetscCall(MatGetVecType(J, &vtype));
    PetscCall(PetscObjectTypeCompare((PetscObject)r, vtype, &same));
    PetscCheck(same == PETSC_TRUE, PETSC_COMM_WORLD, PETSC_ERR_PLIB, "The matrix-free Jacobian did not inherit the residual vector type");
    /* demonstrates differencing a different function than FormFunction() to apply a matrix operator */
    /* note we use the same context for this function as FormFunction, the F vector */
    PetscCall(MatMFFDSetFunction(J, OtherFunctionForDifferencing, F));
  }

  /* Set various routines and options */
  PetscCall(SNESSetJacobian(snes, J, puremf == PETSC_TRUE ? J : B, puremf == PETSC_TRUE ? FormJacobianNoMatrix : FormJacobian, &user));
  PetscCall(SNESSetFromOptions(snes));

  /* Solve nonlinear system */
  PetscCall(FormInitialGuess(snes, x));
  PetscCall(SNESSolve(snes, NULL, x));
  PetscCall(SNESGetIterationNumber(snes, &its));
  PetscCall(PetscPrintf(PETSC_COMM_SELF, "number of SNES iterations = %" PetscInt_FMT "\n\n", its));

  if (user.variant == PETSC_FALSE) {
    Vec       residual, y, yref;
    PetscBool reuse, equal;

    PetscCall(VecDuplicate(U, &yref));
    PetscCall(VecDuplicate(U, &y));
    // Replace the differencing function after assembly has selected the SNES residual.
    PetscCall(MatMFFDSetFunction(J, (MatMFFDFn *)SNESComputeFunction, snes));
    PetscCall(MatMFFDComputeJacobian(snes, x, J, J, NULL));
    PetscCall(SNESGetFunction(snes, &residual, NULL, NULL));
    PetscCall(VecCopy(residual, yref));
    PetscCall(MatMFFDSetFunction(J, OtherFunctionForDifferencing, F));
    PetscCall(MatMult(J, U, y));
    PetscCall(VecEqual(residual, yref, &equal));
    PetscCheck(equal == PETSC_TRUE, PETSC_COMM_SELF, PETSC_ERR_PLIB, "MatMult() overwrote the SNES residual");
    PetscCall(MatMFFDComputeJacobian(snes, x, J, J, NULL));
    PetscCall(MatMult(J, U, yref));
    PetscCall(VecEqual(y, yref, &equal));
    PetscCheck(equal == PETSC_TRUE, PETSC_COMM_SELF, PETSC_ERR_PLIB, "MatMult() reused the SNES residual after the differencing function changed");

    // A lagged Jacobian must still track the solution when SNES manages the base.
    PetscCall(SNESSetLagJacobian(snes, -1));
    PetscCall(VecSet(x, 1.0));
    PetscCall(SNESComputeJacobian(snes, x, J, B));
    PetscCall(MatMult(J, U, y));
    PetscCall(MatMFFDComputeJacobian(snes, x, J, B, NULL));
    PetscCall(MatMult(J, U, yref));
    PetscCall(VecEqual(y, yref, &equal));
    PetscCheck(equal == PETSC_TRUE, PETSC_COMM_SELF, PETSC_ERR_PLIB, "The lagged Jacobian did not update the SNES base");

    // A manual base must survive assembly for either setting of MatSNESMFSetReuseBase().
    PetscCall(MatSNESMFSetReuseBase(J, PETSC_TRUE));
    PetscCall(MatSNESMFGetReuseBase(J, &reuse));
    PetscCheck(reuse == PETSC_TRUE, PETSC_COMM_SELF, PETSC_ERR_PLIB, "Expected forced reuse of the SNES residual");
    PetscCall(VecSet(U, 2.0));
    PetscCall(MatMFFDSetBase(J, U, NULL));
    PetscCall(MatMult(J, U, yref));
    for (i = 0; i < 2; i++) {
      PetscCall(MatSNESMFSetReuseBase(J, i ? PETSC_TRUE : PETSC_FALSE));
      PetscCall(MatSNESMFGetReuseBase(J, &reuse));
      PetscCheck(reuse == PETSC_FALSE, PETSC_COMM_SELF, PETSC_ERR_PLIB, "Unexpected forced reuse of the SNES residual with a manual base");
      PetscCall(MatAssemblyBegin(J, MAT_FINAL_ASSEMBLY));
      PetscCall(MatAssemblyEnd(J, MAT_FINAL_ASSEMBLY));
      PetscCall(MatMult(J, U, y));
      PetscCall(VecEqual(y, yref, &equal));
      PetscCheck(equal == PETSC_TRUE, PETSC_COMM_SELF, PETSC_ERR_PLIB, "Assembly changed the manually set base");
    }

    // With an explicit base, lagging must preserve the operator shift*I - J used by TS.
    PetscCall(MatScale(J, -1.0));
    PetscCall(MatShift(J, 8.0));
    PetscCall(MatMult(J, U, yref));
    PetscCall(SNESSetLagJacobian(snes, 2));
    PetscCall(SNESSetIterationNumber(snes, 1));
    PetscCall(SNESComputeJacobian(snes, x, J, B));
    PetscCall(MatMult(J, U, y));
    PetscCall(VecEqual(y, yref, &equal));
    PetscCheck(equal == PETSC_TRUE, PETSC_COMM_SELF, PETSC_ERR_PLIB, "Lagging changed the scaled and shifted Jacobian with an explicit base");
    PetscCall(VecDestroy(&y));
    PetscCall(VecDestroy(&yref));
  }

  /* Free data structures */
  PetscCall(VecDestroy(&x));
  PetscCall(VecDestroy(&r));
  PetscCall(VecDestroy(&U));
  PetscCall(VecDestroy(&F));
  PetscCall(MatDestroy(&J));
  PetscCall(MatDestroy(&B));
  PetscCall(SNESDestroy(&snes));
  PetscCall(PetscFinalize());
  return 0;
}
/* --------------------  Evaluate Function F(x) --------------------- */

PetscErrorCode FormFunction(SNES snes, Vec x, Vec f, void *dummy)
{
  const PetscScalar *xx, *FF;
  PetscScalar       *ff, d;
  PetscInt           i, n;

  PetscFunctionBeginUser;
  PetscCall(VecGetArrayRead(x, &xx));
  PetscCall(VecGetArray(f, &ff));
  PetscCall(VecGetArrayRead((Vec)dummy, &FF));
  PetscCall(VecGetSize(x, &n));
  d     = (PetscReal)(n - 1);
  d     = d * d;
  ff[0] = xx[0];
  for (i = 1; i < n - 1; i++) ff[i] = d * (xx[i - 1] - 2.0 * xx[i] + xx[i + 1]) + xx[i] * xx[i] - FF[i];
  ff[n - 1] = xx[n - 1] - 1.0;
  PetscCall(VecRestoreArrayRead(x, &xx));
  PetscCall(VecRestoreArray(f, &ff));
  PetscCall(VecRestoreArrayRead((Vec)dummy, &FF));
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode FormFunctioni(void *dummy, PetscInt i, Vec x, PetscScalar *s)
{
  const PetscScalar *xx, *FF;
  PetscScalar        d;
  PetscInt           n;
  SNES               snes = (SNES)dummy;
  Vec                F;

  PetscFunctionBeginUser;
  PetscCall(SNESGetFunction(snes, NULL, NULL, (void **)&F));
  PetscCall(VecGetArrayRead(x, &xx));
  PetscCall(VecGetArrayRead(F, &FF));
  PetscCall(VecGetSize(x, &n));
  d = (PetscReal)(n - 1);
  d = d * d;
  if (i == 0) {
    *s = xx[0];
  } else if (i == n - 1) {
    *s = xx[n - 1] - 1.0;
  } else {
    *s = d * (xx[i - 1] - 2.0 * xx[i] + xx[i + 1]) + xx[i] * xx[i] - FF[i];
  }
  PetscCall(VecRestoreArrayRead(x, &xx));
  PetscCall(VecRestoreArrayRead(F, &FF));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*

   Example function that when differenced produces the same matrix-free Jacobian as FormFunction()
   this is provided to show how a user can provide a different function
*/
PetscErrorCode OtherFunctionForDifferencing(void *dummy, Vec x, Vec f)
{
  PetscFunctionBeginUser;
  PetscCall(FormFunction(NULL, x, f, dummy));
  PetscCall(VecShift(f, 1.0));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* --------------------  Form initial approximation ----------------- */

PetscErrorCode FormInitialGuess(SNES snes, Vec x)
{
  PetscFunctionBeginUser;
  PetscCall(VecSet(x, 0.5));
  PetscFunctionReturn(PETSC_SUCCESS);
}
/* --------------------  Evaluate Jacobian F'(x) -------------------- */
/*  Evaluates a matrix that is used to precondition the matrix-free
    jacobian. In this case, the explicit matrix used to compute the preconditioner is
    also EXACTLY the Jacobian. In general, it would be some lower
    order, simplified apprioximation */

PetscErrorCode FormJacobian(SNES snes, Vec x, Mat jac, Mat B, void *dummy)
{
  const PetscScalar *xx;
  PetscScalar        A[3], d;
  PetscInt           i, n, j[3];
  AppCtx            *user = (AppCtx *)dummy;

  PetscFunctionBeginUser;
  PetscCall(VecGetArrayRead(x, &xx));
  PetscCall(VecGetSize(x, &n));
  d = (PetscReal)(n - 1);
  d = d * d;

  i    = 0;
  A[0] = 1.0;
  PetscCall(MatSetValues(B, 1, &i, 1, &i, &A[0], INSERT_VALUES));
  for (i = 1; i < n - 1; i++) {
    j[0] = i - 1;
    j[1] = i;
    j[2] = i + 1;
    A[0] = d;
    A[1] = -2.0 * d + 2.0 * xx[i];
    A[2] = d;
    PetscCall(MatSetValues(B, 1, &i, 3, j, A, INSERT_VALUES));
  }
  i    = n - 1;
  A[0] = 1.0;
  PetscCall(MatSetValues(B, 1, &i, 1, &i, &A[0], INSERT_VALUES));
  PetscCall(MatAssemblyBegin(B, MAT_FINAL_ASSEMBLY));
  PetscCall(MatAssemblyEnd(B, MAT_FINAL_ASSEMBLY));
  PetscCall(VecRestoreArrayRead(x, &xx));

  if (user->variant == PETSC_TRUE) PetscCall(MatMFFDSetBase(jac, x, NULL));
  PetscCall(MatAssemblyBegin(jac, MAT_FINAL_ASSEMBLY));
  PetscCall(MatAssemblyEnd(jac, MAT_FINAL_ASSEMBLY));
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode FormJacobianNoMatrix(SNES snes, Vec x, Mat jac, Mat B, void *dummy)
{
  AppCtx *user = (AppCtx *)dummy;

  PetscFunctionBeginUser;
  if (user->variant == PETSC_TRUE) PetscCall(MatMFFDSetBase(jac, x, NULL));
  PetscCall(MatAssemblyBegin(jac, MAT_FINAL_ASSEMBLY));
  PetscCall(MatAssemblyEnd(jac, MAT_FINAL_ASSEMBLY));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* --------------------  User-defined monitor ----------------------- */

PetscErrorCode Monitor(SNES snes, PetscInt its, PetscReal fnorm, void *dummy)
{
  MonitorCtx *monP = (MonitorCtx *)dummy;
  Vec         x;
  MPI_Comm    comm;

  PetscFunctionBeginUser;
  PetscCall(PetscObjectGetComm((PetscObject)snes, &comm));
  PetscCall(PetscFPrintf(comm, stdout, "iter = %" PetscInt_FMT ", SNES Function norm %g\n", its, (double)fnorm));
  PetscCall(SNESGetSolution(snes, &x));
  PetscCall(VecView(x, monP->viewer));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*TEST

   test:
      args: -ksp_orthogonalization_cgs_refinement_type refine_always -snes_monitor

   test:
      suffix: 2
      args: -variant -ksp_orthogonalization_cgs_refinement_type refine_always -snes_monitor
      output_file: output/ex7_1.out

   # uses AIJ matrix to define diagonal matrix for Jacobian preconditioning
   test:
      requires: !single
      suffix: 3
      args: -variant -pc_type jacobi -snes_view -ksp_monitor

   # uses MATMFFD matrix to define diagonal matrix for Jacobian preconditioning
   test:
      suffix: 4
      args: -variant -pc_type jacobi -puremf -snes_view -ksp_monitor

TEST*/
