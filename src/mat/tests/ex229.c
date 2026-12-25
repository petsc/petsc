static char help[] = "Test rectangular MATMFFD products and square MATMFFD diagonal extraction\n\n";

#include <petscmat.h>

static PetscErrorCode myF(PetscCtx ctx, Vec x, Vec y)
{
  const PetscScalar *ax;
  PetscScalar       *ay;
  PetscInt           m, n;

  PetscFunctionBeginUser;
  PetscCall(VecGetArrayRead(x, &ax));
  PetscCall(VecGetArray(y, &ay));
  PetscCall(VecGetLocalSize(y, &m));
  PetscCall(VecGetLocalSize(x, &n));
  for (PetscInt i = 0; i < m; i++) {
    PetscScalar xx, yy;

    yy = 0.0;
    for (PetscInt j = 0; j < n; j++) {
      xx = PetscPowScalarInt(ax[j], i + 1);
      yy += xx;
    }
    ay[i] = yy;
  }
  PetscCall(VecRestoreArray(y, &ay));
  PetscCall(VecRestoreArrayRead(x, &ax));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode Identity(PetscCtx ctx, Vec x, Vec y)
{
  PetscBool ismpi;

  PetscFunctionBeginUser;
  PetscCall(PetscObjectTypeCompare((PetscObject)y, VECMPI, &ismpi));
  PetscCheck(ismpi == PETSC_TRUE, PETSC_COMM_WORLD, PETSC_ERR_PLIB, "Expected the output vector type for both function evaluations");
  PetscCall(VecCopy(x, y));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode Identityi(PetscCtx ctx, PetscInt i, Vec x, PetscScalar *v)
{
  PetscFunctionBeginUser;
  PetscCall(VecGetValues(x, 1, &i, v));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode CheckStep(PetscCtx ctx, Vec u, Vec a, PetscScalar *h)
{
  PetscFunctionBeginUser;
  *h = 0.5;
  PetscFunctionReturn(PETSC_SUCCESS);
}

int main(int argc, char **args)
{
  Mat         A, B, C;
  Vec         base, f;
  PetscInt    m = 3, n = 2;
  PetscScalar h, step  = -2.0;
  PetscBool   equal, has, usecomplex = PETSC_FALSE;

  PetscFunctionBeginUser;
  PetscCall(PetscInitialize(&argc, &args, NULL, help));
  PetscCall(PetscOptionsGetInt(NULL, NULL, "-n", &n, NULL));
  PetscCall(PetscOptionsGetInt(NULL, NULL, "-m", &m, NULL));
  PetscCall(MatCreateMFFD(PETSC_COMM_WORLD, PETSC_DECIDE, PETSC_DECIDE, m, n, &A));
  PetscCall(MatCreateVecs(A, &base, &f));
  {
    Mat       J;
    Vec       u, x, y, residual;
    PetscBool match;

    PetscCall(MatCreateMFFD(PETSC_COMM_WORLD, PETSC_DECIDE, PETSC_DECIDE, m, n, &J));
    PetscCall(VecCreateNest(PETSC_COMM_WORLD, 1, NULL, &base, &u));
    PetscCall(MatMFFDSetBase(J, u, NULL));
    PetscCall(MatCreateVecs(J, NULL, &y));
    PetscCall(PetscObjectTypeCompare((PetscObject)y, VECNEST, &match));
    PetscCheck(match == (m == n ? PETSC_TRUE : PETSC_FALSE), PETSC_COMM_WORLD, PETSC_ERR_PLIB, "Incorrect use of the base vector for the range");
    PetscCall(VecDestroy(&y));
    PetscCall(VecCreateNest(PETSC_COMM_WORLD, 1, NULL, &f, &residual));
    PetscCall(MatMFFDSetBase(J, u, residual));
    PetscCall(MatCreateVecs(J, &x, &y));
    PetscCall(VecCopy(u, x));
    PetscCall(VecCopy(residual, y));
    PetscCall(MatMFFDSetType(J, MATMFFD_DS));
    PetscCall(MatMFFDSetFunction(J, myF, NULL));
    PetscCall(VecSet(x, 2.0));
    PetscCall(MatMFFDSetVariableScale(J, x));
    PetscCall(VecSet(x, 1.0));
    PetscCall(MatMult(J, x, y));
    PetscCall(MatMFFDGetH(J, &h));
    PetscCheck(PetscAbsScalar(h - 2 * PETSC_SQRT_MACHINE_EPSILON) <= 8 * PETSC_MACHINE_EPSILON * PETSC_SQRT_MACHINE_EPSILON, PETSC_COMM_WORLD, PETSC_ERR_PLIB, "Incorrect DS step for a nested scale vector");
    PetscCall(VecDestroy(&x));
    PetscCall(VecDestroy(&y));
    // MatCreateVecs() must create a range vector after the matrix releases a nested function vector.
    PetscCall(MatMFFDSetBase(J, u, NULL));
    PetscCall(MatCreateVecs(J, NULL, &y));
    PetscCall(VecDestroy(&y));
    PetscCall(MatMFFDSetBase(J, u, f));
    PetscCall(MatCreateVecs(J, NULL, &y));
    PetscCall(PetscObjectTypeCompare((PetscObject)y, VECNEST, &match));
    PetscCheck(match == PETSC_FALSE, PETSC_COMM_WORLD, PETSC_ERR_PLIB, "Expected the new function vector as the range template");
    PetscCall(VecDestroy(&y));
    PetscCall(MatSetVecType(J, VECMPI));
    PetscCall(MatCreateVecs(J, &x, NULL));
    PetscCall(PetscObjectTypeCompare((PetscObject)x, VECNEST, &match));
    PetscCheck(match == PETSC_TRUE, PETSC_COMM_WORLD, PETSC_ERR_PLIB, "Expected the base vector to take precedence over the default vector type");
    PetscCall(VecDestroy(&x));
    PetscCall(VecDestroy(&u));
    PetscCall(VecDestroy(&residual));
    PetscCall(MatDestroy(&J));
  }
  PetscCall(VecSet(base, 0.0));
  if (m == n) {
    Vec       diag;
    VecType   vtype;
    PetscReal error;
    PetscBool same;

    // An independently created vector with the same ownership ranges is valid.
    PetscCall(VecCreateMPI(PETSC_COMM_WORLD, PETSC_DECIDE, m, &diag));
    PetscCall(MatMFFDSetFunction(A, Identity, NULL));
    PetscCall(MatMFFDSetFunctioni(A, Identityi));
    PetscCall(MatMFFDSetBase(A, base, f));
    PetscCall(MatGetVecType(A, &vtype));
    PetscCall(PetscObjectTypeCompare((PetscObject)f, vtype, &same));
    PetscCheck(same == PETSC_TRUE, PETSC_COMM_WORLD, PETSC_ERR_PLIB, "The matrix did not inherit the supplied function vector type");
    PetscCall(MatMFFDSetBase(A, base, NULL));
    // On one rank the matrix uses VECSEQ, while the product and its work vector use VECMPI.
    PetscCall(VecSet(base, 1.0));
    PetscCall(MatMult(A, base, diag));
    PetscCall(VecSet(base, 0.0));
    PetscCall(MatGetDiagonal(A, diag));
    PetscCall(VecShift(diag, -1.0));
    PetscCall(VecNorm(diag, NORM_INFINITY, &error));
    PetscCheck(error <= PETSC_MACHINE_EPSILON, PETSC_COMM_WORLD, PETSC_ERR_PLIB, "Incorrect identity diagonal, error %g", (double)error);
    PetscCall(MatMFFDSetBase(A, base, diag));
    PetscCall(MatGetVecType(A, &vtype));
    PetscCall(PetscObjectTypeCompare((PetscObject)f, vtype, &same));
    PetscCheck(same == PETSC_TRUE, PETSC_COMM_WORLD, PETSC_ERR_PLIB, "The matrix vector type changed with the base");
    PetscCall(VecDestroy(&diag));
  }
  PetscCall(MatMFFDSetFunctioni(A, NULL));
  PetscCall(MatHasOperation(A, MATOP_GET_DIAGONAL, &has));
  PetscCheck(has == PETSC_FALSE, PETSC_COMM_WORLD, PETSC_ERR_PLIB, "MATMFFD still provides diagonal extraction after removing the component function");

  PetscCall(MatMFFDSetFunction(A, myF, NULL));
  PetscCall(VecSetValue(base, 0, 1.0, INSERT_VALUES));
  PetscCall(VecAssemblyBegin(base));
  PetscCall(VecAssemblyEnd(base));
  h = -0.5;
  PetscCall(MatMFFDCheckPositivity(NULL, base, base, &h));
  PetscCheck(h == -0.5, PETSC_COMM_WORLD, PETSC_ERR_PLIB, "The positivity check changed a feasible step");
  h = -1.0;
  PetscCall(MatMFFDCheckPositivity(NULL, base, base, &h));
  PetscCheck(h == -PetscRealConstant(0.99), PETSC_COMM_WORLD, PETSC_ERR_PLIB, "The positivity check did not shorten a step to the boundary");
  // Only the first entry limits the step, to 99% of half its original magnitude.
#if PetscDefined(USE_COMPLEX)
  step += 2.0 * PETSC_i;
#endif
  h = step;
  PetscCall(MatMFFDCheckPositivity(NULL, base, base, &h));
  PetscCheck(PetscAbsScalar(h - PetscRealConstant(0.495) * step) < PETSC_MACHINE_EPSILON, PETSC_COMM_WORLD, PETSC_ERR_PLIB, "Incorrect positivity adjustment");

  {
    const PetscReal u = 2 * PETSC_REAL_MIN;
    Vec             a;

    // The ratio u/h underflows even though the adjusted step is a normal number.
    PetscCall(VecDuplicate(base, &a));
    PetscCall(VecSet(base, u));
    PetscCall(VecSet(a, -1.0));
    h = 8 / PETSC_MACHINE_EPSILON;
    PetscCall(MatMFFDCheckPositivity(NULL, base, a, &h));
    PetscCheck(h == PetscRealConstant(0.99) * u, PETSC_COMM_WORLD, PETSC_ERR_PLIB, "Incorrect positivity adjustment near the lower bound");
    PetscCall(VecDestroy(&a));
  }

  PetscCall(PetscOptionsGetBool(NULL, NULL, "-mat_mffd_complex", &usecomplex, NULL));
  if (PetscDefined(USE_COMPLEX) && usecomplex == PETSC_TRUE) {
    PetscCall(VecSet(base, 0.0));
    PetscCall(MatMFFDSetBase(A, base, NULL));
    PetscCall(VecSet(base, -1.0));
    PetscCall(MatMFFDSetCheckh(A, CheckStep, NULL));
    PetscCall(MatMult(A, base, f));
    PetscCall(MatMFFDGetH(A, &h));
    PetscCheck(h == 0.5, PETSC_COMM_WORLD, PETSC_ERR_PLIB, "Complex-step differencing skipped the user check");
    PetscCall(MatMFFDSetCheckh(A, MatMFFDCheckPositivity, NULL));
    PetscCall(MatMult(A, base, f));
  }

  PetscCall(VecSet(base, 2.0));
  PetscCall(MatMFFDSetBase(A, base, NULL));
  PetscCall(MatAssemblyBegin(A, MAT_FINAL_ASSEMBLY));
  PetscCall(MatAssemblyEnd(A, MAT_FINAL_ASSEMBLY));
  PetscCall(MatComputeOperator(A, NULL, &B));

  {
    const PetscScalar *steps;
    PetscScalar        history[2];
    PetscInt           nhistory;

    PetscCall(MatMFFDSetHHistory(A, history, 2));
    PetscCall(MatMult(A, base, f));
    PetscCall(MatMFFDGetH(A, &h));
    PetscCall(MatMFFDGetHHistory(A, &steps, &nhistory));
    PetscCheck(steps == history && nhistory == 1 && steps[0] == h, PETSC_COMM_WORLD, PETSC_ERR_PLIB, "Incorrect MFFD step history");
    PetscCall(MatMult(A, base, f));
    PetscCall(MatMult(A, base, f));
    PetscCall(MatMFFDGetHHistory(A, NULL, &nhistory));
    PetscCheck(nhistory == 2, PETSC_COMM_WORLD, PETSC_ERR_PLIB, "Incorrect number of steps in a full MFFD history");
    PetscCall(MatMFFDResetHHistory(A));
    PetscCall(MatMFFDGetHHistory(A, &steps, &nhistory));
    PetscCheck(steps == history && !nhistory, PETSC_COMM_WORLD, PETSC_ERR_PLIB, "Reset did not preserve the empty MFFD history array");
    PetscCall(MatMFFDSetHHistory(A, NULL, 0));
    PetscCall(MatMFFDGetHHistory(A, &steps, NULL));
    PetscCheck(steps == NULL, PETSC_COMM_WORLD, PETSC_ERR_PLIB, "MFFD retained a disabled history array");
  }

  PetscCall(myF(NULL, base, f));
  PetscCall(MatMFFDSetBase(A, base, f));
  PetscCall(VecDestroy(&f));
  PetscCall(VecDestroy(&base));
  PetscCall(MatComputeOperator(A, NULL, &C));
  PetscCall(MatEqual(B, C, &equal));
  PetscCheck(equal == PETSC_TRUE, PETSC_COMM_WORLD, PETSC_ERR_PLIB, "The supplied and internally computed base function values produced different operators");

  if (n >= 2) {
    Vec a, y;

    // For a = (1, -1, 0, ...), the base is orthogonal to a and ||a||_1 = ||a||_2^2.
    PetscCall(MatMFFDSetType(A, MATMFFD_DS));
    PetscCall(MatCreateVecs(A, &a, &y));
    PetscCall(VecSet(a, 0.0));
    PetscCall(VecSetValue(a, 0, 1.0, INSERT_VALUES));
    PetscCall(VecSetValue(a, 1, -1.0, INSERT_VALUES));
    PetscCall(VecAssemblyBegin(a));
    PetscCall(VecAssemblyEnd(a));
    PetscCall(MatMult(A, a, y));
    PetscCall(MatMFFDGetH(A, &h));
    PetscCheck(PetscAbsScalar(h - PETSC_SQRT_MACHINE_EPSILON) <= PETSC_MACHINE_EPSILON, PETSC_COMM_WORLD, PETSC_ERR_PLIB, "Incorrect default MATMFFD_DS step %g", (double)PetscRealPart(h));
    if (n == 2) {
      const PetscInt    idx[] = {0, 1};
      const PetscScalar u[] = {2, -1}, s[] = {4, 1};
      const PetscReal   delta = PETSC_SQRT_MACHINE_EPSILON;

      // Scaling reverses the sign of the projection even though the safeguard sets the magnitude.
      PetscCall(MatMFFDSetCheckh(A, NULL, NULL));
      PetscCall(MatMFFDSetPeriod(A, 2));
      PetscCall(MatMFFDDSSetUtypical(A, 3.0));
      PetscCall(VecSetValues(a, 2, idx, u, INSERT_VALUES));
      PetscCall(VecAssemblyBegin(a));
      PetscCall(VecAssemblyEnd(a));
      PetscCall(MatMFFDSetBase(A, a, NULL));
      PetscCall(VecSetValues(a, 2, idx, s, INSERT_VALUES));
      PetscCall(VecAssemblyBegin(a));
      PetscCall(VecAssemblyEnd(a));
      PetscCall(MatMFFDSetVariableScale(A, a));
      PetscCall(VecSet(a, 1.0));
      PetscCall(MatMult(A, a, y));
      PetscCall(MatMFFDGetH(A, &h));
      PetscCheck(PetscAbsScalar(h / delta + PetscRealConstant(20.0) / 17) <= 8 * PETSC_MACHINE_EPSILON, PETSC_COMM_WORLD, PETSC_ERR_PLIB, "Incorrect scaled DS step %g", (double)PetscRealPart(h));
      PetscCall(MatMFFDSetVariableScale(A, a));
      PetscCall(MatMult(A, a, y));
      PetscCall(MatMFFDGetH(A, &h));
      PetscCheck(PetscAbsScalar(h / delta - 1) <= 8 * PETSC_MACHINE_EPSILON, PETSC_COMM_WORLD, PETSC_ERR_PLIB, "An all-ones scale did not override the scalar typical magnitude");
      PetscCall(MatMFFDSetVariableScale(A, NULL));
      PetscCall(MatMult(A, a, y));
      PetscCall(MatMFFDGetH(A, &h));
      PetscCheck(PetscAbsScalar(h / delta - 3) <= 8 * PETSC_MACHINE_EPSILON, PETSC_COMM_WORLD, PETSC_ERR_PLIB, "Clearing the scale did not restore the scalar typical magnitude");
    }
    PetscCall(VecDestroy(&a));
    PetscCall(VecDestroy(&y));
  }

  PetscCall(MatDestroy(&A));
  PetscCall(MatDestroy(&B));
  PetscCall(MatDestroy(&C));
  PetscCall(PetscFinalize());
  return 0;
}

/*TEST

    test:
      nsize: {{1 2 3 4}}
      args: -fp_trap -mat_mffd_check_positivity
      output_file: output/empty.out

    test:
      suffix: diagonal
      nsize: {{1 2}}
      args: -m 3 -n 3
      output_file: output/empty.out

    test:
      suffix: mat_type
      args: -mat_type aij -options_left no
      output_file: output/empty.out

    test:
      suffix: complex_step
      requires: complex
      args: -mat_mffd_complex -mat_mffd_check_positivity
      output_file: output/empty.out

TEST*/
