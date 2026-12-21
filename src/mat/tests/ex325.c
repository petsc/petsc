static char help[] = "Checks centered MATMFFD products for a scalar function of two variables.\n\n";

#include <petscmat.h>

typedef struct {
  Vec      sample[2];
  PetscInt calls;
} AppCtx;

static PetscErrorCode SquareNorm(PetscCtx ptr, Vec x, Vec f)
{
  AppCtx     *ctx = (AppCtx *)ptr;
  PetscScalar dot;

  PetscFunctionBeginUser;
  PetscCheck(ctx->calls < 2, PETSC_COMM_WORLD, PETSC_ERR_PLIB, "Unexpected extra function evaluation");
  PetscCall(VecCopy(x, ctx->sample[ctx->calls]));
  ctx->calls++;
  PetscCall(VecDot(x, x, &dot));
  PetscCall(VecSet(f, dot));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode CheckProduct(Mat A, AppCtx *ctx, Vec u, Vec v, Vec y, PetscReal expected, PetscReal action)
{
  PetscScalar h, value;
  PetscReal   tol = 8 * PetscSqr(PetscCbrtReal(PETSC_MACHINE_EPSILON));

  PetscFunctionBeginUser;
  ctx->calls = 0;
  PetscCall(MatMult(A, v, y));
  PetscCheck(ctx->calls == 2, PETSC_COMM_WORLD, PETSC_ERR_PLIB, "Expected two function evaluations");
  PetscCall(MatMFFDGetH(A, &h));
  PetscCheck(PetscAbsScalar(h - expected) <= 5 * PETSC_MACHINE_EPSILON * expected, PETSC_COMM_WORLD, PETSC_ERR_PLIB, "Half-width %g, expected %g", (double)PetscRealPart(h), (double)expected);
  for (PetscInt i = 0; i < 2; ++i) {
    PetscReal error;

    PetscCall(VecAXPY(ctx->sample[i], -1, u));
    PetscCall(VecAXPY(ctx->sample[i], i ? h : -h, v));
    PetscCall(VecNorm(ctx->sample[i], NORM_INFINITY, &error));
    PetscCheck(error <= 8 * PETSC_MACHINE_EPSILON, PETSC_COMM_WORLD, PETSC_ERR_PLIB, "Incorrect endpoint %" PetscInt_FMT, i);
  }
  PetscCall(VecSum(y, &value));
  PetscCheck(PetscAbsScalar(value - action) <= tol * (1 + PetscAbsReal(action)), PETSC_COMM_WORLD, PETSC_ERR_PLIB, "Product %g, expected %g", (double)PetscRealPart(value), (double)action);
  PetscFunctionReturn(PETSC_SUCCESS);
}

int main(int argc, char **argv)
{
  AppCtx      ctx;
  Mat         A;
  Vec         u, v, y;
  PetscInt    n, start, end;
  PetscScalar base[] = {3, 4}, direction[] = {0, -2}, history[2], h, last;
  PetscReal   delta = PETSC_SQRT_MACHINE_EPSILON, step = PetscCbrtReal(6 * delta * delta) / 2, norm;

  PetscFunctionBeginUser;
  PetscCall(PetscInitialize(&argc, &argv, NULL, help));
  PetscCall(MatCreateMFFD(PETSC_COMM_WORLD, PETSC_DECIDE, PETSC_DECIDE, 1, 2, &A));
  PetscCall(MatMFFDSetOptionsPrefix(A, "test_"));
  PetscCall(MatSetFromOptions(A));
  PetscCall(MatMFFDSetFunction(A, SquareNorm, &ctx));
  PetscCall(MatMFFDSetHHistory(A, history, 2));
  PetscCall(MatGetOwnershipRangeColumn(A, &start, &end));
  PetscCall(VecCreateMPIWithArray(PETSC_COMM_WORLD, 1, end - start, 2, base + start, &u));
  PetscCall(VecCreateMPIWithArray(PETSC_COMM_WORLD, 1, end - start, 2, direction + start, &v));
  PetscCall(MatCreateVecs(A, NULL, &y));
  PetscCall(VecDuplicate(u, &ctx.sample[0]));
  PetscCall(VecDuplicate(u, &ctx.sample[1]));
  PetscCall(MatMFFDSetBase(A, u, NULL));
  PetscCall(CheckProduct(A, &ctx, u, v, y, step, -16));
  PetscCall(MatMFFDSetFunctionError(A, 64 * delta));
  PetscCall(CheckProduct(A, &ctx, u, v, y, 16 * step, -16));
  PetscCall(VecScale(v, -2));
  PetscCall(CheckProduct(A, &ctx, u, v, y, 8 * step, 32));
  PetscCall(MatMFFDGetH(A, &last));
  PetscCall(MatMFFDGetHHistory(A, NULL, &n));
  PetscCheck(n == 2 && history[1] == 2 * last, PETSC_COMM_WORLD, PETSC_ERR_PLIB, "Incorrect bounded history");

  // On two ranks the second rank limits the step. The inactive zero on rank zero is feasible.
  PetscCall(VecSet(u, 0));
  if (end == 2) PetscCall(VecSetValue(u, 1, 1, INSERT_VALUES));
  PetscCall(VecAssemblyBegin(u));
  PetscCall(VecAssemblyEnd(u));
  PetscCall(MatMFFDSetBase(A, u, NULL));
  PetscCall(VecSet(v, 0));
  ctx.calls = 0;
  PetscCall(MatMult(A, v, y));
  PetscCall(VecNorm(y, NORM_INFINITY, &norm));
  PetscCall(MatMFFDGetH(A, &h));
  PetscCall(MatMFFDGetHHistory(A, NULL, &n));
  PetscCheck(!ctx.calls && norm == 0 && !n && h == last, PETSC_COMM_WORLD, PETSC_ERR_PLIB, "Zero direction changed the product history or sampled the function");
  PetscCall(VecCopy(u, v));
  PetscCall(MatMFFDSetFunctionError(A, delta));
  PetscCall(CheckProduct(A, &ctx, u, v, y, PetscCbrtReal(2 * delta * delta), 2));
  PetscCall(MatMFFDSetFunctionError(A, 1));
  PetscCall(CheckProduct(A, &ctx, u, v, y, PetscRealConstant(0.99), 2));
  PetscCall(VecScale(v, -1));
  PetscCall(CheckProduct(A, &ctx, u, v, y, PetscRealConstant(0.99), -2));
  PetscCall(MatDestroy(&A));
  PetscCall(VecDestroy(&ctx.sample[0]));
  PetscCall(VecDestroy(&ctx.sample[1]));
  PetscCall(VecDestroy(&u));
  PetscCall(VecDestroy(&v));
  PetscCall(VecDestroy(&y));
  PetscCall(PetscFinalize());
  return 0;
}

/*TEST

  test:
    requires: !complex
    nsize: {{1 2}}
    args: -test_mat_mffd_stencil centered -test_mat_mffd_check_positivity -test_mat_mffd_compute_normu {{false true}} -fp_trap
    output_file: output/empty.out

TEST*/
