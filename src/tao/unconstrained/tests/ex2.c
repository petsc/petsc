static char help[] = "Tests that the interpolated initial trust radius respects TaoSetGradientNorm().\n";

/*
  Minimizes f(x) = sum_i w_i sqrt(1 + x_i^2) in two equivalent ways:

  1. with unknown x and the gradient norm defined by diag(w)^{-1}
  2. with unknown y = diag(w)^{1/2} x and the default 2-norm

  The initial trust radius, the objective values, and the gradient norms must agree. The Jacobi
  preconditioner together with -tao_ntr_ksp_cg_tr_norm_type preconditioned or -tao_nls_ksp_cg_tr_norm_type
  preconditioned makes the trust-region norm in the Newton iterations equivalent as well. The
  default Euclidean norm depends on the scaling.
*/

#include <petsctao.h>

typedef struct {
  Vec       w;       // weights
  Vec       s;       // the unknown is s_i x_i
  PetscReal radius0; // trust radius at the start of the first Newton iteration
} AppCtx;

static PetscErrorCode FormFunctionGradient(Tao tao, Vec Y, PetscReal *f, Vec G, PetscCtx ctx)
{
  AppCtx            *user = (AppCtx *)ctx;
  const PetscScalar *y, *w, *s;
  PetscScalar       *g;
  PetscInt           n;

  PetscFunctionBeginUser;
  *f = 0.0;
  PetscCall(VecGetLocalSize(Y, &n));
  PetscCall(VecGetArrayRead(Y, &y));
  PetscCall(VecGetArrayRead(user->w, &w));
  PetscCall(VecGetArrayRead(user->s, &s));
  PetscCall(VecGetArrayWrite(G, &g));
  for (PetscInt i = 0; i < n; i++) {
    const PetscReal x = y[i] / s[i], r = PetscSqrtReal(1.0 + x * x);

    *f += w[i] * r;
    g[i] = w[i] * x / (r * s[i]);
  }
  PetscCall(VecRestoreArrayWrite(G, &g));
  PetscCall(VecRestoreArrayRead(user->s, &s));
  PetscCall(VecRestoreArrayRead(user->w, &w));
  PetscCall(VecRestoreArrayRead(Y, &y));
  PetscCallMPI(MPIU_Allreduce(MPI_IN_PLACE, f, 1, MPIU_REAL, MPIU_SUM, PetscObjectComm((PetscObject)tao)));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode FormHessian(Tao tao, Vec Y, Mat H, Mat Hpre, PetscCtx ctx)
{
  AppCtx            *user = (AppCtx *)ctx;
  const PetscScalar *y, *w, *s;
  PetscInt           rstart, rend;

  PetscFunctionBeginUser;
  PetscCall(VecGetOwnershipRange(Y, &rstart, &rend));
  PetscCall(VecGetArrayRead(Y, &y));
  PetscCall(VecGetArrayRead(user->w, &w));
  PetscCall(VecGetArrayRead(user->s, &s));
  for (PetscInt i = 0; i < rend - rstart; i++) {
    const PetscReal x = y[i] / s[i], r = PetscSqrtReal(1.0 + x * x);

    PetscCall(MatSetValue(H, i + rstart, i + rstart, w[i] / (r * r * r * s[i] * s[i]), INSERT_VALUES));
  }
  PetscCall(VecRestoreArrayRead(user->s, &s));
  PetscCall(VecRestoreArrayRead(user->w, &w));
  PetscCall(VecRestoreArrayRead(Y, &y));
  PetscCall(MatAssemblyBegin(H, MAT_FINAL_ASSEMBLY));
  PetscCall(MatAssemblyEnd(H, MAT_FINAL_ASSEMBLY));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode RecordInitialRadius(Tao tao, PetscInt it, PetscCtx ctx)
{
  AppCtx *user = (AppCtx *)ctx;

  PetscFunctionBeginUser;
  if (it == 0) PetscCall(TaoGetCurrentTrustRegionRadius(tao, &user->radius0));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode Solve(Vec w, PetscBool rescale, PetscReal *radius0, Tao *newtao)
{
  AppCtx      user;
  Tao         tao;
  KSP         ksp;
  PC          pc;
  Mat         H, M;
  Vec         y, winv;
  PetscInt    n, N, rstart, rend;
  PetscScalar x0[] = {1.0, -2.0, 0.5, 1.5};

  PetscFunctionBeginUser;
  user.w       = w;
  user.radius0 = -1.0;
  PetscCall(VecDuplicate(w, &user.s));
  if (rescale == PETSC_TRUE) {
    PetscCall(VecCopy(w, user.s));
    PetscCall(VecSqrtAbs(user.s));
  } else PetscCall(VecSet(user.s, 1.0));

  PetscCall(VecDuplicate(w, &y));
  PetscCall(VecGetOwnershipRange(y, &rstart, &rend));
  for (PetscInt i = rstart; i < rend; i++) PetscCall(VecSetValue(y, i, x0[i % 4], INSERT_VALUES));
  PetscCall(VecAssemblyBegin(y));
  PetscCall(VecAssemblyEnd(y));
  PetscCall(VecPointwiseMult(y, y, user.s));

  PetscCall(VecGetLocalSize(w, &n));
  PetscCall(VecGetSize(w, &N));
  PetscCall(MatCreateAIJ(PetscObjectComm((PetscObject)w), n, n, N, N, 1, NULL, 0, NULL, &H));

  PetscCall(TaoCreate(PetscObjectComm((PetscObject)w), &tao));
  PetscCall(TaoSetType(tao, TAONTR));
  PetscCall(TaoSetSolution(tao, y));
  PetscCall(TaoSetObjectiveAndGradient(tao, NULL, FormFunctionGradient, &user));
  PetscCall(TaoSetHessian(tao, H, H, FormHessian, &user));
  PetscCall(TaoSetUpdate(tao, RecordInitialRadius, &user));
  PetscCall(TaoSetConvergenceHistory(tao, NULL, NULL, NULL, NULL, PETSC_DECIDE, PETSC_TRUE));
  if (rescale == PETSC_FALSE) {
    PetscCall(VecDuplicate(w, &winv));
    PetscCall(VecCopy(w, winv));
    PetscCall(VecReciprocal(winv));
    PetscCall(MatCreateDiagonal(winv, &M));
    PetscCall(TaoSetGradientNorm(tao, M));
    PetscCall(MatDestroy(&M));
    PetscCall(VecDestroy(&winv));
  }
  PetscCall(TaoSetFromOptions(tao));
  PetscCall(TaoGetKSP(tao, &ksp));
  PetscCall(KSPGetPC(ksp, &pc));
  PetscCall(PCSetType(pc, PCJACOBI));
  PetscCall(TaoSolve(tao));

  *radius0 = user.radius0;
  *newtao  = tao;
  PetscCall(MatDestroy(&H));
  PetscCall(VecDestroy(&y));
  PetscCall(VecDestroy(&user.s));
  PetscFunctionReturn(PETSC_SUCCESS);
}

int main(int argc, char **argv)
{
  Tao                tao[2];
  Vec                w;
  PetscReal          radius0[2], tol = PETSC_SQRT_MACHINE_EPSILON;
  PetscReal         *obj[2], *resid[2];
  PetscInt           nhist[2], rstart, rend;
  TaoConvergedReason reason;

  PetscFunctionBeginUser;
  PetscCall(PetscInitialize(&argc, &argv, NULL, help));
  PetscCall(VecCreateMPI(PETSC_COMM_WORLD, PETSC_DECIDE, 4, &w));
  PetscCall(VecGetOwnershipRange(w, &rstart, &rend));
  for (PetscInt i = rstart; i < rend; i++) PetscCall(VecSetValue(w, i, PetscPowRealInt(10.0, i), INSERT_VALUES));
  PetscCall(VecAssemblyBegin(w));
  PetscCall(VecAssemblyEnd(w));

  for (PetscInt k = 0; k < 2; k++) {
    PetscCall(Solve(w, k ? PETSC_TRUE : PETSC_FALSE, &radius0[k], &tao[k]));
    PetscCall(TaoGetConvergedReason(tao[k], &reason));
    PetscCheck(reason > 0, PETSC_COMM_WORLD, PETSC_ERR_PLIB, "Solve %" PetscInt_FMT " did not converge: %s", k, TaoConvergedReasons[reason]);
    PetscCall(TaoGetConvergenceHistory(tao[k], &obj[k], &resid[k], NULL, NULL, &nhist[k]));
  }

  PetscCheck(radius0[0] > 0.0 && PetscIsCloseAtTol(radius0[0], radius0[1], tol, 0.0), PETSC_COMM_WORLD, PETSC_ERR_PLIB, "Initial trust radius %g with the gradient norm, %g with rescaled variables", (double)radius0[0], (double)radius0[1]);
  PetscCheck(nhist[0] == nhist[1], PETSC_COMM_WORLD, PETSC_ERR_PLIB, "History length %" PetscInt_FMT " with the gradient norm, %" PetscInt_FMT " with rescaled variables", nhist[0], nhist[1]);
  for (PetscInt i = 0; i < nhist[0]; i++) {
    PetscCheck(PetscIsCloseAtTol(obj[0][i], obj[1][i], tol, 0.0), PETSC_COMM_WORLD, PETSC_ERR_PLIB, "Entry %" PetscInt_FMT ": objective %g with the gradient norm, %g with rescaled variables", i, (double)obj[0][i], (double)obj[1][i]);
    PetscCheck(PetscIsCloseAtTol(resid[0][i], resid[1][i], tol, tol * resid[1][0]), PETSC_COMM_WORLD, PETSC_ERR_PLIB, "Entry %" PetscInt_FMT ": gradient norm %g with the gradient norm matrix, %g with rescaled variables", i, (double)resid[0][i], (double)resid[1][i]);
  }

  for (PetscInt k = 0; k < 2; k++) PetscCall(TaoDestroy(&tao[k]));
  PetscCall(VecDestroy(&w));
  PetscCall(PetscFinalize());
  return 0;
}

/*TEST

  build:
    requires: !complex !single

  testset:
    nsize: {{1 2}}
    args: -tao_trust0 {{1 100}}
    output_file: output/empty.out
    test:
      suffix: ntr
      args: -tao_type ntr -tao_ntr_ksp_cg_tr_norm_type preconditioned
    test:
      suffix: nls
      args: -tao_type nls -tao_nls_ksp_cg_tr_norm_type preconditioned

TEST*/
