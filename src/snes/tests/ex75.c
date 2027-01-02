static char help[] = "Tests that SNES types and line searches handle each SNESNormSchedule consistently.\n\n";

/*
  Solves the decoupled system x_i^3 + x_i = b_i with many SNESType, SNESLineSearchType, and nonlinear preconditioner
  combinations, each with every SNESNormSchedule. A monitor checks at each iteration that

    - a norm the SNESNormSchedule needs was computed, see SNESNeedsFunctionNorm()
    - a norm that was not computed is -1, and SNESGetFunctionNorm() returns the norm passed to the monitor
    - a computed norm, that is one that is not negative, is the norm of the function vector of the SNES and,
      without SNES_FUNCTION_PRECONDITIONED, the norm of F(x) at the current solution

  After each solve the test checks that

    - the convergence history contains the computed norms, and -1 at the iterations without a computed norm
    - a SNESType that always computes the final residual, see SNESGetAlwaysComputesFinalResidual(), holds F(x) at the solution
    - with a SNESNormSchedule other than SNES_NORM_ALWAYS the solve takes the maximum number of iterations and returns SNES_CONVERGED_ITS

  Each combination prints one line, and a line starting with FAIL for each failed check.
*/

#include <petscsnes.h>

#define MAXIT 4

typedef struct {
  Vec       b, w;         // right-hand side values, work vector
  PetscBool unprecfunc;   // the function of the SNES is the function provided with SNESSetFunction()
  PetscInt  ncalls;       // number of monitor calls
  PetscBool computed[64]; // whether the norm was computed at each monitor call
  PetscReal norms[64];    // the norm passed to each monitor call
  PetscInt  nfail;        // number of failed checks
  char      label[128];   // the combination being tested
} AppCtx;

static PetscErrorCode FormFunction(SNES snes, Vec x, Vec f, PetscCtx ctx)
{
  AppCtx            *user = (AppCtx *)ctx;
  const PetscScalar *xx, *bb;
  PetscScalar       *ff;
  PetscInt           n;

  PetscFunctionBeginUser;
  PetscCall(VecGetLocalSize(x, &n));
  PetscCall(VecGetArrayRead(x, &xx));
  PetscCall(VecGetArrayRead(user->b, &bb));
  PetscCall(VecGetArray(f, &ff));
  for (PetscInt i = 0; i < n; i++) ff[i] = xx[i] * xx[i] * xx[i] + xx[i] - bb[i];
  PetscCall(VecRestoreArray(f, &ff));
  PetscCall(VecRestoreArrayRead(user->b, &bb));
  PetscCall(VecRestoreArrayRead(x, &xx));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode FormJacobian(SNES snes, Vec x, Mat A, Mat B, PetscCtx ctx)
{
  const PetscScalar *xx;
  PetscInt           rstart, rend;

  PetscFunctionBeginUser;
  PetscCall(MatGetOwnershipRange(B, &rstart, &rend));
  PetscCall(VecGetArrayRead(x, &xx));
  for (PetscInt i = rstart; i < rend; i++) PetscCall(MatSetValue(B, i, i, 3.0 * xx[i - rstart] * xx[i - rstart] + 1.0, INSERT_VALUES));
  PetscCall(VecRestoreArrayRead(x, &xx));
  PetscCall(MatAssemblyBegin(B, MAT_FINAL_ASSEMBLY));
  PetscCall(MatAssemblyEnd(B, MAT_FINAL_ASSEMBLY));
  if (A != B) {
    PetscCall(MatAssemblyBegin(A, MAT_FINAL_ASSEMBLY));
    PetscCall(MatAssemblyEnd(A, MAT_FINAL_ASSEMBLY));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscBool Differ(PetscReal a, PetscReal b)
{
  return PetscAbsReal(a - b) > 1.e-12 + 1.e-8 * PetscAbsReal(b) ? PETSC_TRUE : PETSC_FALSE;
}

static PetscErrorCode Fail(AppCtx *user, const char msg[], PetscInt it)
{
  PetscFunctionBeginUser;
  user->nfail++;
  PetscCall(PetscPrintf(PETSC_COMM_WORLD, "FAIL %s: %s at iteration %" PetscInt_FMT "\n", user->label, msg, it));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode Monitor(SNES snes, PetscInt it, PetscReal fnorm, PetscCtx ctx)
{
  AppCtx   *user     = (AppCtx *)ctx;
  PetscBool computed = (PetscBool)(fnorm >= 0.0), need;
  Vec       F, x;
  PetscReal norm;

  PetscFunctionBeginUser;
  PetscCall(SNESNeedsFunctionNorm(snes, it, &need));
  PetscCheck(user->ncalls < (PetscInt)PETSC_STATIC_ARRAY_LENGTH(user->computed), PETSC_COMM_SELF, PETSC_ERR_ARG_OUTOFRANGE, "Too many monitor calls for the stored history");
  user->computed[user->ncalls] = computed;
  user->norms[user->ncalls]    = fnorm;
  user->ncalls++;
  if (need == PETSC_TRUE && computed == PETSC_FALSE) PetscCall(Fail(user, "norm needed by the SNESNormSchedule was not computed", it));
  if (computed == PETSC_FALSE && fnorm != -1.0) PetscCall(Fail(user, "norm that was not computed is not -1", it));
  PetscCall(SNESGetFunctionNorm(snes, &norm));
  if (norm != fnorm) PetscCall(Fail(user, "SNESGetFunctionNorm() differs from the norm passed to the monitor", it));
  if (computed == PETSC_TRUE) {
    PetscCall(SNESGetFunction(snes, &F, NULL, NULL));
    PetscCall(VecNorm(F, NORM_2, &norm));
    if (Differ(fnorm, norm) == PETSC_TRUE) PetscCall(Fail(user, "computed norm is not the norm of the SNES function vector", it));
    if (user->unprecfunc == PETSC_TRUE) {
      PetscCall(SNESGetSolution(snes, &x));
      PetscCall(SNESComputeFunction(snes, x, user->w));
      PetscCall(VecNorm(user->w, NORM_2, &norm));
      if (Differ(fnorm, norm) == PETSC_TRUE) PetscCall(Fail(user, "computed norm is not the norm of F(x)", it));
    }
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

typedef struct {
  const char      *type;
  const char      *linesearch; // NULL for the default line search of the type
  const char      *npc;        // NULL for no nonlinear preconditioner, else the type of the PC_LEFT one
  SNESFunctionType functype;
  PetscBool        exactstop; // the line search stops the solve when it reaches the solution, whatever the SNESNormSchedule
} Combination;

static PetscErrorCode RunCombination(Vec x, Mat J, AppCtx *user, const Combination *c, SNESNormSchedule schedule)
{
  SNES                snes;
  SNESLineSearch      linesearch;
  SNESConvergedReason reason;
  PetscInt            its, nh, k = 0;
  PetscReal          *hist;
  PetscReal           norm;
  PetscBool           alwaysfinal;
  Vec                 F, xsol;

  PetscFunctionBeginUser;
  PetscCall(PetscSNPrintf(user->label, sizeof(user->label), "%s %s%s%s%s %s", c->type, c->linesearch != NULL ? c->linesearch : "default", c->npc != NULL ? " npc " : "", c->npc != NULL ? c->npc : "", c->npc != NULL ? (c->functype == SNES_FUNCTION_PRECONDITIONED ? " precond" : " unprecond") : "", SNESNormSchedules[schedule]));
  user->ncalls     = 0;
  user->nfail      = 0;
  user->unprecfunc = (PetscBool)(c->npc == NULL || c->functype != SNES_FUNCTION_PRECONDITIONED);

  PetscCall(SNESCreate(PETSC_COMM_WORLD, &snes));
  PetscCall(SNESSetType(snes, c->type));
  PetscCall(SNESSetFunction(snes, NULL, FormFunction, user));
  PetscCall(SNESSetJacobian(snes, J, J, FormJacobian, user));
  PetscCall(SNESSetTolerances(snes, PETSC_CURRENT, PETSC_CURRENT, PETSC_CURRENT, MAXIT, PETSC_CURRENT));
  PetscCall(SNESSetNormSchedule(snes, schedule));
  PetscCall(SNESSetConvergenceHistory(snes, NULL, NULL, PETSC_DECIDE, PETSC_TRUE));
  PetscCall(SNESMonitorSet(snes, Monitor, user, NULL));
  if (c->linesearch != NULL) {
    PetscCall(SNESGetLineSearch(snes, &linesearch));
    PetscCall(SNESLineSearchSetType(linesearch, c->linesearch));
  }
  if (strcmp(c->type, SNESCOMPOSITE) == 0) {
    PetscCall(SNESCompositeSetType(snes, SNES_COMPOSITE_MULTIPLICATIVE));
    PetscCall(SNESCompositeAddSNES(snes, SNESNEWTONLS));
    PetscCall(SNESCompositeAddSNES(snes, SNESNRICHARDSON));
  }
  if (c->npc != NULL) {
    SNES npc;

    PetscCall(SNESSetNPCSide(snes, PC_LEFT));
    PetscCall(SNESSetFunctionType(snes, c->functype));
    PetscCall(SNESGetNPC(snes, &npc));
    PetscCall(SNESSetType(npc, c->npc));
  }
  PetscCall(SNESSetFromOptions(snes));
  PetscCall(VecSet(x, 0.0));
  PetscCall(SNESSolve(snes, NULL, x));
  PetscCall(SNESGetConvergedReason(snes, &reason));
  PetscCall(SNESGetIterationNumber(snes, &its));

  // the convergence history holds the computed norms in order, and -1 where the norm was not computed
  PetscCall(SNESGetConvergenceHistory(snes, &hist, NULL, &nh));
  for (PetscInt i = 0; i < nh; i++) {
    if (hist[i] < 0.0) continue;
    while (k < user->ncalls && user->computed[k] == PETSC_FALSE) k++;
    if (k == user->ncalls || Differ(hist[i], user->norms[k]) == PETSC_TRUE) {
      PetscCall(Fail(user, "convergence history does not match the computed norms", i));
      break;
    }
    k++;
  }
  for (; k < user->ncalls; k++)
    if (user->computed[k] == PETSC_TRUE) PetscCall(Fail(user, "computed norm missing from the convergence history", k));

  // a SNESType that always computes the final residual holds F(x) at the solution
  PetscCall(SNESGetAlwaysComputesFinalResidual(snes, &alwaysfinal));
  if (alwaysfinal == PETSC_TRUE && user->unprecfunc == PETSC_TRUE && reason > 0) {
    PetscCall(SNESGetFunction(snes, &F, NULL, NULL));
    PetscCall(SNESGetSolution(snes, &xsol));
    PetscCall(SNESComputeFunction(snes, xsol, user->w));
    PetscCall(VecAXPY(user->w, -1.0, F));
    PetscCall(VecNorm(user->w, NORM_2, &norm));
    if (norm > 1.e-12) PetscCall(Fail(user, "final residual is not F(x) at the solution", its));
  }

  // a schedule other than SNES_NORM_ALWAYS runs the maximum number of iterations
  if (schedule != SNES_NORM_ALWAYS && c->exactstop == PETSC_FALSE && reason > 0 && (reason != SNES_CONVERGED_ITS || its != MAXIT)) PetscCall(Fail(user, "solve with a fixed number of iterations stopped early", its));

  PetscCall(PetscPrintf(PETSC_COMM_WORLD, "%-48s %s%s\n", user->label, SNESConvergedReasons[reason], user->nfail > 0 ? " FAILED" : ""));
  PetscCall(SNESDestroy(&snes));
  PetscFunctionReturn(PETSC_SUCCESS);
}

int main(int argc, char **argv)
{
  AppCtx                 user;
  Vec                    x;
  Mat                    J;
  PetscInt               n           = 10, rstart, rend;
  const SNESNormSchedule schedules[] = {SNES_NORM_NONE, SNES_NORM_INITIAL_ONLY, SNES_NORM_FINAL_ONLY, SNES_NORM_INITIAL_FINAL_ONLY, SNES_NORM_ALWAYS};
  // cp and nleqerr stop Newton's method when it reaches the solution, at roundoff, even with a SNESNormSchedule other than SNES_NORM_ALWAYS
  const Combination combinations[] = {
    {SNESNEWTONLS,    SNESLINESEARCHBT,        NULL,        SNES_FUNCTION_DEFAULT,          PETSC_FALSE},
    {SNESNEWTONLS,    SNESLINESEARCHNONE,      NULL,        SNES_FUNCTION_DEFAULT,          PETSC_FALSE},
    {SNESNEWTONLS,    SNESLINESEARCHSECANT,    NULL,        SNES_FUNCTION_DEFAULT,          PETSC_FALSE},
    {SNESNEWTONLS,    SNESLINESEARCHCP,        NULL,        SNES_FUNCTION_DEFAULT,          PETSC_TRUE },
    {SNESNEWTONLS,    SNESLINESEARCHBISECTION, NULL,        SNES_FUNCTION_DEFAULT,          PETSC_FALSE},
    {SNESNEWTONLS,    SNESLINESEARCHNLEQERR,   NULL,        SNES_FUNCTION_DEFAULT,          PETSC_TRUE },
    {SNESNEWTONLS,    SNESLINESEARCHNONE,      SNESKSPONLY, SNES_FUNCTION_PRECONDITIONED,   PETSC_FALSE},
    {SNESNRICHARDSON, SNESLINESEARCHNONE,      NULL,        SNES_FUNCTION_DEFAULT,          PETSC_FALSE},
    {SNESNRICHARDSON, SNESLINESEARCHSECANT,    NULL,        SNES_FUNCTION_DEFAULT,          PETSC_FALSE},
    {SNESNRICHARDSON, SNESLINESEARCHCP,        NULL,        SNES_FUNCTION_DEFAULT,          PETSC_FALSE},
    {SNESNRICHARDSON, SNESLINESEARCHNONE,      SNESKSPONLY, SNES_FUNCTION_PRECONDITIONED,   PETSC_FALSE},
    {SNESNRICHARDSON, SNESLINESEARCHSECANT,    SNESKSPONLY, SNES_FUNCTION_PRECONDITIONED,   PETSC_FALSE},
    {SNESNRICHARDSON, SNESLINESEARCHNONE,      SNESKSPONLY, SNES_FUNCTION_UNPRECONDITIONED, PETSC_FALSE},
    {SNESNGMRES,      NULL,                    NULL,        SNES_FUNCTION_DEFAULT,          PETSC_FALSE},
    {SNESANDERSON,    NULL,                    NULL,        SNES_FUNCTION_DEFAULT,          PETSC_FALSE},
    {SNESNCG,         NULL,                    NULL,        SNES_FUNCTION_DEFAULT,          PETSC_FALSE},
    {SNESNCG,         SNESLINESEARCHSECANT,    NULL,        SNES_FUNCTION_DEFAULT,          PETSC_FALSE},
    {SNESQN,          NULL,                    NULL,        SNES_FUNCTION_DEFAULT,          PETSC_FALSE},
    {SNESNGS,         NULL,                    NULL,        SNES_FUNCTION_DEFAULT,          PETSC_FALSE},
    {SNESMS,          NULL,                    NULL,        SNES_FUNCTION_DEFAULT,          PETSC_FALSE},
    {SNESCOMPOSITE,   NULL,                    NULL,        SNES_FUNCTION_DEFAULT,          PETSC_FALSE},
  };

  PetscFunctionBeginUser;
  PetscCall(PetscInitialize(&argc, &argv, NULL, help));
  PetscCall(VecCreate(PETSC_COMM_WORLD, &x));
  PetscCall(VecSetSizes(x, PETSC_DECIDE, n));
  PetscCall(VecSetFromOptions(x));
  PetscCall(VecDuplicate(x, &user.b));
  PetscCall(VecDuplicate(x, &user.w));
  PetscCall(VecGetOwnershipRange(x, &rstart, &rend));
  for (PetscInt i = rstart; i < rend; i++) PetscCall(VecSetValue(user.b, i, 0.1 * (PetscReal)(i + 1) / (PetscReal)n, INSERT_VALUES));
  PetscCall(VecAssemblyBegin(user.b));
  PetscCall(VecAssemblyEnd(user.b));
  PetscCall(MatCreateAIJ(PETSC_COMM_WORLD, PETSC_DECIDE, PETSC_DECIDE, n, n, 1, NULL, 0, NULL, &J));
  PetscCall(MatSetOption(J, MAT_NEW_NONZERO_ALLOCATION_ERR, PETSC_TRUE));

  for (size_t c = 0; c < PETSC_STATIC_ARRAY_LENGTH(combinations); c++) {
    for (size_t s = 0; s < PETSC_STATIC_ARRAY_LENGTH(schedules); s++) PetscCall(RunCombination(x, J, &user, &combinations[c], schedules[s]));
  }

  PetscCall(MatDestroy(&J));
  PetscCall(VecDestroy(&user.w));
  PetscCall(VecDestroy(&user.b));
  PetscCall(VecDestroy(&x));
  PetscCall(PetscFinalize());
  return 0;
}

/*TEST

   test:
     requires: !single !__float128
     filter: sed "s/newtonls nleqerr ALWAYS  *CONVERGED_FNORM_RELATIVE/newtonls nleqerr ALWAYS                          CONVERGED_FNORM_ABS/g"

   test:
     suffix: 2
     nsize: 2
     requires: !single !__float128
     filter: sed "s/newtonls nleqerr ALWAYS  *CONVERGED_FNORM_RELATIVE/newtonls nleqerr ALWAYS                          CONVERGED_FNORM_ABS/g"
     output_file: output/ex75_1.out

TEST*/
