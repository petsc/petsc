static char help[] = "Tests repeated TSSolve() calls on one TS for u' = -u.\n\
Restarts from a new initial condition, switches to a new solution vector, and continues to a later final time.\n\
Use -use_vatol to set the absolute tolerance with a vector.\n\
Use -tighten_tolerances to set tighter tolerances before the restart. This requires double precision.\n\n";

#include <petscts.h>

static PetscErrorCode RHSFunction(TS ts, PetscReal t, Vec u, Vec f, PetscCtx ctx)
{
  PetscFunctionBeginUser;
  PetscCall(VecAXPBY(f, -1.0, 0.0, u));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode CheckSolution(const char *label, TS ts, Vec u, PetscReal tol)
{
  PetscReal t, umin, umax, err;

  PetscFunctionBeginUser;
  PetscCall(TSGetSolveTime(ts, &t));
  PetscCall(VecMin(u, NULL, &umin));
  PetscCall(VecMax(u, NULL, &umax));
  err = PetscMax(PetscAbsReal(umin - PetscExpReal(-t)), PetscAbsReal(umax - PetscExpReal(-t)));
  PetscCall(PetscPrintf(PETSC_COMM_WORLD, "%s: final time %g, error %s\n", label, (double)t, err < tol ? "small" : "too large"));
  PetscFunctionReturn(PETSC_SUCCESS);
}

int main(int argc, char **argv)
{
  TS        ts;
  Vec       u, unew;
  PetscBool use_vatol = PETSC_FALSE, tighten = PETSC_FALSE;
  PetscReal tol = 1.e-2;

  PetscFunctionBeginUser;
  PetscCall(PetscInitialize(&argc, &argv, NULL, help));
  PetscCall(VecCreateFromOptions(PETSC_COMM_WORLD, NULL, 1, PETSC_DECIDE, 8, &u));
  PetscCall(VecDuplicate(u, &unew));
  PetscCall(TSCreate(PETSC_COMM_WORLD, &ts));
  PetscCall(TSSetRHSFunction(ts, NULL, RHSFunction, NULL));
  PetscCall(TSSetMaxTime(ts, 1.0));
  PetscCall(TSSetTimeStep(ts, 0.01));
  PetscCall(TSSetExactFinalTime(ts, TS_EXACTFINALTIME_MATCHSTEP));
  PetscCall(PetscOptionsGetBool(NULL, NULL, "-use_vatol", &use_vatol, NULL));
  PetscCall(PetscOptionsGetBool(NULL, NULL, "-tighten_tolerances", &tighten, NULL));
  if (use_vatol == PETSC_TRUE) {
    Vec vatol;

    PetscCall(VecDuplicate(u, &vatol));
    PetscCall(VecSet(vatol, 1.e-6));
    PetscCall(TSSetTolerances(ts, PETSC_CURRENT, vatol, PETSC_CURRENT, NULL));
    PetscCall(VecDestroy(&vatol));
  }
  PetscCall(TSSetFromOptions(ts));

  PetscCall(VecSet(u, 1.0));
  PetscCall(TSSolve(ts, u));
  PetscCall(CheckSolution("First solve", ts, u, tol));

  // Restart from the initial condition with the same solution vector
  if (tighten == PETSC_TRUE) {
    PetscCall(TSSetTolerances(ts, 1.e-8, NULL, 1.e-8, NULL));
    if (use_vatol == PETSC_TRUE) {
      Vec vatol;

      PetscCall(VecDuplicate(u, &vatol));
      PetscCall(VecSet(vatol, 1.e-8));
      PetscCall(TSSetTolerances(ts, PETSC_CURRENT, vatol, PETSC_CURRENT, NULL));
      PetscCall(VecDestroy(&vatol));
    }
    tol = 1.e-5;
  }
  PetscCall(TSSetTime(ts, 0.0));
  PetscCall(TSSetStepNumber(ts, 0));
  PetscCall(TSSetTimeStep(ts, 0.01));
  PetscCall(VecSet(u, 1.0));
  PetscCall(TSSolve(ts, u));
  PetscCall(CheckSolution("Restart", ts, u, tol));

  // Restart with a different solution vector
  PetscCall(TSSetTime(ts, 0.0));
  PetscCall(TSSetStepNumber(ts, 0));
  PetscCall(TSSetTimeStep(ts, 0.01));
  PetscCall(VecSet(unew, 1.0));
  PetscCall(TSSolve(ts, unew));
  PetscCall(CheckSolution("New vector", ts, unew, tol));

  // Continue the last solve to a later final time
  PetscCall(TSSetMaxTime(ts, 2.0));
  PetscCall(TSSolve(ts, unew));
  PetscCall(CheckSolution("Continue", ts, unew, tol));

  PetscCall(VecDestroy(&u));
  PetscCall(VecDestroy(&unew));
  PetscCall(TSDestroy(&ts));
  PetscCall(PetscFinalize());
  return 0;
}

/*TEST

   testset:
     output_file: output/ex83.out
     nsize: {{1 2}}

     test:
       suffix: rk
       args: -ts_type rk

     test:
       suffix: bdf
       args: -ts_type bdf

     test:
       suffix: cvodebdf
       requires: sundials double
       args: -ts_type cvodebdf -tighten_tolerances -use_vatol {{0 1}}

     test:
       suffix: cvodeadams
       requires: sundials double
       args: -ts_type cvodeadams -tighten_tolerances

TEST*/
