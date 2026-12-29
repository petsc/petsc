static char help[] = "Tests DMComputeL2GradientDiff() with a NULL direction and with essential boundary conditions.\n\
The discrete solution is the exact interpolant of u = 1 + x + 2y, so grad u_h = grad u = (1, 2).\n\
1. With n = NULL the function returns the full gradient, and the gradient difference should be 0.\n\
2. With u = 1 + x + 2y imposed as an essential condition on the boundary, DMComputeL2Diff() inserts the boundary\n\
   values and returns 0, so the gradient error along e_1 and e_2 should also be 0.\n\n";

#include <petscdmplex.h>
#include <petscds.h>

static PetscErrorCode u_func(PetscInt dim, PetscReal time, const PetscReal x[], PetscInt Nc, PetscScalar *u, PetscCtx ctx)
{
  PetscFunctionBeginUser;
  u[0] = 1.0 + x[0] + 2.0 * x[1];
  PetscFunctionReturn(PETSC_SUCCESS);
}

// Exact gradient of u along n, or the full gradient when n is NULL
static PetscErrorCode grad_u_func(PetscInt dim, PetscReal time, const PetscReal x[], const PetscReal n[], PetscInt Nc, PetscScalar *u, PetscCtx ctx)
{
  PetscFunctionBeginUser;
  if (n != NULL) u[0] = 1.0 * n[0] + 2.0 * n[1];
  else {
    u[0] = 1.0;
    u[1] = 2.0;
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode SetupDM(DM dm, PetscBool essential)
{
  PetscFE   fe;
  PetscInt  dim;
  PetscBool simplex;

  PetscFunctionBeginUser;
  PetscCall(DMGetDimension(dm, &dim));
  PetscCall(DMPlexIsSimplex(dm, &simplex));
  PetscCall(PetscFECreateLagrange(PETSC_COMM_WORLD, dim, 1, simplex, 1, PETSC_DETERMINE, &fe));
  PetscCall(DMSetField(dm, 0, NULL, (PetscObject)fe));
  PetscCall(PetscFEDestroy(&fe));
  PetscCall(DMCreateDS(dm));
  if (essential == PETSC_TRUE) {
    DMLabel        label;
    const PetscInt id = 1;

    PetscCall(DMCreateLabel(dm, "boundary"));
    PetscCall(DMGetLabel(dm, "boundary", &label));
    PetscCall(DMPlexMarkBoundaryFaces(dm, 1, label));
    PetscCall(DMPlexLabelComplete(dm, label));
    PetscCall(DMAddBoundary(dm, DM_BC_ESSENTIAL, "wall", label, 1, &id, 0, 0, NULL, (PetscVoidFn *)u_func, NULL, NULL, NULL));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

int main(int argc, char **argv)
{
  DM        dm, dmbc;
  Vec       u, locu;
  PetscReal diff, diffx, diffy;
  PetscErrorCode (*funcs[1])(PetscInt, PetscReal, const PetscReal[], PetscInt, PetscScalar *, void *)                        = {u_func};
  PetscErrorCode (*gradFuncs[1])(PetscInt, PetscReal, const PetscReal[], const PetscReal[], PetscInt, PetscScalar *, void *) = {grad_u_func};
  const PetscReal e1[2] = {1.0, 0.0}, e2[2] = {0.0, 1.0};

  PetscFunctionBeginUser;
  PetscCall(PetscInitialize(&argc, &argv, NULL, help));
  PetscCall(DMCreate(PETSC_COMM_WORLD, &dm));
  PetscCall(DMSetType(dm, DMPLEX));
  PetscCall(DMSetFromOptions(dm));
  PetscCall(DMClone(dm, &dmbc));

  // 1. NULL direction
  PetscCall(SetupDM(dm, PETSC_FALSE));
  PetscCall(DMCreateGlobalVector(dm, &u));
  PetscCall(DMProjectFunction(dm, 0.0, funcs, NULL, INSERT_ALL_VALUES, u));
  PetscCall(DMComputeL2GradientDiff(dm, 0.0, gradFuncs, NULL, u, NULL, &diff));
  if (diff < PETSC_SMALL) PetscCall(PetscPrintf(PETSC_COMM_WORLD, "n = NULL: full gradient difference 0\n"));
  else PetscCall(PetscPrintf(PETSC_COMM_WORLD, "n = NULL: full gradient difference %g, expected 0\n", (double)diff));
  PetscCall(VecDestroy(&u));

  // 2. Essential boundary values
  PetscCall(SetupDM(dmbc, PETSC_TRUE));
  PetscCall(DMCreateGlobalVector(dmbc, &u));
  PetscCall(DMProjectFunction(dmbc, 0.0, funcs, NULL, INSERT_ALL_VALUES, u));
  // Clear the work vector that DMProjectFunction() left holding the boundary values
  PetscCall(DMGetLocalVector(dmbc, &locu));
  PetscCall(VecZeroEntries(locu));
  PetscCall(DMRestoreLocalVector(dmbc, &locu));
  PetscCall(DMComputeL2GradientDiff(dmbc, 0.0, gradFuncs, NULL, u, e1, &diffx));
  PetscCall(DMComputeL2GradientDiff(dmbc, 0.0, gradFuncs, NULL, u, e2, &diffy));
  PetscCall(DMComputeL2Diff(dmbc, 0.0, funcs, NULL, u, &diff));
  PetscCall(PetscPrintf(PETSC_COMM_WORLD, "Essential BC: L2 difference %s\n", diff < PETSC_SMALL ? "0" : "nonzero"));
  if (PetscSqrtReal(PetscSqr(diffx) + PetscSqr(diffy)) < PETSC_SMALL) PetscCall(PetscPrintf(PETSC_COMM_WORLD, "Essential BC: H1 seminorm difference 0\n"));
  else PetscCall(PetscPrintf(PETSC_COMM_WORLD, "Essential BC: H1 seminorm difference %g, expected 0\n", (double)PetscSqrtReal(PetscSqr(diffx) + PetscSqr(diffy))));
  PetscCall(VecDestroy(&u));

  PetscCall(DMDestroy(&dmbc));
  PetscCall(DMDestroy(&dm));
  PetscCall(PetscFinalize());
  return 0;
}

/*TEST

  test:
    suffix: 0
    args: -dm_plex_simplex 0 -dm_plex_box_faces 4,4

TEST*/
