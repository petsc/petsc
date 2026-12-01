static char help[] = "Tests natural boundary kernels registered on a sub-DM.\n\
A natural boundary condition is added on the parent DM, a sub-DM is extracted with DMCreateSubDM(), and the boundary\n\
residual f0 = 1 is registered with the label returned by PetscDSGetBoundary() on the sub-DM. The assembled residual\n\
must then sum to the length of the boundary segment.\n\n";

#include <petscdmplex.h>
#include <petscds.h>

static void f0_zero(PetscInt dim, PetscInt Nf, PetscInt NfAux, const PetscInt uOff[], const PetscInt uOff_x[], const PetscScalar u[], const PetscScalar u_t[], const PetscScalar u_x[], const PetscInt aOff[], const PetscInt aOff_x[], const PetscScalar a[], const PetscScalar a_t[], const PetscScalar a_x[], PetscReal t, const PetscReal x[], PetscInt numConstants, const PetscScalar constants[], PetscScalar f0[])
{
  f0[0] = 0.0;
}

static void f0_bd_one(PetscInt dim, PetscInt Nf, PetscInt NfAux, const PetscInt uOff[], const PetscInt uOff_x[], const PetscScalar u[], const PetscScalar u_t[], const PetscScalar u_x[], const PetscInt aOff[], const PetscInt aOff_x[], const PetscScalar a[], const PetscScalar a_t[], const PetscScalar a_x[], PetscReal t, const PetscReal x[], const PetscReal n[], PetscInt numConstants, const PetscScalar constants[], PetscScalar f0[])
{
  f0[0] = 1.0;
}

int main(int argc, char **argv)
{
  DM             dm, subdm;
  DMLabel        label, bdLabel;
  PetscDS        ds, subds;
  PetscFE        fe;
  PetscWeakForm  wf;
  IS             subis, cellIS;
  Vec            locX, locF, F;
  PetscFormKey   key;
  PetscScalar    sum;
  PetscBool      simplex;
  PetscInt       dim, cStart, cEnd, field = 0;
  const PetscInt right = 2; // DMPlexCreateBoxMesh() face value of x = upper in 2D

  PetscFunctionBeginUser;
  PetscCall(PetscInitialize(&argc, &argv, NULL, help));
  PetscCall(DMCreate(PETSC_COMM_WORLD, &dm));
  PetscCall(DMSetType(dm, DMPLEX));
  PetscCall(DMSetFromOptions(dm));
  PetscCall(DMGetDimension(dm, &dim));
  PetscCall(DMPlexIsSimplex(dm, &simplex));

  // Two scalar fields u and p, with a natural boundary condition on u at x = 1
  PetscCall(PetscFECreateLagrange(PETSC_COMM_WORLD, dim, 1, simplex, 1, PETSC_DETERMINE, &fe));
  PetscCall(PetscObjectSetName((PetscObject)fe, "u"));
  PetscCall(DMSetField(dm, 0, NULL, (PetscObject)fe));
  PetscCall(PetscFEDestroy(&fe));
  PetscCall(PetscFECreateLagrange(PETSC_COMM_WORLD, dim, 1, simplex, 1, PETSC_DETERMINE, &fe));
  PetscCall(PetscObjectSetName((PetscObject)fe, "p"));
  PetscCall(DMSetField(dm, 1, NULL, (PetscObject)fe));
  PetscCall(PetscFEDestroy(&fe));
  PetscCall(DMCreateDS(dm));
  PetscCall(DMGetDS(dm, &ds));
  PetscCall(PetscDSSetResidual(ds, 0, f0_zero, NULL));
  PetscCall(PetscDSSetResidual(ds, 1, f0_zero, NULL));
  PetscCall(DMGetLabel(dm, "Face Sets", &label));
  PetscCall(DMAddBoundary(dm, DM_BC_NATURAL, "right", label, 1, &right, 0, 0, NULL, NULL, NULL, NULL, NULL));

  // Register the boundary kernel on the sub-DM with the label PetscDSGetBoundary() returns
  PetscCall(DMCreateSubDM(dm, 1, &field, &subis, &subdm));
  PetscCall(DMGetDS(subdm, &subds));
  PetscCall(PetscDSGetBoundary(subds, 0, &wf, NULL, NULL, &bdLabel, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL));
  PetscCall(PetscWeakFormSetIndexBdResidual(wf, bdLabel, right, 0, 0, 0, f0_bd_one, 0, NULL));

  PetscCall(DMGetLocalVector(subdm, &locX));
  PetscCall(DMGetLocalVector(subdm, &locF));
  PetscCall(DMGetGlobalVector(subdm, &F));
  PetscCall(VecZeroEntries(locX));
  PetscCall(VecZeroEntries(locF));
  PetscCall(DMPlexInsertBoundaryValues(subdm, PETSC_TRUE, locX, 0.0, NULL, NULL, NULL));
  PetscCall(DMPlexGetHeightStratum(subdm, 0, &cStart, &cEnd));
  PetscCall(ISCreateStride(PETSC_COMM_SELF, cEnd - cStart, cStart, 1, &cellIS));
  key.label = NULL;
  key.value = 0;
  key.field = 0;
  key.part  = 0;
  PetscCall(DMPlexComputeResidualByKey(subdm, key, cellIS, PETSC_MIN_REAL, locX, NULL, 0.0, locF, NULL));
  PetscCall(VecZeroEntries(F));
  PetscCall(DMLocalToGlobal(subdm, locF, ADD_VALUES, F));
  PetscCall(VecSum(F, &sum));
  // The Lagrange basis is a partition of unity. Thus the residual sum is the length of the segment x = 1
  if (PetscAbsScalar(sum - 1.0) < PETSC_SMALL) PetscCall(PetscPrintf(PETSC_COMM_WORLD, "Natural boundary term on the sub-DM is assembled\n"));
  else PetscCall(PetscPrintf(PETSC_COMM_WORLD, "Natural boundary term on the sub-DM is wrong: residual sum %g, expected 1\n", (double)PetscRealPart(sum)));

  PetscCall(ISDestroy(&cellIS));
  PetscCall(DMRestoreGlobalVector(subdm, &F));
  PetscCall(DMRestoreLocalVector(subdm, &locX));
  PetscCall(DMRestoreLocalVector(subdm, &locF));
  PetscCall(ISDestroy(&subis));
  PetscCall(DMDestroy(&subdm));
  PetscCall(DMDestroy(&dm));
  PetscCall(PetscFinalize());
  return 0;
}

/*TEST

  test:
    suffix: 0
    args: -dm_plex_simplex 0 -dm_plex_box_faces 4,4

TEST*/
