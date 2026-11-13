static char help[] = "Tests DMAddBoundary() on a sub-DM created with DMCreateSubDM().\n\
The sub-DM holds the first of two fields and inherits a natural boundary condition from the parent.\n\
A second natural boundary condition is added to the sub-DM, and DMIsBoundaryPoint() must detect its faces.\n\n";

#include <petscdmplex.h>
#include <petscds.h>

int main(int argc, char **argv)
{
  DM              dm, subdm;
  DMLabel         label;
  PetscDS         subds;
  PetscFE         fe;
  IS              subis, pointIS;
  const PetscInt *points;
  PetscInt        dim, Nbd, Np, fStart, fEnd, face = -1, field = 0;
  const PetscInt  left = 4, right = 2; // DMPlexCreateBoxMesh() face values of x = lower and x = upper in 2D
  PetscBool       simplex, isBd;

  PetscFunctionBeginUser;
  PetscCall(PetscInitialize(&argc, &argv, NULL, help));
  PetscCall(DMCreate(PETSC_COMM_WORLD, &dm));
  PetscCall(DMSetType(dm, DMPLEX));
  PetscCall(DMSetFromOptions(dm));
  PetscCall(DMGetDimension(dm, &dim));
  PetscCall(DMPlexIsSimplex(dm, &simplex));
  for (PetscInt f = 0; f < 2; ++f) {
    PetscCall(PetscFECreateLagrange(PETSC_COMM_WORLD, dim, 1, simplex, 1, PETSC_DETERMINE, &fe));
    PetscCall(DMSetField(dm, f, NULL, (PetscObject)fe));
    PetscCall(PetscFEDestroy(&fe));
  }
  PetscCall(DMCreateDS(dm));
  PetscCall(DMGetLabel(dm, "Face Sets", &label));
  PetscCall(DMAddBoundary(dm, DM_BC_NATURAL, "left", label, 1, &left, 0, 0, NULL, NULL, NULL, NULL, NULL));
  PetscCall(DMCreateSubDM(dm, 1, &field, &subis, &subdm));
  PetscCall(DMGetLabel(subdm, "Face Sets", &label));
  PetscCall(DMPlexGetHeightStratum(subdm, 1, &fStart, &fEnd));
  PetscCall(DMGetStratumIS(subdm, "Face Sets", right, &pointIS));
  PetscCall(ISGetLocalSize(pointIS, &Np));
  PetscCall(ISGetIndices(pointIS, &points));
  for (PetscInt p = 0; p < Np && face < 0; ++p)
    if (points[p] >= fStart && points[p] < fEnd) face = points[p];
  PetscCall(ISRestoreIndices(pointIS, &points));
  PetscCall(ISDestroy(&pointIS));
  PetscCheck(face >= 0, PETSC_COMM_SELF, PETSC_ERR_PLIB, "Did not find the right face in the sub-DM");
  PetscCall(DMIsBoundaryPoint(subdm, face, &isBd));
  PetscCall(PetscPrintf(PETSC_COMM_WORLD, "Right face is a boundary point before DMAddBoundary(): %s\n", PetscBools[isBd]));
  PetscCall(DMAddBoundary(subdm, DM_BC_NATURAL, "right", label, 1, &right, 0, 0, NULL, NULL, NULL, NULL, NULL));
  PetscCall(DMIsBoundaryPoint(subdm, face, &isBd));
  PetscCall(PetscPrintf(PETSC_COMM_WORLD, "Right face is a boundary point after DMAddBoundary(): %s\n", PetscBools[isBd]));
  PetscCall(DMGetDS(subdm, &subds));
  PetscCall(PetscDSGetNumBoundary(subds, &Nbd));
  PetscCall(PetscPrintf(PETSC_COMM_WORLD, "Sub-DM has %" PetscInt_FMT " boundary condition(s)\n", Nbd));
  PetscCall(ISDestroy(&subis));
  PetscCall(DMDestroy(&subdm));
  PetscCall(DMDestroy(&dm));
  PetscCall(PetscFinalize());
  return 0;
}

/*TEST

  test:
    suffix: 0
    args: -dm_plex_simplex 0 -dm_plex_box_faces 2,2

TEST*/
