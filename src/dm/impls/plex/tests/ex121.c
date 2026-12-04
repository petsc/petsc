static char help[] = "Tests that a CGNS round trip preserves the area of a mesh.\n\n";

#include <petscdmplex.h>

int main(int argc, char **argv)
{
  const char     filename[] = "cgnscoordinates.cgns";
  const PetscInt cells[]    = {0, 1, 2, 0, 2, 3};
  PetscInt       cStart, cEnd;
  PetscReal      width = 1., area = 0., coordinates[] = {0., 0., 1., 0., 1., 1., 0., 1.};
  PetscViewer    viewer;
  DM             dm;

  PetscFunctionBeginUser;
  PetscCall(PetscInitialize(&argc, &argv, NULL, help));
  PetscCall(PetscOptionsGetReal(NULL, NULL, "-width", &width, NULL));
  coordinates[2] = coordinates[4] = width;
  PetscCall(DMPlexCreateFromCellListPetsc(PETSC_COMM_WORLD, 2, 2, 4, 3, PETSC_TRUE, cells, 2, coordinates, &dm));
  PetscCall(PetscViewerCGNSOpen(PETSC_COMM_WORLD, filename, FILE_MODE_WRITE, &viewer));
  PetscCall(DMView(dm, viewer));
  PetscCall(PetscViewerDestroy(&viewer));
  PetscCall(DMDestroy(&dm));

  PetscCall(DMPlexCreateFromFile(PETSC_COMM_WORLD, filename, NULL, PETSC_TRUE, &dm));
  PetscCall(DMGetCoordinatesLocalSetUp(dm));
  PetscCall(DMPlexGetHeightStratum(dm, 0, &cStart, &cEnd));
  for (PetscInt c = cStart; c < cEnd; ++c) {
    PetscReal cellArea;

    PetscCall(DMPlexComputeCellGeometryFVM(dm, c, &cellArea, NULL, NULL));
    area += cellArea;
  }
  PetscCheck(PetscAbsReal(area - width) < 10 * PETSC_MACHINE_EPSILON, PETSC_COMM_WORLD, PETSC_ERR_PLIB, "Expected mesh area %g after CGNS round trip, got %g", (double)width, (double)area);
  PetscCall(DMDestroy(&dm));
  PetscCall(PetscFinalize());
  return 0;
}

/*TEST

  build:
    requires: cgns

  test:
    requires: defined(PETSC_HDF5_HAVE_PARALLEL)
    output_file: output/empty.out

  test:
    suffix: parallel_reader
    requires: double defined(PETSC_HDF5_HAVE_PARALLEL)
    args: -dm_plex_cgns_parallel -width 1.00000001
    output_file: output/empty.out

TEST*/
