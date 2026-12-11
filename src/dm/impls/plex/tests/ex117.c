static char help[] = "Compares the time of DMCreateMatrix() for a high-order multi-field problem with a simple cell-closure preallocation.\n\
The DM carries two Lagrange fields of degree k, each with one component per dimension. The reference preallocation inserts\n\
the closure indices of every cell into a MATPREALLOCATOR, which gives the same nonzero pattern.\n\n";

#include <petscdmplex.h>
#include <petscds.h>
#include <petsctime.h>

int main(int argc, char **argv)
{
  DM             dm;
  Mat            J, A, pre;
  PetscSection   section, globalSection;
  PetscScalar   *zeros;
  MatInfo        infoJ, infoA;
  PetscLogDouble t0, t1, timeDM, timeClosure;
  PetscReal      ratioMax = 5.0;
  PetscInt       dim, k = 2, m, n, M, N, bs, cStart, cEnd, maxSize = 0;
  PetscBool      simplex, verbose = PETSC_FALSE;

  PetscFunctionBeginUser;
  PetscCall(PetscInitialize(&argc, &argv, NULL, help));
  PetscOptionsBegin(PETSC_COMM_WORLD, "", "Preallocation options", "DMPLEX");
  PetscCall(PetscOptionsInt("-k", "Polynomial degree of the Lagrange elements", "ex117.c", k, &k, NULL));
  PetscCall(PetscOptionsReal("-ratio_max", "Largest acceptable ratio of DMCreateMatrix() to closure preallocation time", "ex117.c", ratioMax, &ratioMax, NULL));
  PetscCall(PetscOptionsBool("-verbose", "Print the preallocation times", "ex117.c", verbose, &verbose, NULL));
  PetscOptionsEnd();
  PetscCall(DMCreate(PETSC_COMM_WORLD, &dm));
  PetscCall(DMSetType(dm, DMPLEX));
  PetscCall(DMSetFromOptions(dm));
  PetscCall(DMGetDimension(dm, &dim));
  PetscCall(DMPlexIsSimplex(dm, &simplex));
  for (PetscInt f = 0; f < 2; ++f) {
    PetscFE fe;

    PetscCall(PetscFECreateLagrange(PETSC_COMM_WORLD, dim, dim, simplex, k, PETSC_DETERMINE, &fe));
    PetscCall(DMSetField(dm, f, NULL, (PetscObject)fe));
    PetscCall(PetscFEDestroy(&fe));
  }
  PetscCall(DMCreateDS(dm));
  PetscCall(DMGetLocalSection(dm, &section));
  PetscCall(DMGetGlobalSection(dm, &globalSection));

  PetscCall(PetscBarrier((PetscObject)dm));
  PetscCall(PetscTime(&t0));
  PetscCall(DMCreateMatrix(dm, &J));
  PetscCall(PetscTime(&t1));
  timeDM = t1 - t0;

  // Reference: insert the closure indices of each cell into a MATPREALLOCATOR
  PetscCall(MatGetLocalSize(J, &m, &n));
  PetscCall(MatGetSize(J, &M, &N));
  PetscCall(MatGetBlockSize(J, &bs));
  PetscCall(DMPlexGetHeightStratum(dm, 0, &cStart, &cEnd));
  for (PetscInt c = cStart; c < cEnd; ++c) {
    PetscInt *idx;
    PetscInt  cdof;

    PetscCall(DMPlexGetClosureIndices(dm, section, globalSection, c, PETSC_TRUE, &cdof, &idx, NULL, NULL));
    maxSize = PetscMax(maxSize, cdof);
    PetscCall(DMPlexRestoreClosureIndices(dm, section, globalSection, c, PETSC_TRUE, &cdof, &idx, NULL, NULL));
  }
  PetscCall(PetscCalloc1(maxSize * maxSize, &zeros));
  PetscCall(PetscBarrier((PetscObject)dm));
  PetscCall(PetscTime(&t0));
  PetscCall(MatCreate(PETSC_COMM_WORLD, &pre));
  PetscCall(MatSetType(pre, MATPREALLOCATOR));
  PetscCall(MatSetSizes(pre, m, n, M, N));
  PetscCall(MatSetBlockSize(pre, bs));
  PetscCall(MatSetUp(pre));
  for (PetscInt c = cStart; c < cEnd; ++c) {
    PetscInt *idx;
    PetscInt  cdof;

    PetscCall(DMPlexGetClosureIndices(dm, section, globalSection, c, PETSC_TRUE, &cdof, &idx, NULL, NULL));
    PetscCall(MatSetValues(pre, cdof, idx, cdof, idx, zeros, INSERT_VALUES));
    PetscCall(DMPlexRestoreClosureIndices(dm, section, globalSection, c, PETSC_TRUE, &cdof, &idx, NULL, NULL));
  }
  PetscCall(MatAssemblyBegin(pre, MAT_FINAL_ASSEMBLY));
  PetscCall(MatAssemblyEnd(pre, MAT_FINAL_ASSEMBLY));
  PetscCall(MatCreate(PETSC_COMM_WORLD, &A));
  PetscCall(MatSetType(A, MATAIJ));
  PetscCall(MatSetSizes(A, m, n, M, N));
  PetscCall(MatSetBlockSize(A, bs));
  PetscCall(MatPreallocatorPreallocate(pre, PETSC_TRUE, A));
  PetscCall(PetscTime(&t1));
  timeClosure = t1 - t0;
  PetscCallMPI(MPIU_Allreduce(MPI_IN_PLACE, &timeDM, 1, MPIU_PETSCLOGDOUBLE, MPI_MAX, PETSC_COMM_WORLD));
  PetscCallMPI(MPIU_Allreduce(MPI_IN_PLACE, &timeClosure, 1, MPIU_PETSCLOGDOUBLE, MPI_MAX, PETSC_COMM_WORLD));

  PetscCall(MatGetInfo(J, MAT_GLOBAL_SUM, &infoJ));
  PetscCall(MatGetInfo(A, MAT_GLOBAL_SUM, &infoA));
  PetscCall(PetscPrintf(PETSC_COMM_WORLD, "%" PetscInt_FMT " rows, %.0f nonzeros\n", M, (double)infoJ.nz_allocated));
  if (infoJ.nz_allocated == infoA.nz_allocated) PetscCall(PetscPrintf(PETSC_COMM_WORLD, "DMCreateMatrix() and closure preallocation give the same number of nonzeros\n"));
  else PetscCall(PetscPrintf(PETSC_COMM_WORLD, "Nonzeros differ: DMCreateMatrix() %.0f, closure preallocation %.0f\n", (double)infoJ.nz_allocated, (double)infoA.nz_allocated));
  // Wall-clock times vary from run to run, so print the timing comparison only on request
  if (verbose == PETSC_TRUE) {
    PetscCall(PetscPrintf(PETSC_COMM_WORLD, "DMCreateMatrix() %g s, closure preallocation %g s, ratio %g\n", timeDM, timeClosure, timeDM / timeClosure));
    if (timeDM <= ratioMax * timeClosure) PetscCall(PetscPrintf(PETSC_COMM_WORLD, "DMCreateMatrix() is at most %g times slower than closure preallocation\n", (double)ratioMax));
    else PetscCall(PetscPrintf(PETSC_COMM_WORLD, "DMCreateMatrix() is more than %g times slower than closure preallocation\n", (double)ratioMax));
  }

  PetscCall(PetscFree(zeros));
  PetscCall(MatDestroy(&pre));
  PetscCall(MatDestroy(&A));
  PetscCall(MatDestroy(&J));
  PetscCall(DMDestroy(&dm));
  PetscCall(PetscFinalize());
  return 0;
}

/*TEST

  test:
    suffix: q2
    args: -dm_plex_dim 3 -dm_plex_simplex 0 -dm_plex_box_faces 4,4,4 -k 2

TEST*/
