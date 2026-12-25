static char help[] = "Demonstrates use of VecCreateGhost().\n\n";

/*
   Description: Ghost padding is one way to handle local calculations that
      involve values from other processors. VecCreateGhost() provides
      a way to create vectors with extra room at the end of the vector
      array to contain the needed ghost values from other processors,
      vector computations are otherwise unaffected.
*/

/*
  Include "petscvec.h" so that we can use vectors.  Note that this file
  automatically includes:
     petscsys.h       - base PETSc routines   petscis.h     - index sets
*/
#include <petscvec.h>

int main(int argc, char **argv)
{
  PetscMPIInt            rank, size;
  PetscInt               nlocal = 6, nghost = 2, ifrom[2], rstart, rend;
  PetscBool              flg, flg2, flg3, flg4, flg5, setbefore = PETSC_FALSE;
  PetscScalar            value, *array, *tarray = 0;
  Vec                    lx, gx, gxs;
  IS                     ghost;
  ISLocalToGlobalMapping mapping;

  PetscFunctionBeginUser;
  PetscCall(PetscInitialize(&argc, &argv, NULL, help));
  PetscCallMPI(MPI_Comm_rank(PETSC_COMM_WORLD, &rank));
  PetscCallMPI(MPI_Comm_size(PETSC_COMM_WORLD, &size));
  PetscCheck(size == 2, PETSC_COMM_WORLD, PETSC_ERR_WRONG_MPI_SIZE, "Must run example with two processors");

  /*
     Construct a two dimensional graph connecting nlocal degrees of
     freedom per processor. From this we will generate the global
     indices of needed ghost values

     For simplicity we generate the entire graph on each processor:
     in real application the graph would stored in parallel, but this
     example is only to demonstrate the management of ghost padding
     with VecCreateGhost().

     In this example we consider the vector as representing
     degrees of freedom in a one dimensional grid with periodic
     boundary conditions.

        ----Processor  1---------  ----Processor 2 --------
         0    1   2   3   4    5    6    7   8   9   10   11
                               |----|
         |-------------------------------------------------|

  */

  if (rank == 0) {
    ifrom[0] = 11;
    ifrom[1] = 6;
  } else {
    ifrom[0] = 0;
    ifrom[1] = 5;
  }

  /*
     Create the vector with two slots for ghost points. Note that both
     the local vector (lx) and the global vector (gx) share the same
     array for storing vector values.
  */
  PetscCall(PetscOptionsHasName(NULL, NULL, "-allocate", &flg));
  PetscCall(PetscOptionsHasName(NULL, NULL, "-vecmpisetghost", &flg2));
  PetscCall(PetscOptionsHasName(NULL, NULL, "-minvalues", &flg3));
  if (flg == PETSC_TRUE) {
    PetscCall(PetscMalloc1(nlocal + nghost, &tarray));
    PetscCall(VecCreateGhostWithArray(PETSC_COMM_WORLD, nlocal, PETSC_DECIDE, nghost, ifrom, tarray, &gxs));
    PetscCall(VecSetFromOptions(gxs));
  } else if (flg2 == PETSC_TRUE) {
    PetscCall(VecCreate(PETSC_COMM_WORLD, &gxs));
    PetscCall(PetscOptionsGetBool(NULL, NULL, "-setbefore", &setbefore, NULL)); // Set a vector type before VecMPISetGhost()
    if (setbefore == PETSC_TRUE) PetscCall(VecSetFromOptions(gxs));
    else PetscCall(VecSetType(gxs, VECMPI));
    PetscCall(VecSetSizes(gxs, nlocal, PETSC_DECIDE));
    PetscCall(VecMPISetGhost(gxs, nghost, ifrom));
    if (setbefore == PETSC_FALSE) PetscCall(VecSetFromOptions(gxs));
  } else {
    PetscCall(VecCreateGhost(PETSC_COMM_WORLD, nlocal, PETSC_DECIDE, nghost, ifrom, &gxs));
    PetscCall(VecSetFromOptions(gxs));
    PetscCall(VecSet(gxs, 1.0));
    if (rank == 1) PetscCall(VecSetValueLocal(gxs, 0, 2.0, INSERT_VALUES));
    PetscCall(VecAssemblyBegin(gxs));
    PetscCall(VecAssemblyEnd(gxs));
    value = 0.0;
    if (rank == 1) {
      PetscCall(VecGetArray(gxs, &array));
      value = array[0];
      PetscCall(VecRestoreArray(gxs, &array));
    }
    PetscCallMPI(MPIU_Allreduce(MPI_IN_PLACE, &value, 1, MPIU_SCALAR, MPIU_SUM, PETSC_COMM_WORLD));
    PetscCheck(PetscIsCloseAtTolScalar(value, 2.0, PETSC_SMALL, PETSC_SMALL) == PETSC_TRUE, PETSC_COMM_WORLD, PETSC_ERR_PLIB, "%g != 2.0", (double)PetscAbsScalar(value));
  }

  /*
      Test VecDuplicate()
  */
  PetscCall(VecDuplicate(gxs, &gx));
  PetscCall(VecDestroy(&gxs));

  /*
     Access the local representation
  */
  PetscCall(VecGhostGetLocalForm(gx, &lx));

  /*
     Set the values from 0 to 12 into the "global" vector
  */
  PetscCall(VecGetOwnershipRange(gx, &rstart, &rend));
  for (PetscInt i = rstart; i < rend; i++) {
    value = (PetscScalar)i;
    PetscCall(VecSetValues(gx, 1, &i, &value, INSERT_VALUES));
  }
  PetscCall(VecAssemblyBegin(gx));
  PetscCall(VecAssemblyEnd(gx));

  PetscCall(VecGhostUpdateBegin(gx, INSERT_VALUES, SCATTER_FORWARD));
  PetscCall(VecGhostUpdateEnd(gx, INSERT_VALUES, SCATTER_FORWARD));

  /*
     Print out each vector, including the ghost padding region.
  */
  PetscCall(VecGetArray(lx, &array));
  for (PetscInt i = 0; i < nlocal + nghost; i++) PetscCall(PetscSynchronizedPrintf(PETSC_COMM_WORLD, "%" PetscInt_FMT " %g\n", i, (double)PetscRealPart(array[i])));
  PetscCall(VecRestoreArray(lx, &array));
  PetscCall(PetscSynchronizedFlush(PETSC_COMM_WORLD, PETSC_STDOUT));
  PetscCall(VecGhostRestoreLocalForm(gx, &lx));

  /* Another test that sets ghost values and then accumulates onto the owning processors using MIN_VALUES */
  if (flg3 == PETSC_TRUE) {
    if (rank == 0) PetscCall(PetscSynchronizedPrintf(PETSC_COMM_WORLD, "\nTesting VecGhostUpdate with MIN_VALUES\n"));
    PetscCall(VecGhostGetLocalForm(gx, &lx));
    PetscCall(VecGetArray(lx, &array));
    for (PetscInt i = 0; i < nghost; i++) array[nlocal + i] = rank ? (PetscScalar)4 : (PetscScalar)8;
    PetscCall(VecRestoreArray(lx, &array));
    PetscCall(VecGhostRestoreLocalForm(gx, &lx));

    PetscCall(VecGhostUpdateBegin(gx, MIN_VALUES, SCATTER_REVERSE));
    PetscCall(VecGhostUpdateEnd(gx, MIN_VALUES, SCATTER_REVERSE));

    PetscCall(VecGhostGetLocalForm(gx, &lx));
    PetscCall(VecGetArray(lx, &array));

    for (PetscInt i = 0; i < nlocal + nghost; i++) PetscCall(PetscSynchronizedPrintf(PETSC_COMM_WORLD, "%" PetscInt_FMT " %g\n", i, (double)PetscRealPart(array[i])));
    PetscCall(VecRestoreArray(lx, &array));
    PetscCall(PetscSynchronizedFlush(PETSC_COMM_WORLD, PETSC_STDOUT));
    PetscCall(VecGhostRestoreLocalForm(gx, &lx));
  }

  PetscCall(PetscOptionsHasName(NULL, NULL, "-vecghostgetghostis", &flg4));
  if (flg4 == PETSC_TRUE) {
    PetscCall(VecGhostGetGhostIS(gx, &ghost));
    PetscCall(ISView(ghost, PETSC_VIEWER_STDOUT_WORLD));
  }
  PetscCall(PetscOptionsHasName(NULL, NULL, "-getgtlmapping", &flg5));
  if (flg5 == PETSC_TRUE) {
    PetscCall(VecGetLocalToGlobalMapping(gx, &mapping));
    if (rank == 0) PetscCall(ISLocalToGlobalMappingView(mapping, NULL));
  }

  PetscCall(VecDestroy(&gx));

  if (flg == PETSC_TRUE) PetscCall(PetscFree(tarray));
  PetscCall(PetscFinalize());
  return 0;
}

/*TEST

  testset:
    requires: cuda kokkos_kernels
    args: -vec_type {{mpi cuda kokkos}}

    test:
      nsize: 2

    test:
      suffix: 2
      nsize: 2
      args: -allocate
      output_file: output/ex9_1.out

    test:
      suffix: 3
      nsize: 2
      args: -vecmpisetghost -setbefore {{true false}}
      output_file: output/ex9_1.out

    test:
      suffix: 4
      nsize: 2
      args: -minvalues
      output_file: output/ex9_2.out
      requires: !complex

    test:
      suffix: 5
      nsize: 2
      args: -vecghostgetghostis

    test:
      suffix: 6
      nsize: 2
      args: -getgtlmapping

TEST*/
