static char help[] = "Tests that PCJACOBI replaces zero diagonal entries by one, and that it does so without moving a device diagonal to the host.\n\n";

#include <petscksp.h>

int main(int argc, char **args)
{
  Mat            A;
  Vec            x, y;
  PC             pc;
  PetscInt       N       = 10, rstart, rend;
  PetscBool      fixdiag = PETSC_TRUE;
  PetscLogDouble device_to_host_copy_cnt;

  PetscFunctionBeginUser;
  PetscCall(PetscInitialize(&argc, &args, NULL, help));
  PetscCall(PetscOptionsGetBool(NULL, NULL, "-fixdiag", &fixdiag, NULL));

  // A diagonal matrix whose every third diagonal entry is zero
  PetscCall(MatCreate(PETSC_COMM_WORLD, &A));
  PetscCall(MatSetSizes(A, PETSC_DECIDE, PETSC_DECIDE, N, N));
  PetscCall(MatSetFromOptions(A));
  PetscCall(MatSetUp(A));
  PetscCall(MatGetOwnershipRange(A, &rstart, &rend));
  for (PetscInt i = rstart; i < rend; ++i) PetscCall(MatSetValue(A, i, i, i % 3 ? (PetscScalar)(i + 1) : 0.0, INSERT_VALUES));
  PetscCall(MatAssemblyBegin(A, MAT_FINAL_ASSEMBLY));
  PetscCall(MatAssemblyEnd(A, MAT_FINAL_ASSEMBLY));

  PetscCall(PCCreate(PETSC_COMM_WORLD, &pc));
  PetscCall(PCSetType(pc, PCJACOBI));
  PetscCall(PCJacobiSetFixDiagonal(pc, fixdiag));
  PetscCall(PCSetOperators(pc, A, A));
  PetscCall(PCSetFromOptions(pc));
  PetscCall(MatCreateVecs(A, &x, &y));
  PetscCall(VecSet(x, 1.0));

  // With a device matrix, Jacobi setup and application shouldn't copy any data from device to host
  device_to_host_copy_cnt = petsc_gtoc_ct;
  PetscCall(PCSetUp(pc));
  PetscCall(PCApply(pc, x, y));
  PetscCheck(petsc_gtoc_ct == device_to_host_copy_cnt, PETSC_COMM_SELF, PETSC_ERR_PLIB, "Jacobi setup and application copied data from the device to the host");
  {
    const PetscScalar *a;

    PetscCall(VecGetArrayRead(y, &a));
    for (PetscInt i = rstart; i < rend; ++i) {
      const PetscScalar expected = i % 3 ? (PetscScalar)1.0 / (PetscScalar)(i + 1) : (fixdiag == PETSC_TRUE ? 1.0 : 0.0);

      PetscCheck(PetscAbsScalar(a[i - rstart] - expected) <= 100 * PETSC_MACHINE_EPSILON, PETSC_COMM_SELF, PETSC_ERR_PLIB, "Entry %" PetscInt_FMT " is %g, expected %g", i, (double)PetscRealPart(a[i - rstart]), (double)PetscRealPart(expected));
    }
    PetscCall(VecRestoreArrayRead(y, &a));
  }

  PetscCall(VecDestroy(&x));
  PetscCall(VecDestroy(&y));
  PetscCall(PCDestroy(&pc));
  PetscCall(MatDestroy(&A));
  PetscCall(PetscFinalize());
  return 0;
}

/*TEST

  testset:
    output_file: output/empty.out
    args: -fixdiag {{0 1}}

    test:
      nsize: {{1 2}}

    test:
      suffix: cuda
      requires: cuda
      nsize: {{1 2}}
      args: -mat_type aijcusparse

    test:
      suffix: hip
      requires: hip
      nsize: {{1 2}}
      args: -mat_type aijhipsparse

    test:
      suffix: kokkos
      requires: kokkos_kernels
      nsize: {{1 2}}
      args: -mat_type aijkokkos

TEST*/
