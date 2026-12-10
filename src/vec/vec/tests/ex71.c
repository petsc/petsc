static char help[] = "Tests that VecSetNoisy_Private() gives the same entries for every vector type and partition.\n\n";

#include <petsc/private/vecimpl.h>

int main(int argc, char **argv)
{
  Vec                x;
  PetscInt           n = 100, rstart, rend;
  const PetscScalar *a;

  PetscFunctionBeginUser;
  PetscCall(PetscInitialize(&argc, &argv, NULL, help));
  PetscCall(PetscOptionsGetInt(NULL, NULL, "-n", &n, NULL));
  PetscCall(VecCreate(PETSC_COMM_WORLD, &x));
  PetscCall(VecSetSizes(x, PETSC_DECIDE, n));
  PetscCall(VecSetFromOptions(x));
  PetscCall(VecSetNoisy_Private(x));

  // The entries are a function of the global index alone, so device and host fills should agree exactly
  PetscCall(VecGetOwnershipRange(x, &rstart, &rend));
  PetscCall(VecGetArrayRead(x, &a));
  for (PetscInt i = rstart; i < rend; ++i)
    PetscCheck(a[i - rstart] == VecNoisyHash_Private(i), PETSC_COMM_SELF, PETSC_ERR_PLIB, "Entry %" PetscInt_FMT " is %g, expected %g", i, (double)PetscRealPart(a[i - rstart]), (double)PetscRealPart(VecNoisyHash_Private(i)));
  PetscCall(VecRestoreArrayRead(x, &a));

  PetscCall(VecDestroy(&x));
  PetscCall(PetscFinalize());
  return 0;
}

/*TEST

  testset:
    output_file: output/empty.out
    nsize: {{1 3}}

    test:
      suffix: host
      args: -vec_type standard

    test:
      suffix: cuda
      requires: cuda
      args: -vec_type cuda

    test:
      suffix: hip
      requires: hip
      args: -vec_type hip

    test:
      suffix: kokkos
      requires: kokkos_kernels
      args: -vec_type kokkos

TEST*/
