static char help[] = "Tests VecReplaceZeros() on standard, CUDA, HIP, Kokkos, and nested vectors with several partitions.\n\n";

#include <petscvec.h>

// Every third entry of a block is zero, so the expected results are known for any partition
static PetscErrorCode CreateBlock(PetscInt N, Vec *x)
{
  PetscInt     rstart, rend;
  PetscScalar *a;

  PetscFunctionBeginUser;
  PetscCall(VecCreate(PETSC_COMM_WORLD, x));
  PetscCall(VecSetSizes(*x, PETSC_DECIDE, N));
  PetscCall(VecSetFromOptions(*x));
  PetscCall(VecGetOwnershipRange(*x, &rstart, &rend));
  PetscCall(VecGetArrayWrite(*x, &a));
  for (PetscInt i = rstart; i < rend; ++i) a[i - rstart] = i % 3 ? (PetscScalar)(i + 1) : 0.0;
  PetscCall(VecRestoreArrayWrite(*x, &a));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode CheckBlock(Vec x, PetscScalar alpha)
{
  PetscInt           rstart, rend;
  const PetscScalar *b;

  PetscFunctionBeginUser;
  PetscCall(VecGetOwnershipRange(x, &rstart, &rend));
  PetscCall(VecGetArrayRead(x, &b));
  for (PetscInt i = rstart; i < rend; ++i) PetscCheck(b[i - rstart] == (i % 3 ? -(PetscScalar)(i + 1) : alpha), PETSC_COMM_SELF, PETSC_ERR_PLIB, "Entry %" PetscInt_FMT " is %g", i, (double)PetscRealPart(b[i - rstart]));
  PetscCall(VecRestoreArrayRead(x, &b));
  PetscFunctionReturn(PETSC_SUCCESS);
}

int main(int argc, char **argv)
{
  Vec            x, blocks[2];
  PetscInt       N = 100, nblocks;
  PetscCount     count, expected_replacements = 0;
  PetscScalar    alpha = 7.0;
  PetscReal      norm, expected_norm = 0.0;
  PetscBool      nest = PETSC_FALSE, perform_count = PETSC_TRUE;
  PetscLogDouble host_to_device_copy_cnt, device_to_host_copy_cnt;

  PetscFunctionBeginUser;
  PetscCall(PetscInitialize(&argc, &argv, NULL, help));
  PetscCall(PetscOptionsGetInt(NULL, NULL, "-n", &N, NULL));
  PetscCall(PetscOptionsGetBool(NULL, NULL, "-nest", &nest, NULL));
  PetscCall(PetscOptionsGetBool(NULL, NULL, "-perform_count", &perform_count, NULL));

  // A VECNEST gets two blocks of different sizes
  nblocks = nest == PETSC_TRUE ? 2 : 1;
  for (PetscInt k = 0; k < nblocks; ++k) {
    const PetscInt Nk = N + k;

    PetscCall(CreateBlock(Nk, &blocks[k]));
    for (PetscInt i = 0; i < Nk; ++i) {
      expected_replacements += !(i % 3);
      expected_norm += i % 3 ? (PetscReal)(i + 1) : PetscAbsScalar(alpha);
    }
  }
  if (nest == PETSC_TRUE) PetscCall(VecCreateNest(PETSC_COMM_WORLD, nblocks, NULL, blocks, &x));
  else {
    x = blocks[0];
    PetscCall(PetscObjectReference((PetscObject)x));
  }

  // Negating leaves the newest data of a device vector only on the device, so a host fallback would need a copy
  PetscCall(VecScale(x, -1.0));
  // Cache a norm, so that a stale norm after the replacement reveals a missing state increase
  PetscCall(VecNorm(x, NORM_1, &norm));
  host_to_device_copy_cnt = petsc_ctog_ct;
  device_to_host_copy_cnt = petsc_gtoc_ct;
  PetscCall(VecReplaceZeros(x, alpha, perform_count == PETSC_TRUE ? &count : NULL));
  PetscCheck(petsc_ctog_ct == host_to_device_copy_cnt && petsc_gtoc_ct == device_to_host_copy_cnt, PETSC_COMM_SELF, PETSC_ERR_PLIB, "VecReplaceZeros() copied data between the host and the device");
  PetscCheck(perform_count == PETSC_FALSE || count == expected_replacements, PETSC_COMM_WORLD, PETSC_ERR_PLIB, "Replaced %" PetscCount_FMT " entries, expected %" PetscCount_FMT, count, expected_replacements);
  for (PetscInt k = 0; k < nblocks; ++k) PetscCall(CheckBlock(blocks[k], alpha));
  PetscCall(VecNorm(x, NORM_1, &norm));
  PetscCheck(PetscAbsReal(norm - expected_norm) <= 100 * PETSC_MACHINE_EPSILON * expected_norm, PETSC_COMM_WORLD, PETSC_ERR_PLIB, "Norm is %g after the replacement, expected %g", (double)norm, (double)expected_norm);

  // A vector with no zero entries is left as it is
  PetscCall(VecReplaceZeros(x, alpha, &count));
  PetscCheck(count == 0, PETSC_COMM_WORLD, PETSC_ERR_PLIB, "Replaced %" PetscCount_FMT " entries of a vector with no zeros", count);
  for (PetscInt k = 0; k < nblocks; ++k) PetscCall(CheckBlock(blocks[k], alpha));

  for (PetscInt k = 0; k < nblocks; ++k) PetscCall(VecDestroy(&blocks[k]));
  PetscCall(VecDestroy(&x));
  PetscCall(PetscFinalize());
  return 0;
}

/*TEST

  testset:
    output_file: output/empty.out
    nsize: {{1 3}}
    # -n 2 leaves a process without entries when running with 3 ranks
    args: -nest {{0 1}} -n {{2 100}} -perform_count {{0 1}}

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
