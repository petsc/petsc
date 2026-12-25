static char help[] = "Tests MatMatMult() and MatTransposeMatMult() of an MPIAIJ-family matrix with an MPIDENSE-family matrix, including the batched path, against a host reference\n\n";

// Contributed by: Steven Dargaville

#include <petscmat.h>
#include <petsc/private/petscimpl.h>

/* The product of the matrices whose types are set with -A_mat_type and -B_mat_type is compared against
   the product of host MATAIJ and MATDENSE copies holding the same values */
static PetscErrorCode CheckProduct(Mat C, Mat Ch, const char *label)
{
  Mat       Ct;
  PetscReal nrm, err;

  PetscFunctionBeginUser;
  /* a host matrix is duplicated, a device one is copied back to the host */
  PetscCall(MatConvert(C, MATDENSE, MAT_INITIAL_MATRIX, &Ct));
  PetscCall(MatNorm(Ch, NORM_INFINITY, &nrm));
  PetscCall(MatAXPY(Ct, -1.0, Ch, SAME_NONZERO_PATTERN));
  PetscCall(MatNorm(Ct, NORM_INFINITY, &err));
  PetscCheck(err <= 100.0 * PETSC_SMALL * PetscMax(nrm, 1.0), PETSC_COMM_WORLD, PETSC_ERR_PLIB, "%s: error %g relative to %g", label, (double)err, (double)nrm);
  PetscCall(MatDestroy(&Ct));
  PetscFunctionReturn(PETSC_SUCCESS);
}

// C = A * B, or C = A^T * B if transpose is true
static PetscErrorCode Product(Mat A, Mat B, MatReuse reuse, PetscBool transpose, Mat *C)
{
  PetscFunctionBeginUser;
  if (transpose == PETSC_TRUE) PetscCall(MatTransposeMatMult(A, B, reuse, PETSC_DETERMINE, C));
  else PetscCall(MatMatMult(A, B, reuse, PETSC_DETERMINE, C));
  PetscFunctionReturn(PETSC_SUCCESS);
}

// Ch comes from the same batching and reduction code as C, so also check it against matrix-vector products
static PetscErrorCode CheckTransposeReference(Mat Ah, Mat Bh, Mat Ch, const char *label)
{
  PetscBool flg;

  PetscFunctionBeginUser;
  PetscCall(MatTransposeMatMultEqual(Ah, Bh, Ch, 10, &flg));
  PetscCheck(flg == PETSC_TRUE, PETSC_COMM_WORLD, PETSC_ERR_PLIB, "%s: wrong host reference", label);
  PetscFunctionReturn(PETSC_SUCCESS);
}

// Reuse Ch = Ah^T * Bh with an output whose leading dimension changes, on one process only and then on all of them
static PetscErrorCode CheckChangedLDA(Mat Ah, Mat Bh, Mat Ch)
{
  Mat          C;
  PetscScalar *store;
  PetscInt     m, n, M, N;
  PetscMPIInt  rank;

  PetscFunctionBeginUser;
  PetscCallMPI(MPI_Comm_rank(PETSC_COMM_WORLD, &rank));
  PetscCall(MatGetLocalSize(Ch, &m, &n));
  PetscCall(MatGetSize(Ch, &M, &N));
  PetscCall(PetscMalloc1((m + 3) * N, &store));
  PetscCall(MatCreateDense(PETSC_COMM_WORLD, m, n, M, N, store, &C));
  PetscCall(MatDenseSetLDA(C, m + 1));
  PetscCall(MatProductCreateWithMat(Ah, Bh, NULL, C));
  PetscCall(MatProductSetType(C, MATPRODUCT_AtB));
  PetscCall(MatProductSetFromOptions(C));
  PetscCall(MatProductSymbolic(C));
  PetscCall(MatProductNumeric(C));
  PetscCall(CheckProduct(C, Ch, "lda m + 1"));
  if (rank == 0) PetscCall(MatDenseSetLDA(C, m + 3));
  PetscCall(MatProductNumeric(C));
  PetscCall(CheckProduct(C, Ch, "lda m + 3 on the first process"));
  PetscCall(MatDenseSetLDA(C, m + 2));
  PetscCall(MatProductNumeric(C));
  PetscCall(CheckProduct(C, Ch, "lda m + 2"));
  PetscCall(MatDenseSetLDA(C, m + 1));
  PetscCall(MatProductNumeric(C));
  PetscCall(CheckProduct(C, Ch, "lda m + 1 again"));
  PetscCall(MatDestroy(&C));
  PetscCall(PetscFree(store));
  PetscFunctionReturn(PETSC_SUCCESS);
}

int main(int argc, char **args)
{
  Mat           A, B, C, Ah, Bh, Ch;
  char          atype[256], btype[256];
  PetscScalar   vals[4];
  PetscInt      m = 20, n = 7, rstart, rend, ncols, cols[4];
  PetscBool     block_diagonal = PETSC_FALSE, change_lda = PETSC_FALSE, check_copies = PETSC_FALSE, tridiagonal = PETSC_FALSE, transpose = PETSC_FALSE;
  PetscLogEvent event;
  PetscMPIInt   size;

  PetscFunctionBeginUser;
  PetscCall(PetscInitialize(&argc, &args, NULL, help));
  PetscCall(PetscStrncpy(atype, MATAIJ, sizeof(atype)));
  PetscCall(PetscStrncpy(btype, MATDENSE, sizeof(btype)));
  PetscOptionsBegin(PETSC_COMM_WORLD, NULL, "MatMatMult() test options", "Mat");
  PetscCall(PetscOptionsInt("-m", "Number of rows and columns of A", NULL, m, &m, NULL));
  PetscCall(PetscOptionsInt("-n", "Number of columns of B", NULL, n, &n, NULL));
  PetscCall(PetscOptionsFList("-A_mat_type", "Type of A", "MatSetType", MatList, atype, atype, sizeof(atype), NULL));
  PetscCall(PetscOptionsFList("-B_mat_type", "Type of B", "MatSetType", MatList, btype, btype, sizeof(btype), NULL));
  PetscCall(PetscOptionsBool("-block_diagonal", "Only keep the columns of A owned by this process, so the off-diagonal blocks have no columns", NULL, block_diagonal, &block_diagonal, NULL));
  PetscCall(PetscOptionsBool("-tridiagonal", "Make A tridiagonal, so that only the first and last row of each off-diagonal block are nonempty and the block is stored in compressed-row format", NULL, tridiagonal, &tridiagonal, NULL));
  PetscCall(PetscOptionsBool("-transpose", "Compute A^T * B with MatTransposeMatMult() instead of A * B", NULL, transpose, &transpose, NULL));
  PetscCall(PetscOptionsBool("-change_lda", "Reuse A^T * B with an output whose leading dimension changes", NULL, change_lda, &change_lda, NULL));
  PetscCall(PetscOptionsBool("-check_copies", "Check that a product of device matrices does not copy between the host and the device", NULL, check_copies, &check_copies, NULL));
  PetscOptionsEnd();
  PetscCallMPI(MPI_Comm_size(PETSC_COMM_WORLD, &size));
  /* PetscSF stages device buffers through the host when GPU-aware MPI is disabled. */
  if (check_copies == PETSC_TRUE && size > 1 && use_gpu_aware_mpi == PETSC_FALSE) {
    PetscCall(PetscInfo(NULL, "Skipping copy checks because GPU-aware MPI is disabled; numerical checks remain enabled\n"));
    check_copies = PETSC_FALSE;
  }
  if (check_copies == PETSC_TRUE) PetscCall(PetscLogDefaultBegin());
  PetscCall(PetscLogEventRegister("ProductCheck", MAT_CLASSID, &event));

  /* host reference matrices, deliberately not calling MatSetFromOptions() so they keep their host types */
  PetscCall(MatCreate(PETSC_COMM_WORLD, &Ah));
  PetscCall(MatSetSizes(Ah, PETSC_DECIDE, PETSC_DECIDE, m, m));
  PetscCall(MatSetType(Ah, MATAIJ));
  PetscCall(MatSeqAIJSetPreallocation(Ah, 4, NULL));
  PetscCall(MatMPIAIJSetPreallocation(Ah, 4, NULL, 4, NULL));
  PetscCall(MatGetOwnershipRange(Ah, &rstart, &rend));
  for (PetscInt i = rstart; i < rend; i++) {
    if (tridiagonal == PETSC_TRUE) {
      ncols = 0;
      if (i > 0) {
        cols[ncols] = i - 1;
        vals[ncols] = -1.0;
        ncols++;
      }
      cols[ncols] = i;
      vals[ncols] = 2.0;
      ncols++;
      if (i < m - 1) {
        cols[ncols] = i + 1;
        vals[ncols] = -1.0;
        ncols++;
      }
    } else {
      ncols   = 4;
      cols[0] = i;
      cols[1] = (i + 1) % m;
      cols[2] = (i + m / 2) % m;
      cols[3] = (i * 7 + 3) % m;
      for (PetscInt k = 0; k < ncols; k++) vals[k] = 1.0 + 0.1 * (PetscReal)(i + cols[k]);
    }
    /* duplicate columns accumulate with ADD_VALUES */
    for (PetscInt k = 0; k < ncols; k++) {
      if (block_diagonal == PETSC_TRUE && (cols[k] < rstart || cols[k] >= rend)) continue;
      PetscCall(MatSetValue(Ah, i, cols[k], vals[k], ADD_VALUES));
    }
  }
  PetscCall(MatAssemblyBegin(Ah, MAT_FINAL_ASSEMBLY));
  PetscCall(MatAssemblyEnd(Ah, MAT_FINAL_ASSEMBLY));

  PetscCall(MatCreateDense(PETSC_COMM_WORLD, PETSC_DECIDE, PETSC_DECIDE, m, n, NULL, &Bh));
  PetscCall(MatGetOwnershipRange(Bh, &rstart, &rend));
  for (PetscInt i = rstart; i < rend; i++) {
    for (PetscInt j = 0; j < n; j++) PetscCall(MatSetValue(Bh, i, j, 0.5 + PetscSinReal((PetscReal)(i + 3 * j)), INSERT_VALUES));
  }
  PetscCall(MatAssemblyBegin(Bh, MAT_FINAL_ASSEMBLY));
  PetscCall(MatAssemblyEnd(Bh, MAT_FINAL_ASSEMBLY));

  /* the matrices under test hold the same values with the requested types */
  PetscCall(MatDuplicate(Ah, MAT_COPY_VALUES, &A));
  PetscCall(MatConvert(A, atype, MAT_INPLACE_MATRIX, &A));
  PetscCall(MatDuplicate(Bh, MAT_COPY_VALUES, &B));
  PetscCall(MatConvert(B, btype, MAT_INPLACE_MATRIX, &B));

  PetscCall(Product(A, B, MAT_INITIAL_MATRIX, transpose, &C));
  PetscCall(Product(Ah, Bh, MAT_INITIAL_MATRIX, transpose, &Ch));
  PetscCall(CheckProduct(C, Ch, "MAT_INITIAL_MATRIX"));
  if (transpose == PETSC_TRUE) PetscCall(CheckTransposeReference(Ah, Bh, Ch, "MAT_INITIAL_MATRIX"));

  /* change the values of both pairs identically and reuse the products */
  PetscCall(MatScale(A, 2.0));
  PetscCall(MatShift(A, 1.0));
  PetscCall(MatScale(B, -0.5));
  PetscCall(MatScale(Ah, 2.0));
  PetscCall(MatShift(Ah, 1.0));
  PetscCall(MatScale(Bh, -0.5));

  PetscCall(Product(A, B, MAT_REUSE_MATRIX, transpose, &C));
  PetscCall(Product(Ah, Bh, MAT_REUSE_MATRIX, transpose, &Ch));
  PetscCall(CheckProduct(C, Ch, "MAT_REUSE_MATRIX"));
  if (transpose == PETSC_TRUE) PetscCall(CheckTransposeReference(Ah, Bh, Ch, "MAT_REUSE_MATRIX"));
  if (change_lda == PETSC_TRUE) PetscCall(CheckChangedLDA(Ah, Bh, Ch));

  /* the reuse above brings the modified values to the device (MatShift() may run on the host), so any copy logged
     in a further reuse is made by the product itself */
  PetscCall(PetscLogEventBegin(event, 0, 0, 0, 0));
  PetscCall(Product(A, B, MAT_REUSE_MATRIX, transpose, &C));
  PetscCall(PetscLogEventEnd(event, 0, 0, 0, 0));
  if (size > 1) {
    Mat            Cloc;
    MatProductType type;

    PetscCall(MatProductClear(C));
    PetscCall(MatDenseGetLocalMatrix(C, &Cloc));
    PetscCall(MatProductGetType(Cloc, &type));
    PetscCheck(type == MATPRODUCT_UNSPECIFIED, PETSC_COMM_SELF, PETSC_ERR_PLIB, "MatProductClear() left a product on the local block of C");
  }
  PetscCall(CheckProduct(C, Ch, "MAT_REUSE_MATRIX again"));

#if PetscDefined(HAVE_DEVICE)
  /* a product of device matrices must run entirely on the device, in either direction and with any number of processes */
  if (check_copies == PETSC_TRUE) {
    PetscEventPerfInfo info;

    PetscCall(PetscLogEventGetPerfInfo(PETSC_DETERMINE, event, &info));
    PetscCheck(info.GpuToCpuCount == 0, PETSC_COMM_SELF, PETSC_ERR_PLIB, "%g unexpected GPU to CPU copies (%g bytes) in the product", info.GpuToCpuCount, info.GpuToCpuSize);
    PetscCheck(info.CpuToGpuCount == 0, PETSC_COMM_SELF, PETSC_ERR_PLIB, "%g unexpected CPU to GPU copies (%g bytes) in the product", info.CpuToGpuCount, info.CpuToGpuSize);
  }
#endif

  PetscCall(MatDestroy(&A));
  PetscCall(MatDestroy(&B));
  PetscCall(MatDestroy(&C));
  PetscCall(MatDestroy(&Ah));
  PetscCall(MatDestroy(&Bh));
  PetscCall(MatDestroy(&Ch));
  PetscCall(PetscFinalize());
  return 0;
}

/*TEST

  testset:
    output_file: output/empty.out

    test:
      suffix: host
      nsize: {{1 3}}
      args: -block_diagonal {{0 1}} -transpose {{0 1}}

    test:
      suffix: host_batch
      nsize: 3
      args: -matproduct_batch_size {{2 3 4}} -tridiagonal {{0 1}} -transpose {{0 1}}

    test:
      suffix: host_change_lda
      nsize: {{1 3}}
      args: -transpose -change_lda

    test:
      suffix: host_change_lda_batch
      nsize: 3
      args: -transpose -change_lda -matproduct_batch_size {{2 3}}

    # the local block of B is a host MATSEQDENSE here, so the scatter of the off-process rows
    # does not go through device memory and -use_gpu_aware_mpi would only duplicate the runs
    test:
      suffix: kokkos
      requires: kokkos_kernels
      nsize: {{1 3}}
      args: -A_mat_type aijkokkos -transpose {{0 1}}

    test:
      suffix: kokkos_batch
      requires: kokkos_kernels
      nsize: 3
      args: -A_mat_type aijkokkos -matproduct_batch_size {{0 3}} -tridiagonal {{0 1}} -transpose {{0 1}}

  # -check_copies in parallel requires GPU-aware MPI: without it PetscSF stages the device buffers of the
  # scatter through the host, and those copies are logged inside the product. The plain device tests run
  # with that staging, which is valid on every build, and the _copies_par tests cover the GPU-aware path

  testset:
    requires: cuda kokkos_kernels
    args: -A_mat_type aijkokkos -B_mat_type densecuda
    output_file: output/empty.out

    test:
      suffix: kokkos_cuda
      nsize: 3
      args: -matproduct_batch_size {{0 3}} -tridiagonal {{0 1}} -use_gpu_aware_mpi 0 -transpose {{0 1}}

    test:
      suffix: kokkos_cuda_copies
      nsize: 1
      requires: defined(PETSC_USE_LOG)
      args: -check_copies -transpose {{0 1}}

    test:
      suffix: kokkos_cuda_copies_par
      nsize: 3
      requires: defined(PETSC_HAVE_MPI_GPU_AWARE) defined(PETSC_USE_LOG)
      args: -check_copies -matproduct_batch_size {{0 3}} -transpose {{0 1}}

  testset:
    requires: cuda
    args: -A_mat_type aijcusparse
    output_file: output/empty.out

    test:
      suffix: cuda
      nsize: 3
      args: -B_mat_type {{dense densecuda}} -matproduct_batch_size {{0 3}} -tridiagonal {{0 1}} -use_gpu_aware_mpi 0 -transpose {{0 1}}

    test:
      suffix: cuda_copies
      nsize: 1
      requires: defined(PETSC_USE_LOG)
      args: -B_mat_type densecuda -check_copies -transpose {{0 1}}

    test:
      suffix: cuda_copies_par
      nsize: 3
      requires: defined(PETSC_HAVE_MPI_GPU_AWARE) defined(PETSC_USE_LOG)
      args: -B_mat_type densecuda -check_copies -matproduct_batch_size {{0 3}} -transpose {{0 1}}

  testset:
    requires: hip kokkos_kernels
    args: -A_mat_type aijkokkos -B_mat_type densehip
    output_file: output/empty.out

    test:
      suffix: kokkos_hip
      nsize: 3
      args: -matproduct_batch_size {{0 3}} -tridiagonal {{0 1}} -use_gpu_aware_mpi 0 -transpose {{0 1}}

    test:
      suffix: kokkos_hip_copies
      nsize: 1
      requires: defined(PETSC_USE_LOG)
      args: -check_copies -transpose {{0 1}}

    test:
      suffix: kokkos_hip_copies_par
      nsize: 3
      requires: defined(PETSC_HAVE_MPI_GPU_AWARE) defined(PETSC_USE_LOG)
      args: -check_copies -matproduct_batch_size {{0 3}} -transpose {{0 1}}

  testset:
    requires: hip
    args: -A_mat_type aijhipsparse
    output_file: output/empty.out

    test:
      suffix: hip
      nsize: 3
      args: -B_mat_type {{dense densehip}} -matproduct_batch_size {{0 3}} -tridiagonal {{0 1}} -use_gpu_aware_mpi 0 -transpose {{0 1}}

    test:
      suffix: hip_copies
      nsize: 1
      requires: defined(PETSC_USE_LOG)
      args: -B_mat_type densehip -check_copies -transpose {{0 1}}

    test:
      suffix: hip_copies_par
      nsize: 3
      requires: defined(PETSC_HAVE_MPI_GPU_AWARE) defined(PETSC_USE_LOG)
      args: -B_mat_type densehip -check_copies -matproduct_batch_size {{0 3}} -transpose {{0 1}}

TEST*/
