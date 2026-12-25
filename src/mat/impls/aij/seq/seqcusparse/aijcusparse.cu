/*
  Defines the basic matrix operations for the AIJ (compressed row)
  matrix storage format using the CUSPARSE library,
*/
#define PETSC_SKIP_IMMINTRIN_H_CUDAWORKAROUND 1

#include <../src/mat/impls/aij/seq/aij.h> /*I "petscmat.h" I*/
#include <petscpkg_version.h>
#include <../src/mat/impls/sbaij/seq/sbaij.h>
#include <../src/vec/vec/impls/dvecimpl.h>
#include <petsc/private/vecimpl.h>
#undef VecType
#include <../src/mat/impls/aij/seq/seqcusparse/cusparsematimpl.h>
#include <../src/mat/impls/aij/seq/cupm/aijcupm.hpp>
#include <thrust/adjacent_difference.h>
#include <thrust/iterator/constant_iterator.h>
#include <thrust/remove.h>
#include <thrust/sort.h>
#include <thrust/tuple.h>
#include <thrust/unique.h>
#include <thrust/gather.h>
#include <thrust/binary_search.h> // for thrust::lower_bound
#include <thrust/version.h>
#if THRUST_VERSION >= 200800
  #include <cuda/std/functional>
#endif
#if CCCL_VERSION >= 3004000
  #include <cuda/iterator>
#endif

const char *const MatCUSPARSEStorageFormats[] = {"CSR", "ELL", "HYB", "MatCUSPARSEStorageFormat", "MAT_CUSPARSE_", 0};
/*
  The following are copied from cusparse.h in CUDA-11.0. In MatCUSPARSESpMVAlgorithms[] etc, we copy them in
  0-based integer value order, since we want to use PetscOptionsEnum() to parse user command line options for them.
*/
const char *const MatCUSPARSESpMVAlgorithms[]    = {"MV_ALG_DEFAULT", "COOMV_ALG", "CSRMV_ALG1", "CSRMV_ALG2", "cusparseSpMVAlg_t", "CUSPARSE_", 0};
const char *const MatCUSPARSESpMMAlgorithms[]    = {"ALG_DEFAULT", "COO_ALG1", "COO_ALG2", "COO_ALG3", "CSR_ALG1", "COO_ALG4", "CSR_ALG2", "cusparseSpMMAlg_t", "CUSPARSE_SPMM_", 0};
const char *const MatCUSPARSECsr2CscAlgorithms[] = {"INVALID" /*cusparse does not have enum 0! We created one*/, "ALG1", "ALG2", "cusparseCsr2CscAlg_t", "CUSPARSE_CSR2CSC_", 0};

static PetscErrorCode MatICCFactorSymbolic_SeqAIJCUSPARSE(Mat, Mat, IS, const MatFactorInfo *);
static PetscErrorCode MatCholeskyFactorSymbolic_SeqAIJCUSPARSE(Mat, Mat, IS, const MatFactorInfo *);
static PetscErrorCode MatCholeskyFactorNumeric_SeqAIJCUSPARSE(Mat, Mat, const MatFactorInfo *);
static PetscErrorCode MatILUFactorSymbolic_SeqAIJCUSPARSE(Mat, Mat, IS, IS, const MatFactorInfo *);
static PetscErrorCode MatSetFromOptions_SeqAIJCUSPARSE(Mat, PetscOptionItems PetscOptionsObject);
static PetscErrorCode MatAXPY_SeqAIJCUSPARSE(Mat, PetscScalar, Mat, MatStructure);
static PetscErrorCode MatScale_SeqAIJCUSPARSE(Mat, PetscScalar);
static PetscErrorCode MatDiagonalScale_SeqAIJCUSPARSE(Mat, Vec, Vec);
static PetscErrorCode MatMult_SeqAIJCUSPARSE(Mat, Vec, Vec);
static PetscErrorCode MatMultAdd_SeqAIJCUSPARSE(Mat, Vec, Vec, Vec);
static PetscErrorCode MatMultTranspose_SeqAIJCUSPARSE(Mat, Vec, Vec);
static PetscErrorCode MatMultTransposeAdd_SeqAIJCUSPARSE(Mat, Vec, Vec, Vec);
static PetscErrorCode MatMultHermitianTranspose_SeqAIJCUSPARSE(Mat, Vec, Vec);
static PetscErrorCode MatMultHermitianTransposeAdd_SeqAIJCUSPARSE(Mat, Vec, Vec, Vec);
static PetscErrorCode MatMultAddKernel_SeqAIJCUSPARSE(Mat, Vec, Vec, Vec, PetscBool, PetscBool);

static PetscErrorCode CsrMatrix_Destroy(CsrMatrix **);
static PetscErrorCode MatSeqAIJCUSPARSEMultStruct_Destroy(Mat_SeqAIJCUSPARSEMultStruct **, MatCUSPARSEStorageFormat);
static PetscErrorCode MatSeqAIJCUSPARSETriFactors_Destroy(Mat_SeqAIJCUSPARSETriFactors **);
static PetscErrorCode MatSeqAIJCUSPARSE_Destroy(Mat);

static PetscErrorCode MatSeqAIJCUSPARSECopyFromGPU(Mat);
static PetscErrorCode MatSeqAIJCUSPARSEInvalidateTranspose(Mat, PetscBool);

static PetscErrorCode       MatSeqAIJCopySubArray_SeqAIJCUSPARSE(Mat, PetscInt, const PetscInt[], PetscScalar[]);
static PetscErrorCode       MatSetPreallocationCOO_SeqAIJCUSPARSE(Mat, PetscCount, PetscInt[], PetscInt[]);
static PetscErrorCode       MatSetValuesCOO_SeqAIJCUSPARSE(Mat, const PetscScalar[], InsertMode);
PETSC_INTERN PetscErrorCode MatConvert_SeqAIJ_SeqAIJCUSPARSE(Mat, MatType, MatReuse, Mat *);

// cusparseCreateCsr() separates types for row offsets and column indices in prototype, but requires them to have the same type at runtime!
const cusparseIndexType_t csrRowOffsetsType = PetscDefined(USE_64BIT_INDICES) ? CUSPARSE_INDEX_64I : CUSPARSE_INDEX_32I;
const cusparseIndexType_t csrColIndType     = PetscDefined(USE_64BIT_INDICES) ? CUSPARSE_INDEX_64I : CUSPARSE_INDEX_32I;

/* Policy struct for MatSeqAIJCUSPARSE_CUPM shared template (CUDA specialisation) */
struct MatSeqAIJCUSPARSE_Policy {
  typedef Mat_SeqAIJCUSPARSE           mat_struct_type;
  typedef Mat_SeqAIJCUSPARSEMultStruct mult_struct_type;

  static int storage_format_csr() { return (int)MAT_CUSPARSE_CSR; }
  static int storage_format_ell() { return (int)MAT_CUSPARSE_ELL; }
  static int storage_format_hyb() { return (int)MAT_CUSPARSE_HYB; }

  static PetscErrorCode CopyToGPU(Mat A) { return MatSeqAIJCUSPARSECopyToGPU(A); }
  static PetscErrorCode CopyFromGPU(Mat A) { return MatSeqAIJCUSPARSECopyFromGPU(A); }
  static PetscErrorCode InvalidateTranspose(Mat A, PetscBool d) { return MatSeqAIJCUSPARSEInvalidateTranspose(A, d); }
  static PetscErrorCode ConvertFromSeqAIJ(Mat B, MatType t, MatReuse r, Mat *C) { return MatConvert_SeqAIJ_SeqAIJCUSPARSE(B, t, r, C); }
  static const char    *mat_type_name;

  static PetscErrorCode Destroy(Mat A) { return MatSeqAIJCUSPARSE_Destroy(A); }
  static PetscErrorCode TriFactorsDestroy(void **spptr) { return MatSeqAIJCUSPARSETriFactors_Destroy((Mat_SeqAIJCUSPARSETriFactors **)spptr); }
  static const char    *set_format_c;
  static const char    *set_use_cpu_solve_c;
  static const char    *product_seqdense_device_c;
  static const char    *product_seqdense_c;
  static const char    *product_self_c;
  static const char    *seq_convert_hypre_c;

  static PetscErrorCode VecGetArrayRead(Vec v, const PetscScalar **a) { return VecCUDAGetArrayRead(v, a); }
  static PetscErrorCode VecRestoreArrayRead(Vec v, const PetscScalar **a) { return VecCUDARestoreArrayRead(v, a); }
  static PetscErrorCode VecGetArrayWrite(Vec v, PetscScalar **a) { return VecCUDAGetArrayWrite(v, a); }
  static PetscErrorCode VecRestoreArrayWrite(Vec v, PetscScalar **a) { return VecCUDARestoreArrayWrite(v, a); }
};
const char *MatSeqAIJCUSPARSE_Policy::mat_type_name             = MATSEQAIJCUSPARSE;
const char *MatSeqAIJCUSPARSE_Policy::set_format_c              = "MatCUSPARSESetFormat_C";
const char *MatSeqAIJCUSPARSE_Policy::set_use_cpu_solve_c       = "MatCUSPARSESetUseCPUSolve_C";
const char *MatSeqAIJCUSPARSE_Policy::product_seqdense_device_c = "MatProductSetFromOptions_seqaijcusparse_seqdensecuda_C";
const char *MatSeqAIJCUSPARSE_Policy::product_seqdense_c        = "MatProductSetFromOptions_seqaijcusparse_seqdense_C";
const char *MatSeqAIJCUSPARSE_Policy::product_self_c            = "MatProductSetFromOptions_seqaijcusparse_seqaijcusparse_C";
const char *MatSeqAIJCUSPARSE_Policy::seq_convert_hypre_c       = "MatConvert_seqaijcusparse_hypre_C";

using MatSeqAIJCUSPARSE_CUPM_t = Petsc::mat::aij::cupm::impl::MatSeqAIJCUSPARSE_CUPM<Petsc::device::cupm::DeviceType::CUDA, MatSeqAIJCUSPARSE_Policy>;

using SparsePointerModeGuard = Petsc::device::cupm::impl::CUPMSparsePointerModeGuard<Petsc::device::cupm::DeviceType::CUDA>;

using Csr2coo        = Petsc::mat::aij::cupm::impl::Csr2coo;
using PetscIntToCInt = Petsc::mat::aij::cupm::impl::PetscIntToCInt;

PETSC_INTERN PetscErrorCode MatCUSPARSESetFormat_SeqAIJCUSPARSE(Mat A, MatCUSPARSEFormatOperation op, MatCUSPARSEStorageFormat format)
{
  Mat_SeqAIJCUSPARSE *cusparsestruct = (Mat_SeqAIJCUSPARSE *)A->spptr;

  PetscFunctionBegin;
  switch (op) {
  case MAT_CUSPARSE_MULT:
    cusparsestruct->format = format;
    break;
  case MAT_CUSPARSE_ALL:
    cusparsestruct->format = format;
    break;
  default:
    SETERRQ(PETSC_COMM_SELF, PETSC_ERR_SUP, "unsupported operation %d for MatCUSPARSEFormatOperation. MAT_CUSPARSE_MULT and MAT_CUSPARSE_ALL are currently supported.", op);
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  MatCUSPARSESetFormat - Sets the storage format of `MATSEQCUSPARSE` matrices for a particular
  operation. Only the `MatMult()` operation can use different GPU storage formats

  Not Collective

  Input Parameters:
+ A      - Matrix of type `MATSEQAIJCUSPARSE`
. op     - `MatCUSPARSEFormatOperation`. `MATSEQAIJCUSPARSE` matrices support `MAT_CUSPARSE_MULT` and `MAT_CUSPARSE_ALL`.
           `MATMPIAIJCUSPARSE` matrices support `MAT_CUSPARSE_MULT_DIAG`,`MAT_CUSPARSE_MULT_OFFDIAG`, and `MAT_CUSPARSE_ALL`.
- format - `MatCUSPARSEStorageFormat` (one of `MAT_CUSPARSE_CSR`, `MAT_CUSPARSE_ELL`, `MAT_CUSPARSE_HYB`.)

  Level: intermediate

.seealso: [](ch_matrices), `Mat`, `MATSEQAIJCUSPARSE`, `MatCUSPARSEStorageFormat`, `MatCUSPARSEFormatOperation`
@*/
PetscErrorCode MatCUSPARSESetFormat(Mat A, MatCUSPARSEFormatOperation op, MatCUSPARSEStorageFormat format)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(A, MAT_CLASSID, 1);
  PetscTryMethod(A, "MatCUSPARSESetFormat_C", (Mat, MatCUSPARSEFormatOperation, MatCUSPARSEStorageFormat), (A, op, format));
  PetscFunctionReturn(PETSC_SUCCESS);
}

PETSC_INTERN PetscErrorCode MatCUSPARSESetUseCPUSolve_SeqAIJCUSPARSE(Mat A, PetscBool use_cpu)
{
  Mat_SeqAIJCUSPARSE *cusparsestruct = (Mat_SeqAIJCUSPARSE *)A->spptr;

  PetscFunctionBegin;
  cusparsestruct->use_cpu_solve = use_cpu;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  MatCUSPARSESetUseCPUSolve - Sets to use CPU `MatSolve()`.

  Input Parameters:
+ A       - Matrix of type `MATSEQAIJCUSPARSE`
- use_cpu - set flag for using the built-in CPU `MatSolve()`

  Level: intermediate

  Note:
  The NVIDIA cuSPARSE LU solver currently computes the factors with the built-in CPU method
  and moves the factors to the GPU for the solve. We have observed better performance keeping the data on the CPU and performing the solve there.
  This method to specify if the solve is done on the CPU or GPU (GPU is the default).

.seealso: [](ch_matrices), `Mat`, `MatSolve()`, `MATSEQAIJCUSPARSE`, `MatCUSPARSEStorageFormat`, `MatCUSPARSEFormatOperation`
@*/
PetscErrorCode MatCUSPARSESetUseCPUSolve(Mat A, PetscBool use_cpu)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(A, MAT_CLASSID, 1);
  PetscTryMethod(A, "MatCUSPARSESetUseCPUSolve_C", (Mat, PetscBool), (A, use_cpu));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatSetOption_SeqAIJCUSPARSE(Mat A, MatOption op, PetscBool flg)
{
  PetscFunctionBegin;
  switch (op) {
  case MAT_FORM_EXPLICIT_TRANSPOSE:
    /* need to destroy the transpose matrix if present to prevent from logic errors if flg is set to true later */
    if (A->form_explicit_transpose == PETSC_TRUE && flg == PETSC_FALSE) PetscCall(MatSeqAIJCUSPARSEInvalidateTranspose(A, PETSC_TRUE));
    A->form_explicit_transpose = flg;
    break;
  default:
    PetscCall(MatSetOption_SeqAIJ(A, op, flg));
    break;
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatSetFromOptions_SeqAIJCUSPARSE(Mat A, PetscOptionItems PetscOptionsObject)
{
  MatCUSPARSEStorageFormat format;
  PetscBool                flg;
  Mat_SeqAIJCUSPARSE      *cusparsestruct = (Mat_SeqAIJCUSPARSE *)A->spptr;

  PetscFunctionBegin;
  PetscOptionsHeadBegin(PetscOptionsObject, "SeqAIJCUSPARSE options");
  if (A->factortype == MAT_FACTOR_NONE) {
    PetscCall(PetscOptionsEnum("-mat_cusparse_mult_storage_format", "sets storage format of (seq)aijcusparse gpu matrices for SpMV", "MatCUSPARSESetFormat", MatCUSPARSEStorageFormats, (PetscEnum)cusparsestruct->format, (PetscEnum *)&format, &flg));
    if (flg == PETSC_TRUE) PetscCall(MatCUSPARSESetFormat(A, MAT_CUSPARSE_MULT, format));

    PetscCall(PetscOptionsEnum("-mat_cusparse_storage_format", "sets storage format of (seq)aijcusparse gpu matrices for SpMV and TriSolve", "MatCUSPARSESetFormat", MatCUSPARSEStorageFormats, (PetscEnum)cusparsestruct->format, (PetscEnum *)&format, &flg));
    if (flg == PETSC_TRUE) PetscCall(MatCUSPARSESetFormat(A, MAT_CUSPARSE_ALL, format));
    PetscCall(PetscOptionsBool("-mat_cusparse_use_cpu_solve", "Use CPU (I)LU solve", "MatCUSPARSESetUseCPUSolve", cusparsestruct->use_cpu_solve, &cusparsestruct->use_cpu_solve, &flg));
    if (flg == PETSC_TRUE) PetscCall(MatCUSPARSESetUseCPUSolve(A, cusparsestruct->use_cpu_solve));
    PetscCall(PetscOptionsEnum("-mat_cusparse_spmv_alg", "sets cuSPARSE algorithm used in sparse-mat dense-vector multiplication (SpMV)", "cusparseSpMVAlg_t", MatCUSPARSESpMVAlgorithms, (PetscEnum)cusparsestruct->spmvAlg, (PetscEnum *)&cusparsestruct->spmvAlg, &flg));
    /* If user did use this option, check its consistency with cuSPARSE, since PetscOptionsEnum() sets enum values based on their position in MatCUSPARSESpMVAlgorithms[] */
    PetscCheck(flg == PETSC_FALSE || CUSPARSE_SPMV_CSR_ALG1 == 2, PETSC_COMM_SELF, PETSC_ERR_SUP, "cuSPARSE enum cusparseSpMVAlg_t has been changed but PETSc has not been updated accordingly");
    PetscCall(PetscOptionsEnum("-mat_cusparse_spmm_alg", "sets cuSPARSE algorithm used in sparse-mat dense-mat multiplication (SpMM)", "cusparseSpMMAlg_t", MatCUSPARSESpMMAlgorithms, (PetscEnum)cusparsestruct->spmmAlg, (PetscEnum *)&cusparsestruct->spmmAlg, &flg));
    PetscCheck(flg == PETSC_FALSE || CUSPARSE_SPMM_CSR_ALG1 == 4, PETSC_COMM_SELF, PETSC_ERR_SUP, "cuSPARSE enum cusparseSpMMAlg_t has been changed but PETSc has not been updated accordingly");
    PetscCall(
      PetscOptionsEnum("-mat_cusparse_csr2csc_alg", "sets cuSPARSE algorithm used in converting CSR matrices to CSC matrices", "cusparseCsr2CscAlg_t", MatCUSPARSECsr2CscAlgorithms, (PetscEnum)cusparsestruct->csr2cscAlg, (PetscEnum *)&cusparsestruct->csr2cscAlg, &flg));
    PetscCheck(flg == PETSC_FALSE || CUSPARSE_CSR2CSC_ALG1 == 1, PETSC_COMM_SELF, PETSC_ERR_SUP, "cuSPARSE enum cusparseCsr2CscAlg_t has been changed but PETSc has not been updated accordingly");
  }
  PetscOptionsHeadEnd();
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatSeqAIJCUSPARSEBuildFactoredMatrix_LU(Mat A)
{
  Mat_SeqAIJ                   *a  = static_cast<Mat_SeqAIJ *>(A->data);
  PetscInt                      m  = A->rmap->n;
  Mat_SeqAIJCUSPARSETriFactors *fs = static_cast<Mat_SeqAIJCUSPARSETriFactors *>(A->spptr);
  const PetscInt               *Ai = a->i, *Aj = a->j, *adiag;
  const MatScalar              *Aa = a->a;
  PetscInt                     *Mi, *Mj, Mnz;
  PetscScalar                  *Ma;
  PetscDeviceContext            dctx;
  cudaStream_t                  stream;
  cusparseHandle_t              handle;

  PetscFunctionBegin;
  PetscCall(MatSeqAIJCUSPARSE_CUPM_t::GetSparseHandles_(&dctx, &handle, &stream));
  {
    const SparsePointerModeGuard pointer_mode{handle, CUSPARSE_POINTER_MODE_HOST};

    PetscCall(MatGetDiagonalMarkers_SeqAIJ(A, &adiag, NULL));
    if (A->offloadmask == PETSC_OFFLOAD_CPU) { // A's latest factors are on CPU
      if (fs->csrRowPtr == nullptr) {          // Is this the first time we are doing setup? Use csrRowPtr since it is not null even when m=0
        // Re-arrange the (skewed) factored matrix and put the result into M, a regular csr matrix on host
        Mnz = (Ai[m] - Ai[0]) + (adiag[0] - adiag[m]); // Lnz (without the unit diagonal) + Unz (with the non-unit diagonal)
        PetscCall(PetscMalloc1(m + 1, &Mi));
        PetscCall(PetscMalloc1(Mnz, &Mj)); // Mj is temp
        PetscCall(PetscMalloc1(Mnz, &Ma));
        Mi[0] = 0;
        for (PetscInt i = 0; i < m; i++) {
          PetscInt llen = Ai[i + 1] - Ai[i];
          PetscInt ulen = adiag[i] - adiag[i + 1];
          PetscCall(PetscArraycpy(Mj + Mi[i], Aj + Ai[i], llen));                           // entries of L
          Mj[Mi[i] + llen] = i;                                                             // diagonal entry
          PetscCall(PetscArraycpy(Mj + Mi[i] + llen + 1, Aj + adiag[i + 1] + 1, ulen - 1)); // entries of U on the right of the diagonal
          Mi[i + 1] = Mi[i] + llen + ulen;
        }
        // Copy M (L,U) from host to device
        PetscCallCUDA(cudaMalloc(&fs->csrRowPtr, sizeof(*fs->csrRowPtr) * (m + 1)));
        PetscCallCUDA(cudaMalloc(&fs->csrColIdx, sizeof(*fs->csrColIdx) * Mnz));
        PetscCallCUDA(cudaMalloc(&fs->csrVal, sizeof(*fs->csrVal) * Mnz));
        PetscCallCUDA(cudaMemcpyAsync(fs->csrRowPtr, Mi, sizeof(*fs->csrRowPtr) * (m + 1), cudaMemcpyHostToDevice, stream));
        PetscCallCUDA(cudaMemcpyAsync(fs->csrColIdx, Mj, sizeof(*fs->csrColIdx) * Mnz, cudaMemcpyHostToDevice, stream));
        PetscCall(PetscDeviceContextSynchronize(dctx));

        // Create descriptors for L, U. See https://docs.nvidia.com/cuda/cusparse/index.html#cusparseDiagType_t
        // cusparseDiagType_t: This type indicates if the matrix diagonal entries are unity. The diagonal elements are always
        // assumed to be present, but if CUSPARSE_DIAG_TYPE_UNIT is passed to an API routine, then the routine assumes that
        // all diagonal entries are unity and will not read or modify those entries. Note that in this case the routine
        // assumes the diagonal entries are equal to one, regardless of what those entries are actually set to in memory.
        cusparseFillMode_t fillMode = CUSPARSE_FILL_MODE_LOWER;
        cusparseDiagType_t diagType = CUSPARSE_DIAG_TYPE_UNIT;

        PetscCallCUSPARSE(cusparseCreateCsr(&fs->spMatDescr_L, m, m, Mnz, fs->csrRowPtr, fs->csrColIdx, fs->csrVal, csrRowOffsetsType, csrColIndType, CUSPARSE_INDEX_BASE_ZERO, cusparse_scalartype));
        PetscCallCUSPARSE(cusparseSpMatSetAttribute(fs->spMatDescr_L, CUSPARSE_SPMAT_FILL_MODE, &fillMode, sizeof(fillMode)));
        PetscCallCUSPARSE(cusparseSpMatSetAttribute(fs->spMatDescr_L, CUSPARSE_SPMAT_DIAG_TYPE, &diagType, sizeof(diagType)));

        fillMode = CUSPARSE_FILL_MODE_UPPER;
        diagType = CUSPARSE_DIAG_TYPE_NON_UNIT;
        PetscCallCUSPARSE(cusparseCreateCsr(&fs->spMatDescr_U, m, m, Mnz, fs->csrRowPtr, fs->csrColIdx, fs->csrVal, csrRowOffsetsType, csrColIndType, CUSPARSE_INDEX_BASE_ZERO, cusparse_scalartype));
        PetscCallCUSPARSE(cusparseSpMatSetAttribute(fs->spMatDescr_U, CUSPARSE_SPMAT_FILL_MODE, &fillMode, sizeof(fillMode)));
        PetscCallCUSPARSE(cusparseSpMatSetAttribute(fs->spMatDescr_U, CUSPARSE_SPMAT_DIAG_TYPE, &diagType, sizeof(diagType)));

        // Allocate work vectors in SpSv
        PetscCallCUDA(cudaMalloc((void **)&fs->X, sizeof(*fs->X) * m));
        PetscCallCUDA(cudaMalloc((void **)&fs->Y, sizeof(*fs->Y) * m));

        PetscCallCUSPARSE(cusparseCreateDnVec(&fs->dnVecDescr_X, m, fs->X, cusparse_scalartype));
        PetscCallCUSPARSE(cusparseCreateDnVec(&fs->dnVecDescr_Y, m, fs->Y, cusparse_scalartype));

        // Query buffer sizes for SpSV and then allocate buffers, temporarily assuming opA = CUSPARSE_OPERATION_NON_TRANSPOSE
        PetscCallCUSPARSE(cusparseSpSV_createDescr(&fs->spsvDescr_L));
        PetscCallCUSPARSE(cusparseSpSV_bufferSize(handle, CUSPARSE_OPERATION_NON_TRANSPOSE, &PETSC_CUSPARSE_ONE, fs->spMatDescr_L, fs->dnVecDescr_X, fs->dnVecDescr_Y, cusparse_scalartype, CUSPARSE_SPSV_ALG_DEFAULT, fs->spsvDescr_L, &fs->spsvBufferSize_L));
        PetscCallCUSPARSE(cusparseSpSV_createDescr(&fs->spsvDescr_U));
        PetscCallCUSPARSE(cusparseSpSV_bufferSize(handle, CUSPARSE_OPERATION_NON_TRANSPOSE, &PETSC_CUSPARSE_ONE, fs->spMatDescr_U, fs->dnVecDescr_X, fs->dnVecDescr_Y, cusparse_scalartype, CUSPARSE_SPSV_ALG_DEFAULT, fs->spsvDescr_U, &fs->spsvBufferSize_U));
        PetscCallCUDA(cudaMalloc((void **)&fs->spsvBuffer_U, fs->spsvBufferSize_U));
        PetscCallCUDA(cudaMalloc((void **)&fs->spsvBuffer_L, fs->spsvBufferSize_L));

        // Record for reuse
        fs->csrRowPtr_h = Mi;
        fs->csrVal_h    = Ma;
        PetscCall(PetscFree(Mj));
      }
      // Copy the value
      Mi  = fs->csrRowPtr_h;
      Ma  = fs->csrVal_h;
      Mnz = Mi[m];
      for (PetscInt i = 0; i < m; i++) {
        PetscInt llen = Ai[i + 1] - Ai[i];
        PetscInt ulen = adiag[i] - adiag[i + 1];
        PetscCall(PetscArraycpy(Ma + Mi[i], Aa + Ai[i], llen));                           // entries of L
        Ma[Mi[i] + llen] = (MatScalar)1.0 / Aa[adiag[i]];                                 // recover the diagonal entry
        PetscCall(PetscArraycpy(Ma + Mi[i] + llen + 1, Aa + adiag[i + 1] + 1, ulen - 1)); // entries of U on the right of the diagonal
      }
      PetscCallCUDA(cudaMemcpyAsync(fs->csrVal, Ma, sizeof(*Ma) * Mnz, cudaMemcpyHostToDevice, stream));
      PetscCall(PetscDeviceContextSynchronize(dctx));

#if PETSC_PKG_CUDA_VERSION_GE(12, 1, 1)
      if (fs->updatedSpSVAnalysis == PETSC_TRUE) { // have done cusparseSpSV_analysis before, and only matrix values changed?
        // Otherwise cusparse would error out: "On entry to cusparseSpSV_updateMatrix() parameter number 3 (newValues) had an illegal value: NULL pointer"
        if (fs->csrVal != NULL) {
          PetscCallCUSPARSE(cusparseSpSV_updateMatrix(handle, fs->spsvDescr_L, fs->csrVal, CUSPARSE_SPSV_UPDATE_GENERAL));
          PetscCallCUSPARSE(cusparseSpSV_updateMatrix(handle, fs->spsvDescr_U, fs->csrVal, CUSPARSE_SPSV_UPDATE_GENERAL));
          if (fs->updatedTransposeSpSVAnalysis == PETSC_TRUE) {
            PetscCallCUSPARSE(cusparseSpSV_updateMatrix(handle, fs->spsvDescr_Lt, fs->csrVal, CUSPARSE_SPSV_UPDATE_GENERAL));
            PetscCallCUSPARSE(cusparseSpSV_updateMatrix(handle, fs->spsvDescr_Ut, fs->csrVal, CUSPARSE_SPSV_UPDATE_GENERAL));
          }
        }
      } else
#endif
      {
        // Do cusparseSpSV_analysis(), which is numeric and requires valid and up-to-date matrix values
        PetscCallCUSPARSE(cusparseSpSV_analysis(handle, CUSPARSE_OPERATION_NON_TRANSPOSE, &PETSC_CUSPARSE_ONE, fs->spMatDescr_L, fs->dnVecDescr_X, fs->dnVecDescr_Y, cusparse_scalartype, CUSPARSE_SPSV_ALG_DEFAULT, fs->spsvDescr_L, fs->spsvBuffer_L));

        PetscCallCUSPARSE(cusparseSpSV_analysis(handle, CUSPARSE_OPERATION_NON_TRANSPOSE, &PETSC_CUSPARSE_ONE, fs->spMatDescr_U, fs->dnVecDescr_X, fs->dnVecDescr_Y, cusparse_scalartype, CUSPARSE_SPSV_ALG_DEFAULT, fs->spsvDescr_U, fs->spsvBuffer_U));
        fs->updatedSpSVAnalysis          = PETSC_TRUE;
        fs->updatedTransposeSpSVAnalysis = PETSC_FALSE;
      }
    }
    PetscCall(PetscDeviceContextSynchronizeIfWithBarrier_Internal(dctx));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatSeqAIJCUSPARSEILUAnalysisAndCopyToGPU(Mat A)
{
  Mat_SeqAIJ                   *a                  = (Mat_SeqAIJ *)A->data;
  Mat_SeqAIJCUSPARSETriFactors *cusparseTriFactors = (Mat_SeqAIJCUSPARSETriFactors *)A->spptr;
  IS                            isrow = a->row, isicol = a->icol;
  PetscBool                     row_identity, col_identity;
  PetscInt                      n = A->rmap->n;
  PetscDeviceContext            dctx;
  cudaStream_t                  stream;

  PetscFunctionBegin;
  PetscCall(MatSeqAIJCUSPARSE_CUPM_t::GetHandles_(&dctx, &stream));
  PetscCheck(cusparseTriFactors != nullptr, PETSC_COMM_SELF, PETSC_ERR_COR, "Missing cusparseTriFactors");
  PetscCall(MatSeqAIJCUSPARSEBuildFactoredMatrix_LU(A));

  cusparseTriFactors->nnz = a->nz;

  A->offloadmask = PETSC_OFFLOAD_BOTH; // factored matrix is sync'ed to GPU
  /* lower triangular indices */
  PetscCall(ISIdentity(isrow, &row_identity));
  if (row_identity == PETSC_FALSE && cusparseTriFactors->rpermIndices == nullptr) {
    const PetscInt *r;

    PetscCall(ISGetIndices(isrow, &r));
#if THRUST_VERSION >= 300100
    cusparseTriFactors->rpermIndices = new THRUSTINTARRAY(n, thrust::default_init);
#else
    cusparseTriFactors->rpermIndices = new THRUSTINTARRAY(n);
#endif
    PetscCallCUDA(cudaMemcpyAsync(cusparseTriFactors->rpermIndices->data().get(), r, (n) * sizeof(*r), cudaMemcpyHostToDevice, stream));
    PetscCall(PetscDeviceContextSynchronize(dctx));
    PetscCall(ISRestoreIndices(isrow, &r));
    PetscCall(PetscLogCpuToGpu(n * sizeof(PetscInt)));
  }

  /* upper triangular indices */
  PetscCall(ISIdentity(isicol, &col_identity));
  if (col_identity == PETSC_FALSE && cusparseTriFactors->cpermIndices == nullptr) {
    const PetscInt *c;

    PetscCall(ISGetIndices(isicol, &c));
#if THRUST_VERSION >= 300100
    cusparseTriFactors->cpermIndices = new THRUSTINTARRAY(n, thrust::default_init);
#else
    cusparseTriFactors->cpermIndices = new THRUSTINTARRAY(n);
#endif
    PetscCallCUDA(cudaMemcpyAsync(cusparseTriFactors->cpermIndices->data().get(), c, (n) * sizeof(*c), cudaMemcpyHostToDevice, stream));
    PetscCall(PetscDeviceContextSynchronize(dctx));
    PetscCall(ISRestoreIndices(isicol, &c));
    PetscCall(PetscLogCpuToGpu(n * sizeof(PetscInt)));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatSeqAIJCUSPARSEBuildFactoredMatrix_Cholesky(Mat A)
{
  Mat_SeqAIJ                   *a  = static_cast<Mat_SeqAIJ *>(A->data);
  PetscInt                      m  = A->rmap->n;
  Mat_SeqAIJCUSPARSETriFactors *fs = static_cast<Mat_SeqAIJCUSPARSETriFactors *>(A->spptr);
  const PetscInt               *Ai = a->i, *Aj = a->j, *adiag;
  const MatScalar              *Aa = a->a;
  PetscInt                     *Mj, Mnz;
  PetscScalar                  *Ma, *D;
  PetscDeviceContext            dctx;
  cudaStream_t                  stream;
  cusparseHandle_t              handle;

  PetscFunctionBegin;
  PetscCall(MatSeqAIJCUSPARSE_CUPM_t::GetSparseHandles_(&dctx, &handle, &stream));
  {
    const SparsePointerModeGuard pointer_mode{handle, CUSPARSE_POINTER_MODE_HOST};

    PetscCall(MatGetDiagonalMarkers_SeqAIJ(A, &adiag, NULL));
    if (A->offloadmask == PETSC_OFFLOAD_CPU) { // A's latest factors are on CPU
      if (fs->csrRowPtr == nullptr) {          // Is this the first time we are doing setup? Use csrRowPtr since it is not null even m=0
        // Re-arrange the (skewed) factored matrix and put the result into M, a regular csr matrix on host.
        // See comments at MatICCFactorSymbolic_SeqAIJ() on the layout of the factored matrix (U) on host.
        Mnz = Ai[m]; // Unz (with the unit diagonal)
        PetscCall(PetscMalloc1(Mnz, &Ma));
        PetscCall(PetscMalloc1(Mnz, &Mj)); // Mj[] is temp
        PetscCall(PetscMalloc1(m, &D));    // the diagonal
        for (PetscInt i = 0; i < m; i++) {
          PetscInt ulen = Ai[i + 1] - Ai[i];
          Mj[Ai[i]]     = i;                                              // diagonal entry
          PetscCall(PetscArraycpy(Mj + Ai[i] + 1, Aj + Ai[i], ulen - 1)); // entries of U on the right of the diagonal
        }
        // Copy M (U) from host to device
        PetscCallCUDA(cudaMalloc(&fs->csrRowPtr, sizeof(*fs->csrRowPtr) * (m + 1)));
        PetscCallCUDA(cudaMalloc(&fs->csrColIdx, sizeof(*fs->csrColIdx) * Mnz));
        PetscCallCUDA(cudaMalloc(&fs->csrVal, sizeof(*fs->csrVal) * Mnz));
        PetscCallCUDA(cudaMalloc(&fs->diag, sizeof(*fs->diag) * m));
        PetscCallCUDA(cudaMemcpyAsync(fs->csrRowPtr, Ai, sizeof(*Ai) * (m + 1), cudaMemcpyHostToDevice, stream));
        PetscCallCUDA(cudaMemcpyAsync(fs->csrColIdx, Mj, sizeof(*Mj) * Mnz, cudaMemcpyHostToDevice, stream));
        PetscCall(PetscDeviceContextSynchronize(dctx));

        // Create descriptors for L, U. See https://docs.nvidia.com/cuda/cusparse/index.html#cusparseDiagType_t
        // cusparseDiagType_t: This type indicates if the matrix diagonal entries are unity. The diagonal elements are always
        // assumed to be present, but if CUSPARSE_DIAG_TYPE_UNIT is passed to an API routine, then the routine assumes that
        // all diagonal entries are unity and will not read or modify those entries. Note that in this case the routine
        // assumes the diagonal entries are equal to one, regardless of what those entries are actually set to in memory.
        cusparseFillMode_t fillMode = CUSPARSE_FILL_MODE_UPPER;
        cusparseDiagType_t diagType = CUSPARSE_DIAG_TYPE_UNIT; // U is unit diagonal

        PetscCallCUSPARSE(cusparseCreateCsr(&fs->spMatDescr_U, m, m, Mnz, fs->csrRowPtr, fs->csrColIdx, fs->csrVal, csrRowOffsetsType, csrColIndType, CUSPARSE_INDEX_BASE_ZERO, cusparse_scalartype));
        PetscCallCUSPARSE(cusparseSpMatSetAttribute(fs->spMatDescr_U, CUSPARSE_SPMAT_FILL_MODE, &fillMode, sizeof(fillMode)));
        PetscCallCUSPARSE(cusparseSpMatSetAttribute(fs->spMatDescr_U, CUSPARSE_SPMAT_DIAG_TYPE, &diagType, sizeof(diagType)));

        // Allocate work vectors in SpSv
        PetscCallCUDA(cudaMalloc((void **)&fs->X, sizeof(*fs->X) * m));
        PetscCallCUDA(cudaMalloc((void **)&fs->Y, sizeof(*fs->Y) * m));

        PetscCallCUSPARSE(cusparseCreateDnVec(&fs->dnVecDescr_X, m, fs->X, cusparse_scalartype));
        PetscCallCUSPARSE(cusparseCreateDnVec(&fs->dnVecDescr_Y, m, fs->Y, cusparse_scalartype));

        // Query buffer sizes for SpSV and then allocate buffers
        PetscCallCUSPARSE(cusparseSpSV_createDescr(&fs->spsvDescr_U));
        PetscCallCUSPARSE(cusparseSpSV_bufferSize(handle, CUSPARSE_OPERATION_NON_TRANSPOSE, &PETSC_CUSPARSE_ONE, fs->spMatDescr_U, fs->dnVecDescr_X, fs->dnVecDescr_Y, cusparse_scalartype, CUSPARSE_SPSV_ALG_DEFAULT, fs->spsvDescr_U, &fs->spsvBufferSize_U));
        PetscCallCUDA(cudaMalloc((void **)&fs->spsvBuffer_U, fs->spsvBufferSize_U));

        PetscCallCUSPARSE(cusparseSpSV_createDescr(&fs->spsvDescr_Ut)); // Ut solve uses the same matrix (spMatDescr_U), but different descr and buffer
        PetscCallCUSPARSE(cusparseSpSV_bufferSize(handle, CUSPARSE_OPERATION_TRANSPOSE, &PETSC_CUSPARSE_ONE, fs->spMatDescr_U, fs->dnVecDescr_X, fs->dnVecDescr_Y, cusparse_scalartype, CUSPARSE_SPSV_ALG_DEFAULT, fs->spsvDescr_Ut, &fs->spsvBufferSize_Ut));
        PetscCallCUDA(cudaMalloc((void **)&fs->spsvBuffer_Ut, fs->spsvBufferSize_Ut));

        // Record for reuse
        fs->csrVal_h = Ma;
        fs->diag_h   = D;
        PetscCall(PetscFree(Mj));
      }
      // Copy the value
      Ma  = fs->csrVal_h;
      D   = fs->diag_h;
      Mnz = Ai[m];
      for (PetscInt i = 0; i < m; i++) {
        D[i]      = Aa[adiag[i]];   // actually Aa[adiag[i]] is the inverse of the diagonal
        Ma[Ai[i]] = (MatScalar)1.0; // set the unit diagonal, which is cosmetic since cusparse does not really read it given CUSPARSE_DIAG_TYPE_UNIT
        for (PetscInt k = 0; k < Ai[i + 1] - Ai[i] - 1; k++) Ma[Ai[i] + 1 + k] = -Aa[Ai[i] + k];
      }
      PetscCallCUDA(cudaMemcpyAsync(fs->csrVal, Ma, sizeof(*Ma) * Mnz, cudaMemcpyHostToDevice, stream));
      PetscCallCUDA(cudaMemcpyAsync(fs->diag, D, sizeof(*D) * m, cudaMemcpyHostToDevice, stream));
      PetscCall(PetscDeviceContextSynchronize(dctx));

#if PETSC_PKG_CUDA_VERSION_GE(12, 1, 1)
      if (fs->updatedSpSVAnalysis == PETSC_TRUE) {
        if (fs->csrVal != nullptr) PetscCallCUSPARSE(cusparseSpSV_updateMatrix(handle, fs->spsvDescr_U, fs->csrVal, CUSPARSE_SPSV_UPDATE_GENERAL));
        if (fs->csrVal != nullptr) PetscCallCUSPARSE(cusparseSpSV_updateMatrix(handle, fs->spsvDescr_Ut, fs->csrVal, CUSPARSE_SPSV_UPDATE_GENERAL));
      } else
#endif
      {
        // Do cusparseSpSV_analysis(), which is numeric and requires valid and up-to-date matrix values
        PetscCallCUSPARSE(cusparseSpSV_analysis(handle, CUSPARSE_OPERATION_NON_TRANSPOSE, &PETSC_CUSPARSE_ONE, fs->spMatDescr_U, fs->dnVecDescr_X, fs->dnVecDescr_Y, cusparse_scalartype, CUSPARSE_SPSV_ALG_DEFAULT, fs->spsvDescr_U, fs->spsvBuffer_U));
        PetscCallCUSPARSE(cusparseSpSV_analysis(handle, CUSPARSE_OPERATION_TRANSPOSE, &PETSC_CUSPARSE_ONE, fs->spMatDescr_U, fs->dnVecDescr_X, fs->dnVecDescr_Y, cusparse_scalartype, CUSPARSE_SPSV_ALG_DEFAULT, fs->spsvDescr_Ut, fs->spsvBuffer_Ut));
        fs->updatedSpSVAnalysis = PETSC_TRUE;
      }
    }
    PetscCall(PetscDeviceContextSynchronizeIfWithBarrier_Internal(dctx));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

// Solve Ut D U x = b
static PetscErrorCode MatSolve_SeqAIJCUSPARSE_Cholesky(Mat A, Vec b, Vec x)
{
  Mat_SeqAIJCUSPARSETriFactors         *fs  = static_cast<Mat_SeqAIJCUSPARSETriFactors *>(A->spptr);
  Mat_SeqAIJ                           *aij = static_cast<Mat_SeqAIJ *>(A->data);
  const PetscScalar                    *barray;
  PetscScalar                          *xarray;
  thrust::device_ptr<const PetscScalar> bGPU;
  thrust::device_ptr<PetscScalar>       xGPU;
  const cusparseSpSVAlg_t               alg = CUSPARSE_SPSV_ALG_DEFAULT;
  PetscInt                              m   = A->rmap->n;
  PetscDeviceContext                    dctx;
  cudaStream_t                          stream;
  cusparseHandle_t                      handle;

  PetscFunctionBegin;
  PetscCall(MatSeqAIJCUSPARSE_CUPM_t::GetSparseHandles_(&dctx, &handle, &stream));
  {
    const SparsePointerModeGuard pointer_mode{handle, CUSPARSE_POINTER_MODE_HOST};

    PetscCall(PetscLogGpuTimeBegin());
    PetscCall(VecCUDAGetArrayWrite(x, &xarray));
    PetscCall(VecCUDAGetArrayRead(b, &barray));
    xGPU = thrust::device_pointer_cast(xarray);
    bGPU = thrust::device_pointer_cast(barray);

    // Reorder b with the row permutation if needed, and wrap the result in fs->X
    if (fs->rpermIndices != nullptr) {
      PetscCallThrust(thrust::copy(thrust::cuda::par.on(stream), thrust::make_permutation_iterator(bGPU, fs->rpermIndices->begin()), thrust::make_permutation_iterator(bGPU, fs->rpermIndices->end()), thrust::device_pointer_cast(fs->X)));
      PetscCallCUSPARSE(cusparseDnVecSetValues(fs->dnVecDescr_X, fs->X));
    } else {
      PetscCallCUSPARSE(cusparseDnVecSetValues(fs->dnVecDescr_X, (void *)barray));
    }

    // Solve Ut Y = X
    PetscCallCUSPARSE(cusparseDnVecSetValues(fs->dnVecDescr_Y, fs->Y));
    PetscCallCUSPARSE(cusparseSpSV_solve(handle, CUSPARSE_OPERATION_TRANSPOSE, &PETSC_CUSPARSE_ONE, fs->spMatDescr_U, fs->dnVecDescr_X, fs->dnVecDescr_Y, cusparse_scalartype, alg, fs->spsvDescr_Ut));

    // Solve diag(D) Z = Y. Actually just do Y = Y*D since D is already inverted in MatCholeskyFactorNumeric_SeqAIJ().
    // It is basically a vector element-wise multiplication, but cublas does not have it!
#if CCCL_VERSION >= 3001000
    auto multiplies = cuda::std::multiplies<PetscScalar>();
#else
    auto multiplies = thrust::multiplies<PetscScalar>();
#endif
    PetscCallThrust(thrust::transform(thrust::cuda::par.on(stream), thrust::device_pointer_cast(fs->Y), thrust::device_pointer_cast(fs->Y + m), thrust::device_pointer_cast(fs->diag), thrust::device_pointer_cast(fs->Y), multiplies));

    // Solve U X = Y
    if (fs->cpermIndices != nullptr) { // if need to permute, we need to use the intermediate buffer X
      PetscCallCUSPARSE(cusparseDnVecSetValues(fs->dnVecDescr_X, fs->X));
    } else {
      PetscCallCUSPARSE(cusparseDnVecSetValues(fs->dnVecDescr_X, xarray));
    }
    PetscCallCUSPARSE(cusparseSpSV_solve(handle, CUSPARSE_OPERATION_NON_TRANSPOSE, &PETSC_CUSPARSE_ONE, fs->spMatDescr_U, fs->dnVecDescr_Y, fs->dnVecDescr_X, cusparse_scalartype, alg, fs->spsvDescr_U));

    // Reorder X with the column permutation if needed, and put the result back to x
    if (fs->cpermIndices != nullptr) {
      PetscCallThrust(
        thrust::copy(thrust::cuda::par.on(stream), thrust::make_permutation_iterator(thrust::device_pointer_cast(fs->X), fs->cpermIndices->begin()), thrust::make_permutation_iterator(thrust::device_pointer_cast(fs->X + m), fs->cpermIndices->end()), xGPU));
    }

    PetscCall(VecCUDARestoreArrayRead(b, &barray));
    PetscCall(VecCUDARestoreArrayWrite(x, &xarray));
    PetscCall(PetscLogGpuTimeEnd());
    PetscCall(PetscLogGpuFlops(4.0 * aij->nz - A->rmap->n));
    PetscCall(PetscDeviceContextSynchronizeIfWithBarrier_Internal(dctx));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatSeqAIJCUSPARSEICCAnalysisAndCopyToGPU(Mat A)
{
  Mat_SeqAIJ                   *a                  = (Mat_SeqAIJ *)A->data;
  Mat_SeqAIJCUSPARSETriFactors *cusparseTriFactors = (Mat_SeqAIJCUSPARSETriFactors *)A->spptr;
  IS                            ip                 = a->row;
  PetscBool                     perm_identity;
  PetscInt                      n = A->rmap->n;
  PetscDeviceContext            dctx;
  cudaStream_t                  stream;

  PetscFunctionBegin;
  PetscCall(MatSeqAIJCUSPARSE_CUPM_t::GetHandles_(&dctx, &stream));
  PetscCheck(cusparseTriFactors != nullptr, PETSC_COMM_SELF, PETSC_ERR_COR, "Missing cusparseTriFactors");

  PetscCall(MatSeqAIJCUSPARSEBuildFactoredMatrix_Cholesky(A));
  cusparseTriFactors->nnz = (a->nz - n) * 2 + n;

  A->offloadmask = PETSC_OFFLOAD_BOTH;

  /* lower triangular indices */
  PetscCall(ISIdentity(ip, &perm_identity));
  if (perm_identity == PETSC_FALSE) {
    IS              iip;
    const PetscInt *irip, *rip;

    PetscCall(ISInvertPermutation(ip, PETSC_DECIDE, &iip));
    PetscCall(ISGetIndices(iip, &irip));
    PetscCall(ISGetIndices(ip, &rip));
#if THRUST_VERSION >= 300100
    cusparseTriFactors->rpermIndices = new THRUSTINTARRAY(n, thrust::default_init);
    cusparseTriFactors->cpermIndices = new THRUSTINTARRAY(n, thrust::default_init);
#else
    cusparseTriFactors->rpermIndices = new THRUSTINTARRAY(n);
    cusparseTriFactors->cpermIndices = new THRUSTINTARRAY(n);
#endif
    PetscCallCUDA(cudaMemcpyAsync(cusparseTriFactors->rpermIndices->data().get(), rip, (n) * sizeof(*rip), cudaMemcpyHostToDevice, stream));
    PetscCallCUDA(cudaMemcpyAsync(cusparseTriFactors->cpermIndices->data().get(), irip, (n) * sizeof(*irip), cudaMemcpyHostToDevice, stream));
    PetscCall(PetscDeviceContextSynchronize(dctx));
    PetscCall(ISRestoreIndices(iip, &irip));
    PetscCall(ISDestroy(&iip));
    PetscCall(ISRestoreIndices(ip, &rip));
    PetscCall(PetscLogCpuToGpu(2. * n * sizeof(PetscInt)));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatCholeskyFactorNumeric_SeqAIJCUSPARSE(Mat B, Mat A, const MatFactorInfo *info)
{
  PetscFunctionBegin;
  PetscCall(MatSeqAIJCUSPARSECopyFromGPU(A));
  PetscCall(MatCholeskyFactorNumeric_SeqAIJ(B, A, info));
  B->offloadmask            = PETSC_OFFLOAD_CPU;
  B->ops->solve             = MatSolve_SeqAIJCUSPARSE_Cholesky;
  B->ops->solvetranspose    = MatSolve_SeqAIJCUSPARSE_Cholesky; // since symmetric
  B->ops->matsolve          = NULL;
  B->ops->matsolvetranspose = NULL;
  /* get the triangular factors */
  PetscCall(MatSeqAIJCUSPARSEICCAnalysisAndCopyToGPU(B));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatSeqAIJCUSPARSEFormExplicitTranspose(Mat A)
{
  Mat_SeqAIJCUSPARSE           *cusparsestruct = (Mat_SeqAIJCUSPARSE *)A->spptr;
  Mat_SeqAIJCUSPARSEMultStruct *matstruct, *matstructT;
  Mat_SeqAIJ                   *a = (Mat_SeqAIJ *)A->data;
  cusparseIndexBase_t           indexBase;
  PetscDeviceContext            dctx;
  cudaStream_t                  stream;

  PetscFunctionBegin;
  PetscCall(MatSeqAIJCUSPARSE_CUPM_t::GetHandles_(&dctx, &stream));
  PetscCall(MatSeqAIJCUSPARSECopyToGPU(A));
  matstruct = (Mat_SeqAIJCUSPARSEMultStruct *)cusparsestruct->mat;
  PetscCheck(matstruct != nullptr, PETSC_COMM_SELF, PETSC_ERR_GPU, "Missing mat struct");
  matstructT = (Mat_SeqAIJCUSPARSEMultStruct *)cusparsestruct->matTranspose;
  PetscCheck(A->transupdated == PETSC_FALSE || matstructT != nullptr, PETSC_COMM_SELF, PETSC_ERR_GPU, "Missing matTranspose struct");
  if (A->transupdated == PETSC_TRUE) PetscFunctionReturn(PETSC_SUCCESS);
  PetscCall(PetscLogEventBegin(MAT_CUSPARSEGenerateTranspose, A, 0, 0, 0));
  PetscCall(PetscLogGpuTimeBegin());
  if (cusparsestruct->format != MAT_CUSPARSE_CSR) PetscCall(MatSeqAIJCUSPARSEInvalidateTranspose(A, PETSC_TRUE));
  if (cusparsestruct->matTranspose == nullptr) { /* create cusparse matrix */
    matstructT = new Mat_SeqAIJCUSPARSEMultStruct;
    PetscCallCUSPARSE(cusparseCreateMatDescr(&matstructT->descr));
    indexBase = cusparseGetMatIndexBase(matstruct->descr);
    PetscCallCUSPARSE(cusparseSetMatIndexBase(matstructT->descr, indexBase));
    PetscCallCUSPARSE(cusparseSetMatType(matstructT->descr, CUSPARSE_MATRIX_TYPE_GENERAL));

    /* set alpha and beta */
    PetscCallCUDA(cudaMalloc((void **)&matstructT->alpha_one, sizeof(PetscScalar)));
    PetscCallCUDA(cudaMalloc((void **)&matstructT->beta_zero, sizeof(PetscScalar)));
    PetscCallCUDA(cudaMalloc((void **)&matstructT->beta_one, sizeof(PetscScalar)));
    PetscCallCUDA(cudaMemcpyAsync(matstructT->alpha_one, &PETSC_CUSPARSE_ONE, sizeof(PetscScalar), cudaMemcpyHostToDevice, stream));
    PetscCallCUDA(cudaMemcpyAsync(matstructT->beta_zero, &PETSC_CUSPARSE_ZERO, sizeof(PetscScalar), cudaMemcpyHostToDevice, stream));
    PetscCallCUDA(cudaMemcpyAsync(matstructT->beta_one, &PETSC_CUSPARSE_ONE, sizeof(PetscScalar), cudaMemcpyHostToDevice, stream));

    if (cusparsestruct->format == MAT_CUSPARSE_CSR) {
      CsrMatrix *matrixT   = new CsrMatrix;
      matstructT->mat      = matrixT;
      matrixT->num_rows    = A->cmap->n;
      matrixT->num_cols    = A->rmap->n;
      matrixT->num_entries = a->nz;
#if THRUST_VERSION >= 300100
      matrixT->row_offsets    = new THRUSTINTARRAY(matrixT->num_rows + 1, thrust::default_init);
      matrixT->column_indices = new THRUSTINTARRAY(a->nz, thrust::default_init);
      matrixT->values         = new THRUSTARRAY(a->nz, thrust::default_init);
#else
      matrixT->row_offsets    = new THRUSTINTARRAY(matrixT->num_rows + 1);
      matrixT->column_indices = new THRUSTINTARRAY(a->nz);
      matrixT->values         = new THRUSTARRAY(a->nz);
#endif

#if THRUST_VERSION >= 300100
      if (cusparsestruct->rowoffsets_gpu == nullptr) cusparsestruct->rowoffsets_gpu = new THRUSTINTARRAY(A->rmap->n + 1, thrust::default_init);
#else
      if (cusparsestruct->rowoffsets_gpu == nullptr) cusparsestruct->rowoffsets_gpu = new THRUSTINTARRAY(A->rmap->n + 1);
#endif
      PetscCallCUDA(cudaMemcpyAsync(cusparsestruct->rowoffsets_gpu->data().get(), a->i, (A->rmap->n + 1) * sizeof(*a->i), cudaMemcpyHostToDevice, stream));
      PetscCall(PetscDeviceContextSynchronize(dctx));
      PetscCallCUSPARSE(cusparseCreateCsr(&matstructT->matDescr, matrixT->num_rows, matrixT->num_cols, matrixT->num_entries, matrixT->row_offsets->data().get(), matrixT->column_indices->data().get(), matrixT->values->data().get(), csrRowOffsetsType, csrColIndType, indexBase, cusparse_scalartype));
    } else if (cusparsestruct->format == MAT_CUSPARSE_ELL || cusparsestruct->format == MAT_CUSPARSE_HYB) {
      SETERRQ(PETSC_COMM_SELF, PETSC_ERR_SUP, "MAT_CUSPARSE_ELL and MAT_CUSPARSE_HYB are not supported since CUDA-11.0");
    }
  }
  if (cusparsestruct->format == MAT_CUSPARSE_CSR) { /* transpose mat struct may be already present, update data */
    CsrMatrix *matrix  = (CsrMatrix *)matstruct->mat;
    CsrMatrix *matrixT = (CsrMatrix *)matstructT->mat;
    PetscCheck(matrix != nullptr, PETSC_COMM_SELF, PETSC_ERR_GPU, "Missing CsrMatrix");
    PetscCheck(matrix->row_offsets != nullptr, PETSC_COMM_SELF, PETSC_ERR_GPU, "Missing CsrMatrix rows");
    PetscCheck(matrix->column_indices != nullptr, PETSC_COMM_SELF, PETSC_ERR_GPU, "Missing CsrMatrix cols");
    PetscCheck(matrix->values != nullptr, PETSC_COMM_SELF, PETSC_ERR_GPU, "Missing CsrMatrix values");
    PetscCheck(matrixT != nullptr, PETSC_COMM_SELF, PETSC_ERR_GPU, "Missing CsrMatrixT");
    PetscCheck(matrixT->row_offsets != nullptr, PETSC_COMM_SELF, PETSC_ERR_GPU, "Missing CsrMatrixT rows");
    PetscCheck(matrixT->column_indices != nullptr, PETSC_COMM_SELF, PETSC_ERR_GPU, "Missing CsrMatrixT cols");
    PetscCheck(matrixT->values != nullptr, PETSC_COMM_SELF, PETSC_ERR_GPU, "Missing CsrMatrixT values");
    if (cusparsestruct->rowoffsets_gpu == nullptr) { /* this may be absent when we did not construct the transpose with csr2csc */
#if THRUST_VERSION >= 300100
      cusparsestruct->rowoffsets_gpu = new THRUSTINTARRAY(A->rmap->n + 1, thrust::default_init);
#else
      cusparsestruct->rowoffsets_gpu = new THRUSTINTARRAY(A->rmap->n + 1);
#endif
      PetscCallCUDA(cudaMemcpyAsync(cusparsestruct->rowoffsets_gpu->data().get(), a->i, (A->rmap->n + 1) * sizeof(*a->i), cudaMemcpyHostToDevice, stream));
      PetscCall(PetscDeviceContextSynchronize(dctx));
      PetscCall(PetscLogCpuToGpu((A->rmap->n + 1) * sizeof(PetscInt)));
    }
    if (cusparsestruct->csr2csc_i == nullptr) { // not using cusparseCsr2cscEx2() because it requires 32-bit indices
#if THRUST_VERSION >= 300100
      THRUSTINTARRAY row_indices(matrix->num_entries, thrust::default_init);
#else
      THRUSTINTARRAY row_indices(matrix->num_entries);
#endif

      // Transpose the matrix via COO, i.e., by putting the row indices in column_indices[] and the column indices in row_indices[]
#if THRUST_VERSION >= 300100
      cusparsestruct->csr2csc_i = new THRUSTINTARRAY(matrix->num_entries, thrust::default_init);
#else
      cusparsestruct->csr2csc_i = new THRUSTINTARRAY(matrix->num_entries);
#endif
      // Entry i of the transpose comes from entry csr2csc_i[i] of the matrix
      PetscCallThrust(thrust::sequence(thrust::cuda::par.on(stream), cusparsestruct->csr2csc_i->begin(), cusparsestruct->csr2csc_i->end()));
      PetscCallThrust(thrust::for_each(thrust::cuda::par.on(stream), thrust::counting_iterator<PetscInt>(0), thrust::counting_iterator<PetscInt>(A->rmap->n), Csr2coo(cusparsestruct->rowoffsets_gpu->data().get(), matrixT->column_indices->data().get())));
      PetscCallThrust(thrust::copy(thrust::cuda::par.on(stream), matrix->column_indices->begin(), matrix->column_indices->end(), row_indices.begin()));
      // Sort the COO by row then column, and get the permutation csr2csc_i[]
      PetscCallThrust(thrust::sort_by_key(thrust::cuda::par.on(stream), thrust::make_zip_iterator(thrust::make_tuple(row_indices.begin(), matrixT->column_indices->begin())),
                                          thrust::make_zip_iterator(thrust::make_tuple(row_indices.end(), matrixT->column_indices->end())), cusparsestruct->csr2csc_i->begin()));
      // Finalize matrixT's row_offsets by looking up row_indices[]
      PetscCallThrust(thrust::lower_bound(thrust::cuda::par.on(stream), row_indices.begin(), row_indices.end(), thrust::counting_iterator<PetscInt>(0), thrust::counting_iterator<PetscInt>(A->cmap->n + 1), matrixT->row_offsets->begin()));
    }
    PetscCallThrust(thrust::gather(thrust::cuda::par.on(stream), cusparsestruct->csr2csc_i->begin(), cusparsestruct->csr2csc_i->end(), matrix->values->begin(), matrixT->values->begin()));
  }
  PetscCall(PetscLogGpuTimeEnd());
  PetscCall(PetscLogEventEnd(MAT_CUSPARSEGenerateTranspose, A, 0, 0, 0));
  /* the compressed row indices is not used for matTranspose */
  matstructT->cprowIndices = NULL;
  /* assign the pointer */
  ((Mat_SeqAIJCUSPARSE *)A->spptr)->matTranspose = matstructT;
  A->transupdated                                = PETSC_TRUE;
  PetscCall(PetscDeviceContextSynchronizeIfWithBarrier_Internal(dctx));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatSolve_SeqAIJCUSPARSE_LU(Mat A, Vec b, Vec x)
{
  const PetscScalar                    *barray;
  PetscScalar                          *xarray;
  thrust::device_ptr<const PetscScalar> bGPU;
  thrust::device_ptr<PetscScalar>       xGPU;
  Mat_SeqAIJCUSPARSETriFactors         *fs  = static_cast<Mat_SeqAIJCUSPARSETriFactors *>(A->spptr);
  const Mat_SeqAIJ                     *aij = static_cast<Mat_SeqAIJ *>(A->data);
  const cusparseOperation_t             op  = CUSPARSE_OPERATION_NON_TRANSPOSE;
  const cusparseSpSVAlg_t               alg = CUSPARSE_SPSV_ALG_DEFAULT;
  PetscInt                              m   = A->rmap->n;
  PetscDeviceContext                    dctx;
  cudaStream_t                          stream;
  cusparseHandle_t                      handle;

  PetscFunctionBegin;
  PetscCall(MatSeqAIJCUSPARSE_CUPM_t::GetSparseHandles_(&dctx, &handle, &stream));
  {
    const SparsePointerModeGuard pointer_mode{handle, CUSPARSE_POINTER_MODE_HOST};

    PetscCall(PetscLogGpuTimeBegin());
    PetscCall(VecCUDAGetArrayWrite(x, &xarray));
    PetscCall(VecCUDAGetArrayRead(b, &barray));
    xGPU = thrust::device_pointer_cast(xarray);
    bGPU = thrust::device_pointer_cast(barray);

    // Reorder b with the row permutation if needed, and wrap the result in fs->X
    if (fs->rpermIndices != nullptr) {
      PetscCallThrust(thrust::copy(thrust::cuda::par.on(stream), thrust::make_permutation_iterator(bGPU, fs->rpermIndices->begin()), thrust::make_permutation_iterator(bGPU, fs->rpermIndices->end()), thrust::device_pointer_cast(fs->X)));
      PetscCallCUSPARSE(cusparseDnVecSetValues(fs->dnVecDescr_X, fs->X));
    } else {
      PetscCallCUSPARSE(cusparseDnVecSetValues(fs->dnVecDescr_X, (void *)barray));
    }

    // Solve L Y = X
    PetscCallCUSPARSE(cusparseDnVecSetValues(fs->dnVecDescr_Y, fs->Y));
    // Note that cusparseSpSV_solve() secretly uses the external buffer used in cusparseSpSV_analysis()!
    PetscCallCUSPARSE(cusparseSpSV_solve(handle, op, &PETSC_CUSPARSE_ONE, fs->spMatDescr_L, fs->dnVecDescr_X, fs->dnVecDescr_Y, cusparse_scalartype, alg, fs->spsvDescr_L));

    // Solve U X = Y
    if (fs->cpermIndices != nullptr) {
      PetscCallCUSPARSE(cusparseDnVecSetValues(fs->dnVecDescr_X, fs->X));
    } else {
      PetscCallCUSPARSE(cusparseDnVecSetValues(fs->dnVecDescr_X, xarray));
    }
    PetscCallCUSPARSE(cusparseSpSV_solve(handle, op, &PETSC_CUSPARSE_ONE, fs->spMatDescr_U, fs->dnVecDescr_Y, fs->dnVecDescr_X, cusparse_scalartype, alg, fs->spsvDescr_U));

    // Reorder X with the column permutation if needed, and put the result back to x
    if (fs->cpermIndices != nullptr) {
      PetscCallThrust(
        thrust::copy(thrust::cuda::par.on(stream), thrust::make_permutation_iterator(thrust::device_pointer_cast(fs->X), fs->cpermIndices->begin()), thrust::make_permutation_iterator(thrust::device_pointer_cast(fs->X + m), fs->cpermIndices->end()), xGPU));
    }
    PetscCall(VecCUDARestoreArrayRead(b, &barray));
    PetscCall(VecCUDARestoreArrayWrite(x, &xarray));
    PetscCall(PetscLogGpuTimeEnd());
    PetscCall(PetscLogGpuFlops(2.0 * aij->nz - m));
    PetscCall(PetscDeviceContextSynchronizeIfWithBarrier_Internal(dctx));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatSolveTranspose_SeqAIJCUSPARSE_LU(Mat A, Vec b, Vec x)
{
  Mat_SeqAIJCUSPARSETriFactors         *fs  = static_cast<Mat_SeqAIJCUSPARSETriFactors *>(A->spptr);
  Mat_SeqAIJ                           *aij = static_cast<Mat_SeqAIJ *>(A->data);
  const PetscScalar                    *barray;
  PetscScalar                          *xarray;
  thrust::device_ptr<const PetscScalar> bGPU;
  thrust::device_ptr<PetscScalar>       xGPU;
  const cusparseOperation_t             opA = CUSPARSE_OPERATION_TRANSPOSE;
  const cusparseSpSVAlg_t               alg = CUSPARSE_SPSV_ALG_DEFAULT;
  PetscInt                              m   = A->rmap->n;
  PetscDeviceContext                    dctx;
  cudaStream_t                          stream;
  cusparseHandle_t                      handle;

  PetscFunctionBegin;
  PetscCall(MatSeqAIJCUSPARSE_CUPM_t::GetSparseHandles_(&dctx, &handle, &stream));
  {
    const SparsePointerModeGuard pointer_mode{handle, CUSPARSE_POINTER_MODE_HOST};

    PetscCall(PetscLogGpuTimeBegin());
    if (fs->createdTransposeSpSVDescr == PETSC_FALSE) { // Call MatSolveTranspose() for the first time
      PetscCallCUSPARSE(cusparseSpSV_createDescr(&fs->spsvDescr_Lt));
      PetscCallCUSPARSE(cusparseSpSV_bufferSize(handle, opA, &PETSC_CUSPARSE_ONE, fs->spMatDescr_L, /* The matrix is still L. We only do transpose solve with it */
                                                fs->dnVecDescr_X, fs->dnVecDescr_Y, cusparse_scalartype, alg, fs->spsvDescr_Lt, &fs->spsvBufferSize_Lt));

      PetscCallCUSPARSE(cusparseSpSV_createDescr(&fs->spsvDescr_Ut));
      PetscCallCUSPARSE(cusparseSpSV_bufferSize(handle, opA, &PETSC_CUSPARSE_ONE, fs->spMatDescr_U, fs->dnVecDescr_X, fs->dnVecDescr_Y, cusparse_scalartype, alg, fs->spsvDescr_Ut, &fs->spsvBufferSize_Ut));
      PetscCallCUDA(cudaMalloc((void **)&fs->spsvBuffer_Lt, fs->spsvBufferSize_Lt));
      PetscCallCUDA(cudaMalloc((void **)&fs->spsvBuffer_Ut, fs->spsvBufferSize_Ut));
      fs->createdTransposeSpSVDescr = PETSC_TRUE;
    }

    if (fs->updatedTransposeSpSVAnalysis == PETSC_FALSE) {
      PetscCallCUSPARSE(cusparseSpSV_analysis(handle, opA, &PETSC_CUSPARSE_ONE, fs->spMatDescr_L, fs->dnVecDescr_X, fs->dnVecDescr_Y, cusparse_scalartype, alg, fs->spsvDescr_Lt, fs->spsvBuffer_Lt));

      PetscCallCUSPARSE(cusparseSpSV_analysis(handle, opA, &PETSC_CUSPARSE_ONE, fs->spMatDescr_U, fs->dnVecDescr_X, fs->dnVecDescr_Y, cusparse_scalartype, alg, fs->spsvDescr_Ut, fs->spsvBuffer_Ut));
      fs->updatedTransposeSpSVAnalysis = PETSC_TRUE;
    }

    PetscCall(VecCUDAGetArrayWrite(x, &xarray));
    PetscCall(VecCUDAGetArrayRead(b, &barray));
    xGPU = thrust::device_pointer_cast(xarray);
    bGPU = thrust::device_pointer_cast(barray);

    // Reorder b with the row permutation if needed, and wrap the result in fs->X
    if (fs->rpermIndices != nullptr) {
      PetscCallThrust(thrust::copy(thrust::cuda::par.on(stream), thrust::make_permutation_iterator(bGPU, fs->rpermIndices->begin()), thrust::make_permutation_iterator(bGPU, fs->rpermIndices->end()), thrust::device_pointer_cast(fs->X)));
      PetscCallCUSPARSE(cusparseDnVecSetValues(fs->dnVecDescr_X, fs->X));
    } else {
      PetscCallCUSPARSE(cusparseDnVecSetValues(fs->dnVecDescr_X, (void *)barray));
    }

    // Solve Ut Y = X
    PetscCallCUSPARSE(cusparseDnVecSetValues(fs->dnVecDescr_Y, fs->Y));
    PetscCallCUSPARSE(cusparseSpSV_solve(handle, opA, &PETSC_CUSPARSE_ONE, fs->spMatDescr_U, fs->dnVecDescr_X, fs->dnVecDescr_Y, cusparse_scalartype, alg, fs->spsvDescr_Ut));

    // Solve Lt X = Y
    if (fs->cpermIndices != nullptr) { // if need to permute, we need to use the intermediate buffer X
      PetscCallCUSPARSE(cusparseDnVecSetValues(fs->dnVecDescr_X, fs->X));
    } else {
      PetscCallCUSPARSE(cusparseDnVecSetValues(fs->dnVecDescr_X, xarray));
    }
    PetscCallCUSPARSE(cusparseSpSV_solve(handle, opA, &PETSC_CUSPARSE_ONE, fs->spMatDescr_L, fs->dnVecDescr_Y, fs->dnVecDescr_X, cusparse_scalartype, alg, fs->spsvDescr_Lt));

    // Reorder X with the column permutation if needed, and put the result back to x
    if (fs->cpermIndices != nullptr) {
      PetscCallThrust(
        thrust::copy(thrust::cuda::par.on(stream), thrust::make_permutation_iterator(thrust::device_pointer_cast(fs->X), fs->cpermIndices->begin()), thrust::make_permutation_iterator(thrust::device_pointer_cast(fs->X + m), fs->cpermIndices->end()), xGPU));
    }

    PetscCall(VecCUDARestoreArrayRead(b, &barray));
    PetscCall(VecCUDARestoreArrayWrite(x, &xarray));
    PetscCall(PetscLogGpuTimeEnd());
    PetscCall(PetscLogGpuFlops(2.0 * aij->nz - A->rmap->n));
    PetscCall(PetscDeviceContextSynchronizeIfWithBarrier_Internal(dctx));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatILUFactorNumeric_SeqAIJCUSPARSE_ILU0(Mat fact, Mat A, const MatFactorInfo *)
{
  Mat_SeqAIJCUSPARSETriFactors *fs    = (Mat_SeqAIJCUSPARSETriFactors *)fact->spptr;
  Mat_SeqAIJ                   *aij   = (Mat_SeqAIJ *)fact->data;
  Mat_SeqAIJCUSPARSE           *Acusp = (Mat_SeqAIJCUSPARSE *)A->spptr;
  CsrMatrix                    *Acsr;
  PetscInt                      m, nz;
  PetscBool                     flg;
  PetscDeviceContext            dctx;
  cudaStream_t                  stream;
  cusparseHandle_t              handle;

  PetscFunctionBegin;
  PetscCall(MatSeqAIJCUSPARSE_CUPM_t::GetSparseHandles_(&dctx, &handle, &stream));
  {
    const SparsePointerModeGuard pointer_mode{handle, CUSPARSE_POINTER_MODE_HOST};

    if (PetscDefined(USE_DEBUG)) {
      PetscCall(PetscObjectTypeCompare((PetscObject)A, MATSEQAIJCUSPARSE, &flg));
      PetscCheck(flg == PETSC_TRUE, PetscObjectComm((PetscObject)A), PETSC_ERR_GPU, "Expected MATSEQAIJCUSPARSE, but input is %s", ((PetscObject)A)->type_name);
    }

    /* Copy A's value to fact */
    m  = fact->rmap->n;
    nz = aij->nz;
    PetscCall(MatSeqAIJCUSPARSECopyToGPU(A));
    Acsr = (CsrMatrix *)Acusp->mat->mat;
    PetscCallCUDA(cudaMemcpyAsync(fs->csrVal, Acsr->values->data().get(), sizeof(PetscScalar) * nz, cudaMemcpyDeviceToDevice, stream));

    PetscCall(PetscLogGpuTimeBegin());
    /* Factorize fact inplace */
    if (m)
      PetscCallCUSPARSE(cusparseXcsrilu02(handle, m, nz, /* cusparseXcsrilu02 errors out with empty matrices (m=0) */
                                          fs->matDescr_M, fs->csrVal, fs->csrRowPtr32, fs->csrColIdx32, fs->ilu0Info_M, fs->policy_M, fs->factBuffer_M));
    if (PetscDefined(USE_DEBUG)) {
      int              numerical_zero;
      cusparseStatus_t status;
      status = cusparseXcsrilu02_zeroPivot(handle, fs->ilu0Info_M, &numerical_zero);
      PetscAssert(CUSPARSE_STATUS_ZERO_PIVOT != status, PETSC_COMM_SELF, PETSC_ERR_USER_INPUT, "Numerical zero pivot detected in csrilu02: A(%d,%d) is zero", numerical_zero, numerical_zero);
    }

#if PETSC_PKG_CUDA_VERSION_GE(12, 1, 1)
    if (fs->updatedSpSVAnalysis == PETSC_TRUE) {
      if (fs->csrVal != NULL) {
        PetscCallCUSPARSE(cusparseSpSV_updateMatrix(handle, fs->spsvDescr_L, fs->csrVal, CUSPARSE_SPSV_UPDATE_GENERAL));
        PetscCallCUSPARSE(cusparseSpSV_updateMatrix(handle, fs->spsvDescr_U, fs->csrVal, CUSPARSE_SPSV_UPDATE_GENERAL));
        if (fs->updatedTransposeSpSVAnalysis == PETSC_TRUE) {
          PetscCallCUSPARSE(cusparseSpSV_updateMatrix(handle, fs->spsvDescr_Lt, fs->csrVal, CUSPARSE_SPSV_UPDATE_GENERAL));
          PetscCallCUSPARSE(cusparseSpSV_updateMatrix(handle, fs->spsvDescr_Ut, fs->csrVal, CUSPARSE_SPSV_UPDATE_GENERAL));
        }
      }
    } else
#endif
    {
      /* cusparseSpSV_analysis() is numeric, i.e., it requires valid matrix values, therefore, we do it after cusparseXcsrilu02()
       See discussion at https://github.com/NVIDIA/CUDALibrarySamples/issues/78
      */
      PetscCallCUSPARSE(cusparseSpSV_analysis(handle, CUSPARSE_OPERATION_NON_TRANSPOSE, &PETSC_CUSPARSE_ONE, fs->spMatDescr_L, fs->dnVecDescr_X, fs->dnVecDescr_Y, cusparse_scalartype, CUSPARSE_SPSV_ALG_DEFAULT, fs->spsvDescr_L, fs->spsvBuffer_L));

      PetscCallCUSPARSE(cusparseSpSV_analysis(handle, CUSPARSE_OPERATION_NON_TRANSPOSE, &PETSC_CUSPARSE_ONE, fs->spMatDescr_U, fs->dnVecDescr_X, fs->dnVecDescr_Y, cusparse_scalartype, CUSPARSE_SPSV_ALG_DEFAULT, fs->spsvDescr_U, fs->spsvBuffer_U));

      fs->updatedSpSVAnalysis = PETSC_TRUE;
      /* L, U values have changed, reset the flag to indicate we need to redo cusparseSpSV_analysis() for transpose solve */
      fs->updatedTransposeSpSVAnalysis = PETSC_FALSE;
    }

    fact->offloadmask            = PETSC_OFFLOAD_GPU;
    fact->ops->solve             = MatSolve_SeqAIJCUSPARSE_LU; // spMatDescr_L/U uses 32-bit indices, but cusparseSpSV_solve() supports both 32 and 64. The info is encoded in cusparseSpMatDescr_t.
    fact->ops->solvetranspose    = MatSolveTranspose_SeqAIJCUSPARSE_LU;
    fact->ops->matsolve          = NULL;
    fact->ops->matsolvetranspose = NULL;
    PetscCall(PetscLogGpuTimeEnd());
    PetscCall(PetscLogGpuFlops(fs->numericFactFlops));
    PetscCall(PetscDeviceContextSynchronizeIfWithBarrier_Internal(dctx));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatILUFactorSymbolic_SeqAIJCUSPARSE_ILU0(Mat fact, Mat A, IS, IS, const MatFactorInfo *info)
{
  Mat_SeqAIJCUSPARSETriFactors *fs  = (Mat_SeqAIJCUSPARSETriFactors *)fact->spptr;
  Mat_SeqAIJ                   *aij = (Mat_SeqAIJ *)fact->data;
  PetscInt                      m, nz;
  PetscDeviceContext            dctx;
  cudaStream_t                  stream;
  cusparseHandle_t              handle;

  PetscFunctionBegin;
  PetscCall(MatSeqAIJCUSPARSE_CUPM_t::GetSparseHandles_(&dctx, &handle, &stream));
  {
    const SparsePointerModeGuard pointer_mode{handle, CUSPARSE_POINTER_MODE_HOST};

    if (PetscDefined(USE_DEBUG)) {
      PetscBool flg, diagDense;

      PetscCall(PetscObjectTypeCompare((PetscObject)A, MATSEQAIJCUSPARSE, &flg));
      PetscCheck(flg == PETSC_TRUE, PetscObjectComm((PetscObject)A), PETSC_ERR_GPU, "Expected MATSEQAIJCUSPARSE, but input is %s", ((PetscObject)A)->type_name);
      PetscCheck(A->rmap->n == A->cmap->n, PETSC_COMM_SELF, PETSC_ERR_ARG_WRONG, "Must be square matrix, rows %" PetscInt_FMT " columns %" PetscInt_FMT, A->rmap->n, A->cmap->n);
      PetscCall(MatGetDiagonalMarkers_SeqAIJ(A, NULL, &diagDense));
      PetscCheck(diagDense == PETSC_TRUE, PETSC_COMM_SELF, PETSC_ERR_ARG_WRONGSTATE, "Matrix is missing a diagonal entry");
    }

    /* Free the old stale stuff */
    PetscCall(MatSeqAIJCUSPARSETriFactors_Reset(&fs));

    /* Copy over A's meta data to fact. Note that we also allocated fact's i,j,a on host,
       but they will not be used. Allocate them just for easy debugging.
     */
    PetscCall(MatDuplicateNoCreate_SeqAIJ(fact, A, MAT_DO_NOT_COPY_VALUES, PETSC_TRUE /*malloc*/));

    fact->offloadmask            = PETSC_OFFLOAD_BOTH;
    fact->factortype             = MAT_FACTOR_ILU;
    fact->info.factor_mallocs    = 0;
    fact->info.fill_ratio_given  = info->fill;
    fact->info.fill_ratio_needed = 1.0;

    aij->row = NULL;
    aij->col = NULL;

    /* ====================================================================== */
    /* Copy A's i, j to fact and also allocate the value array of fact.       */
    /* We'll do in-place factorization on fact                                */
    /* ====================================================================== */
    const PetscInt *Ai, *Aj;

    m  = fact->rmap->n;
    nz = aij->nz;

    PetscCallCUDA(cudaMalloc((void **)&fs->csrRowPtr32, sizeof(*fs->csrRowPtr32) * (m + 1)));
    PetscCallCUDA(cudaMalloc((void **)&fs->csrColIdx32, sizeof(*fs->csrColIdx32) * nz));
    PetscCallCUDA(cudaMalloc((void **)&fs->csrVal, sizeof(*fs->csrVal) * nz));
    PetscCall(MatSeqAIJCUSPARSEGetIJ(A, PETSC_FALSE, &Ai, &Aj)); // Ai is uncompressed

    PetscCheck(nz <= INT_MAX && m <= INT_MAX, PETSC_COMM_SELF, PETSC_ERR_SUP, "nnz %" PetscInt_FMT " and rows %" PetscInt_FMT " overflow C int", nz, m);
    PetscCallThrust(thrust::transform(thrust::cuda::par.on(stream), Ai, Ai + m + 1, fs->csrRowPtr32, PetscIntToCInt()));
    PetscCallThrust(thrust::transform(thrust::cuda::par.on(stream), Aj, Aj + nz, fs->csrColIdx32, PetscIntToCInt()));

    /* ====================================================================== */
    /* Create descriptors for M, L, U                                         */
    /* ====================================================================== */
    cusparseFillMode_t fillMode;
    cusparseDiagType_t diagType;

    PetscCallCUSPARSE(cusparseCreateMatDescr(&fs->matDescr_M));
    PetscCallCUSPARSE(cusparseSetMatIndexBase(fs->matDescr_M, CUSPARSE_INDEX_BASE_ZERO));
    PetscCallCUSPARSE(cusparseSetMatType(fs->matDescr_M, CUSPARSE_MATRIX_TYPE_GENERAL));

    /* https://docs.nvidia.com/cuda/cusparse/index.html#cusparseDiagType_t
      cusparseDiagType_t: This type indicates if the matrix diagonal entries are unity. The diagonal elements are always
      assumed to be present, but if CUSPARSE_DIAG_TYPE_UNIT is passed to an API routine, then the routine assumes that
      all diagonal entries are unity and will not read or modify those entries. Note that in this case the routine
      assumes the diagonal entries are equal to one, regardless of what those entries are actually set to in memory.
    */
    fillMode = CUSPARSE_FILL_MODE_LOWER;
    diagType = CUSPARSE_DIAG_TYPE_UNIT;
    PetscCallCUSPARSE(cusparseCreateCsr(&fs->spMatDescr_L, m, m, nz, fs->csrRowPtr32, fs->csrColIdx32, fs->csrVal, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, cusparse_scalartype));
    PetscCallCUSPARSE(cusparseSpMatSetAttribute(fs->spMatDescr_L, CUSPARSE_SPMAT_FILL_MODE, &fillMode, sizeof(fillMode)));
    PetscCallCUSPARSE(cusparseSpMatSetAttribute(fs->spMatDescr_L, CUSPARSE_SPMAT_DIAG_TYPE, &diagType, sizeof(diagType)));

    fillMode = CUSPARSE_FILL_MODE_UPPER;
    diagType = CUSPARSE_DIAG_TYPE_NON_UNIT;
    PetscCallCUSPARSE(cusparseCreateCsr(&fs->spMatDescr_U, m, m, nz, fs->csrRowPtr32, fs->csrColIdx32, fs->csrVal, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, cusparse_scalartype));
    PetscCallCUSPARSE(cusparseSpMatSetAttribute(fs->spMatDescr_U, CUSPARSE_SPMAT_FILL_MODE, &fillMode, sizeof(fillMode)));
    PetscCallCUSPARSE(cusparseSpMatSetAttribute(fs->spMatDescr_U, CUSPARSE_SPMAT_DIAG_TYPE, &diagType, sizeof(diagType)));

    /* ========================================================================= */
    /* Query buffer sizes for csrilu0, SpSV and allocate buffers                 */
    /* ========================================================================= */
    PetscCallCUSPARSE(cusparseCreateCsrilu02Info(&fs->ilu0Info_M));
    if (m)
      PetscCallCUSPARSE(cusparseXcsrilu02_bufferSize(handle, m, nz, /* cusparseXcsrilu02 errors out with empty matrices (m=0) */
                                                     fs->matDescr_M, fs->csrVal, fs->csrRowPtr32, fs->csrColIdx32, fs->ilu0Info_M, &fs->factBufferSize_M));

    PetscCallCUDA(cudaMalloc((void **)&fs->X, sizeof(PetscScalar) * m));
    PetscCallCUDA(cudaMalloc((void **)&fs->Y, sizeof(PetscScalar) * m));

    PetscCallCUSPARSE(cusparseCreateDnVec(&fs->dnVecDescr_X, m, fs->X, cusparse_scalartype));
    PetscCallCUSPARSE(cusparseCreateDnVec(&fs->dnVecDescr_Y, m, fs->Y, cusparse_scalartype));

    PetscCallCUSPARSE(cusparseSpSV_createDescr(&fs->spsvDescr_L));
    PetscCallCUSPARSE(cusparseSpSV_bufferSize(handle, CUSPARSE_OPERATION_NON_TRANSPOSE, &PETSC_CUSPARSE_ONE, fs->spMatDescr_L, fs->dnVecDescr_X, fs->dnVecDescr_Y, cusparse_scalartype, CUSPARSE_SPSV_ALG_DEFAULT, fs->spsvDescr_L, &fs->spsvBufferSize_L));

    PetscCallCUSPARSE(cusparseSpSV_createDescr(&fs->spsvDescr_U));
    PetscCallCUSPARSE(cusparseSpSV_bufferSize(handle, CUSPARSE_OPERATION_NON_TRANSPOSE, &PETSC_CUSPARSE_ONE, fs->spMatDescr_U, fs->dnVecDescr_X, fs->dnVecDescr_Y, cusparse_scalartype, CUSPARSE_SPSV_ALG_DEFAULT, fs->spsvDescr_U, &fs->spsvBufferSize_U));

    /* From my experiment with the example at https://github.com/NVIDIA/CUDALibrarySamples/tree/master/cuSPARSE/bicgstab,
       and discussion at https://github.com/NVIDIA/CUDALibrarySamples/issues/77,
       spsvBuffer_L/U can not be shared (i.e., the same) for our case, but factBuffer_M can share with either of spsvBuffer_L/U.
       To save memory, we make factBuffer_M share with the bigger of spsvBuffer_L/U.
     */
    if (fs->spsvBufferSize_L > fs->spsvBufferSize_U) {
      PetscCallCUDA(cudaMalloc((void **)&fs->factBuffer_M, PetscMax(fs->spsvBufferSize_L, (size_t)fs->factBufferSize_M)));
      fs->spsvBuffer_L = fs->factBuffer_M;
      PetscCallCUDA(cudaMalloc((void **)&fs->spsvBuffer_U, fs->spsvBufferSize_U));
    } else {
      PetscCallCUDA(cudaMalloc((void **)&fs->factBuffer_M, PetscMax(fs->spsvBufferSize_U, (size_t)fs->factBufferSize_M)));
      fs->spsvBuffer_U = fs->factBuffer_M;
      PetscCallCUDA(cudaMalloc((void **)&fs->spsvBuffer_L, fs->spsvBufferSize_L));
    }

    /* ========================================================================== */
    /* Perform analysis of ilu0 on M, SpSv on L and U                             */
    /* The lower(upper) triangular part of M has the same sparsity pattern as L(U)*/
    /* ========================================================================== */
    int              structural_zero;
    cusparseStatus_t status;

    fs->policy_M = CUSPARSE_SOLVE_POLICY_USE_LEVEL;
    if (m)
      PetscCallCUSPARSE(cusparseXcsrilu02_analysis(handle, m, nz, /* cusparseXcsrilu02 errors out with empty matrices (m=0) */
                                                   fs->matDescr_M, fs->csrVal, fs->csrRowPtr32, fs->csrColIdx32, fs->ilu0Info_M, fs->policy_M, fs->factBuffer_M));
    if (PetscDefined(USE_DEBUG)) {
      /* cusparseXcsrilu02_zeroPivot() is a blocking call. It calls cudaDeviceSynchronize() to make sure all previous kernels are done. */
      status = cusparseXcsrilu02_zeroPivot(handle, fs->ilu0Info_M, &structural_zero);
      PetscCheck(CUSPARSE_STATUS_ZERO_PIVOT != status, PETSC_COMM_SELF, PETSC_ERR_USER_INPUT, "Structural zero pivot detected in csrilu02: A(%d,%d) is missing", structural_zero, structural_zero);
    }

    /* Estimate FLOPs of the numeric factorization */
    {
      Mat_SeqAIJ     *Aseq = (Mat_SeqAIJ *)A->data;
      PetscInt       *Ai, nzRow, nzLeft;
      const PetscInt *adiag;
      PetscLogDouble  flops = 0.0;

      PetscCall(MatGetDiagonalMarkers_SeqAIJ(A, &adiag, NULL));
      Ai = Aseq->i;
      for (PetscInt i = 0; i < m; i++) {
        if (Ai[i] < adiag[i] && adiag[i] < Ai[i + 1]) { /* There are nonzeros left to the diagonal of row i */
          nzRow  = Ai[i + 1] - Ai[i];
          nzLeft = adiag[i] - Ai[i];
          /* We want to eliminate nonzeros left to the diagonal one by one. Assume each time, nonzeros right
            and include the eliminated one will be updated, which incurs a multiplication and an addition.
          */
          nzLeft = (nzRow - 1) / 2;
          flops += nzLeft * (2.0 * nzRow - nzLeft + 1);
        }
      }
      fs->numericFactFlops = flops;
    }
    fact->ops->lufactornumeric = MatILUFactorNumeric_SeqAIJCUSPARSE_ILU0;
    PetscCall(PetscDeviceContextSynchronizeIfWithBarrier_Internal(dctx));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatSolve_SeqAIJCUSPARSE_ICC0(Mat fact, Vec b, Vec x)
{
  Mat_SeqAIJCUSPARSETriFactors *fs  = (Mat_SeqAIJCUSPARSETriFactors *)fact->spptr;
  Mat_SeqAIJ                   *aij = (Mat_SeqAIJ *)fact->data;
  const PetscScalar            *barray;
  PetscScalar                  *xarray;
  PetscDeviceContext            dctx;
  cusparseHandle_t              handle;

  PetscFunctionBegin;
  PetscCall(MatSeqAIJCUSPARSE_CUPM_t::GetSparseHandles_(&dctx, &handle));
  {
    const SparsePointerModeGuard pointer_mode{handle, CUSPARSE_POINTER_MODE_HOST};

    PetscCall(VecCUDAGetArrayWrite(x, &xarray));
    PetscCall(VecCUDAGetArrayRead(b, &barray));
    PetscCall(PetscLogGpuTimeBegin());

    /* Solve L*y = b */
    PetscCallCUSPARSE(cusparseDnVecSetValues(fs->dnVecDescr_X, (void *)barray));
    PetscCallCUSPARSE(cusparseDnVecSetValues(fs->dnVecDescr_Y, fs->Y));
    PetscCallCUSPARSE(cusparseSpSV_solve(handle, CUSPARSE_OPERATION_NON_TRANSPOSE, &PETSC_CUSPARSE_ONE, fs->spMatDescr_L, /* L Y = X */
                                         fs->dnVecDescr_X, fs->dnVecDescr_Y, cusparse_scalartype, CUSPARSE_SPSV_ALG_DEFAULT, fs->spsvDescr_L));

    /* Solve Lt*x = y */
    PetscCallCUSPARSE(cusparseDnVecSetValues(fs->dnVecDescr_X, xarray));
    PetscCallCUSPARSE(cusparseSpSV_solve(handle, CUSPARSE_OPERATION_TRANSPOSE, &PETSC_CUSPARSE_ONE, fs->spMatDescr_L, /* Lt X = Y */
                                         fs->dnVecDescr_Y, fs->dnVecDescr_X, cusparse_scalartype, CUSPARSE_SPSV_ALG_DEFAULT, fs->spsvDescr_Lt));

    PetscCall(VecCUDARestoreArrayRead(b, &barray));
    PetscCall(VecCUDARestoreArrayWrite(x, &xarray));

    PetscCall(PetscLogGpuTimeEnd());
    PetscCall(PetscLogGpuFlops(2.0 * aij->nz - fact->rmap->n));
    PetscCall(PetscDeviceContextSynchronizeIfWithBarrier_Internal(dctx));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatICCFactorNumeric_SeqAIJCUSPARSE_ICC0(Mat fact, Mat A, const MatFactorInfo *)
{
  Mat_SeqAIJCUSPARSETriFactors *fs    = (Mat_SeqAIJCUSPARSETriFactors *)fact->spptr;
  Mat_SeqAIJ                   *aij   = (Mat_SeqAIJ *)fact->data;
  Mat_SeqAIJCUSPARSE           *Acusp = (Mat_SeqAIJCUSPARSE *)A->spptr;
  CsrMatrix                    *Acsr;
  PetscInt                      m, nz;
  PetscBool                     flg;
  PetscDeviceContext            dctx;
  cudaStream_t                  stream;
  cusparseHandle_t              handle;

  PetscFunctionBegin;
  PetscCall(MatSeqAIJCUSPARSE_CUPM_t::GetSparseHandles_(&dctx, &handle, &stream));
  {
    const SparsePointerModeGuard pointer_mode{handle, CUSPARSE_POINTER_MODE_HOST};

    if (PetscDefined(USE_DEBUG)) {
      PetscCall(PetscObjectTypeCompare((PetscObject)A, MATSEQAIJCUSPARSE, &flg));
      PetscCheck(flg == PETSC_TRUE, PetscObjectComm((PetscObject)A), PETSC_ERR_GPU, "Expected MATSEQAIJCUSPARSE, but input is %s", ((PetscObject)A)->type_name);
    }

    /* Copy A's value to fact */
    m  = fact->rmap->n;
    nz = aij->nz;
    PetscCall(MatSeqAIJCUSPARSECopyToGPU(A));
    Acsr = (CsrMatrix *)Acusp->mat->mat;
    PetscCallCUDA(cudaMemcpyAsync(fs->csrVal, Acsr->values->data().get(), sizeof(PetscScalar) * nz, cudaMemcpyDeviceToDevice, stream));

    /* Factorize fact inplace */
    /* https://docs.nvidia.com/cuda/cusparse/index.html#csric02_solve
       csric02() only takes the lower triangular part of matrix A to perform factorization.
       The matrix type must be CUSPARSE_MATRIX_TYPE_GENERAL, the fill mode and diagonal type are ignored,
       and the strictly upper triangular part is ignored and never touched. It does not matter if A is Hermitian or not.
       In other words, from the point of view of csric02() A is Hermitian and only the lower triangular part is provided.
     */
    if (m) PetscCallCUSPARSE(cusparseXcsric02(handle, m, nz, fs->matDescr_M, fs->csrVal, fs->csrRowPtr32, fs->csrColIdx32, fs->ic0Info_M, fs->policy_M, fs->factBuffer_M));
    if (PetscDefined(USE_DEBUG)) {
      int              numerical_zero;
      cusparseStatus_t status;
      status = cusparseXcsric02_zeroPivot(handle, fs->ic0Info_M, &numerical_zero);
      PetscAssert(CUSPARSE_STATUS_ZERO_PIVOT != status, PETSC_COMM_SELF, PETSC_ERR_USER_INPUT, "Numerical zero pivot detected in csric02: A(%d,%d) is zero", numerical_zero, numerical_zero);
    }

#if PETSC_PKG_CUDA_VERSION_GE(12, 1, 1)
    if (fs->updatedSpSVAnalysis == PETSC_TRUE) {
      if (fs->csrVal != nullptr) PetscCallCUSPARSE(cusparseSpSV_updateMatrix(handle, fs->spsvDescr_L, fs->csrVal, CUSPARSE_SPSV_UPDATE_GENERAL));
      if (fs->csrVal != nullptr) PetscCallCUSPARSE(cusparseSpSV_updateMatrix(handle, fs->spsvDescr_Lt, fs->csrVal, CUSPARSE_SPSV_UPDATE_GENERAL));
    } else
#endif
    {
      PetscCallCUSPARSE(cusparseSpSV_analysis(handle, CUSPARSE_OPERATION_NON_TRANSPOSE, &PETSC_CUSPARSE_ONE, fs->spMatDescr_L, fs->dnVecDescr_X, fs->dnVecDescr_Y, cusparse_scalartype, CUSPARSE_SPSV_ALG_DEFAULT, fs->spsvDescr_L, fs->spsvBuffer_L));

      /* Note that cusparse reports this error if we use double and CUSPARSE_OPERATION_CONJUGATE_TRANSPOSE
      ** On entry to cusparseSpSV_analysis(): conjugate transpose (opA) is not supported for matA data type, current -> CUDA_R_64F
    */
      PetscCallCUSPARSE(cusparseSpSV_analysis(handle, CUSPARSE_OPERATION_TRANSPOSE, &PETSC_CUSPARSE_ONE, fs->spMatDescr_L, fs->dnVecDescr_X, fs->dnVecDescr_Y, cusparse_scalartype, CUSPARSE_SPSV_ALG_DEFAULT, fs->spsvDescr_Lt, fs->spsvBuffer_Lt));
      fs->updatedSpSVAnalysis = PETSC_TRUE;
    }

    fact->offloadmask            = PETSC_OFFLOAD_GPU;
    fact->ops->solve             = MatSolve_SeqAIJCUSPARSE_ICC0;
    fact->ops->solvetranspose    = MatSolve_SeqAIJCUSPARSE_ICC0;
    fact->ops->matsolve          = NULL;
    fact->ops->matsolvetranspose = NULL;
    PetscCall(PetscLogGpuFlops(fs->numericFactFlops));
    PetscCall(PetscDeviceContextSynchronizeIfWithBarrier_Internal(dctx));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatICCFactorSymbolic_SeqAIJCUSPARSE_ICC0(Mat fact, Mat A, IS, const MatFactorInfo *info)
{
  Mat_SeqAIJCUSPARSETriFactors *fs  = (Mat_SeqAIJCUSPARSETriFactors *)fact->spptr;
  Mat_SeqAIJ                   *aij = (Mat_SeqAIJ *)fact->data;
  PetscInt                      m, nz;
  PetscDeviceContext            dctx;
  cudaStream_t                  stream;
  cusparseHandle_t              handle;

  PetscFunctionBegin;
  PetscCall(MatSeqAIJCUSPARSE_CUPM_t::GetSparseHandles_(&dctx, &handle, &stream));
  {
    const SparsePointerModeGuard pointer_mode{handle, CUSPARSE_POINTER_MODE_HOST};

    if (PetscDefined(USE_DEBUG)) {
      PetscBool flg, diagDense;

      PetscCall(PetscObjectTypeCompare((PetscObject)A, MATSEQAIJCUSPARSE, &flg));
      PetscCheck(flg == PETSC_TRUE, PetscObjectComm((PetscObject)A), PETSC_ERR_GPU, "Expected MATSEQAIJCUSPARSE, but input is %s", ((PetscObject)A)->type_name);
      PetscCheck(A->rmap->n == A->cmap->n, PETSC_COMM_SELF, PETSC_ERR_ARG_WRONG, "Must be square matrix, rows %" PetscInt_FMT " columns %" PetscInt_FMT, A->rmap->n, A->cmap->n);
      PetscCall(MatGetDiagonalMarkers_SeqAIJ(A, NULL, &diagDense));
      PetscCheck(diagDense == PETSC_TRUE, PETSC_COMM_SELF, PETSC_ERR_ARG_WRONGSTATE, "Matrix is missing diagonal entries");
    }

    /* Free the old stale stuff */
    PetscCall(MatSeqAIJCUSPARSETriFactors_Reset(&fs));

    /* Copy over A's meta data to fact. Note that we also allocated fact's i,j,a on host,
       but they will not be used. Allocate them just for easy debugging.
     */
    PetscCall(MatDuplicateNoCreate_SeqAIJ(fact, A, MAT_DO_NOT_COPY_VALUES, PETSC_TRUE /*malloc*/));

    fact->offloadmask            = PETSC_OFFLOAD_BOTH;
    fact->factortype             = MAT_FACTOR_ICC;
    fact->info.factor_mallocs    = 0;
    fact->info.fill_ratio_given  = info->fill;
    fact->info.fill_ratio_needed = 1.0;

    aij->row = NULL;
    aij->col = NULL;

    /* ====================================================================== */
    /* Copy A's i, j to fact and also allocate the value array of fact.       */
    /* We'll do in-place factorization on fact                                */
    /* ====================================================================== */
    const PetscInt *Ai, *Aj;

    m  = fact->rmap->n;
    nz = aij->nz;

    PetscCallCUDA(cudaMalloc((void **)&fs->csrRowPtr32, sizeof(*fs->csrRowPtr32) * (m + 1)));
    PetscCallCUDA(cudaMalloc((void **)&fs->csrColIdx32, sizeof(*fs->csrColIdx32) * nz));
    PetscCallCUDA(cudaMalloc((void **)&fs->csrVal, sizeof(PetscScalar) * nz));
    PetscCall(MatSeqAIJCUSPARSEGetIJ(A, PETSC_FALSE, &Ai, &Aj)); // Ai is uncompressed

    PetscCheck(nz <= INT_MAX && m <= INT_MAX, PETSC_COMM_SELF, PETSC_ERR_SUP, "nnz %" PetscInt_FMT " and rows %" PetscInt_FMT " overflow C int", nz, m);
    PetscCallThrust(thrust::transform(thrust::cuda::par.on(stream), Ai, Ai + m + 1, fs->csrRowPtr32, PetscIntToCInt()));
    PetscCallThrust(thrust::transform(thrust::cuda::par.on(stream), Aj, Aj + nz, fs->csrColIdx32, PetscIntToCInt()));

    /* ====================================================================== */
    /* Create mat descriptors for M, L                                        */
    /* ====================================================================== */
    cusparseFillMode_t fillMode;
    cusparseDiagType_t diagType;

    PetscCallCUSPARSE(cusparseCreateMatDescr(&fs->matDescr_M));
    PetscCallCUSPARSE(cusparseSetMatIndexBase(fs->matDescr_M, CUSPARSE_INDEX_BASE_ZERO));
    PetscCallCUSPARSE(cusparseSetMatType(fs->matDescr_M, CUSPARSE_MATRIX_TYPE_GENERAL));

    /* https://docs.nvidia.com/cuda/cusparse/index.html#cusparseDiagType_t
      cusparseDiagType_t: This type indicates if the matrix diagonal entries are unity. The diagonal elements are always
      assumed to be present, but if CUSPARSE_DIAG_TYPE_UNIT is passed to an API routine, then the routine assumes that
      all diagonal entries are unity and will not read or modify those entries. Note that in this case the routine
      assumes the diagonal entries are equal to one, regardless of what those entries are actually set to in memory.
    */
    fillMode = CUSPARSE_FILL_MODE_LOWER;
    diagType = CUSPARSE_DIAG_TYPE_NON_UNIT;
    PetscCallCUSPARSE(cusparseCreateCsr(&fs->spMatDescr_L, m, m, nz, fs->csrRowPtr32, fs->csrColIdx32, fs->csrVal, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, cusparse_scalartype));
    PetscCallCUSPARSE(cusparseSpMatSetAttribute(fs->spMatDescr_L, CUSPARSE_SPMAT_FILL_MODE, &fillMode, sizeof(fillMode)));
    PetscCallCUSPARSE(cusparseSpMatSetAttribute(fs->spMatDescr_L, CUSPARSE_SPMAT_DIAG_TYPE, &diagType, sizeof(diagType)));

    /* ========================================================================= */
    /* Query buffer sizes for csric0, SpSV of L and Lt, and allocate buffers     */
    /* ========================================================================= */
    PetscCallCUSPARSE(cusparseCreateCsric02Info(&fs->ic0Info_M));
    if (m) PetscCallCUSPARSE(cusparseXcsric02_bufferSize(handle, m, nz, fs->matDescr_M, fs->csrVal, fs->csrRowPtr32, fs->csrColIdx32, fs->ic0Info_M, &fs->factBufferSize_M));

    PetscCallCUDA(cudaMalloc((void **)&fs->X, sizeof(PetscScalar) * m));
    PetscCallCUDA(cudaMalloc((void **)&fs->Y, sizeof(PetscScalar) * m));

    PetscCallCUSPARSE(cusparseCreateDnVec(&fs->dnVecDescr_X, m, fs->X, cusparse_scalartype));
    PetscCallCUSPARSE(cusparseCreateDnVec(&fs->dnVecDescr_Y, m, fs->Y, cusparse_scalartype));

    PetscCallCUSPARSE(cusparseSpSV_createDescr(&fs->spsvDescr_L));
    PetscCallCUSPARSE(cusparseSpSV_bufferSize(handle, CUSPARSE_OPERATION_NON_TRANSPOSE, &PETSC_CUSPARSE_ONE, fs->spMatDescr_L, fs->dnVecDescr_X, fs->dnVecDescr_Y, cusparse_scalartype, CUSPARSE_SPSV_ALG_DEFAULT, fs->spsvDescr_L, &fs->spsvBufferSize_L));

    PetscCallCUSPARSE(cusparseSpSV_createDescr(&fs->spsvDescr_Lt));
    PetscCallCUSPARSE(cusparseSpSV_bufferSize(handle, CUSPARSE_OPERATION_TRANSPOSE, &PETSC_CUSPARSE_ONE, fs->spMatDescr_L, fs->dnVecDescr_X, fs->dnVecDescr_Y, cusparse_scalartype, CUSPARSE_SPSV_ALG_DEFAULT, fs->spsvDescr_Lt, &fs->spsvBufferSize_Lt));

    /* To save device memory, we make the factorization buffer share with one of the solver buffer.
       See also comments in MatILUFactorSymbolic_SeqAIJCUSPARSE_ILU0().
     */
    if (fs->spsvBufferSize_L > fs->spsvBufferSize_Lt) {
      PetscCallCUDA(cudaMalloc((void **)&fs->factBuffer_M, PetscMax(fs->spsvBufferSize_L, (size_t)fs->factBufferSize_M)));
      fs->spsvBuffer_L = fs->factBuffer_M;
      PetscCallCUDA(cudaMalloc((void **)&fs->spsvBuffer_Lt, fs->spsvBufferSize_Lt));
    } else {
      PetscCallCUDA(cudaMalloc((void **)&fs->factBuffer_M, PetscMax(fs->spsvBufferSize_Lt, (size_t)fs->factBufferSize_M)));
      fs->spsvBuffer_Lt = fs->factBuffer_M;
      PetscCallCUDA(cudaMalloc((void **)&fs->spsvBuffer_L, fs->spsvBufferSize_L));
    }

    /* ========================================================================== */
    /* Perform analysis of ic0 on M                                               */
    /* The lower triangular part of M has the same sparsity pattern as L          */
    /* ========================================================================== */
    int              structural_zero;
    cusparseStatus_t status;

    fs->policy_M = CUSPARSE_SOLVE_POLICY_USE_LEVEL;
    if (m) PetscCallCUSPARSE(cusparseXcsric02_analysis(handle, m, nz, fs->matDescr_M, fs->csrVal, fs->csrRowPtr32, fs->csrColIdx32, fs->ic0Info_M, fs->policy_M, fs->factBuffer_M));
    if (PetscDefined(USE_DEBUG)) {
      /* cusparseXcsric02_zeroPivot() is a blocking call. It calls cudaDeviceSynchronize() to make sure all previous kernels are done. */
      status = cusparseXcsric02_zeroPivot(handle, fs->ic0Info_M, &structural_zero);
      PetscCheck(CUSPARSE_STATUS_ZERO_PIVOT != status, PETSC_COMM_SELF, PETSC_ERR_USER_INPUT, "Structural zero pivot detected in csric02: A(%d,%d) is missing", structural_zero, structural_zero);
    }

    /* Estimate FLOPs of the numeric factorization */
    {
      Mat_SeqAIJ    *Aseq = (Mat_SeqAIJ *)A->data;
      PetscInt      *Ai, nzRow, nzLeft;
      PetscLogDouble flops = 0.0;

      Ai = Aseq->i;
      for (PetscInt i = 0; i < m; i++) {
        nzRow = Ai[i + 1] - Ai[i];
        if (nzRow > 1) {
          /* We want to eliminate nonzeros left to the diagonal one by one. Assume each time, nonzeros right
            and include the eliminated one will be updated, which incurs a multiplication and an addition.
          */
          nzLeft = (nzRow - 1) / 2;
          flops += nzLeft * (2.0 * nzRow - nzLeft + 1);
        }
      }
      fs->numericFactFlops = flops;
    }
    fact->ops->choleskyfactornumeric = MatICCFactorNumeric_SeqAIJCUSPARSE_ICC0;
    PetscCall(PetscDeviceContextSynchronizeIfWithBarrier_Internal(dctx));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatLUFactorNumeric_SeqAIJCUSPARSE(Mat B, Mat A, const MatFactorInfo *info)
{
  // use_cpu_solve is a field in Mat_SeqAIJCUSPARSE. B, a factored matrix, uses Mat_SeqAIJCUSPARSETriFactors.
  Mat_SeqAIJCUSPARSE *cusparsestruct = static_cast<Mat_SeqAIJCUSPARSE *>(A->spptr);

  PetscFunctionBegin;
  PetscCall(MatSeqAIJCUSPARSECopyFromGPU(A));
  PetscCall(MatLUFactorNumeric_SeqAIJ(B, A, info));
  B->offloadmask = PETSC_OFFLOAD_CPU;

  if (cusparsestruct->use_cpu_solve == PETSC_FALSE) {
    B->ops->solve          = MatSolve_SeqAIJCUSPARSE_LU;
    B->ops->solvetranspose = MatSolveTranspose_SeqAIJCUSPARSE_LU;
  }
  B->ops->matsolve          = NULL;
  B->ops->matsolvetranspose = NULL;

  /* get the triangular factors */
  if (cusparsestruct->use_cpu_solve == PETSC_FALSE) PetscCall(MatSeqAIJCUSPARSEILUAnalysisAndCopyToGPU(B));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatLUFactorSymbolic_SeqAIJCUSPARSE(Mat B, Mat A, IS isrow, IS iscol, const MatFactorInfo *info)
{
  Mat_SeqAIJCUSPARSETriFactors *cusparseTriFactors = static_cast<Mat_SeqAIJCUSPARSETriFactors *>(B->spptr);

  PetscFunctionBegin;
  PetscCall(MatSeqAIJCUSPARSETriFactors_Reset(&cusparseTriFactors));
  PetscCall(MatLUFactorSymbolic_SeqAIJ(B, A, isrow, iscol, info));
  B->ops->lufactornumeric = MatLUFactorNumeric_SeqAIJCUSPARSE;
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatILUFactorSymbolic_SeqAIJCUSPARSE(Mat B, Mat A, IS isrow, IS iscol, const MatFactorInfo *info)
{
  Mat_SeqAIJCUSPARSETriFactors *cusparseTriFactors = (Mat_SeqAIJCUSPARSETriFactors *)B->spptr;

  PetscFunctionBegin;
  PetscBool row_identity = PETSC_FALSE, col_identity = PETSC_FALSE;
  if (info->factoronhost == PETSC_FALSE) {
    PetscCall(ISIdentity(isrow, &row_identity));
    PetscCall(ISIdentity(iscol, &col_identity));
  }
  if (!info->levels && row_identity == PETSC_TRUE && col_identity == PETSC_TRUE) {
    PetscCall(MatILUFactorSymbolic_SeqAIJCUSPARSE_ILU0(B, A, isrow, iscol, info));
  } else {
    PetscCall(MatSeqAIJCUSPARSETriFactors_Reset(&cusparseTriFactors));
    PetscCall(MatILUFactorSymbolic_SeqAIJ(B, A, isrow, iscol, info));
    B->ops->lufactornumeric = MatLUFactorNumeric_SeqAIJCUSPARSE;
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatICCFactorSymbolic_SeqAIJCUSPARSE(Mat B, Mat A, IS perm, const MatFactorInfo *info)
{
  Mat_SeqAIJCUSPARSETriFactors *cusparseTriFactors = (Mat_SeqAIJCUSPARSETriFactors *)B->spptr;

  PetscFunctionBegin;
  PetscBool perm_identity = PETSC_FALSE;
  if (info->factoronhost == PETSC_FALSE) PetscCall(ISIdentity(perm, &perm_identity));
  if (!info->levels && perm_identity == PETSC_TRUE) {
    PetscCall(MatICCFactorSymbolic_SeqAIJCUSPARSE_ICC0(B, A, perm, info));
  } else {
    PetscCall(MatSeqAIJCUSPARSETriFactors_Reset(&cusparseTriFactors));
    PetscCall(MatICCFactorSymbolic_SeqAIJ(B, A, perm, info));
    B->ops->choleskyfactornumeric = MatCholeskyFactorNumeric_SeqAIJCUSPARSE;
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatCholeskyFactorSymbolic_SeqAIJCUSPARSE(Mat B, Mat A, IS perm, const MatFactorInfo *info)
{
  Mat_SeqAIJCUSPARSETriFactors *cusparseTriFactors = (Mat_SeqAIJCUSPARSETriFactors *)B->spptr;

  PetscFunctionBegin;
  PetscCall(MatSeqAIJCUSPARSETriFactors_Reset(&cusparseTriFactors));
  PetscCall(MatCholeskyFactorSymbolic_SeqAIJ(B, A, perm, info));
  B->ops->choleskyfactornumeric = MatCholeskyFactorNumeric_SeqAIJCUSPARSE;
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatFactorGetSolverType_seqaij_cusparse(Mat, MatSolverType *type)
{
  PetscFunctionBegin;
  *type = MATSOLVERCUSPARSE;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*MC
  MATSOLVERCUSPARSE = "cusparse" - A matrix type providing triangular solvers for seq matrices
  on a single GPU of type, `MATSEQAIJCUSPARSE`. Currently supported
  algorithms are ILU(k) and ICC(k). Typically, deeper factorizations (larger k) results in poorer
  performance in the triangular solves. Full LU, and Cholesky decompositions can be solved through the
  CuSPARSE triangular solve algorithm. However, the performance can be quite poor and thus these
  algorithms are not recommended. This class does NOT support direct solver operations.

  Level: beginner

.seealso: [](ch_matrices), `Mat`, `MATSEQAIJCUSPARSE`, `PCFactorSetMatSolverType()`, `MatSolverType`, `MatCreateSeqAIJCUSPARSE()`,
          `MATAIJCUSPARSE`, `MatCreateAIJCUSPARSE()`, `MatCUSPARSESetFormat()`, `MatCUSPARSEStorageFormat`, `MatCUSPARSEFormatOperation`
M*/

PETSC_EXTERN PetscErrorCode MatGetFactor_seqaijcusparse_cusparse(Mat A, MatFactorType ftype, Mat *B)
{
  PetscInt n = A->rmap->n;

  PetscFunctionBegin;
  PetscCall(MatCreate(PetscObjectComm((PetscObject)A), B));
  PetscCall(MatSetSizes(*B, n, n, n, n));
  (*B)->factortype = ftype; // factortype makes MatSetType() allocate spptr of type Mat_SeqAIJCUSPARSETriFactors
  PetscCall(MatSetType(*B, MATSEQAIJCUSPARSE));

  if (A->boundtocpu == PETSC_TRUE && A->bindingpropagates == PETSC_TRUE) PetscCall(MatBindToCPU(*B, PETSC_TRUE));
  if (ftype == MAT_FACTOR_LU || ftype == MAT_FACTOR_ILU || ftype == MAT_FACTOR_ILUDT) {
    PetscCall(MatSetBlockSizesFromMats(*B, A, A));
    if (A->boundtocpu == PETSC_FALSE) {
      (*B)->ops->ilufactorsymbolic = MatILUFactorSymbolic_SeqAIJCUSPARSE;
      (*B)->ops->lufactorsymbolic  = MatLUFactorSymbolic_SeqAIJCUSPARSE;
    } else {
      (*B)->ops->ilufactorsymbolic = MatILUFactorSymbolic_SeqAIJ;
      (*B)->ops->lufactorsymbolic  = MatLUFactorSymbolic_SeqAIJ;
    }
    PetscCall(PetscStrallocpy(MATORDERINGND, (char **)&(*B)->preferredordering[MAT_FACTOR_LU]));
    PetscCall(PetscStrallocpy(MATORDERINGNATURAL, (char **)&(*B)->preferredordering[MAT_FACTOR_ILU]));
    PetscCall(PetscStrallocpy(MATORDERINGNATURAL, (char **)&(*B)->preferredordering[MAT_FACTOR_ILUDT]));
  } else if (ftype == MAT_FACTOR_CHOLESKY || ftype == MAT_FACTOR_ICC) {
    if (A->boundtocpu == PETSC_FALSE) {
      (*B)->ops->iccfactorsymbolic      = MatICCFactorSymbolic_SeqAIJCUSPARSE;
      (*B)->ops->choleskyfactorsymbolic = MatCholeskyFactorSymbolic_SeqAIJCUSPARSE;
    } else {
      (*B)->ops->iccfactorsymbolic      = MatICCFactorSymbolic_SeqAIJ;
      (*B)->ops->choleskyfactorsymbolic = MatCholeskyFactorSymbolic_SeqAIJ;
    }
    PetscCall(PetscStrallocpy(MATORDERINGND, (char **)&(*B)->preferredordering[MAT_FACTOR_CHOLESKY]));
    PetscCall(PetscStrallocpy(MATORDERINGNATURAL, (char **)&(*B)->preferredordering[MAT_FACTOR_ICC]));
  } else SETERRQ(PETSC_COMM_SELF, PETSC_ERR_SUP, "Factor type not supported for CUSPARSE Matrix Types");

  PetscCall(MatSeqAIJSetPreallocation(*B, MAT_SKIP_ALLOCATION, NULL));
  (*B)->canuseordering = PETSC_TRUE;
  PetscCall(PetscObjectComposeFunction((PetscObject)*B, "MatFactorGetSolverType_C", MatFactorGetSolverType_seqaij_cusparse));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatSeqAIJCUSPARSECopyFromGPU(Mat A)
{
  Mat_SeqAIJ                   *a    = (Mat_SeqAIJ *)A->data;
  Mat_SeqAIJCUSPARSE           *cusp = (Mat_SeqAIJCUSPARSE *)A->spptr;
  Mat_SeqAIJCUSPARSETriFactors *fs   = (Mat_SeqAIJCUSPARSETriFactors *)A->spptr;
  PetscDeviceContext            dctx;
  cudaStream_t                  stream;

  PetscFunctionBegin;
  PetscCall(MatSeqAIJCUSPARSE_CUPM_t::GetHandles_(&dctx, &stream));
  if (A->offloadmask == PETSC_OFFLOAD_GPU) {
    PetscCall(PetscLogEventBegin(MAT_CUSPARSECopyFromGPU, A, 0, 0, 0));
    if (A->factortype == MAT_FACTOR_NONE) {
      CsrMatrix *matrix = (CsrMatrix *)cusp->mat->mat;
      PetscCallCUDA(cudaMemcpyAsync(a->a, matrix->values->data().get(), a->nz * sizeof(PetscScalar), cudaMemcpyDeviceToHost, stream));
    } else if (fs->csrVal != nullptr) {
      /* We have a factorized matrix on device and are able to copy it to host */
      PetscCallCUDA(cudaMemcpyAsync(a->a, fs->csrVal, a->nz * sizeof(PetscScalar), cudaMemcpyDeviceToHost, stream));
    } else SETERRQ(PETSC_COMM_SELF, PETSC_ERR_SUP, "No support for copying this type of factorized matrix from device to host");
    PetscCall(PetscDeviceContextSynchronize(dctx));
    PetscCall(PetscLogGpuToCpu(a->nz * sizeof(PetscScalar)));
    PetscCall(PetscLogEventEnd(MAT_CUSPARSECopyFromGPU, A, 0, 0, 0));
    A->offloadmask = PETSC_OFFLOAD_BOTH;
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatSeqAIJGetArray_SeqAIJCUSPARSE(Mat A, PetscScalar *array[])
{
  return MatSeqAIJCUSPARSE_CUPM_t::SeqAIJGetArray(A, array);
}

static PetscErrorCode MatSeqAIJRestoreArray_SeqAIJCUSPARSE(Mat A, PetscScalar *array[])
{
  return MatSeqAIJCUSPARSE_CUPM_t::SeqAIJRestoreArray(A, array);
}

static PetscErrorCode MatSeqAIJGetArrayRead_SeqAIJCUSPARSE(Mat A, const PetscScalar *array[])
{
  return MatSeqAIJCUSPARSE_CUPM_t::SeqAIJGetArrayRead(A, array);
}

static PetscErrorCode MatSeqAIJRestoreArrayRead_SeqAIJCUSPARSE(Mat A, const PetscScalar *array[])
{
  return MatSeqAIJCUSPARSE_CUPM_t::SeqAIJRestoreArrayRead(A, array);
}

static PetscErrorCode MatSeqAIJGetArrayWrite_SeqAIJCUSPARSE(Mat A, PetscScalar *array[])
{
  return MatSeqAIJCUSPARSE_CUPM_t::SeqAIJGetArrayWrite(A, array);
}

static PetscErrorCode MatSeqAIJRestoreArrayWrite_SeqAIJCUSPARSE(Mat A, PetscScalar *array[])
{
  return MatSeqAIJCUSPARSE_CUPM_t::SeqAIJRestoreArrayWrite(A, array);
}

static PetscErrorCode MatSeqAIJGetCSRAndMemType_SeqAIJCUSPARSE(Mat A, const PetscInt **i, const PetscInt **j, PetscScalar **a, PetscMemType *mtype)
{
  Mat_SeqAIJCUSPARSE *cusp;
  CsrMatrix          *matrix;

  PetscFunctionBegin;
  PetscCall(MatSeqAIJCUSPARSECopyToGPU(A));
  PetscCheck(A->factortype == MAT_FACTOR_NONE, PetscObjectComm((PetscObject)A), PETSC_ERR_ARG_WRONGSTATE, "Not for factored matrix");
  cusp = static_cast<Mat_SeqAIJCUSPARSE *>(A->spptr);
  PetscCheck(cusp != NULL, PetscObjectComm((PetscObject)A), PETSC_ERR_ARG_WRONGSTATE, "cusp is NULL");
  matrix = (CsrMatrix *)cusp->mat->mat;

  if (i != nullptr) *i = matrix->row_offsets->data().get();
  if (j != nullptr) *j = matrix->column_indices->data().get();
  if (a != nullptr) *a = matrix->values->data().get();
  if (mtype != nullptr) *mtype = PETSC_MEMTYPE_CUDA;
  PetscFunctionReturn(PETSC_SUCCESS);
}

PETSC_INTERN PetscErrorCode MatSeqAIJCUSPARSECopyToGPU(Mat A)
{
  Mat_SeqAIJCUSPARSE           *cusparsestruct = (Mat_SeqAIJCUSPARSE *)A->spptr;
  Mat_SeqAIJCUSPARSEMultStruct *matstruct      = cusparsestruct->mat;
  Mat_SeqAIJ                   *a              = (Mat_SeqAIJ *)A->data;
  PetscInt                      m              = A->rmap->n, *ii, *ridx, tmp;
  PetscBool                     both           = PETSC_TRUE;
  PetscDeviceContext            dctx;
  cudaStream_t                  stream;

  PetscFunctionBegin;
  PetscCall(MatSeqAIJCUSPARSE_CUPM_t::GetHandles_(&dctx, &stream));
  PetscCheck(A->boundtocpu == PETSC_FALSE, PETSC_COMM_SELF, PETSC_ERR_GPU, "Cannot copy to GPU");
  if (A->offloadmask == PETSC_OFFLOAD_UNALLOCATED || A->offloadmask == PETSC_OFFLOAD_CPU) {
    if (A->nonzerostate == cusparsestruct->nonzerostate && cusparsestruct->format == MAT_CUSPARSE_CSR) { /* Copy values only */
      CsrMatrix *matrix;
      matrix = (CsrMatrix *)cusparsestruct->mat->mat;

      PetscCheck(!a->nz || a->a != nullptr, PETSC_COMM_SELF, PETSC_ERR_GPU, "Missing CSR values");
      PetscCall(PetscLogEventBegin(MAT_CUSPARSECopyToGPU, A, 0, 0, 0));
      PetscCallCUDA(cudaMemcpyAsync(matrix->values->data().get(), a->a, a->nz * sizeof(PetscScalar), cudaMemcpyHostToDevice, stream));
      PetscCall(PetscDeviceContextSynchronize(dctx));
      PetscCall(PetscLogCpuToGpu(a->nz * sizeof(PetscScalar)));
      PetscCall(PetscLogEventEnd(MAT_CUSPARSECopyToGPU, A, 0, 0, 0));
      PetscCall(MatSeqAIJCUSPARSEInvalidateTranspose(A, PETSC_FALSE));
    } else {
      PetscInt nnz;
      PetscCall(PetscLogEventBegin(MAT_CUSPARSECopyToGPU, A, 0, 0, 0));
      PetscCall(MatSeqAIJCUSPARSEMultStruct_Destroy(&cusparsestruct->mat, cusparsestruct->format));
      PetscCall(MatSeqAIJCUSPARSEInvalidateTranspose(A, PETSC_TRUE));
      delete cusparsestruct->workVector;
      delete cusparsestruct->rowoffsets_gpu;
      cusparsestruct->workVector     = NULL;
      cusparsestruct->rowoffsets_gpu = NULL;
      try {
        if (a->compressedrow.use == PETSC_TRUE) {
          m    = a->compressedrow.nrows;
          ii   = a->compressedrow.i;
          ridx = a->compressedrow.rindex;
        } else {
          m    = A->rmap->n;
          ii   = a->i;
          ridx = NULL;
        }
        PetscCheck(ii != nullptr, PETSC_COMM_SELF, PETSC_ERR_GPU, "Missing CSR row data");
        if (a->a == nullptr) {
          nnz  = ii[m];
          both = PETSC_FALSE;
        } else nnz = a->nz;
        PetscCheck(!nnz || a->j != nullptr, PETSC_COMM_SELF, PETSC_ERR_GPU, "Missing CSR column data");

        /* create cusparse matrix */
        cusparsestruct->nrows = m;
        matstruct             = new Mat_SeqAIJCUSPARSEMultStruct;
        PetscCallCUSPARSE(cusparseCreateMatDescr(&matstruct->descr));
        PetscCallCUSPARSE(cusparseSetMatIndexBase(matstruct->descr, CUSPARSE_INDEX_BASE_ZERO));
        PetscCallCUSPARSE(cusparseSetMatType(matstruct->descr, CUSPARSE_MATRIX_TYPE_GENERAL));

        PetscCallCUDA(cudaMalloc((void **)&matstruct->alpha_one, sizeof(PetscScalar)));
        PetscCallCUDA(cudaMalloc((void **)&matstruct->beta_zero, sizeof(PetscScalar)));
        PetscCallCUDA(cudaMalloc((void **)&matstruct->beta_one, sizeof(PetscScalar)));
        PetscCallCUDA(cudaMemcpyAsync(matstruct->alpha_one, &PETSC_CUSPARSE_ONE, sizeof(PetscScalar), cudaMemcpyHostToDevice, stream));
        PetscCallCUDA(cudaMemcpyAsync(matstruct->beta_zero, &PETSC_CUSPARSE_ZERO, sizeof(PetscScalar), cudaMemcpyHostToDevice, stream));
        PetscCallCUDA(cudaMemcpyAsync(matstruct->beta_one, &PETSC_CUSPARSE_ONE, sizeof(PetscScalar), cudaMemcpyHostToDevice, stream));

        /* Build a hybrid/ellpack matrix if this option is chosen for the storage */
        if (cusparsestruct->format == MAT_CUSPARSE_CSR) {
          /* set the matrix */
          CsrMatrix *mat   = new CsrMatrix;
          mat->num_rows    = m;
          mat->num_cols    = A->cmap->n;
          mat->num_entries = nnz;
#if THRUST_VERSION >= 300100
          PetscCallCXX(mat->row_offsets = new THRUSTINTARRAY(m + 1, thrust::default_init));
          PetscCallCXX(mat->column_indices = new THRUSTINTARRAY(nnz, thrust::default_init));
          if (a->a != nullptr) PetscCallCXX(mat->values = new THRUSTARRAY(nnz, thrust::default_init));
          else PetscCallCXX(mat->values = new THRUSTARRAY(nnz));
#else
          PetscCallCXX(mat->row_offsets = new THRUSTINTARRAY(m + 1));
          PetscCallCXX(mat->column_indices = new THRUSTINTARRAY(nnz));
          PetscCallCXX(mat->values = new THRUSTARRAY(nnz));
#endif
          PetscCallCUDA(cudaMemcpyAsync(mat->row_offsets->data().get(), ii, (m + 1) * sizeof(*ii), cudaMemcpyHostToDevice, stream));
          PetscCallCUDA(cudaMemcpyAsync(mat->column_indices->data().get(), a->j, (nnz) * sizeof(*a->j), cudaMemcpyHostToDevice, stream));
          if (a->a != nullptr) PetscCallCUDA(cudaMemcpyAsync(mat->values->data().get(), a->a, (nnz) * sizeof(*a->a), cudaMemcpyHostToDevice, stream));

          /* assign the pointer */
          matstruct->mat = mat;
          if (mat->num_rows) { /* cusparse errors on empty matrices! */
            PetscCallCUSPARSE(cusparseCreateCsr(&matstruct->matDescr, mat->num_rows, mat->num_cols, mat->num_entries, mat->row_offsets->data().get(), mat->column_indices->data().get(), mat->values->data().get(), csrRowOffsetsType, csrColIndType, CUSPARSE_INDEX_BASE_ZERO, cusparse_scalartype));
          }
        } else if (cusparsestruct->format == MAT_CUSPARSE_ELL || cusparsestruct->format == MAT_CUSPARSE_HYB) {
          SETERRQ(PETSC_COMM_SELF, PETSC_ERR_SUP, "MAT_CUSPARSE_ELL and MAT_CUSPARSE_HYB are not supported since CUDA-11.0");
        }

        /* assign the compressed row indices */
        if (a->compressedrow.use == PETSC_TRUE) {
#if THRUST_VERSION >= 300100
          PetscCallCXX(cusparsestruct->workVector = new THRUSTARRAY(m, thrust::default_init));
          PetscCallCXX(matstruct->cprowIndices = new THRUSTINTARRAY(m, thrust::default_init));
#else
          PetscCallCXX(cusparsestruct->workVector = new THRUSTARRAY(m));
          PetscCallCXX(matstruct->cprowIndices = new THRUSTINTARRAY(m));
#endif
          PetscCallCUDA(cudaMemcpyAsync(matstruct->cprowIndices->data().get(), ridx, (m) * sizeof(*ridx), cudaMemcpyHostToDevice, stream));
          tmp = m;
        } else {
          cusparsestruct->workVector = NULL;
          matstruct->cprowIndices    = NULL;
          tmp                        = 0;
        }
        PetscCall(PetscLogCpuToGpu(((m + 1) + (a->nz)) * sizeof(int) + tmp * sizeof(PetscInt) + (3 + (a->nz)) * sizeof(PetscScalar)));

        /* assign the pointer */
        cusparsestruct->mat = matstruct;
      } catch (char *ex) {
        SETERRQ(PETSC_COMM_SELF, PETSC_ERR_LIB, "CUSPARSE error: %s", ex);
      }
      PetscCall(PetscDeviceContextSynchronize(dctx));
      PetscCall(PetscLogEventEnd(MAT_CUSPARSECopyToGPU, A, 0, 0, 0));
      cusparsestruct->nonzerostate = A->nonzerostate;
    }
    if (both == PETSC_TRUE) A->offloadmask = PETSC_OFFLOAD_BOTH;
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

struct VecCUDAPlusEquals {
  template <typename Tuple>
  __host__ __device__ void operator()(Tuple t)
  {
    thrust::get<1>(t) = thrust::get<1>(t) + thrust::get<0>(t);
  }
};

struct VecCUDAEquals {
  template <typename Tuple>
  __host__ __device__ void operator()(Tuple t)
  {
    thrust::get<1>(t) = thrust::get<0>(t);
  }
};

struct VecCUDAEqualsReverse {
  template <typename Tuple>
  __host__ __device__ void operator()(Tuple t)
  {
    thrust::get<0>(t) = thrust::get<1>(t);
  }
};

struct MatProductCtx_MatMatCusparse {
  PetscBool      cisdense;
  PetscScalar   *Bt;
  Mat            X;
  PetscBool      reusesym; /* Cusparse does not have split symbolic and numeric phases for sparse matmat operations */
  PetscLogDouble flops;
  CsrMatrix     *Bcsr;

  cusparseSpMatDescr_t  matSpBDescr;
  cusparseSpMatDescr_t  matSpADescr;
  PetscObjectId         Aid;
  PetscObjectState      Anonzerostate;
  const void           *Arowptr, *Acolidx;
  PetscInt              Brows, Bcols, Crows, Ccols;
  cusparseOperation_t   opA, opB;
  cusparseSpMMAlg_t     spmmAlg;
  PetscBool             initialized;
  cusparseDnMatDescr_t  matBDescr;
  cusparseDnMatDescr_t  matCDescr;
  PetscInt              Blda, Clda; /* Record leading dimensions of B and C here to detect changes*/
  void                 *dBuffer4;
  void                 *dBuffer5;
  size_t                mmBufferSize;
  void                 *mmBuffer;
  void                 *mmBuffer2; /* SpGEMM WorkEstimation buffer */
  cusparseSpGEMMDescr_t spgemmDesc;
};

static PetscErrorCode MatProductCtxDestroy_MatMatCusparse(PetscCtxRt data)
{
  MatProductCtx_MatMatCusparse *mmdata = *(MatProductCtx_MatMatCusparse **)data;

  PetscFunctionBegin;
  PetscCallCUDA(cudaFree(mmdata->Bt));
  delete mmdata->Bcsr;
  if (mmdata->matSpADescr != NULL) PetscCallCUSPARSE(cusparseDestroySpMat(mmdata->matSpADescr));
  if (mmdata->matSpBDescr != nullptr) PetscCallCUSPARSE(cusparseDestroySpMat(mmdata->matSpBDescr));
  if (mmdata->matBDescr != nullptr) PetscCallCUSPARSE(cusparseDestroyDnMat(mmdata->matBDescr));
  if (mmdata->matCDescr != nullptr) PetscCallCUSPARSE(cusparseDestroyDnMat(mmdata->matCDescr));
  if (mmdata->spgemmDesc != nullptr) PetscCallCUSPARSE(cusparseSpGEMM_destroyDescr(mmdata->spgemmDesc));
  PetscCallCUDA(cudaFree(mmdata->dBuffer4));
  PetscCallCUDA(cudaFree(mmdata->dBuffer5));
  PetscCallCUDA(cudaFree(mmdata->mmBuffer));
  PetscCallCUDA(cudaFree(mmdata->mmBuffer2));
  PetscCall(MatDestroy(&mmdata->X));
  PetscCall(PetscFree(mmdata));
  PetscFunctionReturn(PETSC_SUCCESS);
}

#include <../src/mat/impls/dense/seq/dense.h> // MatMatMultNumeric_SeqDenseCUDA_SeqDenseCUDA_Internal()

static PetscErrorCode MatProductNumeric_SeqAIJCUSPARSE_SeqDENSECUDA(Mat C)
{
  Mat_Product                  *product = C->product;
  Mat                           A, B;
  PetscInt                      m, n, blda, clda, brows, bcols;
  PetscInt                     *arowptr, *acolidx;
  PetscBool                     flg, biscuda, compressed;
  PetscObjectId                 aid;
  PetscObjectState              anonzerostate;
  Mat_SeqAIJ                   *a;
  Mat_SeqAIJCUSPARSE           *cusp;
  cusparseOperation_t           opA, opB;
  const PetscScalar            *barray;
  PetscScalar                  *carray;
  MatProductCtx_MatMatCusparse *mmdata;
  Mat_SeqAIJCUSPARSEMultStruct *mat;
  CsrMatrix                    *csrmat;
  PetscDeviceContext            dctx;
  cudaStream_t                  stream;
  cusparseHandle_t              handle;

  PetscFunctionBegin;
  PetscCall(MatSeqAIJCUSPARSE_CUPM_t::GetSparseHandles_(&dctx, &handle, &stream));
  {
    const SparsePointerModeGuard pointer_mode{handle, CUSPARSE_POINTER_MODE_DEVICE};

    MatCheckProduct(C, 1);
    PetscCheck(C->product->data != nullptr, PetscObjectComm((PetscObject)C), PETSC_ERR_GPU, "Product data empty");
    mmdata = (MatProductCtx_MatMatCusparse *)product->data;
    A      = product->A;
    B      = product->B;
    PetscCall(PetscObjectTypeCompare((PetscObject)A, MATSEQAIJCUSPARSE, &flg));
    PetscCheck(flg == PETSC_TRUE, PetscObjectComm((PetscObject)A), PETSC_ERR_GPU, "Not for type %s", ((PetscObject)A)->type_name);
    /* currently CopyToGpu does not copy if the matrix is bound to CPU
       Instead of silently accepting the wrong answer, I prefer to raise the error */
    PetscCheck(A->boundtocpu == PETSC_FALSE, PetscObjectComm((PetscObject)A), PETSC_ERR_ARG_WRONG, "Cannot bind to CPU a CUSPARSE matrix between MatProductSymbolic and MatProductNumeric phases");
    PetscCall(MatSeqAIJCUSPARSECopyToGPU(A));
    a    = (Mat_SeqAIJ *)A->data;
    cusp = (Mat_SeqAIJCUSPARSE *)A->spptr;
    switch (product->type) {
    case MATPRODUCT_AB:
    case MATPRODUCT_PtAP:
      mat = cusp->mat;
      opA = CUSPARSE_OPERATION_NON_TRANSPOSE;
      m   = A->rmap->n;
      n   = B->cmap->n;
      break;
    case MATPRODUCT_AtB:
      if (A->form_explicit_transpose == PETSC_FALSE) {
        mat = cusp->mat;
        opA = CUSPARSE_OPERATION_TRANSPOSE;
      } else {
        PetscCall(MatSeqAIJCUSPARSEFormExplicitTranspose(A));
        mat = cusp->matTranspose;
        opA = CUSPARSE_OPERATION_NON_TRANSPOSE;
      }
      m = A->cmap->n;
      n = B->cmap->n;
      break;
    case MATPRODUCT_ABt:
    case MATPRODUCT_RARt:
      mat = cusp->mat;
      opA = CUSPARSE_OPERATION_NON_TRANSPOSE;
      m   = A->rmap->n;
      n   = B->rmap->n;
      break;
    default:
      SETERRQ(PetscObjectComm((PetscObject)C), PETSC_ERR_GPU, "Unsupported product type %s", MatProductTypes[product->type]);
    }
    PetscCheck(mat != nullptr, PetscObjectComm((PetscObject)C), PETSC_ERR_GPU, "Missing Mat_SeqAIJCUSPARSEMultStruct");
    csrmat = (CsrMatrix *)mat->mat;
    /* when the rows of A are compressed on the device, csrmat holds only the nonempty rows of A, so the
       SpMM descriptor below must be built with the full row offsets instead of those of csrmat */
    compressed = (PetscBool)(mat->cprowIndices != NULL);
    /* if the user passed a CPU matrix, copy the data to the GPU */
    PetscCall(PetscObjectTypeCompare((PetscObject)B, MATSEQDENSECUDA, &biscuda));
    if (biscuda == PETSC_FALSE) PetscCall(MatConvert(B, MATSEQDENSECUDA, MAT_INPLACE_MATRIX, &B));
    PetscCall(MatDenseGetArrayReadAndMemType(B, &barray, nullptr));

    PetscCall(MatDenseGetLDA(B, &blda));
    PetscCall(MatGetSize(B, &brows, &bcols));
    if (product->type == MATPRODUCT_RARt || product->type == MATPRODUCT_PtAP) {
      PetscCall(MatDenseGetArrayWriteAndMemType(mmdata->X, &carray, nullptr));
      PetscCall(MatDenseGetLDA(mmdata->X, &clda));
    } else {
      PetscCall(MatDenseGetArrayWriteAndMemType(C, &carray, nullptr));
      PetscCall(MatDenseGetLDA(C, &clda));
    }

    PetscCall(PetscLogGpuTimeBegin());
    opB = (product->type == MATPRODUCT_ABt || product->type == MATPRODUCT_RARt) ? CUSPARSE_OPERATION_TRANSPOSE : CUSPARSE_OPERATION_NON_TRANSPOSE;
    if (compressed == PETSC_TRUE && cusp->rowoffsets_gpu == NULL) {
#if THRUST_VERSION >= 300100
      PetscCallCXX(cusp->rowoffsets_gpu = new THRUSTINTARRAY(A->rmap->n + 1, thrust::default_init));
#else
      PetscCallCXX(cusp->rowoffsets_gpu = new THRUSTINTARRAY(A->rmap->n + 1));
#endif
      PetscCallCUDA(cudaMemcpyAsync(cusp->rowoffsets_gpu->data().get(), a->i, (A->rmap->n + 1) * sizeof(*a->i), cudaMemcpyHostToDevice, stream));
      PetscCall(PetscDeviceContextSynchronize(dctx));
      PetscCall(PetscLogCpuToGpu((A->rmap->n + 1) * sizeof(PetscInt)));
    }
    arowptr = compressed == PETSC_TRUE ? cusp->rowoffsets_gpu->data().get() : csrmat->row_offsets->data().get();
    acolidx = csrmat->column_indices->data().get();
    PetscCall(PetscObjectGetId((PetscObject)A, &aid));
    PetscCall(MatGetNonzeroState(A, &anonzerostate));

    if (mmdata->initialized == PETSC_FALSE || mmdata->Aid != aid || mmdata->Anonzerostate != anonzerostate || mmdata->Arowptr != arowptr || mmdata->Acolidx != acolidx || mmdata->opA != opA || mmdata->opB != opB || mmdata->spmmAlg != cusp->spmmAlg ||
        mmdata->Blda != blda || mmdata->Clda != clda || mmdata->Brows != brows || mmdata->Bcols != bcols || mmdata->Crows != m || mmdata->Ccols != n) {
      mmdata->initialized = PETSC_FALSE;
      if (mmdata->matSpADescr != NULL) {
        PetscCallCUSPARSE(cusparseDestroySpMat(mmdata->matSpADescr));
        mmdata->matSpADescr = NULL;
      }
      if (mmdata->matBDescr != NULL && (mmdata->Blda != blda || mmdata->Brows != brows || mmdata->Bcols != bcols)) {
        PetscCallCUSPARSE(cusparseDestroyDnMat(mmdata->matBDescr));
        mmdata->matBDescr = NULL;
      }
      if (mmdata->matBDescr == nullptr) {
        PetscCallCUSPARSE(cusparseCreateDnMat(&mmdata->matBDescr, brows, bcols, blda, (void *)barray, cusparse_scalartype, CUSPARSE_ORDER_COL));
        mmdata->Blda  = blda;
        mmdata->Brows = brows;
        mmdata->Bcols = bcols;
      }

      if (mmdata->matCDescr != NULL && (mmdata->Clda != clda || mmdata->Crows != m || mmdata->Ccols != n)) {
        PetscCallCUSPARSE(cusparseDestroyDnMat(mmdata->matCDescr));
        mmdata->matCDescr = NULL;
      }
      if (mmdata->matCDescr == nullptr) { /* matCDescr is for C or mmdata->X */
        PetscCallCUSPARSE(cusparseCreateDnMat(&mmdata->matCDescr, m, n, clda, (void *)carray, cusparse_scalartype, CUSPARSE_ORDER_COL));
        mmdata->Clda  = clda;
        mmdata->Crows = m;
        mmdata->Ccols = n;
      }
    }
    PetscCallCUSPARSE(cusparseDnMatSetValues(mmdata->matBDescr, (void *)barray));
    PetscCallCUSPARSE(cusparseDnMatSetValues(mmdata->matCDescr, (void *)carray));
    if (mmdata->initialized == PETSC_FALSE) {
      const PetscInt rows = compressed == PETSC_TRUE ? A->rmap->n : csrmat->num_rows;
      size_t         mmBufferSize;

      PetscCallCUSPARSE(cusparseCreateCsr(&mmdata->matSpADescr, rows, csrmat->num_cols, csrmat->num_entries, arowptr, acolidx, csrmat->values->data().get(), csrRowOffsetsType, csrColIndType, CUSPARSE_INDEX_BASE_ZERO, cusparse_scalartype));
      PetscCallCUSPARSE(cusparseSpMM_bufferSize(handle, opA, opB, mat->alpha_one, mmdata->matSpADescr, mmdata->matBDescr, mat->beta_zero, mmdata->matCDescr, cusparse_scalartype, cusp->spmmAlg, &mmBufferSize));

      if (mmdata->mmBufferSize < mmBufferSize) {
        PetscCallCUDA(cudaFree(mmdata->mmBuffer));
        mmdata->mmBuffer     = NULL;
        mmdata->mmBufferSize = 0;
        PetscCallCUDA(cudaMalloc(&mmdata->mmBuffer, mmBufferSize));
        mmdata->mmBufferSize = mmBufferSize;
      }

#if PETSC_PKG_CUDA_VERSION_GE(12, 4, 0) // the _preprocess was added in 11.2.1, but PETSc worked without it until 12.4.0
      PetscCallCUSPARSE(cusparseSpMM_preprocess(handle, opA, opB, mat->alpha_one, mmdata->matSpADescr, mmdata->matBDescr, mat->beta_zero, mmdata->matCDescr, cusparse_scalartype, cusp->spmmAlg, mmdata->mmBuffer));
#endif

      mmdata->Aid           = aid;
      mmdata->Anonzerostate = anonzerostate;
      mmdata->Arowptr       = arowptr;
      mmdata->Acolidx       = acolidx;
      mmdata->opA           = opA;
      mmdata->opB           = opB;
      mmdata->spmmAlg       = cusp->spmmAlg;
      mmdata->initialized   = PETSC_TRUE;
    } else PetscCallCUSPARSE(cusparseSpMatSetValues(mmdata->matSpADescr, csrmat->values->data().get()));

    /* do cusparseSpMM, which supports transpose on B */
    PetscCallCUSPARSE(cusparseSpMM(handle, opA, opB, mat->alpha_one, mmdata->matSpADescr, mmdata->matBDescr, mat->beta_zero, mmdata->matCDescr, cusparse_scalartype, cusp->spmmAlg, mmdata->mmBuffer));

    PetscCall(PetscLogGpuTimeEnd());
    PetscCall(PetscLogGpuFlops(n * 2.0 * csrmat->num_entries));
    PetscCall(MatDenseRestoreArrayReadAndMemType(B, &barray));
    if (product->type == MATPRODUCT_RARt) {
      PetscCall(MatDenseRestoreArrayWriteAndMemType(mmdata->X, &carray));
      PetscCall(MatMatMultNumeric_SeqDenseCUDA_SeqDenseCUDA_Internal(B, mmdata->X, C, PETSC_FALSE, PETSC_FALSE));
    } else if (product->type == MATPRODUCT_PtAP) {
      PetscCall(MatDenseRestoreArrayWriteAndMemType(mmdata->X, &carray));
      PetscCall(MatMatMultNumeric_SeqDenseCUDA_SeqDenseCUDA_Internal(B, mmdata->X, C, PETSC_TRUE, PETSC_FALSE));
    } else {
      PetscCall(MatDenseRestoreArrayWriteAndMemType(C, &carray));
    }
    if (mmdata->cisdense == PETSC_TRUE) PetscCall(MatConvert(C, MATSEQDENSE, MAT_INPLACE_MATRIX, &C));
    if (biscuda == PETSC_FALSE) PetscCall(MatConvert(B, MATSEQDENSE, MAT_INPLACE_MATRIX, &B));
    PetscCall(PetscDeviceContextSynchronizeIfWithBarrier_Internal(dctx));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatProductSymbolic_SeqAIJCUSPARSE_SeqDENSECUDA(Mat C)
{
  Mat_Product                  *product = C->product;
  Mat                           A, B;
  PetscInt                      m, n;
  PetscBool                     cisdense, flg;
  MatProductCtx_MatMatCusparse *mmdata;
  Mat_SeqAIJCUSPARSE           *cusp;

  PetscFunctionBegin;
  MatCheckProduct(C, 1);
  PetscCheck(C->product->data == nullptr, PetscObjectComm((PetscObject)C), PETSC_ERR_GPU, "Product data not empty");
  A = product->A;
  B = product->B;
  PetscCall(PetscObjectTypeCompare((PetscObject)A, MATSEQAIJCUSPARSE, &flg));
  PetscCheck(flg == PETSC_TRUE, PetscObjectComm((PetscObject)C), PETSC_ERR_GPU, "Not for type %s", ((PetscObject)A)->type_name);
  cusp = (Mat_SeqAIJCUSPARSE *)A->spptr;
  PetscCheck(cusp->format == MAT_CUSPARSE_CSR, PetscObjectComm((PetscObject)C), PETSC_ERR_GPU, "Only for MAT_CUSPARSE_CSR format");
  switch (product->type) {
  case MATPRODUCT_AB:
    m = A->rmap->n;
    n = B->cmap->n;
    PetscCall(MatSetBlockSizesFromMats(C, A, B));
    break;
  case MATPRODUCT_AtB:
    m = A->cmap->n;
    n = B->cmap->n;
    if (A->cmap->bs > 0) PetscCall(PetscLayoutSetBlockSize(C->rmap, A->cmap->bs));
    if (B->cmap->bs > 0) PetscCall(PetscLayoutSetBlockSize(C->cmap, B->cmap->bs));
    break;
  case MATPRODUCT_ABt:
    m = A->rmap->n;
    n = B->rmap->n;
    if (A->rmap->bs > 0) PetscCall(PetscLayoutSetBlockSize(C->rmap, A->rmap->bs));
    if (B->rmap->bs > 0) PetscCall(PetscLayoutSetBlockSize(C->cmap, B->rmap->bs));
    break;
  case MATPRODUCT_PtAP:
    m = B->cmap->n;
    n = B->cmap->n;
    if (B->cmap->bs > 0) PetscCall(PetscLayoutSetBlockSize(C->rmap, B->cmap->bs));
    if (B->cmap->bs > 0) PetscCall(PetscLayoutSetBlockSize(C->cmap, B->cmap->bs));
    break;
  case MATPRODUCT_RARt:
    m = B->rmap->n;
    n = B->rmap->n;
    if (B->rmap->bs > 0) PetscCall(PetscLayoutSetBlockSize(C->rmap, B->rmap->bs));
    if (B->rmap->bs > 0) PetscCall(PetscLayoutSetBlockSize(C->cmap, B->rmap->bs));
    break;
  default:
    SETERRQ(PetscObjectComm((PetscObject)C), PETSC_ERR_GPU, "Unsupported product type %s", MatProductTypes[product->type]);
  }
  PetscCall(MatSetSizes(C, m, n, m, n));
  /* if C is of type MATSEQDENSE (CPU), perform the operation on the GPU and then copy on the CPU */
  PetscCall(PetscObjectTypeCompare((PetscObject)C, MATSEQDENSE, &cisdense));
  PetscCall(MatSetType(C, MATSEQDENSECUDA));
  /* keep the VecType of B, e.g. VECKOKKOS from MatCreateDenseFromVecType(), but only if B is a MATSEQDENSECUDA like C, since the VecType of a MATSEQDENSE B, e.g. VECSTANDARD, is not valid for C */
  PetscCall(PetscObjectTypeCompare((PetscObject)B, MATSEQDENSECUDA, &flg));
  if (flg == PETSC_TRUE) PetscCall(MatSetVecType(C, B->defaultvectype));

  /* product data */
  PetscCall(PetscNew(&mmdata));
  mmdata->cisdense = cisdense;
  /* for these products we need intermediate storage */
  if (product->type == MATPRODUCT_RARt || product->type == MATPRODUCT_PtAP) {
    PetscCall(MatCreate(PetscObjectComm((PetscObject)C), &mmdata->X));
    PetscCall(MatSetType(mmdata->X, MATSEQDENSECUDA));
    if (product->type == MATPRODUCT_RARt) { /* do not preallocate, since the first call to MatDenseCUDAGetArray will preallocate on the GPU for us */
      PetscCall(MatSetSizes(mmdata->X, A->rmap->n, B->rmap->n, A->rmap->n, B->rmap->n));
    } else {
      PetscCall(MatSetSizes(mmdata->X, A->rmap->n, B->cmap->n, A->rmap->n, B->cmap->n));
    }
  }
  C->product->data    = mmdata;
  C->product->destroy = MatProductCtxDestroy_MatMatCusparse;

  C->ops->productnumeric = MatProductNumeric_SeqAIJCUSPARSE_SeqDENSECUDA;
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatProductNumeric_SeqAIJCUSPARSE_SeqAIJCUSPARSE(Mat C)
{
  Mat_Product                  *product = C->product;
  Mat                           A, B;
  Mat_SeqAIJCUSPARSE           *Acusp, *Bcusp, *Ccusp;
  Mat_SeqAIJ                   *c = (Mat_SeqAIJ *)C->data;
  Mat_SeqAIJCUSPARSEMultStruct *Amat, *Bmat, *Cmat;
  CsrMatrix                    *Acsr, *Bcsr, *Ccsr;
  PetscBool                     flg;
  MatProductType                ptype;
  MatProductCtx_MatMatCusparse *mmdata;
  cusparseSpMatDescr_t          BmatSpDescr;
  cusparseOperation_t           opA = CUSPARSE_OPERATION_NON_TRANSPOSE, opB = CUSPARSE_OPERATION_NON_TRANSPOSE; /* cuSPARSE spgemm doesn't support transpose yet */
  PetscDeviceContext            dctx;
  cusparseHandle_t              handle;

  PetscFunctionBegin;
  PetscCall(MatSeqAIJCUSPARSE_CUPM_t::GetSparseHandles_(&dctx, &handle));
  {
    const SparsePointerModeGuard pointer_mode{handle, CUSPARSE_POINTER_MODE_DEVICE};

    MatCheckProduct(C, 1);
    PetscCheck(C->product->data != nullptr, PetscObjectComm((PetscObject)C), PETSC_ERR_GPU, "Product data empty");
    PetscCall(PetscObjectTypeCompare((PetscObject)C, MATSEQAIJCUSPARSE, &flg));
    PetscCheck(flg == PETSC_TRUE, PetscObjectComm((PetscObject)C), PETSC_ERR_GPU, "Not for C of type %s", ((PetscObject)C)->type_name);
    mmdata = (MatProductCtx_MatMatCusparse *)C->product->data;
    A      = product->A;
    B      = product->B;
    if (mmdata->reusesym == PETSC_TRUE) { /* this happens when api_user is true, meaning that the matrix values have been already computed in the MatProductSymbolic phase */
      mmdata->reusesym = PETSC_FALSE;
      Ccusp            = (Mat_SeqAIJCUSPARSE *)C->spptr;
      PetscCheck(Ccusp->format == MAT_CUSPARSE_CSR, PetscObjectComm((PetscObject)C), PETSC_ERR_GPU, "Only for MAT_CUSPARSE_CSR format");
      Cmat = Ccusp->mat;
      PetscCheck(Cmat != nullptr, PetscObjectComm((PetscObject)C), PETSC_ERR_GPU, "Missing C mult struct for product type %s", MatProductTypes[C->product->type]);
      Ccsr = (CsrMatrix *)Cmat->mat;
      PetscCheck(Ccsr != nullptr, PetscObjectComm((PetscObject)C), PETSC_ERR_GPU, "Missing C CSR struct");
      goto finalize;
    }
    if (!c->nz) goto finalize;
    PetscCall(PetscObjectTypeCompare((PetscObject)A, MATSEQAIJCUSPARSE, &flg));
    PetscCheck(flg == PETSC_TRUE, PetscObjectComm((PetscObject)C), PETSC_ERR_GPU, "Not for type %s", ((PetscObject)A)->type_name);
    PetscCall(PetscObjectTypeCompare((PetscObject)B, MATSEQAIJCUSPARSE, &flg));
    PetscCheck(flg == PETSC_TRUE, PetscObjectComm((PetscObject)C), PETSC_ERR_GPU, "Not for B of type %s", ((PetscObject)B)->type_name);
    PetscCheck(A->boundtocpu == PETSC_FALSE, PetscObjectComm((PetscObject)C), PETSC_ERR_ARG_WRONG, "Cannot bind to CPU a CUSPARSE matrix between MatProductSymbolic and MatProductNumeric phases");
    PetscCheck(B->boundtocpu == PETSC_FALSE, PetscObjectComm((PetscObject)C), PETSC_ERR_ARG_WRONG, "Cannot bind to CPU a CUSPARSE matrix between MatProductSymbolic and MatProductNumeric phases");
    Acusp = (Mat_SeqAIJCUSPARSE *)A->spptr;
    Bcusp = (Mat_SeqAIJCUSPARSE *)B->spptr;
    Ccusp = (Mat_SeqAIJCUSPARSE *)C->spptr;
    PetscCheck(Acusp->format == MAT_CUSPARSE_CSR, PetscObjectComm((PetscObject)C), PETSC_ERR_GPU, "Only for MAT_CUSPARSE_CSR format");
    PetscCheck(Bcusp->format == MAT_CUSPARSE_CSR, PetscObjectComm((PetscObject)C), PETSC_ERR_GPU, "Only for MAT_CUSPARSE_CSR format");
    PetscCheck(Ccusp->format == MAT_CUSPARSE_CSR, PetscObjectComm((PetscObject)C), PETSC_ERR_GPU, "Only for MAT_CUSPARSE_CSR format");
    PetscCall(MatSeqAIJCUSPARSECopyToGPU(A));
    PetscCall(MatSeqAIJCUSPARSECopyToGPU(B));

    ptype = product->type;
    if (A->symmetric == PETSC_BOOL3_TRUE && ptype == MATPRODUCT_AtB) {
      ptype = MATPRODUCT_AB;
      PetscCheck(product->symbolic_used_the_fact_A_is_symmetric == PETSC_TRUE, PetscObjectComm((PetscObject)C), PETSC_ERR_PLIB, "Symbolic should have been built using the fact that A is symmetric");
    }
    if (B->symmetric == PETSC_BOOL3_TRUE && ptype == MATPRODUCT_ABt) {
      ptype = MATPRODUCT_AB;
      PetscCheck(product->symbolic_used_the_fact_B_is_symmetric == PETSC_TRUE, PetscObjectComm((PetscObject)C), PETSC_ERR_PLIB, "Symbolic should have been built using the fact that B is symmetric");
    }
    switch (ptype) {
    case MATPRODUCT_AB:
      Amat = Acusp->mat;
      Bmat = Bcusp->mat;
      break;
    case MATPRODUCT_AtB:
      PetscCall(MatSeqAIJCUSPARSEFormExplicitTranspose(A));
      Amat = Acusp->matTranspose;
      Bmat = Bcusp->mat;
      break;
    case MATPRODUCT_ABt:
      Amat = Acusp->mat;
      PetscCall(MatSeqAIJCUSPARSEFormExplicitTranspose(B));
      Bmat = Bcusp->matTranspose;
      break;
    default:
      SETERRQ(PetscObjectComm((PetscObject)C), PETSC_ERR_GPU, "Unsupported product type %s", MatProductTypes[product->type]);
    }
    Cmat = Ccusp->mat;
    PetscCheck(Amat != nullptr, PetscObjectComm((PetscObject)C), PETSC_ERR_GPU, "Missing A mult struct for product type %s", MatProductTypes[ptype]);
    PetscCheck(Bmat != nullptr, PetscObjectComm((PetscObject)C), PETSC_ERR_GPU, "Missing B mult struct for product type %s", MatProductTypes[ptype]);
    PetscCheck(Cmat != nullptr, PetscObjectComm((PetscObject)C), PETSC_ERR_GPU, "Missing C mult struct for product type %s", MatProductTypes[ptype]);
    Acsr = (CsrMatrix *)Amat->mat;
    Bcsr = mmdata->Bcsr != nullptr ? mmdata->Bcsr : (CsrMatrix *)Bmat->mat; /* B may be in compressed row storage */
    Ccsr = (CsrMatrix *)Cmat->mat;
    PetscCheck(Acsr != nullptr, PetscObjectComm((PetscObject)C), PETSC_ERR_GPU, "Missing A CSR struct");
    PetscCheck(Bcsr != nullptr, PetscObjectComm((PetscObject)C), PETSC_ERR_GPU, "Missing B CSR struct");
    PetscCheck(Ccsr != nullptr, PetscObjectComm((PetscObject)C), PETSC_ERR_GPU, "Missing C CSR struct");
    PetscCall(PetscLogGpuTimeBegin());
    BmatSpDescr = mmdata->Bcsr != nullptr ? mmdata->matSpBDescr : Bmat->matDescr; /* B may be in compressed row storage */
    PetscCallCUSPARSE(cusparseSpGEMM_compute(handle, opA, opB, Cmat->alpha_one, Amat->matDescr, BmatSpDescr, Cmat->beta_zero, Cmat->matDescr, cusparse_scalartype, CUSPARSE_SPGEMM_DEFAULT, mmdata->spgemmDesc, &mmdata->mmBufferSize, mmdata->mmBuffer));
    PetscCallCUSPARSE(cusparseSpGEMM_copy(handle, opA, opB, Cmat->alpha_one, Amat->matDescr, BmatSpDescr, Cmat->beta_zero, Cmat->matDescr, cusparse_scalartype, CUSPARSE_SPGEMM_DEFAULT, mmdata->spgemmDesc));
    PetscCall(PetscLogGpuFlops(mmdata->flops));
    PetscCall(PetscDeviceContextSynchronize(dctx));
    PetscCall(PetscLogGpuTimeEnd());
    C->offloadmask = PETSC_OFFLOAD_GPU;
  finalize:
    /* shorter version of MatAssemblyEnd_SeqAIJ */
    PetscCall(PetscInfo(C, "Matrix size: %" PetscInt_FMT " X %" PetscInt_FMT "; storage space: 0 unneeded, %" PetscInt_FMT " used\n", C->rmap->n, C->cmap->n, c->nz));
    PetscCall(PetscInfo(C, "Number of mallocs during MatSetValues() is 0\n"));
    PetscCall(PetscInfo(C, "Maximum nonzeros in any row is %" PetscInt_FMT "\n", c->rmax));
    c->reallocs = 0;
    C->info.mallocs += 0;
    C->info.nz_unneeded = 0;
    C->assembled = C->was_assembled = PETSC_TRUE;
    C->num_ass++;
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatProductSymbolic_SeqAIJCUSPARSE_SeqAIJCUSPARSE(Mat C)
{
  Mat_Product                  *product = C->product;
  Mat                           A, B;
  Mat_SeqAIJCUSPARSE           *Acusp, *Bcusp, *Ccusp;
  Mat_SeqAIJ                   *a, *b, *c;
  Mat_SeqAIJCUSPARSEMultStruct *Amat, *Bmat, *Cmat;
  CsrMatrix                    *Acsr, *Bcsr, *Ccsr;
  PetscInt                      i, j, m, n, k;
  PetscBool                     flg;
  MatProductType                ptype;
  MatProductCtx_MatMatCusparse *mmdata;
  PetscLogDouble                flops;
  PetscBool                     biscompressed, ciscompressed;
  int64_t                       C_num_rows1, C_num_cols1, C_nnz1;
  cusparseSpMatDescr_t          BmatSpDescr;
  cusparseOperation_t           opA = CUSPARSE_OPERATION_NON_TRANSPOSE, opB = CUSPARSE_OPERATION_NON_TRANSPOSE; /* cuSPARSE spgemm doesn't support transpose yet */
  size_t                        bufSize2;
  PetscDeviceContext            dctx;
  cudaStream_t                  stream;
  cusparseHandle_t              handle;

  PetscFunctionBegin;
  PetscCall(MatSeqAIJCUSPARSE_CUPM_t::GetSparseHandles_(&dctx, &handle, &stream));
  {
    const SparsePointerModeGuard pointer_mode{handle, CUSPARSE_POINTER_MODE_DEVICE};

    MatCheckProduct(C, 1);
    PetscCheck(C->product->data == nullptr, PetscObjectComm((PetscObject)C), PETSC_ERR_GPU, "Product data not empty");
    A = product->A;
    B = product->B;
    PetscCall(PetscObjectTypeCompare((PetscObject)A, MATSEQAIJCUSPARSE, &flg));
    PetscCheck(flg == PETSC_TRUE, PetscObjectComm((PetscObject)C), PETSC_ERR_GPU, "Not for type %s", ((PetscObject)A)->type_name);
    PetscCall(PetscObjectTypeCompare((PetscObject)B, MATSEQAIJCUSPARSE, &flg));
    PetscCheck(flg == PETSC_TRUE, PetscObjectComm((PetscObject)C), PETSC_ERR_GPU, "Not for B of type %s", ((PetscObject)B)->type_name);
    a = (Mat_SeqAIJ *)A->data;
    b = (Mat_SeqAIJ *)B->data;
    /* product data */
    PetscCall(PetscNew(&mmdata));
    C->product->data    = mmdata;
    C->product->destroy = MatProductCtxDestroy_MatMatCusparse;

    PetscCall(MatSeqAIJCUSPARSECopyToGPU(A));
    PetscCall(MatSeqAIJCUSPARSECopyToGPU(B));
    Acusp = (Mat_SeqAIJCUSPARSE *)A->spptr; /* Access spptr after MatSeqAIJCUSPARSECopyToGPU, not before */
    Bcusp = (Mat_SeqAIJCUSPARSE *)B->spptr;
    PetscCheck(Acusp->format == MAT_CUSPARSE_CSR, PetscObjectComm((PetscObject)C), PETSC_ERR_GPU, "Only for MAT_CUSPARSE_CSR format");
    PetscCheck(Bcusp->format == MAT_CUSPARSE_CSR, PetscObjectComm((PetscObject)C), PETSC_ERR_GPU, "Only for MAT_CUSPARSE_CSR format");

    ptype = product->type;
    if (A->symmetric == PETSC_BOOL3_TRUE && ptype == MATPRODUCT_AtB) {
      ptype                                          = MATPRODUCT_AB;
      product->symbolic_used_the_fact_A_is_symmetric = PETSC_TRUE;
    }
    if (B->symmetric == PETSC_BOOL3_TRUE && ptype == MATPRODUCT_ABt) {
      ptype                                          = MATPRODUCT_AB;
      product->symbolic_used_the_fact_B_is_symmetric = PETSC_TRUE;
    }
    biscompressed = PETSC_FALSE;
    ciscompressed = PETSC_FALSE;
    switch (ptype) {
    case MATPRODUCT_AB:
      m    = A->rmap->n;
      n    = B->cmap->n;
      k    = A->cmap->n;
      Amat = Acusp->mat;
      Bmat = Bcusp->mat;
      if (a->compressedrow.use == PETSC_TRUE) ciscompressed = PETSC_TRUE;
      if (b->compressedrow.use == PETSC_TRUE) biscompressed = PETSC_TRUE;
      break;
    case MATPRODUCT_AtB:
      m = A->cmap->n;
      n = B->cmap->n;
      k = A->rmap->n;
      PetscCall(MatSeqAIJCUSPARSEFormExplicitTranspose(A));
      Amat = Acusp->matTranspose;
      Bmat = Bcusp->mat;
      if (b->compressedrow.use == PETSC_TRUE) biscompressed = PETSC_TRUE;
      break;
    case MATPRODUCT_ABt:
      m = A->rmap->n;
      n = B->rmap->n;
      k = A->cmap->n;
      PetscCall(MatSeqAIJCUSPARSEFormExplicitTranspose(B));
      Amat = Acusp->mat;
      Bmat = Bcusp->matTranspose;
      if (a->compressedrow.use == PETSC_TRUE) ciscompressed = PETSC_TRUE;
      break;
    default:
      SETERRQ(PetscObjectComm((PetscObject)C), PETSC_ERR_GPU, "Unsupported product type %s", MatProductTypes[product->type]);
    }

    /* create cusparse matrix */
    PetscCall(MatSetSizes(C, m, n, m, n));
    PetscCall(MatSetType(C, MATSEQAIJCUSPARSE));
    c     = (Mat_SeqAIJ *)C->data;
    Ccusp = (Mat_SeqAIJCUSPARSE *)C->spptr;
    Cmat  = new Mat_SeqAIJCUSPARSEMultStruct;
    Ccsr  = new CsrMatrix;

    c->compressedrow.use = ciscompressed;
    if (c->compressedrow.use == PETSC_TRUE) { /* if a is in compressed row, than c will be in compressed row format */
      c->compressedrow.nrows = a->compressedrow.nrows;
      PetscCall(PetscMalloc2(c->compressedrow.nrows + 1, &c->compressedrow.i, c->compressedrow.nrows, &c->compressedrow.rindex));
      PetscCall(PetscArraycpy(c->compressedrow.rindex, a->compressedrow.rindex, c->compressedrow.nrows));
#if THRUST_VERSION >= 300100
      Ccusp->workVector  = new THRUSTARRAY(c->compressedrow.nrows, thrust::default_init);
      Cmat->cprowIndices = new THRUSTINTARRAY(c->compressedrow.nrows, thrust::default_init);
#else
      Ccusp->workVector  = new THRUSTARRAY(c->compressedrow.nrows);
      Cmat->cprowIndices = new THRUSTINTARRAY(c->compressedrow.nrows);
#endif
      PetscCallCUDA(cudaMemcpyAsync(Cmat->cprowIndices->data().get(), c->compressedrow.rindex, (c->compressedrow.nrows) * sizeof(*c->compressedrow.rindex), cudaMemcpyHostToDevice, stream));
    } else {
      c->compressedrow.nrows  = 0;
      c->compressedrow.i      = NULL;
      c->compressedrow.rindex = NULL;
      Ccusp->workVector       = NULL;
      Cmat->cprowIndices      = NULL;
    }
    Ccusp->nrows      = ciscompressed == PETSC_TRUE ? c->compressedrow.nrows : m;
    Ccusp->mat        = Cmat;
    Ccusp->mat->mat   = Ccsr;
    Ccsr->num_rows    = Ccusp->nrows;
    Ccsr->num_cols    = n;
    Ccsr->row_offsets = new THRUSTINTARRAY(Ccusp->nrows + 1);
    PetscCallCUSPARSE(cusparseCreateMatDescr(&Cmat->descr));
    PetscCallCUSPARSE(cusparseSetMatIndexBase(Cmat->descr, CUSPARSE_INDEX_BASE_ZERO));
    PetscCallCUSPARSE(cusparseSetMatType(Cmat->descr, CUSPARSE_MATRIX_TYPE_GENERAL));
    PetscCallCUDA(cudaMalloc((void **)&Cmat->alpha_one, sizeof(PetscScalar)));
    PetscCallCUDA(cudaMalloc((void **)&Cmat->beta_zero, sizeof(PetscScalar)));
    PetscCallCUDA(cudaMalloc((void **)&Cmat->beta_one, sizeof(PetscScalar)));
    PetscCallCUDA(cudaMemcpyAsync(Cmat->alpha_one, &PETSC_CUSPARSE_ONE, sizeof(PetscScalar), cudaMemcpyHostToDevice, stream));
    PetscCallCUDA(cudaMemcpyAsync(Cmat->beta_zero, &PETSC_CUSPARSE_ZERO, sizeof(PetscScalar), cudaMemcpyHostToDevice, stream));
    PetscCallCUDA(cudaMemcpyAsync(Cmat->beta_one, &PETSC_CUSPARSE_ONE, sizeof(PetscScalar), cudaMemcpyHostToDevice, stream));
    if (!Ccsr->num_rows || !Ccsr->num_cols || !a->nz || !b->nz) { /* cusparse raise errors in different calls when matrices have zero rows/columns! */
      PetscCallThrust(thrust::fill(thrust::cuda::par.on(stream), Ccsr->row_offsets->begin(), Ccsr->row_offsets->end(), 0));
      c->nz                = 0;
      Ccsr->column_indices = new THRUSTINTARRAY(c->nz);
      Ccsr->values         = new THRUSTARRAY(c->nz);
      goto finalizesym;
    }

    PetscCheck(Amat != nullptr, PetscObjectComm((PetscObject)C), PETSC_ERR_GPU, "Missing A mult struct for product type %s", MatProductTypes[ptype]);
    PetscCheck(Bmat != nullptr, PetscObjectComm((PetscObject)C), PETSC_ERR_GPU, "Missing B mult struct for product type %s", MatProductTypes[ptype]);
    Acsr = (CsrMatrix *)Amat->mat;
    if (biscompressed == PETSC_FALSE) {
      Bcsr        = (CsrMatrix *)Bmat->mat;
      BmatSpDescr = Bmat->matDescr;
    } else { /* we need to use row offsets for the full matrix */
      CsrMatrix *cBcsr     = (CsrMatrix *)Bmat->mat;
      Bcsr                 = new CsrMatrix;
      Bcsr->num_rows       = B->rmap->n;
      Bcsr->num_cols       = cBcsr->num_cols;
      Bcsr->num_entries    = cBcsr->num_entries;
      Bcsr->column_indices = cBcsr->column_indices;
      Bcsr->values         = cBcsr->values;
      if (Bcusp->rowoffsets_gpu == nullptr) {
#if THRUST_VERSION >= 300100
        Bcusp->rowoffsets_gpu = new THRUSTINTARRAY(B->rmap->n + 1, thrust::default_init);
#else
        Bcusp->rowoffsets_gpu = new THRUSTINTARRAY(B->rmap->n + 1);
#endif
        PetscCallCUDA(cudaMemcpyAsync(Bcusp->rowoffsets_gpu->data().get(), b->i, (B->rmap->n + 1) * sizeof(*b->i), cudaMemcpyHostToDevice, stream));
        PetscCall(PetscLogCpuToGpu((B->rmap->n + 1) * sizeof(PetscInt)));
      }
      Bcsr->row_offsets = Bcusp->rowoffsets_gpu;
      mmdata->Bcsr      = Bcsr;
      if (Bcsr->num_rows && Bcsr->num_cols) {
        PetscCallCUSPARSE(cusparseCreateCsr(&mmdata->matSpBDescr, Bcsr->num_rows, Bcsr->num_cols, Bcsr->num_entries, Bcsr->row_offsets->data().get(), Bcsr->column_indices->data().get(), Bcsr->values->data().get(), csrRowOffsetsType, csrColIndType, CUSPARSE_INDEX_BASE_ZERO, cusparse_scalartype));
      }
      BmatSpDescr = mmdata->matSpBDescr;
    }
    PetscCheck(Acsr != nullptr, PetscObjectComm((PetscObject)C), PETSC_ERR_GPU, "Missing A CSR struct");
    PetscCheck(Bcsr != nullptr, PetscObjectComm((PetscObject)C), PETSC_ERR_GPU, "Missing B CSR struct");
    /* precompute flops count */
    if (ptype == MATPRODUCT_AB) {
      for (i = 0, flops = 0; i < A->rmap->n; i++) {
        const PetscInt st = a->i[i];
        const PetscInt en = a->i[i + 1];
        for (j = st; j < en; j++) {
          const PetscInt brow = a->j[j];
          flops += 2. * (b->i[brow + 1] - b->i[brow]);
        }
      }
    } else if (ptype == MATPRODUCT_AtB) {
      for (i = 0, flops = 0; i < A->rmap->n; i++) {
        const PetscInt anzi = a->i[i + 1] - a->i[i];
        const PetscInt bnzi = b->i[i + 1] - b->i[i];
        flops += (2. * anzi) * bnzi;
      }
    } else { /* TODO */
      flops = 0.;
    }

    mmdata->flops = flops;
    PetscCall(PetscLogGpuTimeBegin());

    // cuda-12.2 requires non-null csrRowOffsets
    PetscCallCUSPARSE(cusparseCreateCsr(&Cmat->matDescr, Ccsr->num_rows, Ccsr->num_cols, 0, Ccsr->row_offsets->data().get(), NULL, NULL, csrRowOffsetsType, csrColIndType, CUSPARSE_INDEX_BASE_ZERO, cusparse_scalartype));
    PetscCallCUSPARSE(cusparseSpGEMM_createDescr(&mmdata->spgemmDesc));
    // Note that cusparseSpGEMMreuse is deprecated in CUDA 13.2.1

    PetscCheck(!PetscDefined(USE_64BIT_INDICES) || PETSC_PKG_CUDA_VERSION_GE(13, 0, 0), PETSC_COMM_SELF, PETSC_ERR_SUP_SYS, "cusparseSpGEMM did not support 64-bit indices before CUDA 13.0. Update your CUDA installation.");
    /* ask bufferSize bytes for external memory */
    PetscCallCUSPARSE(cusparseSpGEMM_workEstimation(handle, opA, opB, Cmat->alpha_one, Amat->matDescr, BmatSpDescr, Cmat->beta_zero, Cmat->matDescr, cusparse_scalartype, CUSPARSE_SPGEMM_DEFAULT, mmdata->spgemmDesc, &bufSize2, NULL));
    PetscCallCUDA(cudaMalloc((void **)&mmdata->mmBuffer2, bufSize2));
    /* inspect the matrices A and B to understand the memory requirement for the next step */
    PetscCallCUSPARSE(cusparseSpGEMM_workEstimation(handle, opA, opB, Cmat->alpha_one, Amat->matDescr, BmatSpDescr, Cmat->beta_zero, Cmat->matDescr, cusparse_scalartype, CUSPARSE_SPGEMM_DEFAULT, mmdata->spgemmDesc, &bufSize2, mmdata->mmBuffer2));
    /* ask bufferSize again bytes for external memory */
    PetscCallCUSPARSE(cusparseSpGEMM_compute(handle, opA, opB, Cmat->alpha_one, Amat->matDescr, BmatSpDescr, Cmat->beta_zero, Cmat->matDescr, cusparse_scalartype, CUSPARSE_SPGEMM_DEFAULT, mmdata->spgemmDesc, &mmdata->mmBufferSize, NULL));
    /* The CUSPARSE documentation is not clear, nor the API
       We need both buffers to perform the operations properly!
       mmdata->mmBuffer2 does not appear anywhere in the compute/copy API
       it only appears for the workEstimation stuff, but it seems it is needed in compute, so probably the address
       is stored in the descriptor! What a messy API... */
    PetscCallCUDA(cudaMalloc((void **)&mmdata->mmBuffer, mmdata->mmBufferSize));
    /* compute the intermediate product of A * B */
    PetscCallCUSPARSE(cusparseSpGEMM_compute(handle, opA, opB, Cmat->alpha_one, Amat->matDescr, BmatSpDescr, Cmat->beta_zero, Cmat->matDescr, cusparse_scalartype, CUSPARSE_SPGEMM_DEFAULT, mmdata->spgemmDesc, &mmdata->mmBufferSize, mmdata->mmBuffer));
    /* get matrix C non-zero entries C_nnz1 */
    PetscCallCUSPARSE(cusparseSpMatGetSize(Cmat->matDescr, &C_num_rows1, &C_num_cols1, &C_nnz1));
    PetscCall(PetscIntCast(C_nnz1, &c->nz));
    PetscCall(PetscInfo(C, "Buffer sizes for type %s, result %" PetscInt_FMT " x %" PetscInt_FMT " (k %" PetscInt_FMT ", nzA %" PetscInt_FMT ", nzB %" PetscInt_FMT ", nzC %" PetscInt_FMT ") are: %ldKB %ldKB\n", MatProductTypes[ptype], m, n, k, a->nz, b->nz, c->nz, bufSize2 / 1024,
                        mmdata->mmBufferSize / 1024));
#if THRUST_VERSION >= 300100
    Ccsr->column_indices = new THRUSTINTARRAY(c->nz, thrust::default_init);
#else
    Ccsr->column_indices = new THRUSTINTARRAY(c->nz);
#endif
    PetscCallCUDA(cudaPeekAtLastError()); /* catch out of memory errors */
#if THRUST_VERSION >= 300100
    Ccsr->values = new THRUSTARRAY(c->nz, thrust::default_init);
#else
    Ccsr->values = new THRUSTARRAY(c->nz);
#endif
    PetscCallCUDA(cudaPeekAtLastError()); /* catch out of memory errors */
    if (c->nz) PetscCallCUSPARSE(cusparseCsrSetPointers(Cmat->matDescr, Ccsr->row_offsets->data().get(), Ccsr->column_indices->data().get(), Ccsr->values->data().get()));
    PetscCallCUSPARSE(cusparseSpGEMM_copy(handle, opA, opB, Cmat->alpha_one, Amat->matDescr, BmatSpDescr, Cmat->beta_zero, Cmat->matDescr, cusparse_scalartype, CUSPARSE_SPGEMM_DEFAULT, mmdata->spgemmDesc));
    PetscCall(PetscLogGpuFlops(mmdata->flops));
    PetscCall(PetscLogGpuTimeEnd());
  finalizesym:
    c->free_a = PETSC_TRUE;
    PetscCall(PetscShmgetAllocateArray(c->nz, sizeof(PetscInt), (void **)&c->j));
    PetscCall(PetscShmgetAllocateArray(m + 1, sizeof(PetscInt), (void **)&c->i));
    c->free_ij = PETSC_TRUE;

    PetscInt *d_i = c->i;
    if (ciscompressed == PETSC_TRUE) d_i = c->compressedrow.i;
    PetscCallCUDA(cudaMemcpyAsync(d_i, Ccsr->row_offsets->data().get(), Ccsr->row_offsets->size() * sizeof(PetscInt), cudaMemcpyDeviceToHost, stream));
    PetscCallCUDA(cudaMemcpyAsync(c->j, Ccsr->column_indices->data().get(), Ccsr->column_indices->size() * sizeof(PetscInt), cudaMemcpyDeviceToHost, stream));
    PetscCall(PetscDeviceContextSynchronize(dctx));
    if (ciscompressed == PETSC_TRUE) { /* need to expand host row offsets */
      PetscInt r = 0;
      c->i[0]    = 0;
      for (k = 0; k < c->compressedrow.nrows; k++) {
        const PetscInt next = c->compressedrow.rindex[k];
        const PetscInt old  = c->compressedrow.i[k];
        for (; r < next; r++) c->i[r + 1] = old;
      }
      for (; r < m; r++) c->i[r + 1] = c->compressedrow.i[c->compressedrow.nrows];
    }
    PetscCall(PetscLogGpuToCpu((Ccsr->column_indices->size() + Ccsr->row_offsets->size()) * sizeof(PetscInt)));
    PetscCall(PetscMalloc1(m, &c->ilen));
    PetscCall(PetscMalloc1(m, &c->imax));
    c->maxnz         = c->nz;
    c->nonzerorowcnt = 0;
    c->rmax          = 0;
    for (k = 0; k < m; k++) {
      const PetscInt nn = c->i[k + 1] - c->i[k];
      c->ilen[k] = c->imax[k] = nn;
      c->nonzerorowcnt += (PetscInt)!!nn;
      c->rmax = PetscMax(c->rmax, nn);
    }
    PetscCall(PetscCalloc1(c->nz, &c->a));
    Ccsr->num_entries = c->nz;

    C->nonzerostate++;
    PetscCall(PetscLayoutSetUp(C->rmap));
    PetscCall(PetscLayoutSetUp(C->cmap));
    Ccusp->nonzerostate = C->nonzerostate;
    C->offloadmask      = PETSC_OFFLOAD_GPU; // Not UNALLOCATED, see issue #2018
    C->preallocated     = PETSC_TRUE;
    C->assembled        = PETSC_FALSE;
    C->was_assembled    = PETSC_FALSE;
    if (product->api_user == PETSC_TRUE && A->offloadmask == PETSC_OFFLOAD_BOTH && B->offloadmask == PETSC_OFFLOAD_BOTH) { /* flag the matrix C values as computed, so that the numeric phase will only call MatAssembly */
      mmdata->reusesym = PETSC_TRUE;
      C->offloadmask   = PETSC_OFFLOAD_GPU;
    }
    C->ops->productnumeric = MatProductNumeric_SeqAIJCUSPARSE_SeqAIJCUSPARSE;
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

PETSC_INTERN PetscErrorCode MatProductSetFromOptions_SeqAIJ_SeqDense(Mat);

/* handles sparse or dense B */
static PetscErrorCode MatProductSetFromOptions_SeqAIJCUSPARSE(Mat mat)
{
  Mat_Product *product = mat->product;
  PetscBool    isdense = PETSC_FALSE, Biscusp = PETSC_FALSE, Ciscusp = PETSC_TRUE;

  PetscFunctionBegin;
  MatCheckProduct(mat, 1);
  PetscCall(PetscObjectBaseTypeCompare((PetscObject)product->B, MATSEQDENSE, &isdense));
  if (product->A->boundtocpu == PETSC_FALSE && product->B->boundtocpu == PETSC_FALSE) PetscCall(PetscObjectTypeCompare((PetscObject)product->B, MATSEQAIJCUSPARSE, &Biscusp));
  if (product->type == MATPRODUCT_ABC) {
    Ciscusp = PETSC_FALSE;
    if (product->C->boundtocpu == PETSC_FALSE) PetscCall(PetscObjectTypeCompare((PetscObject)product->C, MATSEQAIJCUSPARSE, &Ciscusp));
  }
  if (Biscusp == PETSC_TRUE && Ciscusp == PETSC_TRUE) { /* we can always select the CPU backend */
    PetscBool usecpu = PETSC_FALSE;
    switch (product->type) {
    case MATPRODUCT_AB:
      if (product->api_user == PETSC_TRUE) {
        PetscOptionsBegin(PetscObjectComm((PetscObject)mat), ((PetscObject)mat)->prefix, "MatMatMult", "Mat");
        PetscCall(PetscOptionsBool("-matmatmult_backend_cpu", "Use CPU code", "MatMatMult", usecpu, &usecpu, NULL));
        PetscOptionsEnd();
      } else {
        PetscOptionsBegin(PetscObjectComm((PetscObject)mat), ((PetscObject)mat)->prefix, "MatProduct_AB", "Mat");
        PetscCall(PetscOptionsBool("-mat_product_algorithm_backend_cpu", "Use CPU code", "MatMatMult", usecpu, &usecpu, NULL));
        PetscOptionsEnd();
      }
      break;
    case MATPRODUCT_AtB:
      if (product->api_user == PETSC_TRUE) {
        PetscOptionsBegin(PetscObjectComm((PetscObject)mat), ((PetscObject)mat)->prefix, "MatTransposeMatMult", "Mat");
        PetscCall(PetscOptionsBool("-mattransposematmult_backend_cpu", "Use CPU code", "MatTransposeMatMult", usecpu, &usecpu, NULL));
        PetscOptionsEnd();
      } else {
        PetscOptionsBegin(PetscObjectComm((PetscObject)mat), ((PetscObject)mat)->prefix, "MatProduct_AtB", "Mat");
        PetscCall(PetscOptionsBool("-mat_product_algorithm_backend_cpu", "Use CPU code", "MatTransposeMatMult", usecpu, &usecpu, NULL));
        PetscOptionsEnd();
      }
      break;
    case MATPRODUCT_PtAP:
      if (product->api_user == PETSC_TRUE) {
        PetscOptionsBegin(PetscObjectComm((PetscObject)mat), ((PetscObject)mat)->prefix, "MatPtAP", "Mat");
        PetscCall(PetscOptionsBool("-matptap_backend_cpu", "Use CPU code", "MatPtAP", usecpu, &usecpu, NULL));
        PetscOptionsEnd();
      } else {
        PetscOptionsBegin(PetscObjectComm((PetscObject)mat), ((PetscObject)mat)->prefix, "MatProduct_PtAP", "Mat");
        PetscCall(PetscOptionsBool("-mat_product_algorithm_backend_cpu", "Use CPU code", "MatPtAP", usecpu, &usecpu, NULL));
        PetscOptionsEnd();
      }
      break;
    case MATPRODUCT_RARt:
      if (product->api_user == PETSC_TRUE) {
        PetscOptionsBegin(PetscObjectComm((PetscObject)mat), ((PetscObject)mat)->prefix, "MatRARt", "Mat");
        PetscCall(PetscOptionsBool("-matrart_backend_cpu", "Use CPU code", "MatRARt", usecpu, &usecpu, NULL));
        PetscOptionsEnd();
      } else {
        PetscOptionsBegin(PetscObjectComm((PetscObject)mat), ((PetscObject)mat)->prefix, "MatProduct_RARt", "Mat");
        PetscCall(PetscOptionsBool("-mat_product_algorithm_backend_cpu", "Use CPU code", "MatRARt", usecpu, &usecpu, NULL));
        PetscOptionsEnd();
      }
      break;
    case MATPRODUCT_ABC:
      if (product->api_user == PETSC_TRUE) {
        PetscOptionsBegin(PetscObjectComm((PetscObject)mat), ((PetscObject)mat)->prefix, "MatMatMatMult", "Mat");
        PetscCall(PetscOptionsBool("-matmatmatmult_backend_cpu", "Use CPU code", "MatMatMatMult", usecpu, &usecpu, NULL));
        PetscOptionsEnd();
      } else {
        PetscOptionsBegin(PetscObjectComm((PetscObject)mat), ((PetscObject)mat)->prefix, "MatProduct_ABC", "Mat");
        PetscCall(PetscOptionsBool("-mat_product_algorithm_backend_cpu", "Use CPU code", "MatMatMatMult", usecpu, &usecpu, NULL));
        PetscOptionsEnd();
      }
      break;
    default:
      break;
    }
    if (usecpu == PETSC_TRUE) Biscusp = Ciscusp = PETSC_FALSE;
  }
  /* dispatch */
  if (isdense == PETSC_TRUE) {
    switch (product->type) {
    case MATPRODUCT_AB:
    case MATPRODUCT_AtB:
    case MATPRODUCT_ABt:
    case MATPRODUCT_PtAP:
    case MATPRODUCT_RARt:
      if (product->A->boundtocpu == PETSC_TRUE) {
        PetscCall(MatProductSetFromOptions_SeqAIJ_SeqDense(mat));
      } else {
        mat->ops->productsymbolic = MatProductSymbolic_SeqAIJCUSPARSE_SeqDENSECUDA;
      }
      break;
    case MATPRODUCT_ABC:
      mat->ops->productsymbolic = MatProductSymbolic_ABC_Basic;
      break;
    default:
      break;
    }
  } else if (Biscusp == PETSC_TRUE && Ciscusp == PETSC_TRUE) {
    switch (product->type) {
    case MATPRODUCT_AB:
    case MATPRODUCT_AtB:
    case MATPRODUCT_ABt:
      mat->ops->productsymbolic = MatProductSymbolic_SeqAIJCUSPARSE_SeqAIJCUSPARSE;
      break;
    case MATPRODUCT_PtAP:
    case MATPRODUCT_RARt:
    case MATPRODUCT_ABC:
      mat->ops->productsymbolic = MatProductSymbolic_ABC_Basic;
      break;
    default:
      break;
    }
  } else { /* fallback for AIJ */
    PetscCall(MatProductSetFromOptions_SeqAIJ(mat));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatMult_SeqAIJCUSPARSE(Mat A, Vec xx, Vec yy)
{
  PetscFunctionBegin;
  PetscCall(MatMultAddKernel_SeqAIJCUSPARSE(A, xx, NULL, yy, PETSC_FALSE, PETSC_FALSE));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatMultAdd_SeqAIJCUSPARSE(Mat A, Vec xx, Vec yy, Vec zz)
{
  PetscFunctionBegin;
  PetscCall(MatMultAddKernel_SeqAIJCUSPARSE(A, xx, yy, zz, PETSC_FALSE, PETSC_FALSE));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatMultHermitianTranspose_SeqAIJCUSPARSE(Mat A, Vec xx, Vec yy)
{
  PetscFunctionBegin;
  PetscCall(MatMultAddKernel_SeqAIJCUSPARSE(A, xx, NULL, yy, PETSC_TRUE, PETSC_TRUE));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatMultHermitianTransposeAdd_SeqAIJCUSPARSE(Mat A, Vec xx, Vec yy, Vec zz)
{
  PetscFunctionBegin;
  PetscCall(MatMultAddKernel_SeqAIJCUSPARSE(A, xx, yy, zz, PETSC_TRUE, PETSC_TRUE));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatMultTranspose_SeqAIJCUSPARSE(Mat A, Vec xx, Vec yy)
{
  PetscFunctionBegin;
  PetscCall(MatMultAddKernel_SeqAIJCUSPARSE(A, xx, NULL, yy, PETSC_TRUE, PETSC_FALSE));
  PetscFunctionReturn(PETSC_SUCCESS);
}

__global__ static void ScatterAdd(PetscInt n, PetscInt *idx, const PetscScalar *x, PetscScalar *y)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[idx[i]] += x[i];
}

/* z = op(A) x + y. If trans & !herm, op = ^T; if trans & herm, op = ^H; if !trans, op = no-op */
static PetscErrorCode MatMultAddKernel_SeqAIJCUSPARSE(Mat A, Vec xx, Vec yy, Vec zz, PetscBool trans, PetscBool herm)
{
  Mat_SeqAIJ                   *a              = (Mat_SeqAIJ *)A->data;
  Mat_SeqAIJCUSPARSE           *cusparsestruct = (Mat_SeqAIJCUSPARSE *)A->spptr;
  Mat_SeqAIJCUSPARSEMultStruct *matstruct;
  PetscScalar                  *xarray, *zarray, *dptr, *beta, *xptr;
  cusparseOperation_t           opA = CUSPARSE_OPERATION_NON_TRANSPOSE;
  PetscBool                     compressed;
  PetscInt                      nx, ny;
  PetscDeviceContext            dctx;
  cudaStream_t                  stream;
  cusparseHandle_t              handle;

  PetscFunctionBegin;
  PetscCall(MatSeqAIJCUSPARSE_CUPM_t::GetSparseHandles_(&dctx, &handle, &stream));
  {
    const SparsePointerModeGuard pointer_mode{handle, CUSPARSE_POINTER_MODE_DEVICE};

    PetscCheck(herm == PETSC_FALSE || trans == PETSC_TRUE, PetscObjectComm((PetscObject)A), PETSC_ERR_GPU, "Hermitian and not transpose not supported");
    if (!a->nz) {
      if (yy != nullptr) PetscCall(VecSeq_CUDA::Copy(yy, zz));
      else PetscCall(VecSeq_CUDA::Set(zz, 0));
      PetscFunctionReturn(PETSC_SUCCESS);
    }
    /* The line below is necessary due to the operations that modify the matrix on the CPU (axpy, scale, etc) */
    PetscCall(MatSeqAIJCUSPARSECopyToGPU(A));
    if (trans == PETSC_FALSE) {
      matstruct = (Mat_SeqAIJCUSPARSEMultStruct *)cusparsestruct->mat;
      PetscCheck(matstruct != nullptr, PetscObjectComm((PetscObject)A), PETSC_ERR_GPU, "SeqAIJCUSPARSE does not have a 'mat' (need to fix)");
    } else {
      if (herm == PETSC_TRUE || A->form_explicit_transpose == PETSC_FALSE) {
        opA       = herm == PETSC_TRUE ? CUSPARSE_OPERATION_CONJUGATE_TRANSPOSE : CUSPARSE_OPERATION_TRANSPOSE;
        matstruct = (Mat_SeqAIJCUSPARSEMultStruct *)cusparsestruct->mat;
      } else {
        if (A->transupdated == PETSC_FALSE) PetscCall(MatSeqAIJCUSPARSEFormExplicitTranspose(A));
        matstruct = (Mat_SeqAIJCUSPARSEMultStruct *)cusparsestruct->matTranspose;
      }
    }
    /* Does the matrix use compressed rows (i.e., drop zero rows)? */
    compressed = matstruct->cprowIndices != nullptr ? PETSC_TRUE : PETSC_FALSE;

    try {
      PetscCall(VecCUDAGetArrayRead(xx, (const PetscScalar **)&xarray));
      if (yy == zz) PetscCall(VecCUDAGetArray(zz, &zarray)); /* read & write zz, so need to get up-to-date zarray on GPU */
      else PetscCall(VecCUDAGetArrayWrite(zz, &zarray));     /* write zz, so no need to init zarray on GPU */

      PetscCall(PetscLogGpuTimeBegin());
      if (opA == CUSPARSE_OPERATION_NON_TRANSPOSE) {
        /* z = A x + beta y.
           If A is compressed (with less rows), then Ax is shorter than the full z, so we need a work vector to store Ax.
           When A is non-compressed, and z = y, we can set beta=1 to compute y = Ax + y in one call.
        */
        xptr = xarray;
        dptr = compressed == PETSC_TRUE ? cusparsestruct->workVector->data().get() : zarray;
        beta = (yy == zz && compressed == PETSC_FALSE) ? matstruct->beta_one : matstruct->beta_zero;
        /* Get length of x, y for y=Ax. ny might be shorter than the work vector's allocated length, since the work vector is
            allocated to accommodate different uses. So we get the length info directly from mat.
         */
        if (cusparsestruct->format == MAT_CUSPARSE_CSR) {
          CsrMatrix *mat = (CsrMatrix *)matstruct->mat;
          nx             = mat->num_cols; // since y = Ax
          ny             = mat->num_rows;
        }
      } else {
        /* z = A^T x + beta y
           If A is compressed, then we need a work vector as the shorter version of x to compute A^T x.
           Note A^Tx is of full length, so we set beta to 1.0 if y exists.
         */
        xptr = compressed == PETSC_TRUE ? cusparsestruct->workVector->data().get() : xarray;
        dptr = zarray;
        beta = yy != nullptr ? matstruct->beta_one : matstruct->beta_zero;
        if (compressed == PETSC_TRUE) { /* Scatter x to work vector */
          thrust::device_ptr<PetscScalar> xarr = thrust::device_pointer_cast(xarray);

          PetscCallThrust(thrust::for_each(thrust::cuda::par.on(stream), thrust::make_zip_iterator(thrust::make_tuple(cusparsestruct->workVector->begin(), thrust::make_permutation_iterator(xarr, matstruct->cprowIndices->begin()))),
                                           thrust::make_zip_iterator(thrust::make_tuple(cusparsestruct->workVector->begin(), thrust::make_permutation_iterator(xarr, matstruct->cprowIndices->begin()))) + matstruct->cprowIndices->size(), VecCUDAEqualsReverse()));
        }
        if (cusparsestruct->format == MAT_CUSPARSE_CSR) {
          CsrMatrix *mat = (CsrMatrix *)matstruct->mat;
          nx             = mat->num_rows; // since y = A^T x
          ny             = mat->num_cols;
        }
      }

      /* csr_spmv does y = alpha op(A) x + beta y */
      if (cusparsestruct->format == MAT_CUSPARSE_CSR) {
        PetscCheck(opA >= 0 && opA <= 2, PETSC_COMM_SELF, PETSC_ERR_SUP, "cuSPARSE ABI on cusparseOperation_t has changed and PETSc has not been updated accordingly");

        if (matstruct->cuSpMV[opA].initialized == PETSC_FALSE) { /* built on demand */
          CsrMatrix *mat = (CsrMatrix *)matstruct->mat;
          PetscCallCUSPARSE(cusparseCreateCsr(&matstruct->cuSpMV[opA].matDescr, mat->num_rows, mat->num_cols, mat->num_entries, mat->row_offsets->data().get(), mat->column_indices->data().get(), mat->values->data().get(), csrRowOffsetsType, csrColIndType, CUSPARSE_INDEX_BASE_ZERO, cusparse_scalartype));
          PetscCallCUSPARSE(cusparseCreateDnVec(&matstruct->cuSpMV[opA].vecXDescr, nx, xptr, cusparse_scalartype));
          PetscCallCUSPARSE(cusparseCreateDnVec(&matstruct->cuSpMV[opA].vecYDescr, ny, dptr, cusparse_scalartype));
          PetscCallCUSPARSE(
            cusparseSpMV_bufferSize(handle, opA, matstruct->alpha_one, matstruct->cuSpMV[opA].matDescr, matstruct->cuSpMV[opA].vecXDescr, beta, matstruct->cuSpMV[opA].vecYDescr, cusparse_scalartype, cusparsestruct->spmvAlg, &matstruct->cuSpMV[opA].spmvBufferSize));
          PetscCallCUDA(cudaMalloc(&matstruct->cuSpMV[opA].spmvBuffer, matstruct->cuSpMV[opA].spmvBufferSize));
#if PETSC_PKG_CUDA_VERSION_GE(12, 4, 0) // cusparseSpMV_preprocess is added in 12.4
          PetscCallCUSPARSE(
            cusparseSpMV_preprocess(handle, opA, matstruct->alpha_one, matstruct->cuSpMV[opA].matDescr, matstruct->cuSpMV[opA].vecXDescr, beta, matstruct->cuSpMV[opA].vecYDescr, cusparse_scalartype, cusparsestruct->spmvAlg, matstruct->cuSpMV[opA].spmvBuffer));
#endif
          matstruct->cuSpMV[opA].initialized = PETSC_TRUE;
        } else {
          /* x, y's value pointers might change between calls, but their shape is kept, so we just update pointers */
          PetscCallCUSPARSE(cusparseDnVecSetValues(matstruct->cuSpMV[opA].vecXDescr, xptr));
          PetscCallCUSPARSE(cusparseDnVecSetValues(matstruct->cuSpMV[opA].vecYDescr, dptr));
        }

        PetscCallCUSPARSE(cusparseSpMV(handle, opA, matstruct->alpha_one, matstruct->cuSpMV[opA].matDescr, matstruct->cuSpMV[opA].vecXDescr, beta, matstruct->cuSpMV[opA].vecYDescr, cusparse_scalartype, cusparsestruct->spmvAlg, matstruct->cuSpMV[opA].spmvBuffer));

      } else {
        if (cusparsestruct->nrows) {
          SETERRQ(PETSC_COMM_SELF, PETSC_ERR_SUP, "MAT_CUSPARSE_ELL and MAT_CUSPARSE_HYB are not supported since CUDA-11.0");
        }
      }
      PetscCall(PetscLogGpuTimeEnd());

      if (opA == CUSPARSE_OPERATION_NON_TRANSPOSE) {
        if (yy != nullptr) {                           /* MatMultAdd: zz = A*xx + yy */
          if (compressed == PETSC_TRUE) {              /* A is compressed. We first copy yy to zz, then ScatterAdd the work vector to zz */
            PetscCall(VecSeq_CUDA::Copy(yy, zz));      /* zz = yy */
          } else if (zz != yy) {                       /* A is not compressed. zz already contains A*xx, and we just need to add yy */
            PetscCall(VecSeq_CUDA::AXPY(zz, 1.0, yy)); /* zz += yy */
          }
        } else if (compressed == PETSC_TRUE) { /* MatMult: zz = A*xx. A is compressed, so we zero zz first, then ScatterAdd the work vector to zz */
          PetscCall(VecSeq_CUDA::Set(zz, 0));
        }

        /* ScatterAdd the result from work vector into the full vector when A is compressed */
        if (compressed == PETSC_TRUE) {
          PetscCall(PetscLogGpuTimeBegin());
          PetscInt n = (PetscInt)matstruct->cprowIndices->size();
          ScatterAdd<<<(int)((n + 255) / 256), 256, 0, stream>>>(n, matstruct->cprowIndices->data().get(), cusparsestruct->workVector->data().get(), zarray);
          PetscCall(PetscLogGpuTimeEnd());
        }
      } else {
        if (yy != nullptr && yy != zz) PetscCall(VecSeq_CUDA::AXPY(zz, 1.0, yy)); /* zz += yy */
      }
      PetscCall(VecCUDARestoreArrayRead(xx, (const PetscScalar **)&xarray));
      if (yy == zz) PetscCall(VecCUDARestoreArray(zz, &zarray));
      else PetscCall(VecCUDARestoreArrayWrite(zz, &zarray));
    } catch (char *ex) {
      SETERRQ(PETSC_COMM_SELF, PETSC_ERR_LIB, "CUSPARSE error: %s", ex);
    }
    if (yy != nullptr) PetscCall(PetscLogGpuFlops(2.0 * a->nz));
    else PetscCall(PetscLogGpuFlops(2.0 * a->nz - a->nonzerorowcnt));
    PetscCall(PetscDeviceContextSynchronizeIfWithBarrier_Internal(dctx));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatMultTransposeAdd_SeqAIJCUSPARSE(Mat A, Vec xx, Vec yy, Vec zz)
{
  PetscFunctionBegin;
  PetscCall(MatMultAddKernel_SeqAIJCUSPARSE(A, xx, yy, zz, PETSC_TRUE, PETSC_FALSE));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatGetDiagonal_SeqAIJCUSPARSE(Mat A, Vec diag)
{
  PetscFunctionBegin;
  PetscCall(MatSeqAIJCUSPARSE_CUPM_t::GetDiagonal(A, diag));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatGetRowSumAbs_SeqAIJCUSPARSE(Mat A, Vec v)
{
  PetscFunctionBegin;
  PetscCall(MatSeqAIJCUSPARSE_CUPM_t::GetRowSumAbs(A, v));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatDiagonalScale_SeqAIJCUSPARSE(Mat A, Vec ll, Vec rr)
{
  PetscFunctionBegin;
  PetscCall(MatSeqAIJCUSPARSE_CUPM_t::DiagonalScale(A, ll, rr));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatAssemblyEnd_SeqAIJCUSPARSE(Mat A, MatAssemblyType mode)
{
  PetscFunctionBegin;
  PetscCall(MatSeqAIJCUSPARSE_CUPM_t::AssemblyEnd(A, mode));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  MatCreateSeqAIJCUSPARSE - Creates a sparse matrix in `MATAIJCUSPARSE` (compressed row) format for use on NVIDIA GPUs

  Collective

  Input Parameters:
+ comm - MPI communicator, set to `PETSC_COMM_SELF`
. m    - number of rows
. n    - number of columns
. nz   - number of nonzeros per row (same for all rows), ignored if `nnz` is provide
- nnz  - array containing the number of nonzeros in the various rows (possibly different for each row) or `NULL`

  Output Parameter:
. A - the matrix

  Level: intermediate

  Notes:
  This matrix will ultimately pushed down to NVIDIA GPUs and use the CuSPARSE library for
  calculations. For good matrix assembly performance the user should preallocate the matrix
  storage by setting the parameter `nz` (or the array `nnz`).

  It is recommended that one use the `MatCreate()`, `MatSetType()` and/or `MatSetFromOptions()`,
  MatXXXXSetPreallocation() paradgm instead of this routine directly.
  [MatXXXXSetPreallocation() is, for example, `MatSeqAIJSetPreallocation()`]

  The AIJ format, also called
  compressed row storage, is fully compatible with standard Fortran
  storage.  That is, the stored row and column indices can begin at
  either one (as in Fortran) or zero.

  Specify the preallocated storage with either nz or nnz (not both).
  Set `nz` = `PETSC_DEFAULT` and `nnz` = `NULL` for PETSc to control dynamic memory
  allocation.

  When working with matrices for GPUs, it is often better to use the `MatSetPreallocationCOO()` and `MatSetValuesCOO()` paradigm rather than using this routine and `MatSetValues()`

.seealso: [](ch_matrices), `Mat`, `MATSEQAIJCUSPARSE`, `MatCreate()`, `MatCreateAIJ()`, `MatSetValues()`, `MatSeqAIJSetColumnIndices()`, `MatCreateSeqAIJWithArrays()`, `MATAIJCUSPARSE`,
          `MatSetPreallocationCOO()`, `MatSetValuesCOO()`
@*/
PetscErrorCode MatCreateSeqAIJCUSPARSE(MPI_Comm comm, PetscInt m, PetscInt n, PetscInt nz, const PetscInt nnz[], Mat *A)
{
  return MatSeqAIJCUSPARSE_CUPM_t::CreateSeqAIJ(comm, m, n, nz, nnz, A);
}

static PetscErrorCode MatDestroy_SeqAIJCUSPARSE(Mat A)
{
  return MatSeqAIJCUSPARSE_CUPM_t::Destroy(A);
}

static PetscErrorCode MatDuplicate_SeqAIJCUSPARSE(Mat A, MatDuplicateOption cpvalues, Mat *B)
{
  PetscFunctionBegin;
  PetscCall(MatSeqAIJCUSPARSE_CUPM_t::Duplicate(A, cpvalues, B));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatAXPY_SeqAIJCUSPARSE(Mat Y, PetscScalar a, Mat X, MatStructure str)
{
  Mat_SeqAIJ         *x = (Mat_SeqAIJ *)X->data, *y = (Mat_SeqAIJ *)Y->data;
  Mat_SeqAIJCUSPARSE *cy;
  Mat_SeqAIJCUSPARSE *cx;
  CsrMatrix          *csry, *csrx;
  PetscDeviceContext  dctx;
  cudaStream_t        stream;
  cusparseHandle_t    handle;

  PetscFunctionBegin;
  PetscCall(MatSeqAIJCUSPARSE_CUPM_t::GetSparseHandles_(&dctx, &handle, &stream));
  {
    const SparsePointerModeGuard pointer_mode{handle, CUSPARSE_POINTER_MODE_HOST};

    cy = (Mat_SeqAIJCUSPARSE *)Y->spptr;
    cx = (Mat_SeqAIJCUSPARSE *)X->spptr;
    if (X->ops->axpy != Y->ops->axpy) {
      PetscCall(MatSeqAIJCUSPARSEInvalidateTranspose(Y, PETSC_FALSE));
      PetscCall(MatAXPY_SeqAIJ(Y, a, X, str));
      PetscFunctionReturn(PETSC_SUCCESS);
    }
    /* if we are here, it means both matrices are bound to GPU */
    PetscCall(MatSeqAIJCUSPARSECopyToGPU(Y));
    PetscCall(MatSeqAIJCUSPARSECopyToGPU(X));
    PetscCheck(cy->format == MAT_CUSPARSE_CSR, PetscObjectComm((PetscObject)Y), PETSC_ERR_GPU, "only MAT_CUSPARSE_CSR supported");
    PetscCheck(cx->format == MAT_CUSPARSE_CSR, PetscObjectComm((PetscObject)X), PETSC_ERR_GPU, "only MAT_CUSPARSE_CSR supported");
    csry = (CsrMatrix *)cy->mat->mat;
    csrx = (CsrMatrix *)cx->mat->mat;
    /* see if we can turn this into a cublas axpy */
    if (str != SAME_NONZERO_PATTERN && x->nz == y->nz && x->compressedrow.use == PETSC_FALSE && y->compressedrow.use == PETSC_FALSE) {
      bool eq;

      PetscCallThrust(eq = thrust::equal(thrust::cuda::par.on(stream), csry->row_offsets->begin(), csry->row_offsets->end(), csrx->row_offsets->begin()));
      if (eq) PetscCallThrust(eq = thrust::equal(thrust::cuda::par.on(stream), csry->column_indices->begin(), csry->column_indices->end(), csrx->column_indices->begin()));
      if (eq) str = SAME_NONZERO_PATTERN;
    }
    /* spgeam is buggy with one column */
    if (Y->cmap->n == 1 && str != SAME_NONZERO_PATTERN) str = DIFFERENT_NONZERO_PATTERN;

#if !PetscDefined(USE_64BIT_INDICES) // cusparseScsrgeam2 etc. do not support 64bit indices
    if (str == SUBSET_NONZERO_PATTERN) {
      PetscScalar       *ay, b = 1.0;
      const PetscScalar *ax;
      size_t             bufferSize;
      void              *buffer;

      PetscCall(MatSeqAIJCUSPARSEGetArrayRead(X, &ax));
      PetscCall(MatSeqAIJCUSPARSEGetArray(Y, &ay));
      PetscCallCUSPARSE(cusparse_csr_spgeam_bufferSize(handle, Y->rmap->n, Y->cmap->n, &a, cx->mat->descr, x->nz, ax, csrx->row_offsets->data().get(), csrx->column_indices->data().get(), &b, cy->mat->descr, y->nz, ay, csry->row_offsets->data().get(),
                                                       csry->column_indices->data().get(), cy->mat->descr, ay, csry->row_offsets->data().get(), csry->column_indices->data().get(), &bufferSize));
      PetscCallCUDA(cudaMalloc(&buffer, bufferSize));
      PetscCall(PetscLogGpuTimeBegin());
      PetscCallCUSPARSE(cusparse_csr_spgeam(handle, Y->rmap->n, Y->cmap->n, &a, cx->mat->descr, x->nz, ax, csrx->row_offsets->data().get(), csrx->column_indices->data().get(), &b, cy->mat->descr, y->nz, ay, csry->row_offsets->data().get(),
                                            csry->column_indices->data().get(), cy->mat->descr, ay, csry->row_offsets->data().get(), csry->column_indices->data().get(), buffer));
      PetscCall(PetscLogGpuFlops(x->nz + y->nz));
      PetscCall(PetscLogGpuTimeEnd());
      PetscCallCUDA(cudaFree(buffer));

      PetscCall(MatSeqAIJCUSPARSERestoreArrayRead(X, &ax));
      PetscCall(MatSeqAIJCUSPARSERestoreArray(Y, &ay));
    } else
#endif
      if (str == SAME_NONZERO_PATTERN) {
      PetscCall(MatSeqAIJCUSPARSE_CUPM_t::AXPY_SameNZ(Y, a, X));
    } else {
      PetscCall(MatSeqAIJCUSPARSEInvalidateTranspose(Y, PETSC_FALSE));
      PetscCall(MatAXPY_SeqAIJ(Y, a, X, str));
    }
    PetscCall(PetscDeviceContextSynchronizeIfWithBarrier_Internal(dctx));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatScale_SeqAIJCUSPARSE(Mat Y, PetscScalar a)
{
  PetscFunctionBegin;
  PetscCall(MatSeqAIJCUSPARSE_CUPM_t::Scale(Y, a));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatZeroEntries_SeqAIJCUSPARSE(Mat A)
{
  PetscFunctionBegin;
  PetscCall(MatSeqAIJCUSPARSE_CUPM_t::ZeroEntries(A));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatGetCurrentMemType_SeqAIJCUSPARSE(Mat A, PetscMemType *m)
{
  PetscFunctionBegin;
  PetscCall(MatSeqAIJCUSPARSE_CUPM_t::GetCurrentMemType(A, m));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatBindToCPU_SeqAIJCUSPARSE(Mat A, PetscBool flg)
{
  Mat_SeqAIJ *a = (Mat_SeqAIJ *)A->data;

  PetscFunctionBegin;
  if (A->factortype != MAT_FACTOR_NONE) {
    A->boundtocpu = flg;
    PetscFunctionReturn(PETSC_SUCCESS);
  }
  if (flg == PETSC_TRUE) {
    PetscCall(MatSeqAIJCUSPARSECopyFromGPU(A));

    A->ops->scale                     = MatScale_SeqAIJ;
    A->ops->getdiagonal               = MatGetDiagonal_SeqAIJ;
    A->ops->getrowsumabs              = MatGetRowSumAbs_SeqAIJ;
    A->ops->diagonalscale             = MatDiagonalScale_SeqAIJ;
    A->ops->axpy                      = MatAXPY_SeqAIJ;
    A->ops->zeroentries               = MatZeroEntries_SeqAIJ;
    A->ops->mult                      = MatMult_SeqAIJ;
    A->ops->multadd                   = MatMultAdd_SeqAIJ;
    A->ops->multtranspose             = MatMultTranspose_SeqAIJ;
    A->ops->multtransposeadd          = MatMultTransposeAdd_SeqAIJ;
    A->ops->multhermitiantranspose    = NULL;
    A->ops->multhermitiantransposeadd = NULL;
    A->ops->productsetfromoptions     = MatProductSetFromOptions_SeqAIJ;
    A->ops->getcurrentmemtype         = NULL;
    PetscCall(PetscMemzero(a->ops, sizeof(Mat_SeqAIJOps)));
    PetscCall(PetscObjectComposeFunction((PetscObject)A, "MatSeqAIJCopySubArray_C", NULL));
    PetscCall(PetscObjectComposeFunction((PetscObject)A, "MatProductSetFromOptions_seqaijcusparse_seqdensecuda_C", NULL));
    PetscCall(PetscObjectComposeFunction((PetscObject)A, "MatProductSetFromOptions_seqaijcusparse_seqdense_C", NULL));
    PetscCall(PetscObjectComposeFunction((PetscObject)A, "MatSetPreallocationCOO_C", NULL));
    PetscCall(PetscObjectComposeFunction((PetscObject)A, "MatSetValuesCOO_C", NULL));
    PetscCall(PetscObjectComposeFunction((PetscObject)A, "MatProductSetFromOptions_seqaijcusparse_seqaijcusparse_C", NULL));
  } else {
    A->ops->scale                     = MatScale_SeqAIJCUSPARSE;
    A->ops->getdiagonal               = MatGetDiagonal_SeqAIJCUSPARSE;
    A->ops->getrowsumabs              = MatGetRowSumAbs_SeqAIJCUSPARSE;
    A->ops->diagonalscale             = MatDiagonalScale_SeqAIJCUSPARSE;
    A->ops->axpy                      = MatAXPY_SeqAIJCUSPARSE;
    A->ops->zeroentries               = MatZeroEntries_SeqAIJCUSPARSE;
    A->ops->mult                      = MatMult_SeqAIJCUSPARSE;
    A->ops->multadd                   = MatMultAdd_SeqAIJCUSPARSE;
    A->ops->multtranspose             = MatMultTranspose_SeqAIJCUSPARSE;
    A->ops->multtransposeadd          = MatMultTransposeAdd_SeqAIJCUSPARSE;
    A->ops->multhermitiantranspose    = MatMultHermitianTranspose_SeqAIJCUSPARSE;
    A->ops->multhermitiantransposeadd = MatMultHermitianTransposeAdd_SeqAIJCUSPARSE;
    A->ops->productsetfromoptions     = MatProductSetFromOptions_SeqAIJCUSPARSE;
    A->ops->getcurrentmemtype         = MatGetCurrentMemType_SeqAIJCUSPARSE;
    a->ops->getarray                  = MatSeqAIJGetArray_SeqAIJCUSPARSE;
    a->ops->restorearray              = MatSeqAIJRestoreArray_SeqAIJCUSPARSE;
    a->ops->getarrayread              = MatSeqAIJGetArrayRead_SeqAIJCUSPARSE;
    a->ops->restorearrayread          = MatSeqAIJRestoreArrayRead_SeqAIJCUSPARSE;
    a->ops->getarraywrite             = MatSeqAIJGetArrayWrite_SeqAIJCUSPARSE;
    a->ops->restorearraywrite         = MatSeqAIJRestoreArrayWrite_SeqAIJCUSPARSE;
    a->ops->getcsrandmemtype          = MatSeqAIJGetCSRAndMemType_SeqAIJCUSPARSE;

    PetscCall(PetscObjectComposeFunction((PetscObject)A, "MatSeqAIJCopySubArray_C", MatSeqAIJCopySubArray_SeqAIJCUSPARSE));
    PetscCall(PetscObjectComposeFunction((PetscObject)A, "MatProductSetFromOptions_seqaijcusparse_seqdensecuda_C", MatProductSetFromOptions_SeqAIJCUSPARSE));
    PetscCall(PetscObjectComposeFunction((PetscObject)A, "MatProductSetFromOptions_seqaijcusparse_seqdense_C", MatProductSetFromOptions_SeqAIJCUSPARSE));
    PetscCall(PetscObjectComposeFunction((PetscObject)A, "MatSetPreallocationCOO_C", MatSetPreallocationCOO_SeqAIJCUSPARSE));
    PetscCall(PetscObjectComposeFunction((PetscObject)A, "MatSetValuesCOO_C", MatSetValuesCOO_SeqAIJCUSPARSE));
    PetscCall(PetscObjectComposeFunction((PetscObject)A, "MatProductSetFromOptions_seqaijcusparse_seqaijcusparse_C", MatProductSetFromOptions_SeqAIJCUSPARSE));
  }
  A->boundtocpu = flg;
  a->inode.use  = (flg == PETSC_TRUE && a->inode.size_csr != nullptr) ? PETSC_TRUE : PETSC_FALSE;
  PetscFunctionReturn(PETSC_SUCCESS);
}

PETSC_INTERN PetscErrorCode MatConvert_SeqAIJ_SeqAIJCUSPARSE(Mat A, MatType, MatReuse reuse, Mat *newmat)
{
  Mat B;

  PetscFunctionBegin;
  PetscCall(PetscDeviceInitialize(PETSC_DEVICE_CUDA)); /* first use of CUSPARSE may be via MatConvert */
  if (reuse == MAT_INITIAL_MATRIX) {
    PetscCall(MatDuplicate(A, MAT_COPY_VALUES, newmat));
  } else if (reuse == MAT_REUSE_MATRIX) {
    PetscCall(MatCopy(A, *newmat, SAME_NONZERO_PATTERN));
  }
  B = *newmat;

  PetscCall(PetscFree(B->defaultvectype));
  PetscCall(PetscStrallocpy(VECCUDA, &B->defaultvectype));

  if (reuse != MAT_REUSE_MATRIX && B->spptr == nullptr) {
    if (B->factortype == MAT_FACTOR_NONE) {
      Mat_SeqAIJCUSPARSE *spptr;
      PetscCall(PetscNew(&spptr));
      spptr->format     = MAT_CUSPARSE_CSR;
      spptr->spmvAlg    = CUSPARSE_SPMV_CSR_ALG1; /* default, since we only support csr */
      spptr->spmmAlg    = CUSPARSE_SPMM_CSR_ALG1; /* default, only support column-major dense matrix B */
      spptr->csr2cscAlg = CUSPARSE_CSR2CSC_ALG1;
      B->spptr          = spptr;
    } else {
      Mat_SeqAIJCUSPARSETriFactors *spptr;

      PetscCall(PetscNew(&spptr));
      B->spptr = spptr;
    }
    B->offloadmask = PETSC_OFFLOAD_UNALLOCATED;
  }
  B->ops->assemblyend       = MatAssemblyEnd_SeqAIJCUSPARSE;
  B->ops->destroy           = MatDestroy_SeqAIJCUSPARSE;
  B->ops->setoption         = MatSetOption_SeqAIJCUSPARSE;
  B->ops->setfromoptions    = MatSetFromOptions_SeqAIJCUSPARSE;
  B->ops->bindtocpu         = MatBindToCPU_SeqAIJCUSPARSE;
  B->ops->duplicate         = MatDuplicate_SeqAIJCUSPARSE;
  B->ops->getcurrentmemtype = MatGetCurrentMemType_SeqAIJCUSPARSE;

  PetscCall(MatBindToCPU_SeqAIJCUSPARSE(B, PETSC_FALSE));
  PetscCall(PetscObjectChangeTypeName((PetscObject)B, MATSEQAIJCUSPARSE));
  PetscCall(PetscObjectComposeFunction((PetscObject)B, "MatCUSPARSESetFormat_C", MatCUSPARSESetFormat_SeqAIJCUSPARSE));
#if PetscDefined(HAVE_HYPRE)
  PetscCall(PetscObjectComposeFunction((PetscObject)B, "MatConvert_seqaijcusparse_hypre_C", MatConvert_AIJ_HYPRE));
#endif
  PetscCall(PetscObjectComposeFunction((PetscObject)B, "MatCUSPARSESetUseCPUSolve_C", MatCUSPARSESetUseCPUSolve_SeqAIJCUSPARSE));
  PetscFunctionReturn(PETSC_SUCCESS);
}

PETSC_EXTERN PetscErrorCode MatCreate_SeqAIJCUSPARSE(Mat B)
{
  PetscFunctionBegin;
  PetscCall(MatCreate_SeqAIJ(B));
  PetscCall(MatConvert_SeqAIJ_SeqAIJCUSPARSE(B, MATSEQAIJCUSPARSE, MAT_INPLACE_MATRIX, &B));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*MC
   MATSEQAIJCUSPARSE - MATAIJCUSPARSE = "(seq)aijcusparse" - A matrix type to be used for sparse matrices on NVIDIA GPUs.

   Options Database Keys:
+  -mat_type aijcusparse                           - Sets the matrix type to `MATSEQAIJCUSPARSE` during a call to `MatSetFromOptions()`
.  -mat_cusparse_storage_format (csr|ell|hyb)      - Sets the storage format of matrices (for `MatMult()` and factors in `MatSolve()`).
.  -mat_cusparse_mult_storage_format (csr|ell|hyb) - Sets the storage format of matrices (for `MatMult()`).
-  -mat_cusparse_use_cpu_solve (true|false)        - Performs the `MatSolve()` on the CPU.

  Level: beginner

  Notes:
  These matrices can be in either CSR, ELL, or HYB format.

  All matrix calculations are performed on NVIDIA GPUs using the cuSPARSE library.

  Uses 32-bit integers internally. If PETSc is configured `--with-64-bit-indices`, the integer row and column indices are stored on the GPU with `int`. It is unclear what happens
  if some integer values passed in do not fit in `int`.

.seealso: [](ch_matrices), `Mat`, `MatCreateSeqAIJCUSPARSE()`, `MatCUSPARSESetUseCPUSolve()`, `MATAIJCUSPARSE`, `MatCreateAIJCUSPARSE()`, `MatCUSPARSESetFormat()`, `MatCUSPARSEStorageFormat`, `MatCUSPARSEFormatOperation`
M*/

PETSC_INTERN PetscErrorCode MatSolverTypeRegister_CUSPARSE(void)
{
  PetscFunctionBegin;
  PetscCall(MatSolverTypeRegister(MATSOLVERCUSPARSE, MATSEQAIJCUSPARSE, MAT_FACTOR_LU, MatGetFactor_seqaijcusparse_cusparse));
  PetscCall(MatSolverTypeRegister(MATSOLVERCUSPARSE, MATSEQAIJCUSPARSE, MAT_FACTOR_CHOLESKY, MatGetFactor_seqaijcusparse_cusparse));
  PetscCall(MatSolverTypeRegister(MATSOLVERCUSPARSE, MATSEQAIJCUSPARSE, MAT_FACTOR_ILU, MatGetFactor_seqaijcusparse_cusparse));
  PetscCall(MatSolverTypeRegister(MATSOLVERCUSPARSE, MATSEQAIJCUSPARSE, MAT_FACTOR_ICC, MatGetFactor_seqaijcusparse_cusparse));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatSeqAIJCUSPARSE_Destroy(Mat mat)
{
  Mat_SeqAIJCUSPARSE *cusp = static_cast<Mat_SeqAIJCUSPARSE *>(mat->spptr);

  PetscFunctionBegin;
  if (cusp != nullptr) {
    PetscCall(MatSeqAIJCUSPARSEMultStruct_Destroy(&cusp->mat, cusp->format));
    PetscCall(MatSeqAIJCUSPARSEMultStruct_Destroy(&cusp->matTranspose, cusp->format));
    delete cusp->workVector;
    delete cusp->rowoffsets_gpu;
    delete cusp->csr2csc_i;
    delete cusp->coords;
    PetscCall(PetscFree(mat->spptr));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode CsrMatrix_Destroy(CsrMatrix **mat)
{
  PetscFunctionBegin;
  if (*mat != nullptr) {
    delete (*mat)->values;
    delete (*mat)->column_indices;
    delete (*mat)->row_offsets;
    delete *mat;
    *mat = 0;
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatSeqAIJCUSPARSEMultStruct_Destroy(Mat_SeqAIJCUSPARSEMultStruct **matstruct, MatCUSPARSEStorageFormat format)
{
  CsrMatrix *mat;

  PetscFunctionBegin;
  if (*matstruct != nullptr) {
    if ((*matstruct)->mat != nullptr) {
      if (format == MAT_CUSPARSE_ELL || format == MAT_CUSPARSE_HYB) {
        SETERRQ(PETSC_COMM_SELF, PETSC_ERR_SUP, "MAT_CUSPARSE_ELL and MAT_CUSPARSE_HYB are not supported since CUDA-11.0");
      } else {
        mat = (CsrMatrix *)(*matstruct)->mat;
        PetscCall(CsrMatrix_Destroy(&mat));
      }
    }
    if ((*matstruct)->descr != nullptr) PetscCallCUSPARSE(cusparseDestroyMatDescr((*matstruct)->descr));
    delete (*matstruct)->cprowIndices;
    PetscCallCUDA(cudaFree((*matstruct)->alpha_one));
    PetscCallCUDA(cudaFree((*matstruct)->beta_zero));
    PetscCallCUDA(cudaFree((*matstruct)->beta_one));

    Mat_SeqAIJCUSPARSEMultStruct *mdata = *matstruct;
    if (mdata->matDescr != nullptr) PetscCallCUSPARSE(cusparseDestroySpMat(mdata->matDescr));

    for (int i = 0; i < 3; i++) {
      if (mdata->cuSpMV[i].initialized == PETSC_TRUE) {
        PetscCallCUDA(cudaFree(mdata->cuSpMV[i].spmvBuffer));
        PetscCallCUSPARSE(cusparseDestroyDnVec(mdata->cuSpMV[i].vecXDescr));
        PetscCallCUSPARSE(cusparseDestroyDnVec(mdata->cuSpMV[i].vecYDescr));
        PetscCallCUSPARSE(cusparseDestroySpMat(mdata->cuSpMV[i].matDescr));
      }
    }
    delete *matstruct;
    *matstruct = NULL;
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode MatSeqAIJCUSPARSETriFactors_Reset(Mat_SeqAIJCUSPARSETriFactors_p *trifactors)
{
  Mat_SeqAIJCUSPARSETriFactors *fs = *trifactors;

  PetscFunctionBegin;
  if (fs != nullptr) {
    delete fs->rpermIndices;
    delete fs->cpermIndices;
    fs->rpermIndices  = NULL;
    fs->cpermIndices  = NULL;
    fs->init_dev_prop = PETSC_FALSE;
    PetscCallCUDA(cudaFree(fs->csrRowPtr));
    PetscCallCUDA(cudaFree(fs->csrColIdx));
    PetscCallCUDA(cudaFree(fs->csrRowPtr32));
    PetscCallCUDA(cudaFree(fs->csrColIdx32));
    PetscCallCUDA(cudaFree(fs->csrVal));
    PetscCallCUDA(cudaFree(fs->diag));
    PetscCallCUDA(cudaFree(fs->X));
    PetscCallCUDA(cudaFree(fs->Y));
    // PetscCallCUDA(cudaFree(fs->factBuffer_M)); /* No needed since factBuffer_M shares with one of spsvBuffer_L/U */
    PetscCallCUDA(cudaFree(fs->spsvBuffer_L));
    PetscCallCUDA(cudaFree(fs->spsvBuffer_U));
    PetscCallCUDA(cudaFree(fs->spsvBuffer_Lt));
    PetscCallCUDA(cudaFree(fs->spsvBuffer_Ut));
    PetscCallCUSPARSE(cusparseDestroyMatDescr(fs->matDescr_M));
    if (fs->spMatDescr_L != nullptr) PetscCallCUSPARSE(cusparseDestroySpMat(fs->spMatDescr_L));
    if (fs->spMatDescr_U != nullptr) PetscCallCUSPARSE(cusparseDestroySpMat(fs->spMatDescr_U));
    PetscCallCUSPARSE(cusparseSpSV_destroyDescr(fs->spsvDescr_L));
    PetscCallCUSPARSE(cusparseSpSV_destroyDescr(fs->spsvDescr_Lt));
    PetscCallCUSPARSE(cusparseSpSV_destroyDescr(fs->spsvDescr_U));
    PetscCallCUSPARSE(cusparseSpSV_destroyDescr(fs->spsvDescr_Ut));
    if (fs->dnVecDescr_X != nullptr) PetscCallCUSPARSE(cusparseDestroyDnVec(fs->dnVecDescr_X));
    if (fs->dnVecDescr_Y != nullptr) PetscCallCUSPARSE(cusparseDestroyDnVec(fs->dnVecDescr_Y));
    PetscCallCUSPARSE(cusparseDestroyCsrilu02Info(fs->ilu0Info_M));
    PetscCallCUSPARSE(cusparseDestroyCsric02Info(fs->ic0Info_M));
    PetscCall(PetscFree(fs->csrRowPtr_h));
    PetscCall(PetscFree(fs->csrVal_h));
    PetscCall(PetscFree(fs->diag_h));
    fs->createdTransposeSpSVDescr    = PETSC_FALSE;
    fs->updatedTransposeSpSVAnalysis = PETSC_FALSE;
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatSeqAIJCUSPARSETriFactors_Destroy(Mat_SeqAIJCUSPARSETriFactors **trifactors)
{
  PetscFunctionBegin;
  if (*trifactors != nullptr) {
    PetscCall(MatSeqAIJCUSPARSETriFactors_Reset(trifactors));
    PetscCall(PetscFree(*trifactors));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatSeqAIJCUSPARSEInvalidateTranspose(Mat A, PetscBool destroy)
{
  Mat_SeqAIJCUSPARSE *cusp = (Mat_SeqAIJCUSPARSE *)A->spptr;

  PetscFunctionBegin;
  PetscCheckTypeName(A, MATSEQAIJCUSPARSE);
  if (cusp == nullptr) PetscFunctionReturn(PETSC_SUCCESS);
  if (destroy == PETSC_TRUE) {
    PetscCall(MatSeqAIJCUSPARSEMultStruct_Destroy(&cusp->matTranspose, cusp->format));
    delete cusp->csr2csc_i;
    cusp->csr2csc_i = NULL;
  }
  A->transupdated = PETSC_FALSE;
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatSetPreallocationCOO_SeqAIJCUSPARSE(Mat mat, PetscCount coo_n, PetscInt coo_i[], PetscInt coo_j[])
{
  PetscFunctionBegin;
  PetscCall(MatSeqAIJCUSPARSE_CUPM_t::SetPreallocationCOO(mat, coo_n, coo_i, coo_j));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatSetValuesCOO_SeqAIJCUSPARSE(Mat A, const PetscScalar v[], InsertMode imode)
{
  PetscFunctionBegin;
  PetscCall(MatSeqAIJCUSPARSE_CUPM_t::SetValuesCOO(A, v, imode));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  MatSeqAIJCUSPARSEGetIJ - returns the device row storage `i` and `j` indices for `MATSEQAIJCUSPARSE` matrices.

  Not Collective

  Input Parameters:
+ A          - the matrix
- compressed - `PETSC_TRUE` or `PETSC_FALSE` indicating the matrix data structure should be always returned in compressed form

  Output Parameters:
+ i - the CSR row pointers
- j - the CSR column indices

  Level: developer

  Note:
  When compressed is true, the CSR structure does not contain empty rows

.seealso: [](ch_matrices), `Mat`, `MatSeqAIJCUSPARSERestoreIJ()`, `MatSeqAIJCUSPARSEGetArrayRead()`
@*/
PetscErrorCode MatSeqAIJCUSPARSEGetIJ(Mat A, PetscBool compressed, const PetscInt *i[], const PetscInt *j[])
{
  PetscFunctionBegin;
  PetscCall(MatSeqAIJCUSPARSE_CUPM_t::GetIJ(A, compressed, i, j));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  MatSeqAIJCUSPARSERestoreIJ - restore the device row storage `i` and `j` indices obtained with `MatSeqAIJCUSPARSEGetIJ()`

  Not Collective

  Input Parameters:
+ A          - the matrix
. compressed - `PETSC_TRUE` or `PETSC_FALSE` indicating the matrix data structure should be always returned in compressed form
. i          - the CSR row pointers
- j          - the CSR column indices

  Level: developer

.seealso: [](ch_matrices), `Mat`, `MatSeqAIJCUSPARSEGetIJ()`
@*/
PetscErrorCode MatSeqAIJCUSPARSERestoreIJ(Mat A, PetscBool compressed, const PetscInt *i[], const PetscInt *j[])
{
  PetscFunctionBegin;
  PetscCall(MatSeqAIJCUSPARSE_CUPM_t::RestoreIJ(A, compressed, i, j));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  MatSeqAIJCUSPARSEGetArrayRead - gives read-only access to the array where the device data for a `MATSEQAIJCUSPARSE` matrix nonzero entries are stored

  Not Collective

  Input Parameter:
. A - a `MATSEQAIJCUSPARSE` matrix

  Output Parameter:
. a - pointer to the device data

  Level: developer

  Note:
  Will trigger host-to-device copies if the most up-to-date matrix data is on the host

.seealso: [](ch_matrices), `Mat`, `MatSeqAIJCUSPARSEGetArray()`, `MatSeqAIJCUSPARSEGetArrayWrite()`, `MatSeqAIJCUSPARSERestoreArrayRead()`
@*/
PetscErrorCode MatSeqAIJCUSPARSEGetArrayRead(Mat A, const PetscScalar **a)
{
  return MatSeqAIJCUSPARSE_CUPM_t::GetArrayRead(A, a);
}

/*@
  MatSeqAIJCUSPARSERestoreArrayRead - restore the read-only access array obtained from `MatSeqAIJCUSPARSEGetArrayRead()`

  Not Collective

  Input Parameters:
+ A - a `MATSEQAIJCUSPARSE` matrix
- a - pointer to the device data

  Level: developer

.seealso: [](ch_matrices), `Mat`, `MatSeqAIJCUSPARSEGetArrayRead()`
@*/
PetscErrorCode MatSeqAIJCUSPARSERestoreArrayRead(Mat A, const PetscScalar **a)
{
  return MatSeqAIJCUSPARSE_CUPM_t::RestoreArrayRead(A, a);
}

/*@
  MatSeqAIJCUSPARSEGetArray - gives read-write access to the array where the device data for a `MATSEQAIJCUSPARSE` matrix is stored

  Not Collective

  Input Parameter:
. A - a `MATSEQAIJCUSPARSE` matrix

  Output Parameter:
. a - pointer to the device data

  Level: developer

  Note:
  Will trigger host-to-device copies if the most up-to-date matrix data is on the host

.seealso: [](ch_matrices), `Mat`, `MatSeqAIJCUSPARSEGetArrayRead()`, `MatSeqAIJCUSPARSEGetArrayWrite()`, `MatSeqAIJCUSPARSERestoreArray()`
@*/
PetscErrorCode MatSeqAIJCUSPARSEGetArray(Mat A, PetscScalar **a)
{
  return MatSeqAIJCUSPARSE_CUPM_t::GetArray(A, a);
}
/*@
  MatSeqAIJCUSPARSERestoreArray - restore the read-write access array obtained from `MatSeqAIJCUSPARSEGetArray()`

  Not Collective

  Input Parameters:
+ A - a `MATSEQAIJCUSPARSE` matrix
- a - pointer to the device data

  Level: developer

.seealso: [](ch_matrices), `Mat`, `MatSeqAIJCUSPARSEGetArray()`
@*/
PetscErrorCode MatSeqAIJCUSPARSERestoreArray(Mat A, PetscScalar **a)
{
  return MatSeqAIJCUSPARSE_CUPM_t::RestoreArray(A, a);
}

/*@
  MatSeqAIJCUSPARSEGetArrayWrite - gives write access to the array where the device data for a `MATSEQAIJCUSPARSE` matrix is stored

  Not Collective

  Input Parameter:
. A - a `MATSEQAIJCUSPARSE` matrix

  Output Parameter:
. a - pointer to the device data

  Level: developer

  Note:
  Does not trigger any host to device copies.

  It marks the data GPU valid so users must set all the values in `a` to ensure out-of-date data is not considered current

.seealso: [](ch_matrices), `Mat`, `MatSeqAIJCUSPARSEGetArray()`, `MatSeqAIJCUSPARSEGetArrayRead()`, `MatSeqAIJCUSPARSERestoreArrayWrite()`
@*/
PetscErrorCode MatSeqAIJCUSPARSEGetArrayWrite(Mat A, PetscScalar **a)
{
  return MatSeqAIJCUSPARSE_CUPM_t::GetArrayWrite(A, a);
}

/*@
  MatSeqAIJCUSPARSERestoreArrayWrite - restore the write-only access array obtained from `MatSeqAIJCUSPARSEGetArrayWrite()`

  Not Collective

  Input Parameters:
+ A - a `MATSEQAIJCUSPARSE` matrix
- a - pointer to the device data

  Level: developer

.seealso: [](ch_matrices), `Mat`, `MatSeqAIJCUSPARSEGetArrayWrite()`
@*/
PetscErrorCode MatSeqAIJCUSPARSERestoreArrayWrite(Mat A, PetscScalar **a)
{
  return MatSeqAIJCUSPARSE_CUPM_t::RestoreArrayWrite(A, a);
}

struct IJCompare4 {
  __host__ __device__ inline bool operator()(const thrust::tuple<PetscInt, PetscInt, PetscScalar, PetscInt> &t1, const thrust::tuple<PetscInt, PetscInt, PetscScalar, PetscInt> &t2)
  {
    if (thrust::get<0>(t1) < thrust::get<0>(t2)) return true;
    if (thrust::get<0>(t1) == thrust::get<0>(t2)) return thrust::get<1>(t1) < thrust::get<1>(t2);
    return false;
  }
};

struct Shift {
  PetscInt _shift;

  Shift(PetscInt shift) : _shift(shift) { }
  __host__ __device__ inline PetscInt operator()(const PetscInt &c) { return c + _shift; }
};

/* merges two SeqAIJCUSPARSE matrices A, B by concatenating their rows. [A';B']' operation in MATLAB notation */
PetscErrorCode MatSeqAIJCUSPARSEMergeMats(Mat A, Mat B, MatReuse reuse, Mat *C)
{
  Mat_SeqAIJ                   *a = (Mat_SeqAIJ *)A->data, *b = (Mat_SeqAIJ *)B->data, *c;
  Mat_SeqAIJCUSPARSE           *Acusp = (Mat_SeqAIJCUSPARSE *)A->spptr, *Bcusp = (Mat_SeqAIJCUSPARSE *)B->spptr, *Ccusp;
  Mat_SeqAIJCUSPARSEMultStruct *Cmat;
  CsrMatrix                    *Acsr, *Bcsr, *Ccsr;
  PetscInt                      Annz, Bnnz;
  PetscInt                      i, m, n, zero = 0;
  PetscDeviceContext            dctx;
  cudaStream_t                  stream;

  PetscFunctionBegin;
  PetscValidHeaderSpecific(A, MAT_CLASSID, 1);
  PetscValidHeaderSpecific(B, MAT_CLASSID, 2);
  PetscAssertPointer(C, 4);
  PetscCheckTypeName(A, MATSEQAIJCUSPARSE);
  PetscCheckTypeName(B, MATSEQAIJCUSPARSE);
  PetscCheck(A->rmap->n == B->rmap->n, PETSC_COMM_SELF, PETSC_ERR_ARG_SIZ, "Invalid number or rows %" PetscInt_FMT " != %" PetscInt_FMT, A->rmap->n, B->rmap->n);
  PetscCheck(reuse != MAT_INPLACE_MATRIX, PETSC_COMM_SELF, PETSC_ERR_SUP, "MAT_INPLACE_MATRIX not supported");
  PetscCheck(Acusp->format != MAT_CUSPARSE_ELL && Acusp->format != MAT_CUSPARSE_HYB, PETSC_COMM_SELF, PETSC_ERR_SUP, "Not implemented");
  PetscCheck(Bcusp->format != MAT_CUSPARSE_ELL && Bcusp->format != MAT_CUSPARSE_HYB, PETSC_COMM_SELF, PETSC_ERR_SUP, "Not implemented");
  PetscCall(MatSeqAIJCUSPARSE_CUPM_t::GetHandles_(&dctx, &stream));
  if (reuse == MAT_INITIAL_MATRIX) {
    m = A->rmap->n;
    n = A->cmap->n + B->cmap->n;
    PetscCall(MatCreate(PETSC_COMM_SELF, C));
    PetscCall(MatSetSizes(*C, m, n, m, n));
    PetscCall(MatSetType(*C, MATSEQAIJCUSPARSE));
    c                       = (Mat_SeqAIJ *)(*C)->data;
    Ccusp                   = (Mat_SeqAIJCUSPARSE *)(*C)->spptr;
    Cmat                    = new Mat_SeqAIJCUSPARSEMultStruct;
    Ccsr                    = new CsrMatrix;
    Cmat->cprowIndices      = NULL;
    c->compressedrow.use    = PETSC_FALSE;
    c->compressedrow.nrows  = 0;
    c->compressedrow.i      = NULL;
    c->compressedrow.rindex = NULL;
    Ccusp->workVector       = NULL;
    Ccusp->nrows            = m;
    Ccusp->mat              = Cmat;
    Ccusp->mat->mat         = Ccsr;
    Ccsr->num_rows          = m;
    Ccsr->num_cols          = n;
    PetscCallCUSPARSE(cusparseCreateMatDescr(&Cmat->descr));
    PetscCallCUSPARSE(cusparseSetMatIndexBase(Cmat->descr, CUSPARSE_INDEX_BASE_ZERO));
    PetscCallCUSPARSE(cusparseSetMatType(Cmat->descr, CUSPARSE_MATRIX_TYPE_GENERAL));
    PetscCallCUDA(cudaMalloc((void **)&Cmat->alpha_one, sizeof(PetscScalar)));
    PetscCallCUDA(cudaMalloc((void **)&Cmat->beta_zero, sizeof(PetscScalar)));
    PetscCallCUDA(cudaMalloc((void **)&Cmat->beta_one, sizeof(PetscScalar)));
    PetscCallCUDA(cudaMemcpyAsync(Cmat->alpha_one, &PETSC_CUSPARSE_ONE, sizeof(PetscScalar), cudaMemcpyHostToDevice, stream));
    PetscCallCUDA(cudaMemcpyAsync(Cmat->beta_zero, &PETSC_CUSPARSE_ZERO, sizeof(PetscScalar), cudaMemcpyHostToDevice, stream));
    PetscCallCUDA(cudaMemcpyAsync(Cmat->beta_one, &PETSC_CUSPARSE_ONE, sizeof(PetscScalar), cudaMemcpyHostToDevice, stream));
    PetscCall(MatSeqAIJCUSPARSECopyToGPU(A));
    PetscCall(MatSeqAIJCUSPARSECopyToGPU(B));
    PetscCheck(Acusp->mat != nullptr, PETSC_COMM_SELF, PETSC_ERR_COR, "Missing Mat_SeqAIJCUSPARSEMultStruct");
    PetscCheck(Bcusp->mat != nullptr, PETSC_COMM_SELF, PETSC_ERR_COR, "Missing Mat_SeqAIJCUSPARSEMultStruct");

    Acsr              = (CsrMatrix *)Acusp->mat->mat;
    Bcsr              = (CsrMatrix *)Bcusp->mat->mat;
    Annz              = (PetscInt)Acsr->column_indices->size();
    Bnnz              = (PetscInt)Bcsr->column_indices->size();
    c->nz             = Annz + Bnnz;
    Ccsr->row_offsets = new THRUSTINTARRAY(m + 1);
#if THRUST_VERSION >= 300100
    Ccsr->column_indices = new THRUSTINTARRAY(c->nz, thrust::default_init);
    Ccsr->values         = new THRUSTARRAY(c->nz, thrust::default_init);
#else
    Ccsr->column_indices = new THRUSTINTARRAY(c->nz);
    Ccsr->values         = new THRUSTARRAY(c->nz);
#endif
    Ccsr->num_entries = c->nz;
#if THRUST_VERSION >= 300100
    Ccusp->coords = new THRUSTINTARRAY(c->nz, thrust::default_init);
#else
    Ccusp->coords = new THRUSTINTARRAY(c->nz);
#endif
    if (c->nz) {
#if THRUST_VERSION >= 300100
      auto Acoo = new THRUSTINTARRAY(Annz, thrust::default_init);
      auto Bcoo = new THRUSTINTARRAY(Bnnz, thrust::default_init);
      auto Ccoo = new THRUSTINTARRAY(c->nz, thrust::default_init);
#else
      auto Acoo = new THRUSTINTARRAY(Annz);
      auto Bcoo = new THRUSTINTARRAY(Bnnz);
      auto Ccoo = new THRUSTINTARRAY(c->nz);
#endif
      THRUSTINTARRAY *Aroff, *Broff;

      if (a->compressedrow.use == PETSC_TRUE) { /* need full row offset */
        if (Acusp->rowoffsets_gpu == nullptr) {
#if THRUST_VERSION >= 300100
          Acusp->rowoffsets_gpu = new THRUSTINTARRAY(A->rmap->n + 1, thrust::default_init);
#else
          Acusp->rowoffsets_gpu = new THRUSTINTARRAY(A->rmap->n + 1);
#endif
          PetscCallCUDA(cudaMemcpyAsync(Acusp->rowoffsets_gpu->data().get(), a->i, (A->rmap->n + 1) * sizeof(*a->i), cudaMemcpyHostToDevice, stream));
          PetscCall(PetscLogCpuToGpu((A->rmap->n + 1) * sizeof(PetscInt)));
        }
        Aroff = Acusp->rowoffsets_gpu;
      } else Aroff = Acsr->row_offsets;
      if (b->compressedrow.use == PETSC_TRUE) { /* need full row offset */
        if (Bcusp->rowoffsets_gpu == nullptr) {
#if THRUST_VERSION >= 300100
          Bcusp->rowoffsets_gpu = new THRUSTINTARRAY(B->rmap->n + 1, thrust::default_init);
#else
          Bcusp->rowoffsets_gpu = new THRUSTINTARRAY(B->rmap->n + 1);
#endif
          PetscCallCUDA(cudaMemcpyAsync(Bcusp->rowoffsets_gpu->data().get(), b->i, (B->rmap->n + 1) * sizeof(*b->i), cudaMemcpyHostToDevice, stream));
          PetscCall(PetscLogCpuToGpu((B->rmap->n + 1) * sizeof(PetscInt)));
        }
        Broff = Bcusp->rowoffsets_gpu;
      } else Broff = Bcsr->row_offsets;
      PetscCall(PetscLogGpuTimeBegin());
      // Implement cusparseXcsr2coo() with Thrust, as the former doesn't support 64-bit indices.
      PetscCallThrust(thrust::for_each(thrust::cuda::par.on(stream), thrust::counting_iterator<PetscInt>(0), thrust::counting_iterator<PetscInt>(m), Csr2coo(Aroff->data().get(), Acoo->data().get())));
      PetscCallThrust(thrust::for_each(thrust::cuda::par.on(stream), thrust::counting_iterator<PetscInt>(0), thrust::counting_iterator<PetscInt>(m), Csr2coo(Broff->data().get(), Bcoo->data().get())));

      /* Issues when using bool with large matrices on SUMMIT 10.2.89 */
#if CCCL_VERSION >= 3004000
      auto Aperm = cuda::make_constant_iterator(1);
      auto Bperm = cuda::make_constant_iterator(0);
#else
      auto Aperm = thrust::make_constant_iterator(1);
      auto Bperm = thrust::make_constant_iterator(0);
#endif
      auto Bcib = thrust::make_transform_iterator(Bcsr->column_indices->begin(), Shift(A->cmap->n));
      auto Bcie = thrust::make_transform_iterator(Bcsr->column_indices->end(), Shift(A->cmap->n));
#if THRUST_VERSION >= 300100
      auto wPerm = new THRUSTINTARRAY(Annz + Bnnz, thrust::default_init);
#else
      auto wPerm = new THRUSTINTARRAY(Annz + Bnnz);
#endif
      auto Azb = thrust::make_zip_iterator(thrust::make_tuple(Acoo->begin(), Acsr->column_indices->begin(), Acsr->values->begin(), Aperm));
      auto Aze = thrust::make_zip_iterator(thrust::make_tuple(Acoo->end(), Acsr->column_indices->end(), Acsr->values->end(), Aperm));
      auto Bzb = thrust::make_zip_iterator(thrust::make_tuple(Bcoo->begin(), Bcib, Bcsr->values->begin(), Bperm)); // Use B column indices shifted by A->cmap->n
      auto Bze = thrust::make_zip_iterator(thrust::make_tuple(Bcoo->end(), Bcie, Bcsr->values->end(), Bperm));
      auto Czb = thrust::make_zip_iterator(thrust::make_tuple(Ccoo->begin(), Ccsr->column_indices->begin(), Ccsr->values->begin(), wPerm->begin()));
      auto p1  = Ccusp->coords->begin();
      auto p2  = Ccusp->coords->begin();
#if CCCL_VERSION >= 3001000
      cuda::std::advance(p2, Annz);
#else
      thrust::advance(p2, Annz);
#endif
      PetscCallThrust(thrust::merge(thrust::cuda::par.on(stream), Azb, Aze, Bzb, Bze, Czb, IJCompare4())); // put nonzeros in A and B to C in sorted order (by row and then by column)
      auto cci = thrust::make_counting_iterator(zero);
      auto cce = thrust::make_counting_iterator(c->nz);
#if THRUST_VERSION < 200800
      auto pred = thrust::identity<int>();
#else
      auto pred = cuda::std::identity();
#endif
      PetscCallThrust(thrust::copy_if(thrust::cuda::par.on(stream), cci, cce, wPerm->begin(), p1, pred));
      PetscCallThrust(thrust::remove_copy_if(thrust::cuda::par.on(stream), cci, cce, wPerm->begin(), p2, pred));
      // Implement a simplified cusparseXcoo2csr() with Thrust (assuming the row indices are already sorted), as the former doesn't support 64-bit indices.
      PetscCallThrust(thrust::lower_bound(thrust::cuda::par.on(stream), Ccoo->begin(), Ccoo->end(), thrust::counting_iterator<PetscInt>(0), thrust::counting_iterator<PetscInt>(m + 1), Ccsr->row_offsets->begin()));
      PetscCall(PetscLogGpuTimeEnd());
      delete wPerm;
      delete Acoo;
      delete Bcoo;
      delete Ccoo;
      PetscCallCUSPARSE(cusparseCreateCsr(&Cmat->matDescr, Ccsr->num_rows, Ccsr->num_cols, Ccsr->num_entries, Ccsr->row_offsets->data().get(), Ccsr->column_indices->data().get(), Ccsr->values->data().get(), csrRowOffsetsType, csrColIndType, CUSPARSE_INDEX_BASE_ZERO, cusparse_scalartype));
      if (A->form_explicit_transpose == PETSC_TRUE && B->form_explicit_transpose == PETSC_TRUE) { /* if A and B have the transpose, generate C transpose too */
        PetscCall(MatSeqAIJCUSPARSEFormExplicitTranspose(A));
        PetscCall(MatSeqAIJCUSPARSEFormExplicitTranspose(B));
        PetscBool                     AT = Acusp->matTranspose != nullptr ? PETSC_TRUE : PETSC_FALSE, BT = Bcusp->matTranspose != nullptr ? PETSC_TRUE : PETSC_FALSE;
        Mat_SeqAIJCUSPARSEMultStruct *CmatT = new Mat_SeqAIJCUSPARSEMultStruct;
        CsrMatrix                    *CcsrT = new CsrMatrix;
        CsrMatrix                    *AcsrT = AT == PETSC_TRUE ? (CsrMatrix *)Acusp->matTranspose->mat : NULL;
        CsrMatrix                    *BcsrT = BT == PETSC_TRUE ? (CsrMatrix *)Bcusp->matTranspose->mat : NULL;

        (*C)->form_explicit_transpose = PETSC_TRUE;
        (*C)->transupdated            = PETSC_TRUE;
        Ccusp->rowoffsets_gpu         = NULL;
        CmatT->cprowIndices           = NULL;
        CmatT->mat                    = CcsrT;
        CcsrT->num_rows               = n;
        CcsrT->num_cols               = m;
        CcsrT->num_entries            = c->nz;

        CcsrT->row_offsets    = new THRUSTINTARRAY(n + 1);
        CcsrT->column_indices = new THRUSTINTARRAY(c->nz);
        CcsrT->values         = new THRUSTARRAY(c->nz);

        PetscCall(PetscLogGpuTimeBegin());
        auto rT = CcsrT->row_offsets->begin();
        if (AT == PETSC_TRUE) {
          PetscCallThrust(rT = thrust::copy(thrust::cuda::par.on(stream), AcsrT->row_offsets->begin(), AcsrT->row_offsets->end(), rT));
#if CCCL_VERSION >= 3001000
          cuda::std::advance(rT, -1);
#else
          thrust::advance(rT, -1);
#endif
        }
        if (BT == PETSC_TRUE) {
          auto titb = thrust::make_transform_iterator(BcsrT->row_offsets->begin(), Shift(a->nz));
          auto tite = thrust::make_transform_iterator(BcsrT->row_offsets->end(), Shift(a->nz));
          PetscCallThrust(thrust::copy(thrust::cuda::par.on(stream), titb, tite, rT));
        }
        auto cT = CcsrT->column_indices->begin();
        if (AT == PETSC_TRUE) PetscCallThrust(cT = thrust::copy(thrust::cuda::par.on(stream), AcsrT->column_indices->begin(), AcsrT->column_indices->end(), cT));
        if (BT == PETSC_TRUE) PetscCallThrust(thrust::copy(thrust::cuda::par.on(stream), BcsrT->column_indices->begin(), BcsrT->column_indices->end(), cT));
        auto vT = CcsrT->values->begin();
        if (AT == PETSC_TRUE) PetscCallThrust(vT = thrust::copy(thrust::cuda::par.on(stream), AcsrT->values->begin(), AcsrT->values->end(), vT));
        if (BT == PETSC_TRUE) PetscCallThrust(thrust::copy(thrust::cuda::par.on(stream), BcsrT->values->begin(), BcsrT->values->end(), vT));
        PetscCall(PetscLogGpuTimeEnd());

        PetscCallCUSPARSE(cusparseCreateMatDescr(&CmatT->descr));
        PetscCallCUSPARSE(cusparseSetMatIndexBase(CmatT->descr, CUSPARSE_INDEX_BASE_ZERO));
        PetscCallCUSPARSE(cusparseSetMatType(CmatT->descr, CUSPARSE_MATRIX_TYPE_GENERAL));
        PetscCallCUDA(cudaMalloc((void **)&CmatT->alpha_one, sizeof(PetscScalar)));
        PetscCallCUDA(cudaMalloc((void **)&CmatT->beta_zero, sizeof(PetscScalar)));
        PetscCallCUDA(cudaMalloc((void **)&CmatT->beta_one, sizeof(PetscScalar)));
        PetscCallCUDA(cudaMemcpyAsync(CmatT->alpha_one, &PETSC_CUSPARSE_ONE, sizeof(PetscScalar), cudaMemcpyHostToDevice, stream));
        PetscCallCUDA(cudaMemcpyAsync(CmatT->beta_zero, &PETSC_CUSPARSE_ZERO, sizeof(PetscScalar), cudaMemcpyHostToDevice, stream));
        PetscCallCUDA(cudaMemcpyAsync(CmatT->beta_one, &PETSC_CUSPARSE_ONE, sizeof(PetscScalar), cudaMemcpyHostToDevice, stream));
        PetscCallCUSPARSE(cusparseCreateCsr(&CmatT->matDescr, CcsrT->num_rows, CcsrT->num_cols, CcsrT->num_entries, CcsrT->row_offsets->data().get(), CcsrT->column_indices->data().get(), CcsrT->values->data().get(), csrRowOffsetsType, csrColIndType, CUSPARSE_INDEX_BASE_ZERO, cusparse_scalartype));
        Ccusp->matTranspose = CmatT;
      }
    }

    c->free_a = PETSC_TRUE;
    PetscCall(PetscShmgetAllocateArray(c->nz, sizeof(PetscInt), (void **)&c->j));
    PetscCall(PetscShmgetAllocateArray(m + 1, sizeof(PetscInt), (void **)&c->i));
    c->free_ij = PETSC_TRUE;
    PetscCallCUDA(cudaMemcpyAsync(c->i, Ccsr->row_offsets->data().get(), Ccsr->row_offsets->size() * sizeof(PetscInt), cudaMemcpyDeviceToHost, stream));
    PetscCallCUDA(cudaMemcpyAsync(c->j, Ccsr->column_indices->data().get(), Ccsr->column_indices->size() * sizeof(PetscInt), cudaMemcpyDeviceToHost, stream));
    PetscCall(PetscDeviceContextSynchronize(dctx));
    PetscCall(PetscLogGpuToCpu((Ccsr->column_indices->size() + Ccsr->row_offsets->size()) * sizeof(PetscInt)));
    PetscCall(PetscMalloc1(m, &c->ilen));
    PetscCall(PetscMalloc1(m, &c->imax));
    c->maxnz         = c->nz;
    c->nonzerorowcnt = 0;
    c->rmax          = 0;
    for (i = 0; i < m; i++) {
      const PetscInt nn = c->i[i + 1] - c->i[i];
      c->ilen[i] = c->imax[i] = nn;
      c->nonzerorowcnt += (PetscInt)!!nn;
      c->rmax = PetscMax(c->rmax, nn);
    }
    PetscCall(PetscMalloc1(c->nz, &c->a));
    (*C)->nonzerostate++;
    PetscCall(PetscLayoutSetUp((*C)->rmap));
    PetscCall(PetscLayoutSetUp((*C)->cmap));
    Ccusp->nonzerostate = (*C)->nonzerostate;
    (*C)->preallocated  = PETSC_TRUE;
  } else {
    PetscCheck((*C)->rmap->n == B->rmap->n, PETSC_COMM_SELF, PETSC_ERR_ARG_SIZ, "Invalid number or rows %" PetscInt_FMT " != %" PetscInt_FMT, (*C)->rmap->n, B->rmap->n);
    c = (Mat_SeqAIJ *)(*C)->data;
    if (c->nz) {
      Ccusp = (Mat_SeqAIJCUSPARSE *)(*C)->spptr;
      PetscCheck(Ccusp->coords != nullptr, PETSC_COMM_SELF, PETSC_ERR_COR, "Missing coords");
      PetscCheck(Ccusp->format != MAT_CUSPARSE_ELL && Ccusp->format != MAT_CUSPARSE_HYB, PETSC_COMM_SELF, PETSC_ERR_SUP, "Not implemented");
      PetscCheck(Ccusp->nonzerostate == (*C)->nonzerostate, PETSC_COMM_SELF, PETSC_ERR_COR, "Wrong nonzerostate");
      PetscCall(MatSeqAIJCUSPARSECopyToGPU(A));
      PetscCall(MatSeqAIJCUSPARSECopyToGPU(B));
      PetscCheck(Acusp->mat != nullptr, PETSC_COMM_SELF, PETSC_ERR_COR, "Missing Mat_SeqAIJCUSPARSEMultStruct");
      PetscCheck(Bcusp->mat != nullptr, PETSC_COMM_SELF, PETSC_ERR_COR, "Missing Mat_SeqAIJCUSPARSEMultStruct");
      Acsr = (CsrMatrix *)Acusp->mat->mat;
      Bcsr = (CsrMatrix *)Bcusp->mat->mat;
      Ccsr = (CsrMatrix *)Ccusp->mat->mat;
      PetscCheck(Acsr->num_entries == (PetscInt)Acsr->values->size(), PETSC_COMM_SELF, PETSC_ERR_COR, "A nnz %" PetscInt_FMT " != %" PetscInt_FMT, Acsr->num_entries, (PetscInt)Acsr->values->size());
      PetscCheck(Bcsr->num_entries == (PetscInt)Bcsr->values->size(), PETSC_COMM_SELF, PETSC_ERR_COR, "B nnz %" PetscInt_FMT " != %" PetscInt_FMT, Bcsr->num_entries, (PetscInt)Bcsr->values->size());
      PetscCheck(Ccsr->num_entries == (PetscInt)Ccsr->values->size(), PETSC_COMM_SELF, PETSC_ERR_COR, "C nnz %" PetscInt_FMT " != %" PetscInt_FMT, Ccsr->num_entries, (PetscInt)Ccsr->values->size());
      PetscCheck(Ccsr->num_entries == Acsr->num_entries + Bcsr->num_entries, PETSC_COMM_SELF, PETSC_ERR_COR, "C nnz %" PetscInt_FMT " != %" PetscInt_FMT " + %" PetscInt_FMT, Ccsr->num_entries, Acsr->num_entries, Bcsr->num_entries);
      PetscCheck(Ccusp->coords->size() == Ccsr->values->size(), PETSC_COMM_SELF, PETSC_ERR_COR, "permSize %" PetscInt_FMT " != %" PetscInt_FMT, (PetscInt)Ccusp->coords->size(), (PetscInt)Ccsr->values->size());
      auto pmid = Ccusp->coords->begin();
#if CCCL_VERSION >= 3001000
      cuda::std::advance(pmid, Acsr->num_entries);
#else
      thrust::advance(pmid, Acsr->num_entries);
#endif
      PetscCall(PetscLogGpuTimeBegin());
      auto zibait = thrust::make_zip_iterator(thrust::make_tuple(Acsr->values->begin(), thrust::make_permutation_iterator(Ccsr->values->begin(), Ccusp->coords->begin())));
      auto zieait = thrust::make_zip_iterator(thrust::make_tuple(Acsr->values->end(), thrust::make_permutation_iterator(Ccsr->values->begin(), pmid)));
      PetscCallThrust(thrust::for_each(thrust::cuda::par.on(stream), zibait, zieait, VecCUDAEquals()));
      auto zibbit = thrust::make_zip_iterator(thrust::make_tuple(Bcsr->values->begin(), thrust::make_permutation_iterator(Ccsr->values->begin(), pmid)));
      auto ziebit = thrust::make_zip_iterator(thrust::make_tuple(Bcsr->values->end(), thrust::make_permutation_iterator(Ccsr->values->begin(), Ccusp->coords->end())));
      PetscCallThrust(thrust::for_each(thrust::cuda::par.on(stream), zibbit, ziebit, VecCUDAEquals()));
      PetscCall(MatSeqAIJCUSPARSEInvalidateTranspose(*C, PETSC_FALSE));
      if (A->form_explicit_transpose == PETSC_TRUE && B->form_explicit_transpose == PETSC_TRUE && (*C)->form_explicit_transpose == PETSC_TRUE) {
        PetscCheck(Ccusp->matTranspose != nullptr, PETSC_COMM_SELF, PETSC_ERR_COR, "Missing transpose Mat_SeqAIJCUSPARSEMultStruct");
        PetscBool  AT = Acusp->matTranspose != nullptr ? PETSC_TRUE : PETSC_FALSE, BT = Bcusp->matTranspose != nullptr ? PETSC_TRUE : PETSC_FALSE;
        CsrMatrix *AcsrT = AT == PETSC_TRUE ? (CsrMatrix *)Acusp->matTranspose->mat : NULL;
        CsrMatrix *BcsrT = BT == PETSC_TRUE ? (CsrMatrix *)Bcusp->matTranspose->mat : NULL;
        CsrMatrix *CcsrT = (CsrMatrix *)Ccusp->matTranspose->mat;
        auto       vT    = CcsrT->values->begin();
        if (AT == PETSC_TRUE) PetscCallThrust(vT = thrust::copy(thrust::cuda::par.on(stream), AcsrT->values->begin(), AcsrT->values->end(), vT));
        if (BT == PETSC_TRUE) PetscCallThrust(thrust::copy(thrust::cuda::par.on(stream), BcsrT->values->begin(), BcsrT->values->end(), vT));
        (*C)->transupdated = PETSC_TRUE;
      }
      PetscCall(PetscLogGpuTimeEnd());
    }
    PetscCall(PetscDeviceContextSynchronizeIfWithBarrier_Internal(dctx));
  }
  PetscCall(PetscObjectStateIncrease((PetscObject)*C));
  (*C)->assembled     = PETSC_TRUE;
  (*C)->was_assembled = PETSC_FALSE;
  (*C)->offloadmask   = PETSC_OFFLOAD_GPU;
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatSeqAIJCopySubArray_SeqAIJCUSPARSE(Mat A, PetscInt n, const PetscInt idx[], PetscScalar v[])
{
  PetscFunctionBegin;
  PetscCall(MatSeqAIJCUSPARSE_CUPM_t::CopySubArray(A, n, idx, v));
  PetscFunctionReturn(PETSC_SUCCESS);
}
