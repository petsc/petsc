/*
  Defines the basic matrix operations for the AIJ (compressed row)
  matrix storage format using the HIPSPARSE library,
  Portions of this code are under:
  Copyright (c) 2022 Advanced Micro Devices, Inc. All rights reserved.
*/
#include <../src/mat/impls/aij/seq/aij.h> /*I "petscmat.h" I*/
#include <petscpkg_version.h>
#include <../src/mat/impls/sbaij/seq/sbaij.h>
#include <../src/mat/impls/dense/seq/dense.h> // MatMatMultNumeric_SeqDenseHIP_SeqDenseHIP_Internal()
#include <../src/vec/vec/impls/dvecimpl.h>
#include <petsc/private/vecimpl.h>
#undef VecType
#include <../src/mat/impls/aij/seq/seqhipsparse/hipsparsematimpl.h>
#include <../src/mat/impls/aij/seq/cupm/aijcupm.hpp>
#include <thrust/adjacent_difference.h>
#include <thrust/iterator/transform_iterator.h>
#include <thrust/iterator/constant_iterator.h>
#include <thrust/iterator/discard_iterator.h>
#include <thrust/binary_search.h>
#include <thrust/remove.h>
#include <thrust/sort.h>
#include <thrust/unique.h>
#include <thrust/gather.h>
#include <thrust/functional.h>

const char *const MatHIPSPARSEStorageFormats[] = {"CSR", "ELL", "HYB", "MatHIPSPARSEStorageFormat", "MAT_HIPSPARSE_", 0};
const char *const MatHIPSPARSESpMVAlgorithms[] = {"MV_ALG_DEFAULT", "COOMV_ALG", "CSRMV_ALG1", "CSRMV_ALG2", "SPMV_ALG_DEFAULT", "SPMV_COO_ALG1", "SPMV_COO_ALG2", "SPMV_CSR_ALG1", "SPMV_CSR_ALG2", "hipsparseSpMVAlg_t", "HIPSPARSE_", 0};
const char *const MatHIPSPARSESpMMAlgorithms[] = {"ALG_DEFAULT", "COO_ALG1", "COO_ALG2", "COO_ALG3", "CSR_ALG1", "COO_ALG4", "CSR_ALG2", "hipsparseSpMMAlg_t", "HIPSPARSE_SPMM_", 0};
//const char *const MatHIPSPARSECsr2CscAlgorithms[] = {"INVALID"/*HIPSPARSE does not have enum 0! We created one*/, "ALG1", "ALG2", "hipsparseCsr2CscAlg_t", "HIPSPARSE_CSR2CSC_", 0};

static PetscErrorCode MatICCFactorSymbolic_SeqAIJHIPSPARSE(Mat, Mat, IS, const MatFactorInfo *);
static PetscErrorCode MatCholeskyFactorSymbolic_SeqAIJHIPSPARSE(Mat, Mat, IS, const MatFactorInfo *);
static PetscErrorCode MatCholeskyFactorNumeric_SeqAIJHIPSPARSE(Mat, Mat, const MatFactorInfo *);
static PetscErrorCode MatILUFactorSymbolic_SeqAIJHIPSPARSE(Mat, Mat, IS, IS, const MatFactorInfo *);
static PetscErrorCode MatSetFromOptions_SeqAIJHIPSPARSE(Mat, PetscOptionItems PetscOptionsObject);
static PetscErrorCode MatAXPY_SeqAIJHIPSPARSE(Mat, PetscScalar, Mat, MatStructure);
static PetscErrorCode MatScale_SeqAIJHIPSPARSE(Mat, PetscScalar);
static PetscErrorCode MatDiagonalScale_SeqAIJHIPSPARSE(Mat, Vec, Vec);
static PetscErrorCode MatMult_SeqAIJHIPSPARSE(Mat, Vec, Vec);
static PetscErrorCode MatMultAdd_SeqAIJHIPSPARSE(Mat, Vec, Vec, Vec);
static PetscErrorCode MatMultTranspose_SeqAIJHIPSPARSE(Mat, Vec, Vec);
static PetscErrorCode MatMultTransposeAdd_SeqAIJHIPSPARSE(Mat, Vec, Vec, Vec);
static PetscErrorCode MatMultHermitianTranspose_SeqAIJHIPSPARSE(Mat, Vec, Vec);
static PetscErrorCode MatMultHermitianTransposeAdd_SeqAIJHIPSPARSE(Mat, Vec, Vec, Vec);
static PetscErrorCode MatMultAddKernel_SeqAIJHIPSPARSE(Mat, Vec, Vec, Vec, PetscBool, PetscBool);

static PetscErrorCode CsrMatrix_Destroy(CsrMatrix **);
static PetscErrorCode MatSeqAIJHIPSPARSEMultStruct_Destroy(Mat_SeqAIJHIPSPARSEMultStruct **, MatHIPSPARSEStorageFormat);
static PetscErrorCode MatSeqAIJHIPSPARSETriFactors_Destroy(Mat_SeqAIJHIPSPARSETriFactors **);
static PetscErrorCode MatSeqAIJHIPSPARSE_Destroy(Mat);

static PetscErrorCode MatSeqAIJHIPSPARSECopyFromGPU(Mat);
static PetscErrorCode MatSeqAIJHIPSPARSEInvalidateTranspose(Mat, PetscBool);

static PetscErrorCode MatSeqAIJCopySubArray_SeqAIJHIPSPARSE(Mat, PetscInt, const PetscInt[], PetscScalar[]);
static PetscErrorCode MatSetPreallocationCOO_SeqAIJHIPSPARSE(Mat, PetscCount, PetscInt[], PetscInt[]);
static PetscErrorCode MatSetValuesCOO_SeqAIJHIPSPARSE(Mat, const PetscScalar[], InsertMode);

PETSC_INTERN PetscErrorCode MatConvert_SeqAIJ_SeqAIJHIPSPARSE(Mat, MatType, MatReuse, Mat *);

// cusparseCreateCsr() separates types for row offsets and column indices in prototype, but requires them to have the same type at runtime!
const hipsparseIndexType_t csrRowOffsetsType = PetscDefined(USE_64BIT_INDICES) ? HIPSPARSE_INDEX_64I : HIPSPARSE_INDEX_32I;
const hipsparseIndexType_t csrColIndType     = PetscDefined(USE_64BIT_INDICES) ? HIPSPARSE_INDEX_64I : HIPSPARSE_INDEX_32I;

/* Policy struct for MatSeqAIJCUSPARSE_CUPM shared template (HIP specialisation) */
struct MatSeqAIJHIPSPARSE_Policy {
  typedef Mat_SeqAIJHIPSPARSE           mat_struct_type;
  typedef Mat_SeqAIJHIPSPARSEMultStruct mult_struct_type;

  static int storage_format_csr() { return (int)MAT_HIPSPARSE_CSR; }
  static int storage_format_ell() { return (int)MAT_HIPSPARSE_ELL; }
  static int storage_format_hyb() { return (int)MAT_HIPSPARSE_HYB; }

  static PetscErrorCode CopyToGPU(Mat A) { return MatSeqAIJHIPSPARSECopyToGPU(A); }
  static PetscErrorCode CopyFromGPU(Mat A) { return MatSeqAIJHIPSPARSECopyFromGPU(A); }
  static PetscErrorCode InvalidateTranspose(Mat A, PetscBool d) { return MatSeqAIJHIPSPARSEInvalidateTranspose(A, d); }
  static PetscErrorCode ConvertFromSeqAIJ(Mat B, MatType t, MatReuse r, Mat *C) { return MatConvert_SeqAIJ_SeqAIJHIPSPARSE(B, t, r, C); }
  static const char    *mat_type_name;

  static PetscErrorCode Destroy(Mat A) { return MatSeqAIJHIPSPARSE_Destroy(A); }
  static PetscErrorCode TriFactorsDestroy(void **spptr) { return MatSeqAIJHIPSPARSETriFactors_Destroy((Mat_SeqAIJHIPSPARSETriFactors **)spptr); }
  static const char    *set_format_c;
  static const char    *set_use_cpu_solve_c;
  static const char    *product_seqdense_device_c;
  static const char    *product_seqdense_c;
  static const char    *product_self_c;
  static const char    *seq_convert_hypre_c;

  static PetscErrorCode VecGetArrayRead(Vec v, const PetscScalar **a) { return VecHIPGetArrayRead(v, a); }
  static PetscErrorCode VecRestoreArrayRead(Vec v, const PetscScalar **a) { return VecHIPRestoreArrayRead(v, a); }
  static PetscErrorCode VecGetArrayWrite(Vec v, PetscScalar **a) { return VecHIPGetArrayWrite(v, a); }
  static PetscErrorCode VecRestoreArrayWrite(Vec v, PetscScalar **a) { return VecHIPRestoreArrayWrite(v, a); }
};
const char *MatSeqAIJHIPSPARSE_Policy::mat_type_name             = MATSEQAIJHIPSPARSE;
const char *MatSeqAIJHIPSPARSE_Policy::set_format_c              = "MatHIPSPARSESetFormat_C";
const char *MatSeqAIJHIPSPARSE_Policy::set_use_cpu_solve_c       = "MatHIPSPARSESetUseCPUSolve_C";
const char *MatSeqAIJHIPSPARSE_Policy::product_seqdense_device_c = "MatProductSetFromOptions_seqaijhipsparse_seqdensehip_C";
const char *MatSeqAIJHIPSPARSE_Policy::product_seqdense_c        = "MatProductSetFromOptions_seqaijhipsparse_seqdense_C";
const char *MatSeqAIJHIPSPARSE_Policy::product_self_c            = "MatProductSetFromOptions_seqaijhipsparse_seqaijhipsparse_C";
const char *MatSeqAIJHIPSPARSE_Policy::seq_convert_hypre_c       = "MatConvert_seqaijhipsparse_hypre_C";

using MatSeqAIJHIPSPARSE_CUPM_t = Petsc::mat::aij::cupm::impl::MatSeqAIJCUSPARSE_CUPM<Petsc::device::cupm::DeviceType::HIP, MatSeqAIJHIPSPARSE_Policy>;

using SparsePointerModeGuard = Petsc::device::cupm::impl::CUPMSparsePointerModeGuard<Petsc::device::cupm::DeviceType::HIP>;

using Csr2coo        = Petsc::mat::aij::cupm::impl::Csr2coo;
using PetscIntToCInt = Petsc::mat::aij::cupm::impl::PetscIntToCInt;

PETSC_INTERN PetscErrorCode MatHIPSPARSESetFormat_SeqAIJHIPSPARSE(Mat A, MatHIPSPARSEFormatOperation op, MatHIPSPARSEStorageFormat format)
{
  Mat_SeqAIJHIPSPARSE *hipsparsestruct = (Mat_SeqAIJHIPSPARSE *)A->spptr;

  PetscFunctionBegin;
  switch (op) {
  case MAT_HIPSPARSE_MULT:
    hipsparsestruct->format = format;
    break;
  case MAT_HIPSPARSE_ALL:
    hipsparsestruct->format = format;
    break;
  default:
    SETERRQ(PETSC_COMM_SELF, PETSC_ERR_SUP, "unsupported operation %d for MatHIPSPARSEFormatOperation. MAT_HIPSPARSE_MULT and MAT_HIPSPARSE_ALL are currently supported.", op);
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  MatHIPSPARSESetFormat - Sets the storage format of `MATSEQHIPSPARSE` matrices for a particular
  operation. Only the `MatMult()` operation can use different GPU storage formats

  Not Collective

  Input Parameters:
+ A      - Matrix of type `MATSEQAIJHIPSPARSE`
. op     - `MatHIPSPARSEFormatOperation`. `MATSEQAIJHIPSPARSE` matrices support `MAT_HIPSPARSE_MULT` and `MAT_HIPSPARSE_ALL`.
         `MATMPIAIJHIPSPARSE` matrices support `MAT_HIPSPARSE_MULT_DIAG`, `MAT_HIPSPARSE_MULT_OFFDIAG`, and `MAT_HIPSPARSE_ALL`.
- format - `MatHIPSPARSEStorageFormat` (one of `MAT_HIPSPARSE_CSR`, `MAT_HIPSPARSE_ELL`, `MAT_HIPSPARSE_HYB`.)

  Level: intermediate

.seealso: [](ch_matrices), `Mat`, `MATSEQAIJHIPSPARSE`, `MatHIPSPARSEStorageFormat`, `MatHIPSPARSEFormatOperation`
@*/
PetscErrorCode MatHIPSPARSESetFormat(Mat A, MatHIPSPARSEFormatOperation op, MatHIPSPARSEStorageFormat format)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(A, MAT_CLASSID, 1);
  PetscTryMethod(A, "MatHIPSPARSESetFormat_C", (Mat, MatHIPSPARSEFormatOperation, MatHIPSPARSEStorageFormat), (A, op, format));
  PetscFunctionReturn(PETSC_SUCCESS);
}

PETSC_INTERN PetscErrorCode MatHIPSPARSESetUseCPUSolve_SeqAIJHIPSPARSE(Mat A, PetscBool use_cpu)
{
  Mat_SeqAIJHIPSPARSE *hipsparsestruct = (Mat_SeqAIJHIPSPARSE *)A->spptr;

  PetscFunctionBegin;
  hipsparsestruct->use_cpu_solve = use_cpu;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  MatHIPSPARSESetUseCPUSolve - Sets use CPU `MatSolve()`.

  Input Parameters:
+ A       - Matrix of type `MATSEQAIJHIPSPARSE`
- use_cpu - set flag for using the built-in CPU `MatSolve()`

  Level: intermediate

  Notes:
  The hipSparse LU solver currently computes the factors with the built-in CPU method
  and moves the factors to the GPU for the solve. We have observed better performance keeping the data on the CPU and computing the solve there.
  This method to specifies if the solve is done on the CPU or GPU (GPU is the default).

.seealso: [](ch_matrices), `Mat`, `MatSolve()`, `MATSEQAIJHIPSPARSE`, `MatHIPSPARSEStorageFormat`, `MatHIPSPARSEFormatOperation`
@*/
PetscErrorCode MatHIPSPARSESetUseCPUSolve(Mat A, PetscBool use_cpu)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(A, MAT_CLASSID, 1);
  PetscTryMethod(A, "MatHIPSPARSESetUseCPUSolve_C", (Mat, PetscBool), (A, use_cpu));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatSetOption_SeqAIJHIPSPARSE(Mat A, MatOption op, PetscBool flg)
{
  PetscFunctionBegin;
  switch (op) {
  case MAT_FORM_EXPLICIT_TRANSPOSE:
    /* need to destroy the transpose matrix if present to prevent from logic errors if flg is set to true later */
    if (A->form_explicit_transpose == PETSC_TRUE && flg == PETSC_FALSE) PetscCall(MatSeqAIJHIPSPARSEInvalidateTranspose(A, PETSC_TRUE));
    A->form_explicit_transpose = flg;
    break;
  default:
    PetscCall(MatSetOption_SeqAIJ(A, op, flg));
    break;
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatSetFromOptions_SeqAIJHIPSPARSE(Mat A, PetscOptionItems PetscOptionsObject)
{
  MatHIPSPARSEStorageFormat format;
  PetscBool                 flg;
  Mat_SeqAIJHIPSPARSE      *hipsparsestruct = (Mat_SeqAIJHIPSPARSE *)A->spptr;

  PetscFunctionBegin;
  PetscOptionsHeadBegin(PetscOptionsObject, "SeqAIJHIPSPARSE options");
  if (A->factortype == MAT_FACTOR_NONE) {
    PetscCall(PetscOptionsEnum("-mat_hipsparse_mult_storage_format", "sets storage format of (seq)aijhipsparse gpu matrices for SpMV", "MatHIPSPARSESetFormat", MatHIPSPARSEStorageFormats, (PetscEnum)hipsparsestruct->format, (PetscEnum *)&format, &flg));
    if (flg == PETSC_TRUE) PetscCall(MatHIPSPARSESetFormat(A, MAT_HIPSPARSE_MULT, format));
    PetscCall(PetscOptionsEnum("-mat_hipsparse_storage_format", "sets storage format of (seq)aijhipsparse gpu matrices for SpMV and TriSolve", "MatHIPSPARSESetFormat", MatHIPSPARSEStorageFormats, (PetscEnum)hipsparsestruct->format, (PetscEnum *)&format, &flg));
    if (flg == PETSC_TRUE) PetscCall(MatHIPSPARSESetFormat(A, MAT_HIPSPARSE_ALL, format));
    PetscCall(PetscOptionsBool("-mat_hipsparse_use_cpu_solve", "Use CPU (I)LU solve", "MatHIPSPARSESetUseCPUSolve", hipsparsestruct->use_cpu_solve, &hipsparsestruct->use_cpu_solve, &flg));
    if (flg == PETSC_TRUE) PetscCall(MatHIPSPARSESetUseCPUSolve(A, hipsparsestruct->use_cpu_solve));
    PetscCall(
      PetscOptionsEnum("-mat_hipsparse_spmv_alg", "sets hipSPARSE algorithm used in sparse-mat dense-vector multiplication (SpMV)", "hipsparseSpMVAlg_t", MatHIPSPARSESpMVAlgorithms, (PetscEnum)hipsparsestruct->spmvAlg, (PetscEnum *)&hipsparsestruct->spmvAlg, &flg));
    /* If user did use this option, check its consistency with hipSPARSE, since PetscOptionsEnum() sets enum values based on their position in MatHIPSPARSESpMVAlgorithms[] */
    PetscCheck(flg == PETSC_FALSE || HIPSPARSE_SPMV_CSR_ALG1 == 2, PETSC_COMM_SELF, PETSC_ERR_SUP, "hipSPARSE enum hipsparseSpMVAlg_t has been changed but PETSc has not been updated accordingly");
    PetscCall(
      PetscOptionsEnum("-mat_hipsparse_spmm_alg", "sets hipSPARSE algorithm used in sparse-mat dense-mat multiplication (SpMM)", "hipsparseSpMMAlg_t", MatHIPSPARSESpMMAlgorithms, (PetscEnum)hipsparsestruct->spmmAlg, (PetscEnum *)&hipsparsestruct->spmmAlg, &flg));
    PetscCheck(flg == PETSC_FALSE || HIPSPARSE_SPMM_CSR_ALG1 == 4, PETSC_COMM_SELF, PETSC_ERR_SUP, "hipSPARSE enum hipsparseSpMMAlg_t has been changed but PETSc has not been updated accordingly");
    /*
    PetscCall(PetscOptionsEnum("-mat_hipsparse_csr2csc_alg", "sets hipSPARSE algorithm used in converting CSR matrices to CSC matrices", "hipsparseCsr2CscAlg_t", MatHIPSPARSECsr2CscAlgorithms, (PetscEnum)hipsparsestruct->csr2cscAlg, (PetscEnum*)&hipsparsestruct->csr2cscAlg, &flg));
    PetscCheck(!flg || HIPSPARSE_CSR2CSC_ALG1 == 1, PETSC_COMM_SELF, PETSC_ERR_SUP, "hipSPARSE enum hipsparseCsr2CscAlg_t has been changed but PETSc has not been updated accordingly");
    */
  }
  PetscOptionsHeadEnd();
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatSeqAIJHIPSPARSEBuildFactoredMatrix_LU(Mat A)
{
  Mat_SeqAIJ                    *a  = static_cast<Mat_SeqAIJ *>(A->data);
  PetscInt                       m  = A->rmap->n;
  Mat_SeqAIJHIPSPARSETriFactors *fs = static_cast<Mat_SeqAIJHIPSPARSETriFactors *>(A->spptr);
  const PetscInt                *Ai = a->i, *Aj = a->j, *adiag;
  const MatScalar               *Aa = a->a;
  PetscInt                      *Mi, *Mj, Mnz;
  PetscScalar                   *Ma;
  PetscDeviceContext             dctx;
  hipStream_t                    stream;
  hipsparseHandle_t              handle;

  PetscFunctionBegin;
  PetscCall(MatSeqAIJHIPSPARSE_CUPM_t::GetSparseHandles_(&dctx, &handle, &stream));
  {
    const SparsePointerModeGuard pointer_mode{handle, HIPSPARSE_POINTER_MODE_HOST};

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
        PetscCallHIP(hipMalloc(&fs->csrRowPtr, sizeof(*fs->csrRowPtr) * (m + 1)));
        PetscCallHIP(hipMalloc(&fs->csrColIdx, sizeof(*fs->csrColIdx) * Mnz));
        PetscCallHIP(hipMalloc(&fs->csrVal, sizeof(*fs->csrVal) * Mnz));
        PetscCallHIP(hipMemcpyAsync(fs->csrRowPtr, Mi, sizeof(*fs->csrRowPtr) * (m + 1), hipMemcpyHostToDevice, stream));
        PetscCallHIP(hipMemcpyAsync(fs->csrColIdx, Mj, sizeof(*fs->csrColIdx) * Mnz, hipMemcpyHostToDevice, stream));
        PetscCall(PetscDeviceContextSynchronize(dctx));

        // Create descriptors for L, U. See https://docs.nvidia.com/cuda/cusparse/index.html#cusparseDiagType_t
        // cusparseDiagType_t: This type indicates if the matrix diagonal entries are unity. The diagonal elements are always
        // assumed to be present, but if CUSPARSE_DIAG_TYPE_UNIT is passed to an API routine, then the routine assumes that
        // all diagonal entries are unity and will not read or modify those entries. Note that in this case the routine
        // assumes the diagonal entries are equal to one, regardless of what those entries are actually set to in memory.
        hipsparseFillMode_t fillMode = HIPSPARSE_FILL_MODE_LOWER;
        hipsparseDiagType_t diagType = HIPSPARSE_DIAG_TYPE_UNIT;

        PetscCallHIPSPARSE(hipsparseCreateCsr(&fs->spMatDescr_L, m, m, Mnz, fs->csrRowPtr, fs->csrColIdx, fs->csrVal, csrRowOffsetsType, csrColIndType, HIPSPARSE_INDEX_BASE_ZERO, hipsparse_scalartype));
        PetscCallHIPSPARSE(hipsparseSpMatSetAttribute(fs->spMatDescr_L, HIPSPARSE_SPMAT_FILL_MODE, &fillMode, sizeof(fillMode)));
        PetscCallHIPSPARSE(hipsparseSpMatSetAttribute(fs->spMatDescr_L, HIPSPARSE_SPMAT_DIAG_TYPE, &diagType, sizeof(diagType)));

        fillMode = HIPSPARSE_FILL_MODE_UPPER;
        diagType = HIPSPARSE_DIAG_TYPE_NON_UNIT;
        PetscCallHIPSPARSE(hipsparseCreateCsr(&fs->spMatDescr_U, m, m, Mnz, fs->csrRowPtr, fs->csrColIdx, fs->csrVal, csrRowOffsetsType, csrColIndType, HIPSPARSE_INDEX_BASE_ZERO, hipsparse_scalartype));
        PetscCallHIPSPARSE(hipsparseSpMatSetAttribute(fs->spMatDescr_U, HIPSPARSE_SPMAT_FILL_MODE, &fillMode, sizeof(fillMode)));
        PetscCallHIPSPARSE(hipsparseSpMatSetAttribute(fs->spMatDescr_U, HIPSPARSE_SPMAT_DIAG_TYPE, &diagType, sizeof(diagType)));

        // Allocate work vectors in SpSv
        PetscCallHIP(hipMalloc((void **)&fs->X, sizeof(*fs->X) * m));
        PetscCallHIP(hipMalloc((void **)&fs->Y, sizeof(*fs->Y) * m));

        PetscCallHIPSPARSE(hipsparseCreateDnVec(&fs->dnVecDescr_X, m, fs->X, hipsparse_scalartype));
        PetscCallHIPSPARSE(hipsparseCreateDnVec(&fs->dnVecDescr_Y, m, fs->Y, hipsparse_scalartype));

        // Query buffer sizes for SpSV and then allocate buffers, temporarily assuming opA = HIPSPARSE_OPERATION_NON_TRANSPOSE
        PetscCallHIPSPARSE(hipsparseSpSV_createDescr(&fs->spsvDescr_L));
        PetscCallHIPSPARSE(hipsparseSpSV_bufferSize(handle, HIPSPARSE_OPERATION_NON_TRANSPOSE, &PETSC_HIPSPARSE_ONE, fs->spMatDescr_L, fs->dnVecDescr_X, fs->dnVecDescr_Y, hipsparse_scalartype, HIPSPARSE_SPSV_ALG_DEFAULT, fs->spsvDescr_L, &fs->spsvBufferSize_L));
        PetscCallHIPSPARSE(hipsparseSpSV_createDescr(&fs->spsvDescr_U));
        PetscCallHIPSPARSE(hipsparseSpSV_bufferSize(handle, HIPSPARSE_OPERATION_NON_TRANSPOSE, &PETSC_HIPSPARSE_ONE, fs->spMatDescr_U, fs->dnVecDescr_X, fs->dnVecDescr_Y, hipsparse_scalartype, HIPSPARSE_SPSV_ALG_DEFAULT, fs->spsvDescr_U, &fs->spsvBufferSize_U));
        PetscCallHIP(hipMalloc((void **)&fs->spsvBuffer_U, fs->spsvBufferSize_U));
        PetscCallHIP(hipMalloc((void **)&fs->spsvBuffer_L, fs->spsvBufferSize_L));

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
      PetscCallHIP(hipMemcpyAsync(fs->csrVal, Ma, sizeof(*Ma) * Mnz, hipMemcpyHostToDevice, stream));
      PetscCall(PetscDeviceContextSynchronize(dctx));

      {
        // Do hipsparseSpSV_analysis(), which is numeric and requires valid and up-to-date matrix values
        PetscCallHIPSPARSE(hipsparseSpSV_analysis(handle, HIPSPARSE_OPERATION_NON_TRANSPOSE, &PETSC_HIPSPARSE_ONE, fs->spMatDescr_L, fs->dnVecDescr_X, fs->dnVecDescr_Y, hipsparse_scalartype, HIPSPARSE_SPSV_ALG_DEFAULT, fs->spsvDescr_L, fs->spsvBuffer_L));

        PetscCallHIPSPARSE(hipsparseSpSV_analysis(handle, HIPSPARSE_OPERATION_NON_TRANSPOSE, &PETSC_HIPSPARSE_ONE, fs->spMatDescr_U, fs->dnVecDescr_X, fs->dnVecDescr_Y, hipsparse_scalartype, HIPSPARSE_SPSV_ALG_DEFAULT, fs->spsvDescr_U, fs->spsvBuffer_U));
        fs->updatedSpSVAnalysis          = PETSC_TRUE;
        fs->updatedTransposeSpSVAnalysis = PETSC_FALSE;
      }
    }
    PetscCall(PetscDeviceContextSynchronizeIfWithBarrier_Internal(dctx));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatSeqAIJHIPSPARSEILUAnalysisAndCopyToGPU(Mat A)
{
  Mat_SeqAIJ                    *a                   = (Mat_SeqAIJ *)A->data;
  Mat_SeqAIJHIPSPARSETriFactors *hipsparseTriFactors = (Mat_SeqAIJHIPSPARSETriFactors *)A->spptr;
  IS                             isrow = a->row, isicol = a->icol;
  PetscBool                      row_identity, col_identity;
  PetscInt                       n = A->rmap->n;
  PetscDeviceContext             dctx;
  hipStream_t                    stream;

  PetscFunctionBegin;
  PetscCall(MatSeqAIJHIPSPARSE_CUPM_t::GetHandles_(&dctx, &stream));
  PetscCheck(hipsparseTriFactors != nullptr, PETSC_COMM_SELF, PETSC_ERR_COR, "Missing hipsparseTriFactors");
  PetscCall(MatSeqAIJHIPSPARSEBuildFactoredMatrix_LU(A));

  hipsparseTriFactors->nnz = a->nz;

  A->offloadmask = PETSC_OFFLOAD_BOTH; // factored matrix is sync'ed to GPU
  /* lower triangular indices */
  PetscCall(ISIdentity(isrow, &row_identity));
  if (row_identity == PETSC_FALSE && hipsparseTriFactors->rpermIndices == nullptr) {
    const PetscInt *r;

    PetscCall(ISGetIndices(isrow, &r));
#if THRUST_VERSION >= 300100
    hipsparseTriFactors->rpermIndices = new THRUSTINTARRAY(n, thrust::default_init);
#else
    hipsparseTriFactors->rpermIndices = new THRUSTINTARRAY(n);
#endif
    PetscCallHIP(hipMemcpyAsync(hipsparseTriFactors->rpermIndices->data().get(), r, (n) * sizeof(*r), hipMemcpyHostToDevice, stream));
    PetscCall(PetscDeviceContextSynchronize(dctx));
    PetscCall(ISRestoreIndices(isrow, &r));
    PetscCall(PetscLogCpuToGpu(n * sizeof(PetscInt)));
  }

  /* upper triangular indices */
  PetscCall(ISIdentity(isicol, &col_identity));
  if (col_identity == PETSC_FALSE && hipsparseTriFactors->cpermIndices == nullptr) {
    const PetscInt *c;

    PetscCall(ISGetIndices(isicol, &c));
#if THRUST_VERSION >= 300100
    hipsparseTriFactors->cpermIndices = new THRUSTINTARRAY(n, thrust::default_init);
#else
    hipsparseTriFactors->cpermIndices = new THRUSTINTARRAY(n);
#endif
    PetscCallHIP(hipMemcpyAsync(hipsparseTriFactors->cpermIndices->data().get(), c, (n) * sizeof(*c), hipMemcpyHostToDevice, stream));
    PetscCall(PetscDeviceContextSynchronize(dctx));
    PetscCall(ISRestoreIndices(isicol, &c));
    PetscCall(PetscLogCpuToGpu(n * sizeof(PetscInt)));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*
  Affected rocSPARSE versions cache SpSV analysis with a descriptor-wide flag, so analysing an
  ordinary solve causes subsequent transpose analysis to be skipped. This occurs in the inspected
  ROCm releases from 5.0.0 through 7.2.0. Separate descriptors avoid sharing that flag while sharing
  the CSR arrays. Upstream fixes the cache to distinguish operation and fill mode:
  https://github.com/ROCm/rocm-libraries/pull/9295
*/
static PetscErrorCode MatSeqAIJHIPSPARSECreateTransposeSolveMat(hipsparseSpMatDescr_t mat, hipsparseSpMatDescr_t *trans)
{
  int64_t              rows, cols, nnz;
  void                *rowptr, *colidx, *values;
  hipsparseIndexType_t rowtype, coltype;
  hipsparseIndexBase_t base;
  hipDataType          datatype;
  hipsparseFillMode_t  fill;
  hipsparseDiagType_t  diag;

  PetscFunctionBegin;
  PetscCallHIPSPARSE(hipsparseCsrGet(mat, &rows, &cols, &nnz, &rowptr, &colidx, &values, &rowtype, &coltype, &base, &datatype));
  PetscCallHIPSPARSE(hipsparseSpMatGetAttribute(mat, HIPSPARSE_SPMAT_FILL_MODE, &fill, sizeof(fill)));
  PetscCallHIPSPARSE(hipsparseSpMatGetAttribute(mat, HIPSPARSE_SPMAT_DIAG_TYPE, &diag, sizeof(diag)));
  PetscCallHIPSPARSE(hipsparseCreateCsr(trans, rows, cols, nnz, rowptr, colidx, values, rowtype, coltype, base, datatype));
  PetscCallHIPSPARSE(hipsparseSpMatSetAttribute(*trans, HIPSPARSE_SPMAT_FILL_MODE, &fill, sizeof(fill)));
  PetscCallHIPSPARSE(hipsparseSpMatSetAttribute(*trans, HIPSPARSE_SPMAT_DIAG_TYPE, &diag, sizeof(diag)));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatSeqAIJHIPSPARSEBuildFactoredMatrix_Cholesky(Mat A)
{
  Mat_SeqAIJ                    *a  = static_cast<Mat_SeqAIJ *>(A->data);
  PetscInt                       m  = A->rmap->n;
  Mat_SeqAIJHIPSPARSETriFactors *fs = static_cast<Mat_SeqAIJHIPSPARSETriFactors *>(A->spptr);
  const PetscInt                *Ai = a->i, *Aj = a->j, *adiag;
  const MatScalar               *Aa = a->a;
  PetscInt                      *Mj, Mnz;
  PetscScalar                   *Ma, *D;
  PetscDeviceContext             dctx;
  hipStream_t                    stream;
  hipsparseHandle_t              handle;

  PetscFunctionBegin;
  PetscCall(MatSeqAIJHIPSPARSE_CUPM_t::GetSparseHandles_(&dctx, &handle, &stream));
  {
    const SparsePointerModeGuard pointer_mode{handle, HIPSPARSE_POINTER_MODE_HOST};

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
        PetscCallHIP(hipMalloc(&fs->csrRowPtr, sizeof(*fs->csrRowPtr) * (m + 1)));
        PetscCallHIP(hipMalloc(&fs->csrColIdx, sizeof(*fs->csrColIdx) * Mnz));
        PetscCallHIP(hipMalloc(&fs->csrVal, sizeof(*fs->csrVal) * Mnz));
        PetscCallHIP(hipMalloc(&fs->diag, sizeof(*fs->diag) * m));
        PetscCallHIP(hipMemcpyAsync(fs->csrRowPtr, Ai, sizeof(*Ai) * (m + 1), hipMemcpyHostToDevice, stream));
        PetscCallHIP(hipMemcpyAsync(fs->csrColIdx, Mj, sizeof(*Mj) * Mnz, hipMemcpyHostToDevice, stream));
        PetscCall(PetscDeviceContextSynchronize(dctx));

        // Create descriptors for L, U. See https://docs.nvidia.com/cuda/cusparse/index.html#cusparseDiagType_t
        // cusparseDiagType_t: This type indicates if the matrix diagonal entries are unity. The diagonal elements are always
        // assumed to be present, but if CUSPARSE_DIAG_TYPE_UNIT is passed to an API routine, then the routine assumes that
        // all diagonal entries are unity and will not read or modify those entries. Note that in this case the routine
        // assumes the diagonal entries are equal to one, regardless of what those entries are actually set to in memory.
        hipsparseFillMode_t fillMode = HIPSPARSE_FILL_MODE_UPPER;
        hipsparseDiagType_t diagType = HIPSPARSE_DIAG_TYPE_UNIT; // U is unit diagonal

        PetscCallHIPSPARSE(hipsparseCreateCsr(&fs->spMatDescr_U, m, m, Mnz, fs->csrRowPtr, fs->csrColIdx, fs->csrVal, csrRowOffsetsType, csrColIndType, HIPSPARSE_INDEX_BASE_ZERO, hipsparse_scalartype));
        PetscCallHIPSPARSE(hipsparseSpMatSetAttribute(fs->spMatDescr_U, HIPSPARSE_SPMAT_FILL_MODE, &fillMode, sizeof(fillMode)));
        PetscCallHIPSPARSE(hipsparseSpMatSetAttribute(fs->spMatDescr_U, HIPSPARSE_SPMAT_DIAG_TYPE, &diagType, sizeof(diagType)));

        // Allocate work vectors in SpSv
        PetscCallHIP(hipMalloc((void **)&fs->X, sizeof(*fs->X) * m));
        PetscCallHIP(hipMalloc((void **)&fs->Y, sizeof(*fs->Y) * m));

        PetscCallHIPSPARSE(hipsparseCreateDnVec(&fs->dnVecDescr_X, m, fs->X, hipsparse_scalartype));
        PetscCallHIPSPARSE(hipsparseCreateDnVec(&fs->dnVecDescr_Y, m, fs->Y, hipsparse_scalartype));

        // Query buffer sizes for SpSV and then allocate buffers
        PetscCallHIPSPARSE(hipsparseSpSV_createDescr(&fs->spsvDescr_U));
        PetscCallHIPSPARSE(hipsparseSpSV_bufferSize(handle, HIPSPARSE_OPERATION_NON_TRANSPOSE, &PETSC_HIPSPARSE_ONE, fs->spMatDescr_U, fs->dnVecDescr_X, fs->dnVecDescr_Y, hipsparse_scalartype, HIPSPARSE_SPSV_ALG_DEFAULT, fs->spsvDescr_U, &fs->spsvBufferSize_U));
        PetscCallHIP(hipMalloc((void **)&fs->spsvBuffer_U, fs->spsvBufferSize_U));

        PetscCall(MatSeqAIJHIPSPARSECreateTransposeSolveMat(fs->spMatDescr_U, &fs->spMatDescr_Ut));
        PetscCallHIPSPARSE(hipsparseSpSV_createDescr(&fs->spsvDescr_Ut));
        PetscCallHIPSPARSE(hipsparseSpSV_bufferSize(handle, HIPSPARSE_OPERATION_TRANSPOSE, &PETSC_HIPSPARSE_ONE, fs->spMatDescr_Ut, fs->dnVecDescr_X, fs->dnVecDescr_Y, hipsparse_scalartype, HIPSPARSE_SPSV_ALG_DEFAULT, fs->spsvDescr_Ut, &fs->spsvBufferSize_Ut));
        PetscCallHIP(hipMalloc((void **)&fs->spsvBuffer_Ut, fs->spsvBufferSize_Ut));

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
      PetscCallHIP(hipMemcpyAsync(fs->csrVal, Ma, sizeof(*Ma) * Mnz, hipMemcpyHostToDevice, stream));
      PetscCallHIP(hipMemcpyAsync(fs->diag, D, sizeof(*D) * m, hipMemcpyHostToDevice, stream));
      PetscCall(PetscDeviceContextSynchronize(dctx));

      {
        // Do hipsparseSpSV_analysis(), which is numeric and requires valid and up-to-date matrix values
        PetscCallHIPSPARSE(hipsparseSpSV_analysis(handle, HIPSPARSE_OPERATION_NON_TRANSPOSE, &PETSC_HIPSPARSE_ONE, fs->spMatDescr_U, fs->dnVecDescr_X, fs->dnVecDescr_Y, hipsparse_scalartype, HIPSPARSE_SPSV_ALG_DEFAULT, fs->spsvDescr_U, fs->spsvBuffer_U));
        PetscCallHIPSPARSE(hipsparseSpSV_analysis(handle, HIPSPARSE_OPERATION_TRANSPOSE, &PETSC_HIPSPARSE_ONE, fs->spMatDescr_Ut, fs->dnVecDescr_X, fs->dnVecDescr_Y, hipsparse_scalartype, HIPSPARSE_SPSV_ALG_DEFAULT, fs->spsvDescr_Ut, fs->spsvBuffer_Ut));
        fs->updatedSpSVAnalysis = PETSC_TRUE;
      }
    }
    PetscCall(PetscDeviceContextSynchronizeIfWithBarrier_Internal(dctx));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

// Solve Ut D U x = b
static PetscErrorCode MatSolve_SeqAIJHIPSPARSE_Cholesky(Mat A, Vec b, Vec x)
{
  Mat_SeqAIJHIPSPARSETriFactors        *fs  = static_cast<Mat_SeqAIJHIPSPARSETriFactors *>(A->spptr);
  Mat_SeqAIJ                           *aij = static_cast<Mat_SeqAIJ *>(A->data);
  const PetscScalar                    *barray;
  PetscScalar                          *xarray;
  thrust::device_ptr<const PetscScalar> bGPU;
  thrust::device_ptr<PetscScalar>       xGPU;
  const hipsparseSpSVAlg_t              alg = HIPSPARSE_SPSV_ALG_DEFAULT;
  PetscInt                              m   = A->rmap->n;
  PetscDeviceContext                    dctx;
  hipStream_t                           stream;
  hipsparseHandle_t                     handle;

  PetscFunctionBegin;
  PetscCall(MatSeqAIJHIPSPARSE_CUPM_t::GetSparseHandles_(&dctx, &handle, &stream));
  {
    const SparsePointerModeGuard pointer_mode{handle, HIPSPARSE_POINTER_MODE_HOST};

    PetscCall(PetscLogGpuTimeBegin());
    PetscCall(VecHIPGetArrayWrite(x, &xarray));
    PetscCall(VecHIPGetArrayRead(b, &barray));
    xGPU = thrust::device_pointer_cast(xarray);
    bGPU = thrust::device_pointer_cast(barray);

    // Reorder b with the row permutation if needed, and wrap the result in fs->X
    if (fs->rpermIndices != nullptr)
      PetscCallThrust(thrust::copy(thrust::device.on(stream), thrust::make_permutation_iterator(bGPU, fs->rpermIndices->begin()), thrust::make_permutation_iterator(bGPU, fs->rpermIndices->end()), thrust::device_pointer_cast(fs->X)));

    PetscCallHIPSPARSE(hipsparseDnVecSetValues(fs->dnVecDescr_X, fs->rpermIndices != nullptr ? fs->X : (void *)barray));

    // Solve Ut Y = X
    PetscCallHIPSPARSE(hipsparseDnVecSetValues(fs->dnVecDescr_Y, fs->Y));
#if PETSC_PKG_HIP_VERSION_EQ(5, 6, 0) || PETSC_PKG_HIP_VERSION_GE(6, 0, 0)
    PetscCallHIPSPARSE(hipsparseSpSV_solve(handle, HIPSPARSE_OPERATION_TRANSPOSE, &PETSC_HIPSPARSE_ONE, fs->spMatDescr_Ut, fs->dnVecDescr_X, fs->dnVecDescr_Y, hipsparse_scalartype, alg, fs->spsvDescr_Ut));
#else
    PetscCallHIPSPARSE(hipsparseSpSV_solve(handle, HIPSPARSE_OPERATION_TRANSPOSE, &PETSC_HIPSPARSE_ONE, fs->spMatDescr_Ut, fs->dnVecDescr_X, fs->dnVecDescr_Y, hipsparse_scalartype, alg, fs->spsvDescr_Ut, fs->spsvBuffer_Ut));
#endif

    // Solve diag(D) Z = Y. Actually just do Y = Y*D since D is already inverted in MatCholeskyFactorNumeric_SeqAIJ().
    // It is basically a vector element-wise multiplication, but cublas does not have it!
    auto multiplies = thrust::multiplies<PetscScalar>();
    PetscCallThrust(thrust::transform(thrust::device.on(stream), thrust::device_pointer_cast(fs->Y), thrust::device_pointer_cast(fs->Y + m), thrust::device_pointer_cast(fs->diag), thrust::device_pointer_cast(fs->Y), multiplies));

    // Solve U X = Y
    PetscCallHIPSPARSE(hipsparseDnVecSetValues(fs->dnVecDescr_X, fs->cpermIndices != nullptr ? fs->X : xarray)); // if need to permute, we need to use the intermediate buffer X

#if PETSC_PKG_HIP_VERSION_EQ(5, 6, 0) || PETSC_PKG_HIP_VERSION_GE(6, 0, 0)
    PetscCallHIPSPARSE(hipsparseSpSV_solve(handle, HIPSPARSE_OPERATION_NON_TRANSPOSE, &PETSC_HIPSPARSE_ONE, fs->spMatDescr_U, fs->dnVecDescr_Y, fs->dnVecDescr_X, hipsparse_scalartype, alg, fs->spsvDescr_U));
#else
    PetscCallHIPSPARSE(hipsparseSpSV_solve(handle, HIPSPARSE_OPERATION_NON_TRANSPOSE, &PETSC_HIPSPARSE_ONE, fs->spMatDescr_U, fs->dnVecDescr_Y, fs->dnVecDescr_X, hipsparse_scalartype, alg, fs->spsvDescr_U, fs->spsvBuffer_U));
#endif

    // Reorder X with the column permutation if needed, and put the result back to x
    if (fs->cpermIndices != nullptr)
      PetscCallThrust(thrust::copy(thrust::device.on(stream), thrust::make_permutation_iterator(thrust::device_pointer_cast(fs->X), fs->cpermIndices->begin()), thrust::make_permutation_iterator(thrust::device_pointer_cast(fs->X + m), fs->cpermIndices->end()), xGPU));

    PetscCall(VecHIPRestoreArrayRead(b, &barray));
    PetscCall(VecHIPRestoreArrayWrite(x, &xarray));
    PetscCall(PetscLogGpuTimeEnd());
    PetscCall(PetscLogGpuFlops(4.0 * aij->nz - A->rmap->n));
    PetscCall(PetscDeviceContextSynchronizeIfWithBarrier_Internal(dctx));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatSeqAIJHIPSPARSEICCAnalysisAndCopyToGPU(Mat A)
{
  Mat_SeqAIJ                    *a                   = (Mat_SeqAIJ *)A->data;
  Mat_SeqAIJHIPSPARSETriFactors *hipsparseTriFactors = (Mat_SeqAIJHIPSPARSETriFactors *)A->spptr;
  IS                             ip                  = a->row;
  PetscBool                      perm_identity;
  PetscInt                       n = A->rmap->n;
  PetscDeviceContext             dctx;
  hipStream_t                    stream;

  PetscFunctionBegin;
  PetscCall(MatSeqAIJHIPSPARSE_CUPM_t::GetHandles_(&dctx, &stream));
  PetscCheck(hipsparseTriFactors != nullptr, PETSC_COMM_SELF, PETSC_ERR_COR, "Missing hipsparseTriFactors");

  PetscCall(MatSeqAIJHIPSPARSEBuildFactoredMatrix_Cholesky(A));
  hipsparseTriFactors->nnz = (a->nz - n) * 2 + n;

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
    hipsparseTriFactors->rpermIndices = new THRUSTINTARRAY(n, thrust::default_init);
    hipsparseTriFactors->cpermIndices = new THRUSTINTARRAY(n, thrust::default_init);
#else
    hipsparseTriFactors->rpermIndices = new THRUSTINTARRAY(n);
    hipsparseTriFactors->cpermIndices = new THRUSTINTARRAY(n);
#endif
    PetscCallHIP(hipMemcpyAsync(hipsparseTriFactors->rpermIndices->data().get(), rip, (n) * sizeof(*rip), hipMemcpyHostToDevice, stream));
    PetscCallHIP(hipMemcpyAsync(hipsparseTriFactors->cpermIndices->data().get(), irip, (n) * sizeof(*irip), hipMemcpyHostToDevice, stream));
    PetscCall(PetscDeviceContextSynchronize(dctx));
    PetscCall(ISRestoreIndices(iip, &irip));
    PetscCall(ISDestroy(&iip));
    PetscCall(ISRestoreIndices(ip, &rip));
    PetscCall(PetscLogCpuToGpu(2. * n * sizeof(PetscInt)));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatCholeskyFactorNumeric_SeqAIJHIPSPARSE(Mat B, Mat A, const MatFactorInfo *info)
{
  PetscFunctionBegin;
  PetscCall(MatSeqAIJHIPSPARSECopyFromGPU(A));
  PetscCall(MatCholeskyFactorNumeric_SeqAIJ(B, A, info));
  B->offloadmask            = PETSC_OFFLOAD_CPU;
  B->ops->solve             = MatSolve_SeqAIJHIPSPARSE_Cholesky;
  B->ops->solvetranspose    = MatSolve_SeqAIJHIPSPARSE_Cholesky; // since symmetric
  B->ops->matsolve          = NULL;
  B->ops->matsolvetranspose = NULL;
  /* get the triangular factors */
  PetscCall(MatSeqAIJHIPSPARSEICCAnalysisAndCopyToGPU(B));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatSeqAIJHIPSPARSEFormExplicitTranspose(Mat A)
{
  Mat_SeqAIJHIPSPARSE           *hipsparsestruct = (Mat_SeqAIJHIPSPARSE *)A->spptr;
  Mat_SeqAIJHIPSPARSEMultStruct *matstruct, *matstructT;
  Mat_SeqAIJ                    *a = (Mat_SeqAIJ *)A->data;
  hipsparseIndexBase_t           indexBase;
  PetscDeviceContext             dctx;
  hipStream_t                    stream;

  PetscFunctionBegin;
  PetscCall(MatSeqAIJHIPSPARSE_CUPM_t::GetHandles_(&dctx, &stream));
  PetscCall(MatSeqAIJHIPSPARSECopyToGPU(A));
  matstruct = (Mat_SeqAIJHIPSPARSEMultStruct *)hipsparsestruct->mat;
  PetscCheck(matstruct != nullptr, PETSC_COMM_SELF, PETSC_ERR_GPU, "Missing mat struct");
  matstructT = (Mat_SeqAIJHIPSPARSEMultStruct *)hipsparsestruct->matTranspose;
  PetscCheck(A->transupdated == PETSC_FALSE || matstructT != nullptr, PETSC_COMM_SELF, PETSC_ERR_GPU, "Missing matTranspose struct");
  if (A->transupdated == PETSC_TRUE) PetscFunctionReturn(PETSC_SUCCESS);
  PetscCall(PetscLogEventBegin(MAT_HIPSPARSEGenerateTranspose, A, 0, 0, 0));
  PetscCall(PetscLogGpuTimeBegin());
  if (hipsparsestruct->format != MAT_HIPSPARSE_CSR) PetscCall(MatSeqAIJHIPSPARSEInvalidateTranspose(A, PETSC_TRUE));
  if (hipsparsestruct->matTranspose == nullptr) { /* create hipsparse matrix */
    matstructT = new Mat_SeqAIJHIPSPARSEMultStruct;
    PetscCallHIPSPARSE(hipsparseCreateMatDescr(&matstructT->descr));
    indexBase = hipsparseGetMatIndexBase(matstruct->descr);
    PetscCallHIPSPARSE(hipsparseSetMatIndexBase(matstructT->descr, indexBase));
    PetscCallHIPSPARSE(hipsparseSetMatType(matstructT->descr, HIPSPARSE_MATRIX_TYPE_GENERAL));

    /* set alpha and beta */
    PetscCallHIP(hipMalloc((void **)&matstructT->alpha_one, sizeof(PetscScalar)));
    PetscCallHIP(hipMalloc((void **)&matstructT->beta_zero, sizeof(PetscScalar)));
    PetscCallHIP(hipMalloc((void **)&matstructT->beta_one, sizeof(PetscScalar)));
    PetscCallHIP(hipMemcpyAsync(matstructT->alpha_one, &PETSC_HIPSPARSE_ONE, sizeof(PetscScalar), hipMemcpyHostToDevice, stream));
    PetscCallHIP(hipMemcpyAsync(matstructT->beta_zero, &PETSC_HIPSPARSE_ZERO, sizeof(PetscScalar), hipMemcpyHostToDevice, stream));
    PetscCallHIP(hipMemcpyAsync(matstructT->beta_one, &PETSC_HIPSPARSE_ONE, sizeof(PetscScalar), hipMemcpyHostToDevice, stream));

    if (hipsparsestruct->format == MAT_HIPSPARSE_CSR) {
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
      if (hipsparsestruct->rowoffsets_gpu == nullptr) hipsparsestruct->rowoffsets_gpu = new THRUSTINTARRAY(A->rmap->n + 1, thrust::default_init);
#else
      if (hipsparsestruct->rowoffsets_gpu == nullptr) hipsparsestruct->rowoffsets_gpu = new THRUSTINTARRAY(A->rmap->n + 1);
#endif
      PetscCallHIP(hipMemcpyAsync(hipsparsestruct->rowoffsets_gpu->data().get(), a->i, (A->rmap->n + 1) * sizeof(*a->i), hipMemcpyHostToDevice, stream));
      PetscCall(PetscDeviceContextSynchronize(dctx));
      PetscCallHIPSPARSE(hipsparseCreateCsr(&matstructT->matDescr, matrixT->num_rows, matrixT->num_cols, matrixT->num_entries, matrixT->row_offsets->data().get(), matrixT->column_indices->data().get(), matrixT->values->data().get(), csrRowOffsetsType, csrColIndType, indexBase, hipsparse_scalartype));
    } else if (hipsparsestruct->format == MAT_HIPSPARSE_ELL || hipsparsestruct->format == MAT_HIPSPARSE_HYB) {
      SETERRQ(PETSC_COMM_SELF, PETSC_ERR_SUP, "MAT_HIPSPARSE_ELL and MAT_HIPSPARSE_HYB are not supported");
    }
  }
  if (hipsparsestruct->format == MAT_HIPSPARSE_CSR) { /* transpose mat struct may be already present, update data */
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
    if (hipsparsestruct->rowoffsets_gpu == nullptr) { /* this may be absent when we did not construct the transpose with csr2csc */
#if THRUST_VERSION >= 300100
      hipsparsestruct->rowoffsets_gpu = new THRUSTINTARRAY(A->rmap->n + 1, thrust::default_init);
#else
      hipsparsestruct->rowoffsets_gpu = new THRUSTINTARRAY(A->rmap->n + 1);
#endif
      PetscCallHIP(hipMemcpyAsync(hipsparsestruct->rowoffsets_gpu->data().get(), a->i, (A->rmap->n + 1) * sizeof(*a->i), hipMemcpyHostToDevice, stream));
      PetscCall(PetscDeviceContextSynchronize(dctx));
      PetscCall(PetscLogCpuToGpu((A->rmap->n + 1) * sizeof(PetscInt)));
    }
    if (hipsparsestruct->csr2csc_i == nullptr) { // not using hipsparseCsr2cscEx2() because it requires 32-bit indices
#if THRUST_VERSION >= 300100
      THRUSTINTARRAY row_indices(matrix->num_entries, thrust::default_init);
#else
      THRUSTINTARRAY row_indices(matrix->num_entries);
#endif

      // Transpose the matrix via COO, i.e., by putting the row indices in column_indices[] and the column indices in row_indices[]
#if THRUST_VERSION >= 300100
      hipsparsestruct->csr2csc_i = new THRUSTINTARRAY(matrix->num_entries, thrust::default_init);
#else
      hipsparsestruct->csr2csc_i = new THRUSTINTARRAY(matrix->num_entries);
#endif
      // Entry i of the transpose comes from entry csr2csc_i[i] of the matrix
      PetscCallThrust(thrust::sequence(thrust::device.on(stream), hipsparsestruct->csr2csc_i->begin(), hipsparsestruct->csr2csc_i->end()));
      PetscCallThrust(thrust::for_each(thrust::device.on(stream), thrust::counting_iterator<PetscInt>(0), thrust::counting_iterator<PetscInt>(A->rmap->n), Csr2coo(hipsparsestruct->rowoffsets_gpu->data().get(), matrixT->column_indices->data().get())));
      PetscCallThrust(thrust::copy(thrust::device.on(stream), matrix->column_indices->begin(), matrix->column_indices->end(), row_indices.begin()));
      // Sort the COO by row then column, and get the permutation csr2csc_i[]
      PetscCallThrust(thrust::sort_by_key(thrust::device.on(stream), thrust::make_zip_iterator(thrust::make_tuple(row_indices.begin(), matrixT->column_indices->begin())),
                                          thrust::make_zip_iterator(thrust::make_tuple(row_indices.end(), matrixT->column_indices->end())), hipsparsestruct->csr2csc_i->begin()));
      // Finalize matrixT's row_offsets by looking up row_indices[]
      PetscCallThrust(thrust::lower_bound(thrust::device.on(stream), row_indices.begin(), row_indices.end(), thrust::counting_iterator<PetscInt>(0), thrust::counting_iterator<PetscInt>(A->cmap->n + 1), matrixT->row_offsets->begin()));
    }
    PetscCallThrust(thrust::gather(thrust::device.on(stream), hipsparsestruct->csr2csc_i->begin(), hipsparsestruct->csr2csc_i->end(), matrix->values->begin(), matrixT->values->begin()));
  }
  PetscCall(PetscLogGpuTimeEnd());
  PetscCall(PetscLogEventEnd(MAT_HIPSPARSEGenerateTranspose, A, 0, 0, 0));
  /* the compressed row indices is not used for matTranspose */
  matstructT->cprowIndices = NULL;
  /* assign the pointer */
  ((Mat_SeqAIJHIPSPARSE *)A->spptr)->matTranspose = matstructT;
  A->transupdated                                 = PETSC_TRUE;
  PetscCall(PetscDeviceContextSynchronizeIfWithBarrier_Internal(dctx));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatSolve_SeqAIJHIPSPARSE_LU(Mat A, Vec b, Vec x)
{
  const PetscScalar                    *barray;
  PetscScalar                          *xarray;
  thrust::device_ptr<const PetscScalar> bGPU;
  thrust::device_ptr<PetscScalar>       xGPU;
  Mat_SeqAIJHIPSPARSETriFactors        *fs  = static_cast<Mat_SeqAIJHIPSPARSETriFactors *>(A->spptr);
  const Mat_SeqAIJ                     *aij = static_cast<Mat_SeqAIJ *>(A->data);
  const hipsparseOperation_t            op  = HIPSPARSE_OPERATION_NON_TRANSPOSE;
  const hipsparseSpSVAlg_t              alg = HIPSPARSE_SPSV_ALG_DEFAULT;
  PetscInt                              m   = A->rmap->n;
  PetscDeviceContext                    dctx;
  hipStream_t                           stream;
  hipsparseHandle_t                     handle;

  PetscFunctionBegin;
  PetscCall(MatSeqAIJHIPSPARSE_CUPM_t::GetSparseHandles_(&dctx, &handle, &stream));
  {
    const SparsePointerModeGuard pointer_mode{handle, HIPSPARSE_POINTER_MODE_HOST};

    PetscCall(PetscLogGpuTimeBegin());
    PetscCall(VecHIPGetArrayWrite(x, &xarray));
    PetscCall(VecHIPGetArrayRead(b, &barray));
    xGPU = thrust::device_pointer_cast(xarray);
    bGPU = thrust::device_pointer_cast(barray);

    // Reorder b with the row permutation if needed, and wrap the result in fs->X
    if (fs->rpermIndices != nullptr)
      PetscCallThrust(thrust::copy(thrust::device.on(stream), thrust::make_permutation_iterator(bGPU, fs->rpermIndices->begin()), thrust::make_permutation_iterator(bGPU, fs->rpermIndices->end()), thrust::device_pointer_cast(fs->X)));

    PetscCallHIPSPARSE(hipsparseDnVecSetValues(fs->dnVecDescr_X, fs->rpermIndices != nullptr ? fs->X : (void *)barray));

    // Solve L Y = X
    PetscCallHIPSPARSE(hipsparseDnVecSetValues(fs->dnVecDescr_Y, fs->Y));
    // Note that hipsparseSpSV_solve() secretly uses the external buffer used in hipsparseSpSV_analysis()!

#if PETSC_PKG_HIP_VERSION_EQ(5, 6, 0) || PETSC_PKG_HIP_VERSION_GE(6, 0, 0)
    PetscCallHIPSPARSE(hipsparseSpSV_solve(handle, op, &PETSC_HIPSPARSE_ONE, fs->spMatDescr_L, fs->dnVecDescr_X, fs->dnVecDescr_Y, hipsparse_scalartype, alg, fs->spsvDescr_L));
#else
    PetscCallHIPSPARSE(hipsparseSpSV_solve(handle, op, &PETSC_HIPSPARSE_ONE, fs->spMatDescr_L, fs->dnVecDescr_X, fs->dnVecDescr_Y, hipsparse_scalartype, alg, fs->spsvDescr_L, fs->spsvBuffer_L));
#endif

    // Solve U X = Y
    PetscCallHIPSPARSE(hipsparseDnVecSetValues(fs->dnVecDescr_X, fs->cpermIndices != nullptr ? fs->X : xarray));

#if PETSC_PKG_HIP_VERSION_EQ(5, 6, 0) || PETSC_PKG_HIP_VERSION_GE(6, 0, 0)
    PetscCallHIPSPARSE(hipsparseSpSV_solve(handle, op, &PETSC_HIPSPARSE_ONE, fs->spMatDescr_U, fs->dnVecDescr_Y, fs->dnVecDescr_X, hipsparse_scalartype, alg, fs->spsvDescr_U));
#else
    PetscCallHIPSPARSE(hipsparseSpSV_solve(handle, op, &PETSC_HIPSPARSE_ONE, fs->spMatDescr_U, fs->dnVecDescr_Y, fs->dnVecDescr_X, hipsparse_scalartype, alg, fs->spsvDescr_U, fs->spsvBuffer_U));
#endif

    // Reorder X with the column permutation if needed, and put the result back to x
    if (fs->cpermIndices != nullptr)
      PetscCallThrust(thrust::copy(thrust::device.on(stream), thrust::make_permutation_iterator(thrust::device_pointer_cast(fs->X), fs->cpermIndices->begin()), thrust::make_permutation_iterator(thrust::device_pointer_cast(fs->X + m), fs->cpermIndices->end()), xGPU));
    PetscCall(VecHIPRestoreArrayRead(b, &barray));
    PetscCall(VecHIPRestoreArrayWrite(x, &xarray));
    PetscCall(PetscLogGpuTimeEnd());
    PetscCall(PetscLogGpuFlops(2.0 * aij->nz - m));
    PetscCall(PetscDeviceContextSynchronizeIfWithBarrier_Internal(dctx));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatSolveTranspose_SeqAIJHIPSPARSE_LU(Mat A, Vec b, Vec x)
{
  Mat_SeqAIJHIPSPARSETriFactors        *fs  = static_cast<Mat_SeqAIJHIPSPARSETriFactors *>(A->spptr);
  Mat_SeqAIJ                           *aij = static_cast<Mat_SeqAIJ *>(A->data);
  const PetscScalar                    *barray;
  PetscScalar                          *xarray;
  thrust::device_ptr<const PetscScalar> bGPU;
  thrust::device_ptr<PetscScalar>       xGPU;
  const hipsparseOperation_t            opA = HIPSPARSE_OPERATION_TRANSPOSE;
  const hipsparseSpSVAlg_t              alg = HIPSPARSE_SPSV_ALG_DEFAULT;
  PetscInt                              m   = A->rmap->n;
  PetscDeviceContext                    dctx;
  hipStream_t                           stream;
  hipsparseHandle_t                     handle;

  PetscFunctionBegin;
  PetscCall(MatSeqAIJHIPSPARSE_CUPM_t::GetSparseHandles_(&dctx, &handle, &stream));
  {
    const SparsePointerModeGuard pointer_mode{handle, HIPSPARSE_POINTER_MODE_HOST};

    PetscCall(PetscLogGpuTimeBegin());
    if (fs->createdTransposeSpSVDescr == PETSC_FALSE) { // Call MatSolveTranspose() for the first time
      PetscCall(MatSeqAIJHIPSPARSECreateTransposeSolveMat(fs->spMatDescr_L, &fs->spMatDescr_Lt));
      PetscCall(MatSeqAIJHIPSPARSECreateTransposeSolveMat(fs->spMatDescr_U, &fs->spMatDescr_Ut));
      PetscCallHIPSPARSE(hipsparseSpSV_createDescr(&fs->spsvDescr_Lt));
      PetscCallHIPSPARSE(hipsparseSpSV_bufferSize(handle, opA, &PETSC_HIPSPARSE_ONE, fs->spMatDescr_Lt, /* The matrix is still L. We only do transpose solve with it */
                                                  fs->dnVecDescr_X, fs->dnVecDescr_Y, hipsparse_scalartype, alg, fs->spsvDescr_Lt, &fs->spsvBufferSize_Lt));

      PetscCallHIPSPARSE(hipsparseSpSV_createDescr(&fs->spsvDescr_Ut));
      PetscCallHIPSPARSE(hipsparseSpSV_bufferSize(handle, opA, &PETSC_HIPSPARSE_ONE, fs->spMatDescr_Ut, fs->dnVecDescr_X, fs->dnVecDescr_Y, hipsparse_scalartype, alg, fs->spsvDescr_Ut, &fs->spsvBufferSize_Ut));
      PetscCallHIP(hipMalloc((void **)&fs->spsvBuffer_Lt, fs->spsvBufferSize_Lt));
      PetscCallHIP(hipMalloc((void **)&fs->spsvBuffer_Ut, fs->spsvBufferSize_Ut));
      fs->createdTransposeSpSVDescr = PETSC_TRUE;
    }

    if (fs->updatedTransposeSpSVAnalysis == PETSC_FALSE) {
      PetscCallHIPSPARSE(hipsparseSpSV_analysis(handle, opA, &PETSC_HIPSPARSE_ONE, fs->spMatDescr_Lt, fs->dnVecDescr_X, fs->dnVecDescr_Y, hipsparse_scalartype, alg, fs->spsvDescr_Lt, fs->spsvBuffer_Lt));

      PetscCallHIPSPARSE(hipsparseSpSV_analysis(handle, opA, &PETSC_HIPSPARSE_ONE, fs->spMatDescr_Ut, fs->dnVecDescr_X, fs->dnVecDescr_Y, hipsparse_scalartype, alg, fs->spsvDescr_Ut, fs->spsvBuffer_Ut));
      fs->updatedTransposeSpSVAnalysis = PETSC_TRUE;
    }

    PetscCall(VecHIPGetArrayWrite(x, &xarray));
    PetscCall(VecHIPGetArrayRead(b, &barray));
    xGPU = thrust::device_pointer_cast(xarray);
    bGPU = thrust::device_pointer_cast(barray);

    // Reorder b with the row permutation if needed, and wrap the result in fs->X
    if (fs->rpermIndices != nullptr)
      PetscCallThrust(thrust::copy(thrust::device.on(stream), thrust::make_permutation_iterator(bGPU, fs->rpermIndices->begin()), thrust::make_permutation_iterator(bGPU, fs->rpermIndices->end()), thrust::device_pointer_cast(fs->X)));

    PetscCallHIPSPARSE(hipsparseDnVecSetValues(fs->dnVecDescr_X, fs->rpermIndices != nullptr ? fs->X : (void *)barray));

    // Solve Ut Y = X
    PetscCallHIPSPARSE(hipsparseDnVecSetValues(fs->dnVecDescr_Y, fs->Y));
#if PETSC_PKG_HIP_VERSION_EQ(5, 6, 0) || PETSC_PKG_HIP_VERSION_GE(6, 0, 0)
    PetscCallHIPSPARSE(hipsparseSpSV_solve(handle, opA, &PETSC_HIPSPARSE_ONE, fs->spMatDescr_Ut, fs->dnVecDescr_X, fs->dnVecDescr_Y, hipsparse_scalartype, alg, fs->spsvDescr_Ut));
#else
    PetscCallHIPSPARSE(hipsparseSpSV_solve(handle, opA, &PETSC_HIPSPARSE_ONE, fs->spMatDescr_Ut, fs->dnVecDescr_X, fs->dnVecDescr_Y, hipsparse_scalartype, alg, fs->spsvDescr_Ut, fs->spsvBuffer_Ut));
#endif

    // Solve Lt X = Y
    PetscCallHIPSPARSE(hipsparseDnVecSetValues(fs->dnVecDescr_X, fs->cpermIndices != nullptr ? fs->X : xarray)); // if need to permute, we need to use the intermediate buffer X

#if PETSC_PKG_HIP_VERSION_EQ(5, 6, 0) || PETSC_PKG_HIP_VERSION_GE(6, 0, 0)
    PetscCallHIPSPARSE(hipsparseSpSV_solve(handle, opA, &PETSC_HIPSPARSE_ONE, fs->spMatDescr_Lt, fs->dnVecDescr_Y, fs->dnVecDescr_X, hipsparse_scalartype, alg, fs->spsvDescr_Lt));
#else
    PetscCallHIPSPARSE(hipsparseSpSV_solve(handle, opA, &PETSC_HIPSPARSE_ONE, fs->spMatDescr_Lt, fs->dnVecDescr_Y, fs->dnVecDescr_X, hipsparse_scalartype, alg, fs->spsvDescr_Lt, fs->spsvBuffer_Lt));
#endif

    // Reorder X with the column permutation if needed, and put the result back to x
    if (fs->cpermIndices != nullptr)
      PetscCallThrust(thrust::copy(thrust::device.on(stream), thrust::make_permutation_iterator(thrust::device_pointer_cast(fs->X), fs->cpermIndices->begin()), thrust::make_permutation_iterator(thrust::device_pointer_cast(fs->X + m), fs->cpermIndices->end()), xGPU));

    PetscCall(VecHIPRestoreArrayRead(b, &barray));
    PetscCall(VecHIPRestoreArrayWrite(x, &xarray));
    PetscCall(PetscLogGpuTimeEnd());
    PetscCall(PetscLogGpuFlops(2.0 * aij->nz - A->rmap->n));
    PetscCall(PetscDeviceContextSynchronizeIfWithBarrier_Internal(dctx));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatILUFactorNumeric_SeqAIJHIPSPARSE_ILU0(Mat fact, Mat A, const MatFactorInfo *info)
{
  Mat_SeqAIJHIPSPARSETriFactors *fs    = (Mat_SeqAIJHIPSPARSETriFactors *)fact->spptr;
  Mat_SeqAIJ                    *aij   = (Mat_SeqAIJ *)fact->data;
  Mat_SeqAIJHIPSPARSE           *Acusp = (Mat_SeqAIJHIPSPARSE *)A->spptr;
  CsrMatrix                     *Acsr;
  PetscInt                       m, nz;
  PetscBool                      flg;
  PetscDeviceContext             dctx;
  hipStream_t                    stream;
  hipsparseHandle_t              handle;

  PetscFunctionBegin;
  PetscCall(MatSeqAIJHIPSPARSE_CUPM_t::GetSparseHandles_(&dctx, &handle, &stream));
  {
    const SparsePointerModeGuard pointer_mode{handle, HIPSPARSE_POINTER_MODE_HOST};

    if (PetscDefined(USE_DEBUG)) {
      PetscCall(PetscObjectTypeCompare((PetscObject)A, MATSEQAIJHIPSPARSE, &flg));
      PetscCheck(flg == PETSC_TRUE, PetscObjectComm((PetscObject)A), PETSC_ERR_GPU, "Expected MATSEQAIJHIPSPARSE, but input is %s", ((PetscObject)A)->type_name);
    }

    /* Copy A's value to fact */
    m  = fact->rmap->n;
    nz = aij->nz;
    PetscCall(MatSeqAIJHIPSPARSECopyToGPU(A));
    Acsr = (CsrMatrix *)Acusp->mat->mat;
    PetscCallHIP(hipMemcpyAsync(fs->csrVal, Acsr->values->data().get(), sizeof(PetscScalar) * nz, hipMemcpyDeviceToDevice, stream));

    PetscCall(PetscLogGpuTimeBegin());
    /* Factorize fact inplace */
    if (m)
      PetscCallHIPSPARSE(hipsparseXcsrilu02(handle, m, nz, /* hipsparseXcsrilu02 errors out with empty matrices (m=0) */
                                            fs->matDescr_M, fs->csrVal, fs->csrRowPtr32, fs->csrColIdx32, fs->ilu0Info_M, fs->policy_M, fs->factBuffer_M));
    if (PetscDefined(USE_DEBUG)) {
      int               numerical_zero;
      hipsparseStatus_t status;
      status = hipsparseXcsrilu02_zeroPivot(handle, fs->ilu0Info_M, &numerical_zero);
      PetscAssert(HIPSPARSE_STATUS_ZERO_PIVOT != status, PETSC_COMM_SELF, PETSC_ERR_USER_INPUT, "Numerical zero pivot detected in csrilu02: A(%d,%d) is zero", numerical_zero, numerical_zero);
    }

    {
      /* hipsparseSpSV_analysis() is numeric, i.e., it requires valid matrix values, therefore, we do it after hipsparseXcsrilu02()
       See discussion at https://github.com/NVIDIA/CUDALibrarySamples/issues/78
      */
      PetscCallHIPSPARSE(hipsparseSpSV_analysis(handle, HIPSPARSE_OPERATION_NON_TRANSPOSE, &PETSC_HIPSPARSE_ONE, fs->spMatDescr_L, fs->dnVecDescr_X, fs->dnVecDescr_Y, hipsparse_scalartype, HIPSPARSE_SPSV_ALG_DEFAULT, fs->spsvDescr_L, fs->spsvBuffer_L));

      PetscCallHIPSPARSE(hipsparseSpSV_analysis(handle, HIPSPARSE_OPERATION_NON_TRANSPOSE, &PETSC_HIPSPARSE_ONE, fs->spMatDescr_U, fs->dnVecDescr_X, fs->dnVecDescr_Y, hipsparse_scalartype, HIPSPARSE_SPSV_ALG_DEFAULT, fs->spsvDescr_U, fs->spsvBuffer_U));

      fs->updatedSpSVAnalysis = PETSC_TRUE;
      /* L, U values have changed, reset the flag to indicate we need to redo hipsparseSpSV_analysis() for transpose solve */
      fs->updatedTransposeSpSVAnalysis = PETSC_FALSE;
    }

    fact->offloadmask            = PETSC_OFFLOAD_GPU;
    fact->ops->solve             = MatSolve_SeqAIJHIPSPARSE_LU; // spMatDescr_L/U uses 32-bit indices, but hipsparseSpSV_solve() supports both 32 and 64. The info is encoded in hipsparseSpMatDescr_t.
    fact->ops->solvetranspose    = MatSolveTranspose_SeqAIJHIPSPARSE_LU;
    fact->ops->matsolve          = NULL;
    fact->ops->matsolvetranspose = NULL;
    PetscCall(PetscLogGpuTimeEnd());
    PetscCall(PetscLogGpuFlops(fs->numericFactFlops));
    PetscCall(PetscDeviceContextSynchronizeIfWithBarrier_Internal(dctx));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatILUFactorSymbolic_SeqAIJHIPSPARSE_ILU0(Mat fact, Mat A, IS isrow, IS iscol, const MatFactorInfo *info)
{
  Mat_SeqAIJHIPSPARSETriFactors *fs  = (Mat_SeqAIJHIPSPARSETriFactors *)fact->spptr;
  Mat_SeqAIJ                    *aij = (Mat_SeqAIJ *)fact->data;
  PetscInt                       m, nz;
  PetscDeviceContext             dctx;
  hipStream_t                    stream;
  hipsparseHandle_t              handle;

  PetscFunctionBegin;
  PetscCall(MatSeqAIJHIPSPARSE_CUPM_t::GetSparseHandles_(&dctx, &handle, &stream));
  {
    const SparsePointerModeGuard pointer_mode{handle, HIPSPARSE_POINTER_MODE_HOST};

    if (PetscDefined(USE_DEBUG)) {
      PetscBool flg, diagDense;

      PetscCall(PetscObjectTypeCompare((PetscObject)A, MATSEQAIJHIPSPARSE, &flg));
      PetscCheck(flg == PETSC_TRUE, PetscObjectComm((PetscObject)A), PETSC_ERR_GPU, "Expected MATSEQAIJHIPSPARSE, but input is %s", ((PetscObject)A)->type_name);
      PetscCheck(A->rmap->n == A->cmap->n, PETSC_COMM_SELF, PETSC_ERR_ARG_WRONG, "Must be square matrix, rows %" PetscInt_FMT " columns %" PetscInt_FMT, A->rmap->n, A->cmap->n);
      PetscCall(MatGetDiagonalMarkers_SeqAIJ(A, NULL, &diagDense));
      PetscCheck(diagDense == PETSC_TRUE, PETSC_COMM_SELF, PETSC_ERR_ARG_WRONGSTATE, "Matrix is missing a diagonal entry");
    }

    /* Free the old stale stuff */
    PetscCall(MatSeqAIJHIPSPARSETriFactors_Reset(&fs));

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

    PetscCallHIP(hipMalloc((void **)&fs->csrRowPtr32, sizeof(*fs->csrRowPtr32) * (m + 1)));
    PetscCallHIP(hipMalloc((void **)&fs->csrColIdx32, sizeof(*fs->csrColIdx32) * nz));
    PetscCallHIP(hipMalloc((void **)&fs->csrVal, sizeof(*fs->csrVal) * nz));
    PetscCall(MatSeqAIJHIPSPARSEGetIJ(A, PETSC_FALSE, &Ai, &Aj)); // Ai is uncompressed

    PetscCheck(nz <= INT_MAX && m <= INT_MAX, PETSC_COMM_SELF, PETSC_ERR_SUP, "nnz %" PetscInt_FMT " and rows %" PetscInt_FMT " overflow C int", nz, m);
    PetscCallThrust(thrust::transform(thrust::device.on(stream), Ai, Ai + m + 1, fs->csrRowPtr32, PetscIntToCInt()));
    PetscCallThrust(thrust::transform(thrust::device.on(stream), Aj, Aj + nz, fs->csrColIdx32, PetscIntToCInt()));

    /* ====================================================================== */
    /* Create descriptors for M, L, U                                         */
    /* ====================================================================== */
    hipsparseFillMode_t fillMode;
    hipsparseDiagType_t diagType;

    PetscCallHIPSPARSE(hipsparseCreateMatDescr(&fs->matDescr_M));
    PetscCallHIPSPARSE(hipsparseSetMatIndexBase(fs->matDescr_M, HIPSPARSE_INDEX_BASE_ZERO));
    PetscCallHIPSPARSE(hipsparseSetMatType(fs->matDescr_M, HIPSPARSE_MATRIX_TYPE_GENERAL));

    /* https://docs.nvidia.com/cuda/cusparse/index.html#cusparseDiagType_t
      cusparseDiagType_t: This type indicates if the matrix diagonal entries are unity. The diagonal elements are always
      assumed to be present, but if CUSPARSE_DIAG_TYPE_UNIT is passed to an API routine, then the routine assumes that
      all diagonal entries are unity and will not read or modify those entries. Note that in this case the routine
      assumes the diagonal entries are equal to one, regardless of what those entries are actually set to in memory.
    */
    fillMode = HIPSPARSE_FILL_MODE_LOWER;
    diagType = HIPSPARSE_DIAG_TYPE_UNIT;
    PetscCallHIPSPARSE(hipsparseCreateCsr(&fs->spMatDescr_L, m, m, nz, fs->csrRowPtr32, fs->csrColIdx32, fs->csrVal, HIPSPARSE_INDEX_32I, HIPSPARSE_INDEX_32I, HIPSPARSE_INDEX_BASE_ZERO, hipsparse_scalartype));
    PetscCallHIPSPARSE(hipsparseSpMatSetAttribute(fs->spMatDescr_L, HIPSPARSE_SPMAT_FILL_MODE, &fillMode, sizeof(fillMode)));
    PetscCallHIPSPARSE(hipsparseSpMatSetAttribute(fs->spMatDescr_L, HIPSPARSE_SPMAT_DIAG_TYPE, &diagType, sizeof(diagType)));

    fillMode = HIPSPARSE_FILL_MODE_UPPER;
    diagType = HIPSPARSE_DIAG_TYPE_NON_UNIT;
    PetscCallHIPSPARSE(hipsparseCreateCsr(&fs->spMatDescr_U, m, m, nz, fs->csrRowPtr32, fs->csrColIdx32, fs->csrVal, HIPSPARSE_INDEX_32I, HIPSPARSE_INDEX_32I, HIPSPARSE_INDEX_BASE_ZERO, hipsparse_scalartype));
    PetscCallHIPSPARSE(hipsparseSpMatSetAttribute(fs->spMatDescr_U, HIPSPARSE_SPMAT_FILL_MODE, &fillMode, sizeof(fillMode)));
    PetscCallHIPSPARSE(hipsparseSpMatSetAttribute(fs->spMatDescr_U, HIPSPARSE_SPMAT_DIAG_TYPE, &diagType, sizeof(diagType)));

    /* ========================================================================= */
    /* Query buffer sizes for csrilu0, SpSV and allocate buffers                 */
    /* ========================================================================= */
    PetscCallHIPSPARSE(hipsparseCreateCsrilu02Info(&fs->ilu0Info_M));
    if (m)
      PetscCallHIPSPARSE(hipsparseXcsrilu02_bufferSize(handle, m, nz, /* hipsparseXcsrilu02 errors out with empty matrices (m=0) */
                                                       fs->matDescr_M, fs->csrVal, fs->csrRowPtr32, fs->csrColIdx32, fs->ilu0Info_M, &fs->factBufferSize_M));

    PetscCallHIP(hipMalloc((void **)&fs->X, sizeof(PetscScalar) * m));
    PetscCallHIP(hipMalloc((void **)&fs->Y, sizeof(PetscScalar) * m));

    PetscCallHIPSPARSE(hipsparseCreateDnVec(&fs->dnVecDescr_X, m, fs->X, hipsparse_scalartype));
    PetscCallHIPSPARSE(hipsparseCreateDnVec(&fs->dnVecDescr_Y, m, fs->Y, hipsparse_scalartype));

    PetscCallHIPSPARSE(hipsparseSpSV_createDescr(&fs->spsvDescr_L));
    PetscCallHIPSPARSE(hipsparseSpSV_bufferSize(handle, HIPSPARSE_OPERATION_NON_TRANSPOSE, &PETSC_HIPSPARSE_ONE, fs->spMatDescr_L, fs->dnVecDescr_X, fs->dnVecDescr_Y, hipsparse_scalartype, HIPSPARSE_SPSV_ALG_DEFAULT, fs->spsvDescr_L, &fs->spsvBufferSize_L));

    PetscCallHIPSPARSE(hipsparseSpSV_createDescr(&fs->spsvDescr_U));
    PetscCallHIPSPARSE(hipsparseSpSV_bufferSize(handle, HIPSPARSE_OPERATION_NON_TRANSPOSE, &PETSC_HIPSPARSE_ONE, fs->spMatDescr_U, fs->dnVecDescr_X, fs->dnVecDescr_Y, hipsparse_scalartype, HIPSPARSE_SPSV_ALG_DEFAULT, fs->spsvDescr_U, &fs->spsvBufferSize_U));

    /* From my experiment with the example at https://github.com/NVIDIA/CUDALibrarySamples/tree/master/cuSPARSE/bicgstab,
       and discussion at https://github.com/NVIDIA/CUDALibrarySamples/issues/77,
       spsvBuffer_L/U can not be shared (i.e., the same) for our case, but factBuffer_M can share with either of spsvBuffer_L/U.
       To save memory, we make factBuffer_M share with the bigger of spsvBuffer_L/U.
     */
    if (fs->spsvBufferSize_L > fs->spsvBufferSize_U) {
      PetscCallHIP(hipMalloc((void **)&fs->factBuffer_M, PetscMax(fs->spsvBufferSize_L, (size_t)fs->factBufferSize_M)));
      fs->spsvBuffer_L = fs->factBuffer_M;
      PetscCallHIP(hipMalloc((void **)&fs->spsvBuffer_U, fs->spsvBufferSize_U));
    } else {
      PetscCallHIP(hipMalloc((void **)&fs->factBuffer_M, PetscMax(fs->spsvBufferSize_U, (size_t)fs->factBufferSize_M)));
      fs->spsvBuffer_U = fs->factBuffer_M;
      PetscCallHIP(hipMalloc((void **)&fs->spsvBuffer_L, fs->spsvBufferSize_L));
    }

    /* ========================================================================== */
    /* Perform analysis of ilu0 on M, SpSv on L and U                             */
    /* The lower(upper) triangular part of M has the same sparsity pattern as L(U)*/
    /* ========================================================================== */
    int               structural_zero;
    hipsparseStatus_t status;

    fs->policy_M = HIPSPARSE_SOLVE_POLICY_USE_LEVEL;
    if (m)
      PetscCallHIPSPARSE(hipsparseXcsrilu02_analysis(handle, m, nz, /* hipsparseXcsrilu02 errors out with empty matrices (m=0) */
                                                     fs->matDescr_M, fs->csrVal, fs->csrRowPtr32, fs->csrColIdx32, fs->ilu0Info_M, fs->policy_M, fs->factBuffer_M));
    if (PetscDefined(USE_DEBUG)) {
      /* hipsparseXcsrilu02_zeroPivot() is a blocking call. It calls hipDeviceSynchronize() to make sure all previous kernels are done. */
      status = hipsparseXcsrilu02_zeroPivot(handle, fs->ilu0Info_M, &structural_zero);
      PetscCheck(HIPSPARSE_STATUS_ZERO_PIVOT != status, PETSC_COMM_SELF, PETSC_ERR_USER_INPUT, "Structural zero pivot detected in csrilu02: A(%d,%d) is missing", structural_zero, structural_zero);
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
    fact->ops->lufactornumeric = MatILUFactorNumeric_SeqAIJHIPSPARSE_ILU0;
    PetscCall(PetscDeviceContextSynchronizeIfWithBarrier_Internal(dctx));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatSolve_SeqAIJHIPSPARSE_ICC0(Mat fact, Vec b, Vec x)
{
  Mat_SeqAIJHIPSPARSETriFactors *fs  = (Mat_SeqAIJHIPSPARSETriFactors *)fact->spptr;
  Mat_SeqAIJ                    *aij = (Mat_SeqAIJ *)fact->data;
  const PetscScalar             *barray;
  PetscScalar                   *xarray;
  PetscDeviceContext             dctx;
  hipsparseHandle_t              handle;

  PetscFunctionBegin;
  PetscCall(MatSeqAIJHIPSPARSE_CUPM_t::GetSparseHandles_(&dctx, &handle));
  {
    const SparsePointerModeGuard pointer_mode{handle, HIPSPARSE_POINTER_MODE_HOST};

    PetscCall(VecHIPGetArrayWrite(x, &xarray));
    PetscCall(VecHIPGetArrayRead(b, &barray));
    PetscCall(PetscLogGpuTimeBegin());

    /* Solve L*y = b */
    PetscCallHIPSPARSE(hipsparseDnVecSetValues(fs->dnVecDescr_X, (void *)barray));
    PetscCallHIPSPARSE(hipsparseDnVecSetValues(fs->dnVecDescr_Y, fs->Y));
#if PETSC_PKG_HIP_VERSION_EQ(5, 6, 0) || PETSC_PKG_HIP_VERSION_GE(6, 0, 0)
    PetscCallHIPSPARSE(hipsparseSpSV_solve(handle, HIPSPARSE_OPERATION_NON_TRANSPOSE, &PETSC_HIPSPARSE_ONE, fs->spMatDescr_L, /* L Y = X */
                                           fs->dnVecDescr_X, fs->dnVecDescr_Y, hipsparse_scalartype, HIPSPARSE_SPSV_ALG_DEFAULT, fs->spsvDescr_L));
#else
    PetscCallHIPSPARSE(hipsparseSpSV_solve(handle, HIPSPARSE_OPERATION_NON_TRANSPOSE, &PETSC_HIPSPARSE_ONE, fs->spMatDescr_L, /* L Y = X */
                                           fs->dnVecDescr_X, fs->dnVecDescr_Y, hipsparse_scalartype, HIPSPARSE_SPSV_ALG_DEFAULT, fs->spsvDescr_L, fs->spsvBuffer_L));
#endif
    /* Solve Lt*x = y */
    PetscCallHIPSPARSE(hipsparseDnVecSetValues(fs->dnVecDescr_X, xarray));
#if PETSC_PKG_HIP_VERSION_EQ(5, 6, 0) || PETSC_PKG_HIP_VERSION_GE(6, 0, 0)
    PetscCallHIPSPARSE(hipsparseSpSV_solve(handle, HIPSPARSE_OPERATION_TRANSPOSE, &PETSC_HIPSPARSE_ONE, fs->spMatDescr_Lt, /* Lt X = Y */
                                           fs->dnVecDescr_Y, fs->dnVecDescr_X, hipsparse_scalartype, HIPSPARSE_SPSV_ALG_DEFAULT, fs->spsvDescr_Lt));
#else
    PetscCallHIPSPARSE(hipsparseSpSV_solve(handle, HIPSPARSE_OPERATION_TRANSPOSE, &PETSC_HIPSPARSE_ONE, fs->spMatDescr_Lt, /* Lt X = Y */
                                           fs->dnVecDescr_Y, fs->dnVecDescr_X, hipsparse_scalartype, HIPSPARSE_SPSV_ALG_DEFAULT, fs->spsvDescr_Lt, fs->spsvBuffer_Lt));
#endif
    PetscCall(VecHIPRestoreArrayRead(b, &barray));
    PetscCall(VecHIPRestoreArrayWrite(x, &xarray));

    PetscCall(PetscLogGpuTimeEnd());
    PetscCall(PetscLogGpuFlops(2.0 * aij->nz - fact->rmap->n));
    PetscCall(PetscDeviceContextSynchronizeIfWithBarrier_Internal(dctx));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatICCFactorNumeric_SeqAIJHIPSPARSE_ICC0(Mat fact, Mat A, const MatFactorInfo *info)
{
  Mat_SeqAIJHIPSPARSETriFactors *fs    = (Mat_SeqAIJHIPSPARSETriFactors *)fact->spptr;
  Mat_SeqAIJ                    *aij   = (Mat_SeqAIJ *)fact->data;
  Mat_SeqAIJHIPSPARSE           *Acusp = (Mat_SeqAIJHIPSPARSE *)A->spptr;
  CsrMatrix                     *Acsr;
  PetscInt                       m, nz;
  PetscBool                      flg;
  PetscDeviceContext             dctx;
  hipStream_t                    stream;
  hipsparseHandle_t              handle;

  PetscFunctionBegin;
  PetscCall(MatSeqAIJHIPSPARSE_CUPM_t::GetSparseHandles_(&dctx, &handle, &stream));
  {
    const SparsePointerModeGuard pointer_mode{handle, HIPSPARSE_POINTER_MODE_HOST};

    if (PetscDefined(USE_DEBUG)) {
      PetscCall(PetscObjectTypeCompare((PetscObject)A, MATSEQAIJHIPSPARSE, &flg));
      PetscCheck(flg == PETSC_TRUE, PetscObjectComm((PetscObject)A), PETSC_ERR_GPU, "Expected MATSEQAIJHIPSPARSE, but input is %s", ((PetscObject)A)->type_name);
    }

    /* Copy A's value to fact */
    m  = fact->rmap->n;
    nz = aij->nz;
    PetscCall(MatSeqAIJHIPSPARSECopyToGPU(A));
    Acsr = (CsrMatrix *)Acusp->mat->mat;
    PetscCallHIP(hipMemcpyAsync(fs->csrVal, Acsr->values->data().get(), sizeof(PetscScalar) * nz, hipMemcpyDeviceToDevice, stream));

    /* Factorize fact inplace */
    /* https://docs.nvidia.com/cuda/cusparse/index.html#csric02_solve
       csric02() only takes the lower triangular part of matrix A to perform factorization.
       The matrix type must be CUSPARSE_MATRIX_TYPE_GENERAL, the fill mode and diagonal type are ignored,
       and the strictly upper triangular part is ignored and never touched. It does not matter if A is Hermitian or not.
       In other words, from the point of view of csric02() A is Hermitian and only the lower triangular part is provided.
     */
    if (m) PetscCallHIPSPARSE(hipsparseXcsric02(handle, m, nz, fs->matDescr_M, fs->csrVal, fs->csrRowPtr32, fs->csrColIdx32, fs->ic0Info_M, fs->policy_M, fs->factBuffer_M));
    if (PetscDefined(USE_DEBUG)) {
      int               numerical_zero;
      hipsparseStatus_t status;
      status = hipsparseXcsric02_zeroPivot(handle, fs->ic0Info_M, &numerical_zero);
      PetscAssert(HIPSPARSE_STATUS_ZERO_PIVOT != status, PETSC_COMM_SELF, PETSC_ERR_USER_INPUT, "Numerical zero pivot detected in csric02: A(%d,%d) is zero", numerical_zero, numerical_zero);
    }

    {
      PetscCallHIPSPARSE(hipsparseSpSV_analysis(handle, HIPSPARSE_OPERATION_NON_TRANSPOSE, &PETSC_HIPSPARSE_ONE, fs->spMatDescr_L, fs->dnVecDescr_X, fs->dnVecDescr_Y, hipsparse_scalartype, HIPSPARSE_SPSV_ALG_DEFAULT, fs->spsvDescr_L, fs->spsvBuffer_L));

      /* Note that cusparse reports this error if we use double and CUSPARSE_OPERATION_CONJUGATE_TRANSPOSE
      ** On entry to cusparseSpSV_analysis(): conjugate transpose (opA) is not supported for matA data type, current -> CUDA_R_64F
    */
      PetscCallHIPSPARSE(hipsparseSpSV_analysis(handle, HIPSPARSE_OPERATION_TRANSPOSE, &PETSC_HIPSPARSE_ONE, fs->spMatDescr_Lt, fs->dnVecDescr_X, fs->dnVecDescr_Y, hipsparse_scalartype, HIPSPARSE_SPSV_ALG_DEFAULT, fs->spsvDescr_Lt, fs->spsvBuffer_Lt));
      fs->updatedSpSVAnalysis = PETSC_TRUE;
    }

    fact->offloadmask            = PETSC_OFFLOAD_GPU;
    fact->ops->solve             = MatSolve_SeqAIJHIPSPARSE_ICC0;
    fact->ops->solvetranspose    = MatSolve_SeqAIJHIPSPARSE_ICC0;
    fact->ops->matsolve          = NULL;
    fact->ops->matsolvetranspose = NULL;
    PetscCall(PetscLogGpuFlops(fs->numericFactFlops));
    PetscCall(PetscDeviceContextSynchronizeIfWithBarrier_Internal(dctx));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatICCFactorSymbolic_SeqAIJHIPSPARSE_ICC0(Mat fact, Mat A, IS perm, const MatFactorInfo *info)
{
  Mat_SeqAIJHIPSPARSETriFactors *fs  = (Mat_SeqAIJHIPSPARSETriFactors *)fact->spptr;
  Mat_SeqAIJ                    *aij = (Mat_SeqAIJ *)fact->data;
  PetscInt                       m, nz;
  PetscDeviceContext             dctx;
  hipStream_t                    stream;
  hipsparseHandle_t              handle;

  PetscFunctionBegin;
  PetscCall(MatSeqAIJHIPSPARSE_CUPM_t::GetSparseHandles_(&dctx, &handle, &stream));
  {
    const SparsePointerModeGuard pointer_mode{handle, HIPSPARSE_POINTER_MODE_HOST};

    if (PetscDefined(USE_DEBUG)) {
      PetscBool flg, diagDense;

      PetscCall(PetscObjectTypeCompare((PetscObject)A, MATSEQAIJHIPSPARSE, &flg));
      PetscCheck(flg == PETSC_TRUE, PetscObjectComm((PetscObject)A), PETSC_ERR_GPU, "Expected MATSEQAIJHIPSPARSE, but input is %s", ((PetscObject)A)->type_name);
      PetscCheck(A->rmap->n == A->cmap->n, PETSC_COMM_SELF, PETSC_ERR_ARG_WRONG, "Must be square matrix, rows %" PetscInt_FMT " columns %" PetscInt_FMT, A->rmap->n, A->cmap->n);
      PetscCall(MatGetDiagonalMarkers_SeqAIJ(A, NULL, &diagDense));
      PetscCheck(diagDense == PETSC_TRUE, PETSC_COMM_SELF, PETSC_ERR_ARG_WRONGSTATE, "Matrix is missing diagonal entries");
    }

    /* Free the old stale stuff */
    PetscCall(MatSeqAIJHIPSPARSETriFactors_Reset(&fs));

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

    PetscCallHIP(hipMalloc((void **)&fs->csrRowPtr32, sizeof(*fs->csrRowPtr32) * (m + 1)));
    PetscCallHIP(hipMalloc((void **)&fs->csrColIdx32, sizeof(*fs->csrColIdx32) * nz));
    PetscCallHIP(hipMalloc((void **)&fs->csrVal, sizeof(PetscScalar) * nz));
    PetscCall(MatSeqAIJHIPSPARSEGetIJ(A, PETSC_FALSE, &Ai, &Aj)); // Ai is uncompressed

    PetscCheck(nz <= INT_MAX && m <= INT_MAX, PETSC_COMM_SELF, PETSC_ERR_SUP, "nnz %" PetscInt_FMT " and rows %" PetscInt_FMT " overflow C int", nz, m);
    PetscCallThrust(thrust::transform(thrust::device.on(stream), Ai, Ai + m + 1, fs->csrRowPtr32, PetscIntToCInt()));
    PetscCallThrust(thrust::transform(thrust::device.on(stream), Aj, Aj + nz, fs->csrColIdx32, PetscIntToCInt()));

    /* ====================================================================== */
    /* Create mat descriptors for M, L                                        */
    /* ====================================================================== */
    hipsparseFillMode_t fillMode;
    hipsparseDiagType_t diagType;

    PetscCallHIPSPARSE(hipsparseCreateMatDescr(&fs->matDescr_M));
    PetscCallHIPSPARSE(hipsparseSetMatIndexBase(fs->matDescr_M, HIPSPARSE_INDEX_BASE_ZERO));
    PetscCallHIPSPARSE(hipsparseSetMatType(fs->matDescr_M, HIPSPARSE_MATRIX_TYPE_GENERAL));

    /* https://docs.nvidia.com/cuda/cusparse/index.html#cusparseDiagType_t
      cusparseDiagType_t: This type indicates if the matrix diagonal entries are unity. The diagonal elements are always
      assumed to be present, but if CUSPARSE_DIAG_TYPE_UNIT is passed to an API routine, then the routine assumes that
      all diagonal entries are unity and will not read or modify those entries. Note that in this case the routine
      assumes the diagonal entries are equal to one, regardless of what those entries are actually set to in memory.
    */
    fillMode = HIPSPARSE_FILL_MODE_LOWER;
    diagType = HIPSPARSE_DIAG_TYPE_NON_UNIT;
    PetscCallHIPSPARSE(hipsparseCreateCsr(&fs->spMatDescr_L, m, m, nz, fs->csrRowPtr32, fs->csrColIdx32, fs->csrVal, HIPSPARSE_INDEX_32I, HIPSPARSE_INDEX_32I, HIPSPARSE_INDEX_BASE_ZERO, hipsparse_scalartype));
    PetscCallHIPSPARSE(hipsparseSpMatSetAttribute(fs->spMatDescr_L, HIPSPARSE_SPMAT_FILL_MODE, &fillMode, sizeof(fillMode)));
    PetscCallHIPSPARSE(hipsparseSpMatSetAttribute(fs->spMatDescr_L, HIPSPARSE_SPMAT_DIAG_TYPE, &diagType, sizeof(diagType)));

    /* ========================================================================= */
    /* Query buffer sizes for csric0, SpSV of L and Lt, and allocate buffers     */
    /* ========================================================================= */
    PetscCallHIPSPARSE(hipsparseCreateCsric02Info(&fs->ic0Info_M));
    if (m) PetscCallHIPSPARSE(hipsparseXcsric02_bufferSize(handle, m, nz, fs->matDescr_M, fs->csrVal, fs->csrRowPtr32, fs->csrColIdx32, fs->ic0Info_M, &fs->factBufferSize_M));

    PetscCallHIP(hipMalloc((void **)&fs->X, sizeof(PetscScalar) * m));
    PetscCallHIP(hipMalloc((void **)&fs->Y, sizeof(PetscScalar) * m));

    PetscCallHIPSPARSE(hipsparseCreateDnVec(&fs->dnVecDescr_X, m, fs->X, hipsparse_scalartype));
    PetscCallHIPSPARSE(hipsparseCreateDnVec(&fs->dnVecDescr_Y, m, fs->Y, hipsparse_scalartype));

    PetscCallHIPSPARSE(hipsparseSpSV_createDescr(&fs->spsvDescr_L));
    PetscCallHIPSPARSE(hipsparseSpSV_bufferSize(handle, HIPSPARSE_OPERATION_NON_TRANSPOSE, &PETSC_HIPSPARSE_ONE, fs->spMatDescr_L, fs->dnVecDescr_X, fs->dnVecDescr_Y, hipsparse_scalartype, HIPSPARSE_SPSV_ALG_DEFAULT, fs->spsvDescr_L, &fs->spsvBufferSize_L));

    PetscCall(MatSeqAIJHIPSPARSECreateTransposeSolveMat(fs->spMatDescr_L, &fs->spMatDescr_Lt));
    PetscCallHIPSPARSE(hipsparseSpSV_createDescr(&fs->spsvDescr_Lt));
    PetscCallHIPSPARSE(hipsparseSpSV_bufferSize(handle, HIPSPARSE_OPERATION_TRANSPOSE, &PETSC_HIPSPARSE_ONE, fs->spMatDescr_Lt, fs->dnVecDescr_X, fs->dnVecDescr_Y, hipsparse_scalartype, HIPSPARSE_SPSV_ALG_DEFAULT, fs->spsvDescr_Lt, &fs->spsvBufferSize_Lt));

    /* To save device memory, we make the factorization buffer share with one of the solver buffer.
       See also comments in MatILUFactorSymbolic_SeqAIJCUSPARSE_ILU0().
     */
    if (fs->spsvBufferSize_L > fs->spsvBufferSize_Lt) {
      PetscCallHIP(hipMalloc((void **)&fs->factBuffer_M, PetscMax(fs->spsvBufferSize_L, (size_t)fs->factBufferSize_M)));
      fs->spsvBuffer_L = fs->factBuffer_M;
      PetscCallHIP(hipMalloc((void **)&fs->spsvBuffer_Lt, fs->spsvBufferSize_Lt));
    } else {
      PetscCallHIP(hipMalloc((void **)&fs->factBuffer_M, PetscMax(fs->spsvBufferSize_Lt, (size_t)fs->factBufferSize_M)));
      fs->spsvBuffer_Lt = fs->factBuffer_M;
      PetscCallHIP(hipMalloc((void **)&fs->spsvBuffer_L, fs->spsvBufferSize_L));
    }

    /* ========================================================================== */
    /* Perform analysis of ic0 on M                                               */
    /* The lower triangular part of M has the same sparsity pattern as L          */
    /* ========================================================================== */
    int               structural_zero;
    hipsparseStatus_t status;

    fs->policy_M = HIPSPARSE_SOLVE_POLICY_USE_LEVEL;
    if (m) PetscCallHIPSPARSE(hipsparseXcsric02_analysis(handle, m, nz, fs->matDescr_M, fs->csrVal, fs->csrRowPtr32, fs->csrColIdx32, fs->ic0Info_M, fs->policy_M, fs->factBuffer_M));
    if (PetscDefined(USE_DEBUG)) {
      /* hipsparseXcsric02_zeroPivot() is a blocking call. It calls cudaDeviceSynchronize() to make sure all previous kernels are done. */
      status = hipsparseXcsric02_zeroPivot(handle, fs->ic0Info_M, &structural_zero);
      PetscCheck(HIPSPARSE_STATUS_ZERO_PIVOT != status, PETSC_COMM_SELF, PETSC_ERR_USER_INPUT, "Structural zero pivot detected in csric02: A(%d,%d) is missing", structural_zero, structural_zero);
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
    fact->ops->choleskyfactornumeric = MatICCFactorNumeric_SeqAIJHIPSPARSE_ICC0;
    PetscCall(PetscDeviceContextSynchronizeIfWithBarrier_Internal(dctx));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatLUFactorNumeric_SeqAIJHIPSPARSE(Mat B, Mat A, const MatFactorInfo *info)
{
  // use_cpu_solve is a field in Mat_SeqAIJHIPSPARSE. B, a factored matrix, uses Mat_SeqAIJHIPSPARSETriFactors.
  Mat_SeqAIJHIPSPARSE *hipsparsestruct = static_cast<Mat_SeqAIJHIPSPARSE *>(A->spptr);

  PetscFunctionBegin;
  PetscCall(MatSeqAIJHIPSPARSECopyFromGPU(A));
  PetscCall(MatLUFactorNumeric_SeqAIJ(B, A, info));
  B->offloadmask = PETSC_OFFLOAD_CPU;

  if (hipsparsestruct->use_cpu_solve == PETSC_FALSE) {
    B->ops->solve          = MatSolve_SeqAIJHIPSPARSE_LU;
    B->ops->solvetranspose = MatSolveTranspose_SeqAIJHIPSPARSE_LU;
  }
  B->ops->matsolve          = NULL;
  B->ops->matsolvetranspose = NULL;

  /* get the triangular factors */
  if (hipsparsestruct->use_cpu_solve == PETSC_FALSE) PetscCall(MatSeqAIJHIPSPARSEILUAnalysisAndCopyToGPU(B));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatLUFactorSymbolic_SeqAIJHIPSPARSE(Mat B, Mat A, IS isrow, IS iscol, const MatFactorInfo *info)
{
  Mat_SeqAIJHIPSPARSETriFactors *hipsparseTriFactors = (Mat_SeqAIJHIPSPARSETriFactors *)B->spptr;

  PetscFunctionBegin;
  PetscCall(MatSeqAIJHIPSPARSETriFactors_Reset(&hipsparseTriFactors));
  PetscCall(MatLUFactorSymbolic_SeqAIJ(B, A, isrow, iscol, info));
  B->ops->lufactornumeric = MatLUFactorNumeric_SeqAIJHIPSPARSE;
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatILUFactorSymbolic_SeqAIJHIPSPARSE(Mat B, Mat A, IS isrow, IS iscol, const MatFactorInfo *info)
{
  Mat_SeqAIJHIPSPARSETriFactors *hipsparseTriFactors = (Mat_SeqAIJHIPSPARSETriFactors *)B->spptr;

  PetscFunctionBegin;
  PetscBool row_identity = PETSC_FALSE, col_identity = PETSC_FALSE;
  if (info->factoronhost == PETSC_FALSE) {
    PetscCall(ISIdentity(isrow, &row_identity));
    PetscCall(ISIdentity(iscol, &col_identity));
  }
  if (!info->levels && row_identity == PETSC_TRUE && col_identity == PETSC_TRUE) PetscCall(MatILUFactorSymbolic_SeqAIJHIPSPARSE_ILU0(B, A, isrow, iscol, info));
  else {
    PetscCall(MatSeqAIJHIPSPARSETriFactors_Reset(&hipsparseTriFactors));
    PetscCall(MatILUFactorSymbolic_SeqAIJ(B, A, isrow, iscol, info));
    B->ops->lufactornumeric = MatLUFactorNumeric_SeqAIJHIPSPARSE;
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatICCFactorSymbolic_SeqAIJHIPSPARSE(Mat B, Mat A, IS perm, const MatFactorInfo *info)
{
  Mat_SeqAIJHIPSPARSETriFactors *hipsparseTriFactors = (Mat_SeqAIJHIPSPARSETriFactors *)B->spptr;

  PetscFunctionBegin;
  PetscBool perm_identity = PETSC_FALSE;
  if (info->factoronhost == PETSC_FALSE) PetscCall(ISIdentity(perm, &perm_identity));
  if (!info->levels && perm_identity == PETSC_TRUE) PetscCall(MatICCFactorSymbolic_SeqAIJHIPSPARSE_ICC0(B, A, perm, info));
  else {
    PetscCall(MatSeqAIJHIPSPARSETriFactors_Reset(&hipsparseTriFactors));
    PetscCall(MatICCFactorSymbolic_SeqAIJ(B, A, perm, info));
    B->ops->choleskyfactornumeric = MatCholeskyFactorNumeric_SeqAIJHIPSPARSE;
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatCholeskyFactorSymbolic_SeqAIJHIPSPARSE(Mat B, Mat A, IS perm, const MatFactorInfo *info)
{
  Mat_SeqAIJHIPSPARSETriFactors *hipsparseTriFactors = (Mat_SeqAIJHIPSPARSETriFactors *)B->spptr;

  PetscFunctionBegin;
  PetscCall(MatSeqAIJHIPSPARSETriFactors_Reset(&hipsparseTriFactors));
  PetscCall(MatCholeskyFactorSymbolic_SeqAIJ(B, A, perm, info));
  B->ops->choleskyfactornumeric = MatCholeskyFactorNumeric_SeqAIJHIPSPARSE;
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatFactorGetSolverType_seqaij_hipsparse(Mat A, MatSolverType *type)
{
  PetscFunctionBegin;
  *type = MATSOLVERHIPSPARSE;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*MC
  MATSOLVERHIPSPARSE = "hipsparse" - A matrix type providing triangular solvers for sequential matrices
  on a single GPU of type, `MATSEQAIJHIPSPARSE`. Currently supported
  algorithms are ILU(k) and ICC(k). Typically, deeper factorizations (larger k) results in poorer
  performance in the triangular solves. Full LU, and Cholesky decompositions can be solved through the
  HipSPARSE triangular solve algorithm. However, the performance can be quite poor and thus these
  algorithms are not recommended. This class does NOT support direct solver operations.

  Level: beginner

.seealso: [](ch_matrices), `Mat`, `MATSEQAIJHIPSPARSE`, `PCFactorSetMatSolverType()`, `MatSolverType`, `MatCreateSeqAIJHIPSPARSE()`, `MATAIJHIPSPARSE`, `MatCreateAIJHIPSPARSE()`, `MatHIPSPARSESetFormat()`, `MatHIPSPARSEStorageFormat`, `MatHIPSPARSEFormatOperation`
M*/

PETSC_EXTERN PetscErrorCode MatGetFactor_seqaijhipsparse_hipsparse(Mat A, MatFactorType ftype, Mat *B)
{
  PetscInt n = A->rmap->n;

  PetscFunctionBegin;
  PetscCall(MatCreate(PetscObjectComm((PetscObject)A), B));
  PetscCall(MatSetSizes(*B, n, n, n, n));
  (*B)->factortype = ftype; // factortype makes MatSetType() allocate spptr of type Mat_SeqAIJHIPSPARSETriFactors
  PetscCall(MatSetType(*B, MATSEQAIJHIPSPARSE));

  if (A->boundtocpu == PETSC_TRUE && A->bindingpropagates == PETSC_TRUE) PetscCall(MatBindToCPU(*B, PETSC_TRUE));
  if (ftype == MAT_FACTOR_LU || ftype == MAT_FACTOR_ILU || ftype == MAT_FACTOR_ILUDT) {
    PetscCall(MatSetBlockSizesFromMats(*B, A, A));
    if (A->boundtocpu == PETSC_FALSE) {
      (*B)->ops->ilufactorsymbolic = MatILUFactorSymbolic_SeqAIJHIPSPARSE;
      (*B)->ops->lufactorsymbolic  = MatLUFactorSymbolic_SeqAIJHIPSPARSE;
    } else {
      (*B)->ops->ilufactorsymbolic = MatILUFactorSymbolic_SeqAIJ;
      (*B)->ops->lufactorsymbolic  = MatLUFactorSymbolic_SeqAIJ;
    }
    PetscCall(PetscStrallocpy(MATORDERINGND, (char **)&(*B)->preferredordering[MAT_FACTOR_LU]));
    PetscCall(PetscStrallocpy(MATORDERINGNATURAL, (char **)&(*B)->preferredordering[MAT_FACTOR_ILU]));
    PetscCall(PetscStrallocpy(MATORDERINGNATURAL, (char **)&(*B)->preferredordering[MAT_FACTOR_ILUDT]));
  } else if (ftype == MAT_FACTOR_CHOLESKY || ftype == MAT_FACTOR_ICC) {
    if (A->boundtocpu == PETSC_FALSE) {
      (*B)->ops->iccfactorsymbolic      = MatICCFactorSymbolic_SeqAIJHIPSPARSE;
      (*B)->ops->choleskyfactorsymbolic = MatCholeskyFactorSymbolic_SeqAIJHIPSPARSE;
    } else {
      (*B)->ops->iccfactorsymbolic      = MatICCFactorSymbolic_SeqAIJ;
      (*B)->ops->choleskyfactorsymbolic = MatCholeskyFactorSymbolic_SeqAIJ;
    }
    PetscCall(PetscStrallocpy(MATORDERINGND, (char **)&(*B)->preferredordering[MAT_FACTOR_CHOLESKY]));
    PetscCall(PetscStrallocpy(MATORDERINGNATURAL, (char **)&(*B)->preferredordering[MAT_FACTOR_ICC]));
  } else SETERRQ(PETSC_COMM_SELF, PETSC_ERR_SUP, "Factor type not supported for HIPSPARSE Matrix Types");

  PetscCall(MatSeqAIJSetPreallocation(*B, MAT_SKIP_ALLOCATION, NULL));
  (*B)->canuseordering = PETSC_TRUE;
  PetscCall(PetscObjectComposeFunction((PetscObject)*B, "MatFactorGetSolverType_C", MatFactorGetSolverType_seqaij_hipsparse));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatSeqAIJHIPSPARSECopyFromGPU(Mat A)
{
  Mat_SeqAIJ                    *a    = (Mat_SeqAIJ *)A->data;
  Mat_SeqAIJHIPSPARSE           *cusp = (Mat_SeqAIJHIPSPARSE *)A->spptr;
  Mat_SeqAIJHIPSPARSETriFactors *fs   = (Mat_SeqAIJHIPSPARSETriFactors *)A->spptr;
  PetscDeviceContext             dctx;
  hipStream_t                    stream;

  PetscFunctionBegin;
  PetscCall(MatSeqAIJHIPSPARSE_CUPM_t::GetHandles_(&dctx, &stream));
  if (A->offloadmask == PETSC_OFFLOAD_GPU) {
    PetscCall(PetscLogEventBegin(MAT_HIPSPARSECopyFromGPU, A, 0, 0, 0));
    if (A->factortype == MAT_FACTOR_NONE) {
      CsrMatrix *matrix = (CsrMatrix *)cusp->mat->mat;
      PetscCallHIP(hipMemcpyAsync(a->a, matrix->values->data().get(), a->nz * sizeof(PetscScalar), hipMemcpyDeviceToHost, stream));
    } else if (fs->csrVal != nullptr) {
      /* We have a factorized matrix on device and are able to copy it to host */
      PetscCallHIP(hipMemcpyAsync(a->a, fs->csrVal, a->nz * sizeof(PetscScalar), hipMemcpyDeviceToHost, stream));
    } else SETERRQ(PETSC_COMM_SELF, PETSC_ERR_SUP, "No support for copying this type of factorized matrix from device to host");
    PetscCall(PetscDeviceContextSynchronize(dctx));
    PetscCall(PetscLogGpuToCpu(a->nz * sizeof(PetscScalar)));
    PetscCall(PetscLogEventEnd(MAT_HIPSPARSECopyFromGPU, A, 0, 0, 0));
    A->offloadmask = PETSC_OFFLOAD_BOTH;
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatSeqAIJGetArray_SeqAIJHIPSPARSE(Mat A, PetscScalar *array[])
{
  return MatSeqAIJHIPSPARSE_CUPM_t::SeqAIJGetArray(A, array);
}

static PetscErrorCode MatSeqAIJRestoreArray_SeqAIJHIPSPARSE(Mat A, PetscScalar *array[])
{
  return MatSeqAIJHIPSPARSE_CUPM_t::SeqAIJRestoreArray(A, array);
}

static PetscErrorCode MatSeqAIJGetArrayRead_SeqAIJHIPSPARSE(Mat A, const PetscScalar *array[])
{
  return MatSeqAIJHIPSPARSE_CUPM_t::SeqAIJGetArrayRead(A, array);
}

static PetscErrorCode MatSeqAIJRestoreArrayRead_SeqAIJHIPSPARSE(Mat A, const PetscScalar *array[])
{
  return MatSeqAIJHIPSPARSE_CUPM_t::SeqAIJRestoreArrayRead(A, array);
}

static PetscErrorCode MatSeqAIJGetArrayWrite_SeqAIJHIPSPARSE(Mat A, PetscScalar *array[])
{
  return MatSeqAIJHIPSPARSE_CUPM_t::SeqAIJGetArrayWrite(A, array);
}

static PetscErrorCode MatSeqAIJRestoreArrayWrite_SeqAIJHIPSPARSE(Mat A, PetscScalar *array[])
{
  return MatSeqAIJHIPSPARSE_CUPM_t::SeqAIJRestoreArrayWrite(A, array);
}

static PetscErrorCode MatSeqAIJGetCSRAndMemType_SeqAIJHIPSPARSE(Mat A, const PetscInt **i, const PetscInt **j, PetscScalar **a, PetscMemType *mtype)
{
  Mat_SeqAIJHIPSPARSE *cusp;
  CsrMatrix           *matrix;

  PetscFunctionBegin;
  PetscCall(MatSeqAIJHIPSPARSECopyToGPU(A));
  PetscCheck(A->factortype == MAT_FACTOR_NONE, PetscObjectComm((PetscObject)A), PETSC_ERR_ARG_WRONGSTATE, "Not for factored matrix");
  cusp = static_cast<Mat_SeqAIJHIPSPARSE *>(A->spptr);
  PetscCheck(cusp != NULL, PetscObjectComm((PetscObject)A), PETSC_ERR_ARG_WRONGSTATE, "cusp is NULL");
  matrix = (CsrMatrix *)cusp->mat->mat;

  if (i != nullptr) *i = matrix->row_offsets->data().get();
  if (j != nullptr) *j = matrix->column_indices->data().get();
  if (a != nullptr) *a = matrix->values->data().get();
  if (mtype != nullptr) *mtype = PETSC_MEMTYPE_HIP;
  PetscFunctionReturn(PETSC_SUCCESS);
}

PETSC_INTERN PetscErrorCode MatSeqAIJHIPSPARSECopyToGPU(Mat A)
{
  Mat_SeqAIJHIPSPARSE           *hipsparsestruct = (Mat_SeqAIJHIPSPARSE *)A->spptr;
  Mat_SeqAIJHIPSPARSEMultStruct *matstruct       = hipsparsestruct->mat;
  Mat_SeqAIJ                    *a               = (Mat_SeqAIJ *)A->data;
  PetscInt                       m               = A->rmap->n, *ii, *ridx, tmp;
  PetscBool                      both            = PETSC_TRUE;
  PetscDeviceContext             dctx;
  hipStream_t                    stream;

  PetscFunctionBegin;
  PetscCall(MatSeqAIJHIPSPARSE_CUPM_t::GetHandles_(&dctx, &stream));
  PetscCheck(A->boundtocpu == PETSC_FALSE, PETSC_COMM_SELF, PETSC_ERR_GPU, "Cannot copy to GPU");
  if (A->offloadmask == PETSC_OFFLOAD_UNALLOCATED || A->offloadmask == PETSC_OFFLOAD_CPU) {
    if (A->nonzerostate == hipsparsestruct->nonzerostate && hipsparsestruct->format == MAT_HIPSPARSE_CSR) { /* Copy values only */
      CsrMatrix *matrix;
      matrix = (CsrMatrix *)hipsparsestruct->mat->mat;

      PetscCheck(!a->nz || a->a != nullptr, PETSC_COMM_SELF, PETSC_ERR_GPU, "Missing CSR values");
      PetscCall(PetscLogEventBegin(MAT_HIPSPARSECopyToGPU, A, 0, 0, 0));
      PetscCallHIP(hipMemcpyAsync(matrix->values->data().get(), a->a, a->nz * sizeof(PetscScalar), hipMemcpyHostToDevice, stream));
      PetscCall(PetscDeviceContextSynchronize(dctx));
      PetscCall(PetscLogCpuToGpu(a->nz * sizeof(PetscScalar)));
      PetscCall(PetscLogEventEnd(MAT_HIPSPARSECopyToGPU, A, 0, 0, 0));
      PetscCall(MatSeqAIJHIPSPARSEInvalidateTranspose(A, PETSC_FALSE));
    } else {
      PetscInt nnz;
      PetscCall(PetscLogEventBegin(MAT_HIPSPARSECopyToGPU, A, 0, 0, 0));
      PetscCall(MatSeqAIJHIPSPARSEMultStruct_Destroy(&hipsparsestruct->mat, hipsparsestruct->format));
      PetscCall(MatSeqAIJHIPSPARSEInvalidateTranspose(A, PETSC_TRUE));
      delete hipsparsestruct->workVector;
      delete hipsparsestruct->rowoffsets_gpu;
      hipsparsestruct->workVector     = NULL;
      hipsparsestruct->rowoffsets_gpu = NULL;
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
        hipsparsestruct->nrows = m;
        matstruct              = new Mat_SeqAIJHIPSPARSEMultStruct;
        PetscCallHIPSPARSE(hipsparseCreateMatDescr(&matstruct->descr));
        PetscCallHIPSPARSE(hipsparseSetMatIndexBase(matstruct->descr, HIPSPARSE_INDEX_BASE_ZERO));
        PetscCallHIPSPARSE(hipsparseSetMatType(matstruct->descr, HIPSPARSE_MATRIX_TYPE_GENERAL));

        PetscCallHIP(hipMalloc((void **)&matstruct->alpha_one, sizeof(PetscScalar)));
        PetscCallHIP(hipMalloc((void **)&matstruct->beta_zero, sizeof(PetscScalar)));
        PetscCallHIP(hipMalloc((void **)&matstruct->beta_one, sizeof(PetscScalar)));
        PetscCallHIP(hipMemcpyAsync(matstruct->alpha_one, &PETSC_HIPSPARSE_ONE, sizeof(PetscScalar), hipMemcpyHostToDevice, stream));
        PetscCallHIP(hipMemcpyAsync(matstruct->beta_zero, &PETSC_HIPSPARSE_ZERO, sizeof(PetscScalar), hipMemcpyHostToDevice, stream));
        PetscCallHIP(hipMemcpyAsync(matstruct->beta_one, &PETSC_HIPSPARSE_ONE, sizeof(PetscScalar), hipMemcpyHostToDevice, stream));

        /* Build a hybrid/ellpack matrix if this option is chosen for the storage */
        if (hipsparsestruct->format == MAT_HIPSPARSE_CSR) {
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
          PetscCallHIP(hipMemcpyAsync(mat->row_offsets->data().get(), ii, (m + 1) * sizeof(*ii), hipMemcpyHostToDevice, stream));
          PetscCallHIP(hipMemcpyAsync(mat->column_indices->data().get(), a->j, (nnz) * sizeof(*a->j), hipMemcpyHostToDevice, stream));
          if (a->a != nullptr) PetscCallHIP(hipMemcpyAsync(mat->values->data().get(), a->a, (nnz) * sizeof(*a->a), hipMemcpyHostToDevice, stream));

          /* assign the pointer */
          matstruct->mat = mat;
          if (mat->num_rows) { /* cusparse errors on empty matrices! */
            PetscCallHIPSPARSE(hipsparseCreateCsr(&matstruct->matDescr, mat->num_rows, mat->num_cols, mat->num_entries, mat->row_offsets->data().get(), mat->column_indices->data().get(), mat->values->data().get(), csrRowOffsetsType, csrColIndType, HIPSPARSE_INDEX_BASE_ZERO, hipsparse_scalartype));
          }
        } else if (hipsparsestruct->format == MAT_HIPSPARSE_ELL || hipsparsestruct->format == MAT_HIPSPARSE_HYB) {
          SETERRQ(PETSC_COMM_SELF, PETSC_ERR_SUP, "MAT_HIPSPARSE_ELL and MAT_HIPSPARSE_HYB are not supported");
        }

        /* assign the compressed row indices */
        if (a->compressedrow.use == PETSC_TRUE) {
#if THRUST_VERSION >= 300100
          PetscCallCXX(hipsparsestruct->workVector = new THRUSTARRAY(m, thrust::default_init));
          PetscCallCXX(matstruct->cprowIndices = new THRUSTINTARRAY(m, thrust::default_init));
#else
          PetscCallCXX(hipsparsestruct->workVector = new THRUSTARRAY(m));
          PetscCallCXX(matstruct->cprowIndices = new THRUSTINTARRAY(m));
#endif
          PetscCallHIP(hipMemcpyAsync(matstruct->cprowIndices->data().get(), ridx, (m) * sizeof(*ridx), hipMemcpyHostToDevice, stream));
          tmp = m;
        } else {
          hipsparsestruct->workVector = NULL;
          matstruct->cprowIndices     = NULL;
          tmp                         = 0;
        }
        PetscCall(PetscLogCpuToGpu(((m + 1) + (a->nz)) * sizeof(int) + tmp * sizeof(PetscInt) + (3 + (a->nz)) * sizeof(PetscScalar)));

        /* assign the pointer */
        hipsparsestruct->mat = matstruct;
      } catch (char *ex) {
        SETERRQ(PETSC_COMM_SELF, PETSC_ERR_LIB, "HIPSPARSE error: %s", ex);
      }
      PetscCall(PetscDeviceContextSynchronize(dctx));
      PetscCall(PetscLogEventEnd(MAT_HIPSPARSECopyToGPU, A, 0, 0, 0));
      hipsparsestruct->nonzerostate = A->nonzerostate;
    }
    if (both == PETSC_TRUE) A->offloadmask = PETSC_OFFLOAD_BOTH;
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

struct VecHIPPlusEquals {
  template <typename Tuple>
  __host__ __device__ void operator()(Tuple t)
  {
    thrust::get<1>(t) = thrust::get<1>(t) + thrust::get<0>(t);
  }
};

struct VecHIPEquals {
  template <typename Tuple>
  __host__ __device__ void operator()(Tuple t)
  {
    thrust::get<1>(t) = thrust::get<0>(t);
  }
};

struct VecHIPEqualsReverse {
  template <typename Tuple>
  __host__ __device__ void operator()(Tuple t)
  {
    thrust::get<0>(t) = thrust::get<1>(t);
  }
};

struct MatProductCtx_MatMatHipsparse {
  PetscBool              cisdense;
  PetscScalar           *Bt;
  Mat                    X;
  PetscBool              reusesym; /* Hipsparse does not have split symbolic and numeric phases for sparse matmat operations */
  PetscLogDouble         flops;
  CsrMatrix             *Bcsr;
  hipsparseSpMatDescr_t  matSpBDescr;
  PetscObjectId          Aid;
  PetscObjectState       Anonzerostate;
  PetscInt               Brows, Bcols, Crows, Ccols;
  hipsparseOperation_t   opA, opB;
  hipsparseSpMMAlg_t     spmmAlg;
  PetscBool              initialized;
  hipsparseDnMatDescr_t  matBDescr;
  hipsparseDnMatDescr_t  matCDescr;
  PetscInt               Blda, Clda; /* Record leading dimensions of B and C here to detect changes*/
  void                  *dBuffer4, *dBuffer5;
  size_t                 mmBufferSize;
  void                  *mmBuffer, *mmBuffer2; /* SpGEMM WorkEstimation buffer */
  hipsparseSpGEMMDescr_t spgemmDesc;
};

static PetscErrorCode MatProductCtxDestroy_MatMatHipsparse(PetscCtxRt data)
{
  MatProductCtx_MatMatHipsparse *mmdata = *(MatProductCtx_MatMatHipsparse **)data;

  PetscFunctionBegin;
  PetscCallHIP(hipFree(mmdata->Bt));
  delete mmdata->Bcsr;
  if (mmdata->matSpBDescr != nullptr) PetscCallHIPSPARSE(hipsparseDestroySpMat(mmdata->matSpBDescr));
  if (mmdata->matBDescr != nullptr) PetscCallHIPSPARSE(hipsparseDestroyDnMat(mmdata->matBDescr));
  if (mmdata->matCDescr != nullptr) PetscCallHIPSPARSE(hipsparseDestroyDnMat(mmdata->matCDescr));
  if (mmdata->spgemmDesc != nullptr) PetscCallHIPSPARSE(hipsparseSpGEMM_destroyDescr(mmdata->spgemmDesc));
  PetscCallHIP(hipFree(mmdata->dBuffer4));
  PetscCallHIP(hipFree(mmdata->dBuffer5));
  PetscCallHIP(hipFree(mmdata->mmBuffer));
  PetscCallHIP(hipFree(mmdata->mmBuffer2));
  PetscCall(MatDestroy(&mmdata->X));
  PetscCall(PetscFree(*(void **)data));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatProductNumeric_SeqAIJHIPSPARSE_SeqDENSEHIP(Mat C)
{
  Mat_Product                   *product = C->product;
  Mat                            A, B;
  PetscInt                       m, n, blda, clda, brows, bcols;
  PetscBool                      flg, biship, compressed;
  PetscObjectId                  aid;
  PetscObjectState               anonzerostate;
  Mat_SeqAIJ                    *a;
  Mat_SeqAIJHIPSPARSE           *cusp;
  hipsparseOperation_t           opA;
  const PetscScalar             *barray;
  PetscScalar                   *carray;
  MatProductCtx_MatMatHipsparse *mmdata;
  Mat_SeqAIJHIPSPARSEMultStruct *mat;
  CsrMatrix                     *csrmat;
  PetscDeviceContext             dctx;
  hipStream_t                    stream;
  hipsparseHandle_t              handle;

  PetscFunctionBegin;
  PetscCall(MatSeqAIJHIPSPARSE_CUPM_t::GetSparseHandles_(&dctx, &handle, &stream));
  {
    const SparsePointerModeGuard pointer_mode{handle, HIPSPARSE_POINTER_MODE_DEVICE};

    MatCheckProduct(C, 1);
    PetscCheck(C->product->data != nullptr, PetscObjectComm((PetscObject)C), PETSC_ERR_GPU, "Product data empty");
    mmdata = (MatProductCtx_MatMatHipsparse *)product->data;
    A      = product->A;
    B      = product->B;
    PetscCall(PetscObjectTypeCompare((PetscObject)A, MATSEQAIJHIPSPARSE, &flg));
    PetscCheck(flg == PETSC_TRUE, PetscObjectComm((PetscObject)A), PETSC_ERR_GPU, "Not for type %s", ((PetscObject)A)->type_name);
    /* currently CopyToGpu does not copy if the matrix is bound to CPU
       Instead of silently accepting the wrong answer, I prefer to raise the error */
    PetscCheck(A->boundtocpu == PETSC_FALSE, PetscObjectComm((PetscObject)A), PETSC_ERR_ARG_WRONG, "Cannot bind to CPU a HIPSPARSE matrix between MatProductSymbolic and MatProductNumeric phases");
    PetscCall(MatSeqAIJHIPSPARSECopyToGPU(A));
    a    = (Mat_SeqAIJ *)A->data;
    cusp = (Mat_SeqAIJHIPSPARSE *)A->spptr;
    switch (product->type) {
    case MATPRODUCT_AB:
    case MATPRODUCT_PtAP:
      mat = cusp->mat;
      opA = HIPSPARSE_OPERATION_NON_TRANSPOSE;
      m   = A->rmap->n;
      n   = B->cmap->n;
      break;
    case MATPRODUCT_AtB:
      if (A->form_explicit_transpose == PETSC_FALSE) {
        mat = cusp->mat;
        opA = HIPSPARSE_OPERATION_TRANSPOSE;
      } else {
        PetscCall(MatSeqAIJHIPSPARSEFormExplicitTranspose(A));
        mat = cusp->matTranspose;
        opA = HIPSPARSE_OPERATION_NON_TRANSPOSE;
      }
      m = A->cmap->n;
      n = B->cmap->n;
      break;
    case MATPRODUCT_ABt:
    case MATPRODUCT_RARt:
      mat = cusp->mat;
      opA = HIPSPARSE_OPERATION_NON_TRANSPOSE;
      m   = A->rmap->n;
      n   = B->rmap->n;
      break;
    default:
      SETERRQ(PetscObjectComm((PetscObject)C), PETSC_ERR_GPU, "Unsupported product type %s", MatProductTypes[product->type]);
    }
    PetscCheck(mat != nullptr, PetscObjectComm((PetscObject)C), PETSC_ERR_GPU, "Missing Mat_SeqAIJHIPSPARSEMultStruct");
    csrmat = (CsrMatrix *)mat->mat;
    /* when the rows of A are compressed on the device, csrmat holds only the nonempty rows of A, so the
       SpMM descriptor below must be built with the full row offsets instead of those of csrmat */
    compressed = (PetscBool)(mat->cprowIndices != NULL);
    /* if the user passed a CPU matrix, copy the data to the GPU */
    PetscCall(PetscObjectTypeCompare((PetscObject)B, MATSEQDENSEHIP, &biship));
    if (biship == PETSC_FALSE) PetscCall(MatConvert(B, MATSEQDENSEHIP, MAT_INPLACE_MATRIX, &B));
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
    hipsparseOperation_t opB = (product->type == MATPRODUCT_ABt || product->type == MATPRODUCT_RARt) ? HIPSPARSE_OPERATION_TRANSPOSE : HIPSPARSE_OPERATION_NON_TRANSPOSE;
    /* mat->matDescr is also used by the SpGEMM code, which relies on its compressed dimensions, so when A is
       compressed the SpMM needs a descriptor of its own */
    hipsparseSpMatDescr_t &matADescr = compressed == PETSC_TRUE ? mat->matDescr_SpMM[opA] : mat->matDescr;
    PetscCall(PetscObjectGetId((PetscObject)A, &aid));
    PetscCall(MatGetNonzeroState(A, &anonzerostate));

    if (mmdata->initialized == PETSC_FALSE || matADescr == NULL || mmdata->Aid != aid || mmdata->Anonzerostate != anonzerostate || mmdata->opA != opA || mmdata->opB != opB || mmdata->spmmAlg != cusp->spmmAlg || mmdata->Blda != blda || mmdata->Clda != clda ||
        mmdata->Brows != brows || mmdata->Bcols != bcols || mmdata->Crows != m || mmdata->Ccols != n) {
      mmdata->initialized = PETSC_FALSE;
      if (mmdata->matBDescr != NULL && (mmdata->Blda != blda || mmdata->Brows != brows || mmdata->Bcols != bcols)) {
        PetscCallHIPSPARSE(hipsparseDestroyDnMat(mmdata->matBDescr));
        mmdata->matBDescr = NULL;
      }
      if (mmdata->matBDescr == NULL) {
        PetscCallHIPSPARSE(hipsparseCreateDnMat(&mmdata->matBDescr, brows, bcols, blda, (void *)barray, hipsparse_scalartype, HIPSPARSE_ORDER_COL));
        mmdata->Blda  = blda;
        mmdata->Brows = brows;
        mmdata->Bcols = bcols;
      }
      if (mmdata->matCDescr != NULL && (mmdata->Clda != clda || mmdata->Crows != m || mmdata->Ccols != n)) {
        PetscCallHIPSPARSE(hipsparseDestroyDnMat(mmdata->matCDescr));
        mmdata->matCDescr = NULL;
      }
      if (mmdata->matCDescr == NULL) { /* matCDescr is for C or mmdata->X */
        PetscCallHIPSPARSE(hipsparseCreateDnMat(&mmdata->matCDescr, m, n, clda, (void *)carray, hipsparse_scalartype, HIPSPARSE_ORDER_COL));
        mmdata->Clda  = clda;
        mmdata->Crows = m;
        mmdata->Ccols = n;
      }
      if (matADescr == NULL) {
        if (compressed == PETSC_TRUE) {
          if (cusp->rowoffsets_gpu == nullptr) { /* the full row offsets may be absent when we did not construct the transpose with csr2csc */
#if THRUST_VERSION >= 300100
            PetscCallCXX(cusp->rowoffsets_gpu = new THRUSTINTARRAY(A->rmap->n + 1, thrust::default_init));
#else
            PetscCallCXX(cusp->rowoffsets_gpu = new THRUSTINTARRAY(A->rmap->n + 1));
#endif
            PetscCallHIP(hipMemcpyAsync(cusp->rowoffsets_gpu->data().get(), a->i, (A->rmap->n + 1) * sizeof(*a->i), hipMemcpyHostToDevice, stream));
            PetscCall(PetscDeviceContextSynchronize(dctx));
            PetscCall(PetscLogCpuToGpu((A->rmap->n + 1) * sizeof(PetscInt)));
          }
          PetscCallHIPSPARSE(hipsparseCreateCsr(&matADescr, A->rmap->n, csrmat->num_cols, csrmat->num_entries, cusp->rowoffsets_gpu->data().get(), csrmat->column_indices->data().get(), csrmat->values->data().get(), csrRowOffsetsType, csrColIndType, HIPSPARSE_INDEX_BASE_ZERO, hipsparse_scalartype));
        } else {
          PetscCallHIPSPARSE(hipsparseCreateCsr(&matADescr, csrmat->num_rows, csrmat->num_cols, csrmat->num_entries, csrmat->row_offsets->data().get(), csrmat->column_indices->data().get(), csrmat->values->data().get(), csrRowOffsetsType, csrColIndType, HIPSPARSE_INDEX_BASE_ZERO, hipsparse_scalartype));
        }
      }
    }
    PetscCallHIPSPARSE(hipsparseSpMatSetValues(matADescr, csrmat->values->data().get()));
    PetscCallHIPSPARSE(hipsparseDnMatSetValues(mmdata->matBDescr, (void *)barray));
    PetscCallHIPSPARSE(hipsparseDnMatSetValues(mmdata->matCDescr, (void *)carray));
    if (mmdata->initialized == PETSC_FALSE) {
      size_t mmBufferSize;

      PetscCallHIPSPARSE(hipsparseSpMM_bufferSize(handle, opA, opB, mat->alpha_one, matADescr, mmdata->matBDescr, mat->beta_zero, mmdata->matCDescr, hipsparse_scalartype, cusp->spmmAlg, &mmBufferSize));
      if (mmdata->mmBufferSize < mmBufferSize) {
        PetscCallHIP(hipFree(mmdata->mmBuffer));
        mmdata->mmBuffer     = NULL;
        mmdata->mmBufferSize = 0;
        PetscCallHIP(hipMalloc(&mmdata->mmBuffer, mmBufferSize));
        mmdata->mmBufferSize = mmBufferSize;
      }
      mmdata->Aid           = aid;
      mmdata->Anonzerostate = anonzerostate;
      mmdata->opA           = opA;
      mmdata->opB           = opB;
      mmdata->spmmAlg       = cusp->spmmAlg;
      mmdata->initialized   = PETSC_TRUE;
    }

    /* do hipsparseSpMM, which supports transpose on B */
    PetscCallHIPSPARSE(hipsparseSpMM(handle, opA, opB, mat->alpha_one, matADescr, mmdata->matBDescr, mat->beta_zero, mmdata->matCDescr, hipsparse_scalartype, cusp->spmmAlg, mmdata->mmBuffer));

    PetscCall(PetscLogGpuTimeEnd());
    PetscCall(PetscLogGpuFlops(n * 2.0 * csrmat->num_entries));
    PetscCall(MatDenseRestoreArrayReadAndMemType(B, &barray));
    if (product->type == MATPRODUCT_RARt) {
      PetscCall(MatDenseRestoreArrayWriteAndMemType(mmdata->X, &carray));
      PetscCall(MatMatMultNumeric_SeqDenseHIP_SeqDenseHIP_Internal(B, mmdata->X, C, PETSC_FALSE, PETSC_FALSE));
    } else if (product->type == MATPRODUCT_PtAP) {
      PetscCall(MatDenseRestoreArrayWriteAndMemType(mmdata->X, &carray));
      PetscCall(MatMatMultNumeric_SeqDenseHIP_SeqDenseHIP_Internal(B, mmdata->X, C, PETSC_TRUE, PETSC_FALSE));
    } else PetscCall(MatDenseRestoreArrayWriteAndMemType(C, &carray));
    if (mmdata->cisdense == PETSC_TRUE) PetscCall(MatConvert(C, MATSEQDENSE, MAT_INPLACE_MATRIX, &C));
    if (biship == PETSC_FALSE) PetscCall(MatConvert(B, MATSEQDENSE, MAT_INPLACE_MATRIX, &B));
    PetscCall(PetscDeviceContextSynchronizeIfWithBarrier_Internal(dctx));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatProductSymbolic_SeqAIJHIPSPARSE_SeqDENSEHIP(Mat C)
{
  Mat_Product                   *product = C->product;
  Mat                            A, B;
  PetscInt                       m, n;
  PetscBool                      cisdense, flg;
  MatProductCtx_MatMatHipsparse *mmdata;
  Mat_SeqAIJHIPSPARSE           *cusp;

  PetscFunctionBegin;
  MatCheckProduct(C, 1);
  PetscCheck(C->product->data == nullptr, PetscObjectComm((PetscObject)C), PETSC_ERR_GPU, "Product data not empty");
  A = product->A;
  B = product->B;
  PetscCall(PetscObjectTypeCompare((PetscObject)A, MATSEQAIJHIPSPARSE, &flg));
  PetscCheck(flg == PETSC_TRUE, PetscObjectComm((PetscObject)C), PETSC_ERR_GPU, "Not for type %s", ((PetscObject)A)->type_name);
  cusp = (Mat_SeqAIJHIPSPARSE *)A->spptr;
  PetscCheck(cusp->format == MAT_HIPSPARSE_CSR, PetscObjectComm((PetscObject)C), PETSC_ERR_GPU, "Only for MAT_HIPSPARSE_CSR format");
  switch (product->type) {
  case MATPRODUCT_AB:
    m = A->rmap->n;
    n = B->cmap->n;
    break;
  case MATPRODUCT_AtB:
    m = A->cmap->n;
    n = B->cmap->n;
    break;
  case MATPRODUCT_ABt:
    m = A->rmap->n;
    n = B->rmap->n;
    break;
  case MATPRODUCT_PtAP:
    m = B->cmap->n;
    n = B->cmap->n;
    break;
  case MATPRODUCT_RARt:
    m = B->rmap->n;
    n = B->rmap->n;
    break;
  default:
    SETERRQ(PetscObjectComm((PetscObject)C), PETSC_ERR_GPU, "Unsupported product type %s", MatProductTypes[product->type]);
  }
  PetscCall(MatSetSizes(C, m, n, m, n));
  /* if C is of type MATSEQDENSE (CPU), perform the operation on the GPU and then copy on the CPU */
  PetscCall(PetscObjectTypeCompare((PetscObject)C, MATSEQDENSE, &cisdense));
  PetscCall(MatSetType(C, MATSEQDENSEHIP));
  /* keep the VecType of B, e.g. VECKOKKOS from MatCreateDenseFromVecType(), but only if B is a MATSEQDENSEHIP like C, since the VecType of a MATSEQDENSE B, e.g. VECSTANDARD, is not valid for C */
  PetscCall(PetscObjectTypeCompare((PetscObject)B, MATSEQDENSEHIP, &flg));
  if (flg == PETSC_TRUE) PetscCall(MatSetVecType(C, B->defaultvectype));

  /* product data */
  PetscCall(PetscNew(&mmdata));
  mmdata->cisdense = cisdense;
  /* for these products we need intermediate storage */
  if (product->type == MATPRODUCT_RARt || product->type == MATPRODUCT_PtAP) {
    PetscCall(MatCreate(PetscObjectComm((PetscObject)C), &mmdata->X));
    PetscCall(MatSetType(mmdata->X, MATSEQDENSEHIP));
    /* do not preallocate, since the first call to MatDenseHIPGetArray will preallocate on the GPU for us */
    if (product->type == MATPRODUCT_RARt) PetscCall(MatSetSizes(mmdata->X, A->rmap->n, B->rmap->n, A->rmap->n, B->rmap->n));
    else PetscCall(MatSetSizes(mmdata->X, A->rmap->n, B->cmap->n, A->rmap->n, B->cmap->n));
  }
  C->product->data       = mmdata;
  C->product->destroy    = MatProductCtxDestroy_MatMatHipsparse;
  C->ops->productnumeric = MatProductNumeric_SeqAIJHIPSPARSE_SeqDENSEHIP;
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatProductNumeric_SeqAIJHIPSPARSE_SeqAIJHIPSPARSE(Mat C)
{
  Mat_Product                   *product = C->product;
  Mat                            A, B;
  Mat_SeqAIJHIPSPARSE           *Acusp, *Bcusp, *Ccusp;
  Mat_SeqAIJ                    *c = (Mat_SeqAIJ *)C->data;
  Mat_SeqAIJHIPSPARSEMultStruct *Amat, *Bmat, *Cmat;
  CsrMatrix                     *Acsr, *Bcsr, *Ccsr;
  PetscBool                      flg;
  MatProductType                 ptype;
  MatProductCtx_MatMatHipsparse *mmdata;
  hipsparseSpMatDescr_t          BmatSpDescr;
  hipsparseOperation_t           opA = HIPSPARSE_OPERATION_NON_TRANSPOSE, opB = HIPSPARSE_OPERATION_NON_TRANSPOSE; /* hipSPARSE spgemm doesn't support transpose yet */
  PetscDeviceContext             dctx;
  hipsparseHandle_t              handle;

  PetscFunctionBegin;
  PetscCall(MatSeqAIJHIPSPARSE_CUPM_t::GetSparseHandles_(&dctx, &handle));
  {
    const SparsePointerModeGuard pointer_mode{handle, HIPSPARSE_POINTER_MODE_DEVICE};

    MatCheckProduct(C, 1);
    PetscCheck(C->product->data != nullptr, PetscObjectComm((PetscObject)C), PETSC_ERR_GPU, "Product data empty");
    PetscCall(PetscObjectTypeCompare((PetscObject)C, MATSEQAIJHIPSPARSE, &flg));
    PetscCheck(flg == PETSC_TRUE, PetscObjectComm((PetscObject)C), PETSC_ERR_GPU, "Not for C of type %s", ((PetscObject)C)->type_name);
    mmdata = (MatProductCtx_MatMatHipsparse *)C->product->data;
    A      = product->A;
    B      = product->B;
    if (mmdata->reusesym == PETSC_TRUE) { /* this happens when api_user is true, meaning that the matrix values have been already computed in the MatProductSymbolic phase */
      mmdata->reusesym = PETSC_FALSE;
      Ccusp            = (Mat_SeqAIJHIPSPARSE *)C->spptr;
      PetscCheck(Ccusp->format == MAT_HIPSPARSE_CSR, PetscObjectComm((PetscObject)C), PETSC_ERR_GPU, "Only for MAT_HIPSPARSE_CSR format");
      Cmat = Ccusp->mat;
      PetscCheck(Cmat != nullptr, PetscObjectComm((PetscObject)C), PETSC_ERR_GPU, "Missing C mult struct for product type %s", MatProductTypes[C->product->type]);
      Ccsr = (CsrMatrix *)Cmat->mat;
      PetscCheck(Ccsr != nullptr, PetscObjectComm((PetscObject)C), PETSC_ERR_GPU, "Missing C CSR struct");
      goto finalize;
    }
    if (!c->nz) goto finalize;
    PetscCall(PetscObjectTypeCompare((PetscObject)A, MATSEQAIJHIPSPARSE, &flg));
    PetscCheck(flg == PETSC_TRUE, PetscObjectComm((PetscObject)C), PETSC_ERR_GPU, "Not for type %s", ((PetscObject)A)->type_name);
    PetscCall(PetscObjectTypeCompare((PetscObject)B, MATSEQAIJHIPSPARSE, &flg));
    PetscCheck(flg == PETSC_TRUE, PetscObjectComm((PetscObject)C), PETSC_ERR_GPU, "Not for B of type %s", ((PetscObject)B)->type_name);
    PetscCheck(A->boundtocpu == PETSC_FALSE, PetscObjectComm((PetscObject)C), PETSC_ERR_ARG_WRONG, "Cannot bind to CPU a HIPSPARSE matrix between MatProductSymbolic and MatProductNumeric phases");
    PetscCheck(B->boundtocpu == PETSC_FALSE, PetscObjectComm((PetscObject)C), PETSC_ERR_ARG_WRONG, "Cannot bind to CPU a HIPSPARSE matrix between MatProductSymbolic and MatProductNumeric phases");
    Acusp = (Mat_SeqAIJHIPSPARSE *)A->spptr;
    Bcusp = (Mat_SeqAIJHIPSPARSE *)B->spptr;
    Ccusp = (Mat_SeqAIJHIPSPARSE *)C->spptr;
    PetscCheck(Acusp->format == MAT_HIPSPARSE_CSR, PetscObjectComm((PetscObject)C), PETSC_ERR_GPU, "Only for MAT_HIPSPARSE_CSR format");
    PetscCheck(Bcusp->format == MAT_HIPSPARSE_CSR, PetscObjectComm((PetscObject)C), PETSC_ERR_GPU, "Only for MAT_HIPSPARSE_CSR format");
    PetscCheck(Ccusp->format == MAT_HIPSPARSE_CSR, PetscObjectComm((PetscObject)C), PETSC_ERR_GPU, "Only for MAT_HIPSPARSE_CSR format");
    PetscCall(MatSeqAIJHIPSPARSECopyToGPU(A));
    PetscCall(MatSeqAIJHIPSPARSECopyToGPU(B));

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
      PetscCall(MatSeqAIJHIPSPARSEFormExplicitTranspose(A));
      Amat = Acusp->matTranspose;
      Bmat = Bcusp->mat;
      break;
    case MATPRODUCT_ABt:
      Amat = Acusp->mat;
      PetscCall(MatSeqAIJHIPSPARSEFormExplicitTranspose(B));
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
    if (c->nz) PetscCallHIPSPARSE(hipsparseSpGEMMreuse_compute(handle, opA, opB, Cmat->alpha_one, Amat->matDescr, BmatSpDescr, Cmat->beta_zero, Cmat->matDescr, hipsparse_scalartype, HIPSPARSE_SPGEMM_DEFAULT, mmdata->spgemmDesc));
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

static PetscErrorCode MatProductSymbolic_SeqAIJHIPSPARSE_SeqAIJHIPSPARSE(Mat C)
{
  Mat_Product                   *product = C->product;
  Mat                            A, B;
  Mat_SeqAIJHIPSPARSE           *Acusp, *Bcusp, *Ccusp;
  Mat_SeqAIJ                    *a, *b, *c;
  Mat_SeqAIJHIPSPARSEMultStruct *Amat, *Bmat, *Cmat;
  CsrMatrix                     *Acsr, *Bcsr, *Ccsr;
  PetscInt                       i, j, m, n, k;
  PetscBool                      flg;
  MatProductType                 ptype;
  MatProductCtx_MatMatHipsparse *mmdata;
  PetscLogDouble                 flops;
  PetscBool                      biscompressed, ciscompressed;
  int64_t                        C_num_rows1, C_num_cols1, C_nnz1;
  hipsparseSpMatDescr_t          BmatSpDescr;
  hipsparseOperation_t           opA = HIPSPARSE_OPERATION_NON_TRANSPOSE, opB = HIPSPARSE_OPERATION_NON_TRANSPOSE; /* HIPSPARSE spgemm doesn't support transpose yet */
  PetscDeviceContext             dctx;
  hipStream_t                    stream;
  hipsparseHandle_t              handle;

  PetscFunctionBegin;
  PetscCall(MatSeqAIJHIPSPARSE_CUPM_t::GetSparseHandles_(&dctx, &handle, &stream));
  {
    const SparsePointerModeGuard pointer_mode{handle, HIPSPARSE_POINTER_MODE_DEVICE};

    MatCheckProduct(C, 1);
    PetscCheck(C->product->data == nullptr, PetscObjectComm((PetscObject)C), PETSC_ERR_GPU, "Product data not empty");
    A = product->A;
    B = product->B;
    PetscCall(PetscObjectTypeCompare((PetscObject)A, MATSEQAIJHIPSPARSE, &flg));
    PetscCheck(flg == PETSC_TRUE, PetscObjectComm((PetscObject)C), PETSC_ERR_GPU, "Not for type %s", ((PetscObject)A)->type_name);
    PetscCall(PetscObjectTypeCompare((PetscObject)B, MATSEQAIJHIPSPARSE, &flg));
    PetscCheck(flg == PETSC_TRUE, PetscObjectComm((PetscObject)C), PETSC_ERR_GPU, "Not for B of type %s", ((PetscObject)B)->type_name);
    a = (Mat_SeqAIJ *)A->data;
    b = (Mat_SeqAIJ *)B->data;
    /* product data */
    PetscCall(PetscNew(&mmdata));
    C->product->data    = mmdata;
    C->product->destroy = MatProductCtxDestroy_MatMatHipsparse;

    PetscCall(MatSeqAIJHIPSPARSECopyToGPU(A));
    PetscCall(MatSeqAIJHIPSPARSECopyToGPU(B));
    Acusp = (Mat_SeqAIJHIPSPARSE *)A->spptr; /* Access spptr after MatSeqAIJHIPSPARSECopyToGPU, not before */
    Bcusp = (Mat_SeqAIJHIPSPARSE *)B->spptr;
    PetscCheck(Acusp->format == MAT_HIPSPARSE_CSR, PetscObjectComm((PetscObject)C), PETSC_ERR_GPU, "Only for MAT_HIPSPARSE_CSR format");
    PetscCheck(Bcusp->format == MAT_HIPSPARSE_CSR, PetscObjectComm((PetscObject)C), PETSC_ERR_GPU, "Only for MAT_HIPSPARSE_CSR format");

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
      PetscCall(MatSeqAIJHIPSPARSEFormExplicitTranspose(A));
      Amat = Acusp->matTranspose;
      Bmat = Bcusp->mat;
      if (b->compressedrow.use == PETSC_TRUE) biscompressed = PETSC_TRUE;
      break;
    case MATPRODUCT_ABt:
      m = A->rmap->n;
      n = B->rmap->n;
      k = A->cmap->n;
      PetscCall(MatSeqAIJHIPSPARSEFormExplicitTranspose(B));
      Amat = Acusp->mat;
      Bmat = Bcusp->matTranspose;
      if (a->compressedrow.use == PETSC_TRUE) ciscompressed = PETSC_TRUE;
      break;
    default:
      SETERRQ(PetscObjectComm((PetscObject)C), PETSC_ERR_GPU, "Unsupported product type %s", MatProductTypes[product->type]);
    }

    /* create hipsparse matrix */
    PetscCall(MatSetSizes(C, m, n, m, n));
    PetscCall(MatSetType(C, MATSEQAIJHIPSPARSE));
    c     = (Mat_SeqAIJ *)C->data;
    Ccusp = (Mat_SeqAIJHIPSPARSE *)C->spptr;
    Cmat  = new Mat_SeqAIJHIPSPARSEMultStruct;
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
      PetscCallHIP(hipMemcpyAsync(Cmat->cprowIndices->data().get(), c->compressedrow.rindex, (c->compressedrow.nrows) * sizeof(*c->compressedrow.rindex), hipMemcpyHostToDevice, stream));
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
    PetscCallHIPSPARSE(hipsparseCreateMatDescr(&Cmat->descr));
    PetscCallHIPSPARSE(hipsparseSetMatIndexBase(Cmat->descr, HIPSPARSE_INDEX_BASE_ZERO));
    PetscCallHIPSPARSE(hipsparseSetMatType(Cmat->descr, HIPSPARSE_MATRIX_TYPE_GENERAL));
    PetscCallHIP(hipMalloc((void **)&Cmat->alpha_one, sizeof(PetscScalar)));
    PetscCallHIP(hipMalloc((void **)&Cmat->beta_zero, sizeof(PetscScalar)));
    PetscCallHIP(hipMalloc((void **)&Cmat->beta_one, sizeof(PetscScalar)));
    PetscCallHIP(hipMemcpyAsync(Cmat->alpha_one, &PETSC_HIPSPARSE_ONE, sizeof(PetscScalar), hipMemcpyHostToDevice, stream));
    PetscCallHIP(hipMemcpyAsync(Cmat->beta_zero, &PETSC_HIPSPARSE_ZERO, sizeof(PetscScalar), hipMemcpyHostToDevice, stream));
    PetscCallHIP(hipMemcpyAsync(Cmat->beta_one, &PETSC_HIPSPARSE_ONE, sizeof(PetscScalar), hipMemcpyHostToDevice, stream));
    if (!Ccsr->num_rows || !Ccsr->num_cols || !a->nz || !b->nz) { /* hipsparse raise errors in different calls when matrices have zero rows/columns! */
      PetscCallThrust(thrust::fill(thrust::device.on(stream), Ccsr->row_offsets->begin(), Ccsr->row_offsets->end(), 0));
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
        PetscCallHIP(hipMemcpyAsync(Bcusp->rowoffsets_gpu->data().get(), b->i, (B->rmap->n + 1) * sizeof(*b->i), hipMemcpyHostToDevice, stream));
        PetscCall(PetscLogCpuToGpu((B->rmap->n + 1) * sizeof(PetscInt)));
      }
      Bcsr->row_offsets = Bcusp->rowoffsets_gpu;
      mmdata->Bcsr      = Bcsr;
      if (Bcsr->num_rows && Bcsr->num_cols) {
        PetscCallHIPSPARSE(hipsparseCreateCsr(&mmdata->matSpBDescr, Bcsr->num_rows, Bcsr->num_cols, Bcsr->num_entries, Bcsr->row_offsets->data().get(), Bcsr->column_indices->data().get(), Bcsr->values->data().get(), csrRowOffsetsType, csrColIndType, HIPSPARSE_INDEX_BASE_ZERO, hipsparse_scalartype));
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
    } else flops = 0.; /* TODO */

    mmdata->flops = flops;
    PetscCall(PetscLogGpuTimeBegin());

    // cuSparse first had cusparseSpGEMM_compute(), then had cusparseSpGEMMreuse_compute(). But NVIDIA deprecated cusparseSpGEMMreuse_compute()
    // later and went back to cusparseSpGEMM_compute(). AMD followed suit. However, hipsparseSpGEMM_compute() is correct on rocm-5.4.3 but buggy
    // in rocm-6.2 and 7.2. Second call to hipsparseSpGEMM_compute() gives stale result with updated input matrices.
    // See https://github.com/ROCm/rocm-libraries/issues/8878. So we will use the _reuse version until AMD fixes the bug.
    {
      PetscCallHIPSPARSE(hipsparseCreateCsr(&Cmat->matDescr, Ccsr->num_rows, Ccsr->num_cols, 0, Ccsr->row_offsets->data().get(), NULL, NULL, csrRowOffsetsType, csrColIndType, HIPSPARSE_INDEX_BASE_ZERO, hipsparse_scalartype));
      PetscCallHIPSPARSE(hipsparseSpGEMM_createDescr(&mmdata->spgemmDesc));

      /* hipsparseSpGEMMreuse has more reasonable APIs than hipsparseSpGEMM, so we prefer to use it.
       We follow the sample code at https://github.com/ROCmSoftwarePlatform/hipSPARSE/blob/develop/clients/include/testing_spgemmreuse_csr.hpp
    */
      void *dBuffer1 = NULL;
      void *dBuffer2 = NULL;
      void *dBuffer3 = NULL;
      /* dBuffer4, dBuffer5 are needed by hipsparseSpGEMMreuse_compute, and therefore are stored in mmdata */
      size_t bufferSize1 = 0;
      size_t bufferSize2 = 0;
      size_t bufferSize3 = 0;
      size_t bufferSize4 = 0;
      size_t bufferSize5 = 0;

      /* ask bufferSize1 bytes for external memory */
      PetscCallHIPSPARSE(hipsparseSpGEMMreuse_workEstimation(handle, opA, opB, Amat->matDescr, BmatSpDescr, Cmat->matDescr, HIPSPARSE_SPGEMM_DEFAULT, mmdata->spgemmDesc, &bufferSize1, NULL));
      PetscCallHIP(hipMalloc((void **)&dBuffer1, bufferSize1));
      /* inspect the matrices A and B to understand the memory requirement for the next step */
      PetscCallHIPSPARSE(hipsparseSpGEMMreuse_workEstimation(handle, opA, opB, Amat->matDescr, BmatSpDescr, Cmat->matDescr, HIPSPARSE_SPGEMM_DEFAULT, mmdata->spgemmDesc, &bufferSize1, dBuffer1));

      PetscCallHIPSPARSE(hipsparseSpGEMMreuse_nnz(handle, opA, opB, Amat->matDescr, BmatSpDescr, Cmat->matDescr, HIPSPARSE_SPGEMM_DEFAULT, mmdata->spgemmDesc, &bufferSize2, NULL, &bufferSize3, NULL, &bufferSize4, NULL));
      PetscCallHIP(hipMalloc((void **)&dBuffer2, bufferSize2));
      PetscCallHIP(hipMalloc((void **)&dBuffer3, bufferSize3));
      PetscCallHIP(hipMalloc((void **)&mmdata->dBuffer4, bufferSize4));
      PetscCallHIPSPARSE(hipsparseSpGEMMreuse_nnz(handle, opA, opB, Amat->matDescr, BmatSpDescr, Cmat->matDescr, HIPSPARSE_SPGEMM_DEFAULT, mmdata->spgemmDesc, &bufferSize2, dBuffer2, &bufferSize3, dBuffer3, &bufferSize4, mmdata->dBuffer4));
      PetscCallHIP(hipFree(dBuffer1));
      PetscCallHIP(hipFree(dBuffer2));

      /* get matrix C non-zero entries C_nnz1 */
      PetscCallHIPSPARSE(hipsparseSpMatGetSize(Cmat->matDescr, &C_num_rows1, &C_num_cols1, &C_nnz1));
      PetscCall(PetscIntCast(C_nnz1, &c->nz));
      /* allocate matrix C */
#if THRUST_VERSION >= 300100
      Ccsr->column_indices = new THRUSTINTARRAY(c->nz, thrust::default_init);
#else
      Ccsr->column_indices = new THRUSTINTARRAY(c->nz);
#endif
      PetscCallHIP(hipPeekAtLastError()); /* catch out of memory errors */
#if THRUST_VERSION >= 300100
      Ccsr->values = new THRUSTARRAY(c->nz, thrust::default_init);
#else
      Ccsr->values = new THRUSTARRAY(c->nz);
#endif
      PetscCallHIP(hipPeekAtLastError()); /* catch out of memory errors */
      /* update matC with the new pointers */
      if (c->nz) { /* 5.5.1 has a bug with nz = 0, exposed by mat_tests_ex123_2_hypre */
        PetscCallHIPSPARSE(hipsparseCsrSetPointers(Cmat->matDescr, Ccsr->row_offsets->data().get(), Ccsr->column_indices->data().get(), Ccsr->values->data().get()));

        PetscCallHIPSPARSE(hipsparseSpGEMMreuse_copy(handle, opA, opB, Amat->matDescr, BmatSpDescr, Cmat->matDescr, HIPSPARSE_SPGEMM_DEFAULT, mmdata->spgemmDesc, &bufferSize5, NULL));
        PetscCallHIP(hipMalloc((void **)&mmdata->dBuffer5, bufferSize5));
        PetscCallHIPSPARSE(hipsparseSpGEMMreuse_copy(handle, opA, opB, Amat->matDescr, BmatSpDescr, Cmat->matDescr, HIPSPARSE_SPGEMM_DEFAULT, mmdata->spgemmDesc, &bufferSize5, mmdata->dBuffer5));
        PetscCallHIPSPARSE(hipsparseSpGEMMreuse_compute(handle, opA, opB, Cmat->alpha_one, Amat->matDescr, BmatSpDescr, Cmat->beta_zero, Cmat->matDescr, hipsparse_scalartype, HIPSPARSE_SPGEMM_DEFAULT, mmdata->spgemmDesc));
      }
      PetscCallHIP(hipFree(dBuffer3));
      PetscCall(PetscInfo(C, "Buffer sizes for type %s, result %" PetscInt_FMT " x %" PetscInt_FMT " (k %" PetscInt_FMT ", nzA %" PetscInt_FMT ", nzB %" PetscInt_FMT ", nzC %" PetscInt_FMT ") are: %ldKB %ldKB\n", MatProductTypes[ptype], m, n, k, a->nz, b->nz, c->nz, bufferSize4 / 1024, bufferSize5 / 1024));
    }

    PetscCall(PetscLogGpuFlops(mmdata->flops));
    PetscCall(PetscLogGpuTimeEnd());
  finalizesym:
    c->free_a = PETSC_TRUE;
    PetscCall(PetscShmgetAllocateArray(c->nz, sizeof(PetscInt), (void **)&c->j));
    PetscCall(PetscShmgetAllocateArray(m + 1, sizeof(PetscInt), (void **)&c->i));
    c->free_ij = PETSC_TRUE;

    PetscInt *d_i = c->i;
    if (ciscompressed == PETSC_TRUE) d_i = c->compressedrow.i;
    PetscCallHIP(hipMemcpyAsync(d_i, Ccsr->row_offsets->data().get(), Ccsr->row_offsets->size() * sizeof(PetscInt), hipMemcpyDeviceToHost, stream));
    PetscCallHIP(hipMemcpyAsync(c->j, Ccsr->column_indices->data().get(), Ccsr->column_indices->size() * sizeof(PetscInt), hipMemcpyDeviceToHost, stream));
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
    C->ops->productnumeric = MatProductNumeric_SeqAIJHIPSPARSE_SeqAIJHIPSPARSE;
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* handles sparse or dense B */
static PetscErrorCode MatProductSetFromOptions_SeqAIJHIPSPARSE(Mat mat)
{
  Mat_Product *product = mat->product;
  PetscBool    isdense = PETSC_FALSE, Biscusp = PETSC_FALSE, Ciscusp = PETSC_TRUE;

  PetscFunctionBegin;
  MatCheckProduct(mat, 1);
  PetscCall(PetscObjectBaseTypeCompare((PetscObject)product->B, MATSEQDENSE, &isdense));
  if (product->A->boundtocpu == PETSC_FALSE && product->B->boundtocpu == PETSC_FALSE) PetscCall(PetscObjectTypeCompare((PetscObject)product->B, MATSEQAIJHIPSPARSE, &Biscusp));
  if (product->type == MATPRODUCT_ABC) {
    Ciscusp = PETSC_FALSE;
    if (product->C->boundtocpu == PETSC_FALSE) PetscCall(PetscObjectTypeCompare((PetscObject)product->C, MATSEQAIJHIPSPARSE, &Ciscusp));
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
      if (product->A->boundtocpu == PETSC_TRUE) PetscCall(MatProductSetFromOptions_SeqAIJ_SeqDense(mat));
      else mat->ops->productsymbolic = MatProductSymbolic_SeqAIJHIPSPARSE_SeqDENSEHIP;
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
      mat->ops->productsymbolic = MatProductSymbolic_SeqAIJHIPSPARSE_SeqAIJHIPSPARSE;
      break;
    case MATPRODUCT_PtAP:
    case MATPRODUCT_RARt:
    case MATPRODUCT_ABC:
      mat->ops->productsymbolic = MatProductSymbolic_ABC_Basic;
      break;
    default:
      break;
    }
  } else PetscCall(MatProductSetFromOptions_SeqAIJ(mat)); /* fallback for AIJ */
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatMult_SeqAIJHIPSPARSE(Mat A, Vec xx, Vec yy)
{
  PetscFunctionBegin;
  PetscCall(MatMultAddKernel_SeqAIJHIPSPARSE(A, xx, NULL, yy, PETSC_FALSE, PETSC_FALSE));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatMultAdd_SeqAIJHIPSPARSE(Mat A, Vec xx, Vec yy, Vec zz)
{
  PetscFunctionBegin;
  PetscCall(MatMultAddKernel_SeqAIJHIPSPARSE(A, xx, yy, zz, PETSC_FALSE, PETSC_FALSE));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatMultHermitianTranspose_SeqAIJHIPSPARSE(Mat A, Vec xx, Vec yy)
{
  PetscFunctionBegin;
  PetscCall(MatMultAddKernel_SeqAIJHIPSPARSE(A, xx, NULL, yy, PETSC_TRUE, PETSC_TRUE));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatMultHermitianTransposeAdd_SeqAIJHIPSPARSE(Mat A, Vec xx, Vec yy, Vec zz)
{
  PetscFunctionBegin;
  PetscCall(MatMultAddKernel_SeqAIJHIPSPARSE(A, xx, yy, zz, PETSC_TRUE, PETSC_TRUE));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatMultTranspose_SeqAIJHIPSPARSE(Mat A, Vec xx, Vec yy)
{
  PetscFunctionBegin;
  PetscCall(MatMultAddKernel_SeqAIJHIPSPARSE(A, xx, NULL, yy, PETSC_TRUE, PETSC_FALSE));
  PetscFunctionReturn(PETSC_SUCCESS);
}

__global__ static void ScatterAdd(PetscInt n, PetscInt *idx, const PetscScalar *x, PetscScalar *y)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[idx[i]] += x[i];
}

/* z = op(A) x + y. If trans & !herm, op = ^T; if trans & herm, op = ^H; if !trans, op = no-op */
static PetscErrorCode MatMultAddKernel_SeqAIJHIPSPARSE(Mat A, Vec xx, Vec yy, Vec zz, PetscBool trans, PetscBool herm)
{
  Mat_SeqAIJ                    *a               = (Mat_SeqAIJ *)A->data;
  Mat_SeqAIJHIPSPARSE           *hipsparsestruct = (Mat_SeqAIJHIPSPARSE *)A->spptr;
  Mat_SeqAIJHIPSPARSEMultStruct *matstruct;
  PetscScalar                   *xarray, *zarray, *dptr, *beta, *xptr;
  hipsparseOperation_t           opA = HIPSPARSE_OPERATION_NON_TRANSPOSE;
  PetscBool                      compressed;
  PetscInt                       nx, ny;
  PetscDeviceContext             dctx;
  hipStream_t                    stream;
  hipsparseHandle_t              handle;

  PetscFunctionBegin;
  PetscCall(MatSeqAIJHIPSPARSE_CUPM_t::GetSparseHandles_(&dctx, &handle, &stream));
  {
    const SparsePointerModeGuard pointer_mode{handle, HIPSPARSE_POINTER_MODE_DEVICE};

    PetscCheck(herm == PETSC_FALSE || trans == PETSC_TRUE, PetscObjectComm((PetscObject)A), PETSC_ERR_GPU, "Hermitian and not transpose not supported");
    if (!a->nz) {
      if (yy != nullptr) PetscCall(VecSeq_HIP::Copy(yy, zz));
      else PetscCall(VecSeq_HIP::Set(zz, 0));
      PetscFunctionReturn(PETSC_SUCCESS);
    }
    /* The line below is necessary due to the operations that modify the matrix on the CPU (axpy, scale, etc) */
    PetscCall(MatSeqAIJHIPSPARSECopyToGPU(A));
    if (trans == PETSC_FALSE) {
      matstruct = (Mat_SeqAIJHIPSPARSEMultStruct *)hipsparsestruct->mat;
      PetscCheck(matstruct != nullptr, PetscObjectComm((PetscObject)A), PETSC_ERR_GPU, "SeqAIJHIPSPARSE does not have a 'mat' (need to fix)");
    } else {
      if (herm == PETSC_TRUE || A->form_explicit_transpose == PETSC_FALSE) {
        opA       = herm == PETSC_TRUE ? HIPSPARSE_OPERATION_CONJUGATE_TRANSPOSE : HIPSPARSE_OPERATION_TRANSPOSE;
        matstruct = (Mat_SeqAIJHIPSPARSEMultStruct *)hipsparsestruct->mat;
      } else {
        if (A->transupdated == PETSC_FALSE) PetscCall(MatSeqAIJHIPSPARSEFormExplicitTranspose(A));
        matstruct = (Mat_SeqAIJHIPSPARSEMultStruct *)hipsparsestruct->matTranspose;
      }
    }
    /* Does the matrix use compressed rows (i.e., drop zero rows)? */
    compressed = matstruct->cprowIndices != nullptr ? PETSC_TRUE : PETSC_FALSE;
    try {
      PetscCall(VecHIPGetArrayRead(xx, (const PetscScalar **)&xarray));
      if (yy == zz) PetscCall(VecHIPGetArray(zz, &zarray)); /* read & write zz, so need to get up-to-date zarray on GPU */
      else PetscCall(VecHIPGetArrayWrite(zz, &zarray));     /* write zz, so no need to init zarray on GPU */

      PetscCall(PetscLogGpuTimeBegin());
      if (opA == HIPSPARSE_OPERATION_NON_TRANSPOSE) {
        /* z = A x + beta y.
           If A is compressed (with less rows), then Ax is shorter than the full z, so we need a work vector to store Ax.
           When A is non-compressed, and z = y, we can set beta=1 to compute y = Ax + y in one call.
        */
        xptr = xarray;
        dptr = compressed == PETSC_TRUE ? hipsparsestruct->workVector->data().get() : zarray;
        beta = (yy == zz && compressed == PETSC_FALSE) ? matstruct->beta_one : matstruct->beta_zero;
        /* Get length of x, y for y=Ax. ny might be shorter than the work vector's allocated length, since the work vector is
            allocated to accommodate different uses. So we get the length info directly from mat.
         */
        if (hipsparsestruct->format == MAT_HIPSPARSE_CSR) {
          CsrMatrix *mat = (CsrMatrix *)matstruct->mat;
          nx             = mat->num_cols;
          ny             = mat->num_rows;
        }
      } else {
        /* z = A^T x + beta y
           If A is compressed, then we need a work vector as the shorter version of x to compute A^T x.
           Note A^Tx is of full length, so we set beta to 1.0 if y exists.
         */
        xptr = compressed == PETSC_TRUE ? hipsparsestruct->workVector->data().get() : xarray;
        dptr = zarray;
        beta = yy != nullptr ? matstruct->beta_one : matstruct->beta_zero;
        if (compressed == PETSC_TRUE) { /* Scatter x to work vector */
          thrust::device_ptr<PetscScalar> xarr = thrust::device_pointer_cast(xarray);

          PetscCallThrust(thrust::for_each(thrust::device.on(stream), thrust::make_zip_iterator(thrust::make_tuple(hipsparsestruct->workVector->begin(), thrust::make_permutation_iterator(xarr, matstruct->cprowIndices->begin()))),
                                           thrust::make_zip_iterator(thrust::make_tuple(hipsparsestruct->workVector->begin(), thrust::make_permutation_iterator(xarr, matstruct->cprowIndices->begin()))) + matstruct->cprowIndices->size(), VecHIPEqualsReverse()));
        }
        if (hipsparsestruct->format == MAT_HIPSPARSE_CSR) {
          CsrMatrix *mat = (CsrMatrix *)matstruct->mat;
          nx             = mat->num_rows;
          ny             = mat->num_cols;
        }
      }
      /* csr_spmv does y = alpha op(A) x + beta y */
      if (hipsparsestruct->format == MAT_HIPSPARSE_CSR) {
        hipsparseSpMVAlg_t spmvAlg = hipsparsestruct->spmvAlg;

#if PETSC_PKG_HIP_VERSION_GE(6, 4, 0) && PETSC_PKG_HIP_VERSION_LT(7, 3, 0) // ALG_DEFAULT in some versions don't support transpose. See https://github.com/ROCm/rocm-libraries/issues/4803
        // We found rocm-7.2.4 also had this problem. We assume rocm-7.3+ will contain a fix.
        if (opA != HIPSPARSE_OPERATION_NON_TRANSPOSE && spmvAlg == HIPSPARSE_SPMV_ALG_DEFAULT) spmvAlg = HIPSPARSE_SPMV_CSR_ALG1;
#endif
        PetscCheck(opA >= 0 && opA <= 2, PETSC_COMM_SELF, PETSC_ERR_SUP, "hipSPARSE API on hipsparseOperation_t has changed and PETSc has not been updated accordingly");

        if (matstruct->hipSpMV[opA].initialized == PETSC_FALSE) { /* built on demand */
          CsrMatrix *mat = (CsrMatrix *)matstruct->mat;
          PetscCallHIPSPARSE(hipsparseCreateCsr(&matstruct->hipSpMV[opA].matDescr, mat->num_rows, mat->num_cols, mat->num_entries, mat->row_offsets->data().get(), mat->column_indices->data().get(), mat->values->data().get(), csrRowOffsetsType, csrColIndType, HIPSPARSE_INDEX_BASE_ZERO, hipsparse_scalartype));
          PetscCallHIPSPARSE(hipsparseCreateDnVec(&matstruct->hipSpMV[opA].vecXDescr, nx, xptr, hipsparse_scalartype));
          PetscCallHIPSPARSE(hipsparseCreateDnVec(&matstruct->hipSpMV[opA].vecYDescr, ny, dptr, hipsparse_scalartype));
          PetscCallHIPSPARSE(
            hipsparseSpMV_bufferSize(handle, opA, matstruct->alpha_one, matstruct->hipSpMV[opA].matDescr, matstruct->hipSpMV[opA].vecXDescr, beta, matstruct->hipSpMV[opA].vecYDescr, hipsparse_scalartype, spmvAlg, &matstruct->hipSpMV[opA].spmvBufferSize));
          PetscCallHIP(hipMalloc(&matstruct->hipSpMV[opA].spmvBuffer, matstruct->hipSpMV[opA].spmvBufferSize));
#if PETSC_PKG_HIP_VERSION_GE(6, 4, 0) // hipsparseSpMV_preprocess is added in rocm-6.4.0
          PetscCallHIPSPARSE(
            hipsparseSpMV_preprocess(handle, opA, matstruct->alpha_one, matstruct->hipSpMV[opA].matDescr, matstruct->hipSpMV[opA].vecXDescr, beta, matstruct->hipSpMV[opA].vecYDescr, hipsparse_scalartype, spmvAlg, matstruct->hipSpMV[opA].spmvBuffer));
#endif
          matstruct->hipSpMV[opA].initialized = PETSC_TRUE;
        } else {
          /* x, y's value pointers might change between calls, but their shape is kept, so we just update pointers */
          PetscCallHIPSPARSE(hipsparseDnVecSetValues(matstruct->hipSpMV[opA].vecXDescr, xptr));
          PetscCallHIPSPARSE(hipsparseDnVecSetValues(matstruct->hipSpMV[opA].vecYDescr, dptr));
        }
        PetscCallHIPSPARSE(hipsparseSpMV(handle, opA, matstruct->alpha_one, matstruct->hipSpMV[opA].matDescr, matstruct->hipSpMV[opA].vecXDescr, beta, matstruct->hipSpMV[opA].vecYDescr, hipsparse_scalartype, spmvAlg, matstruct->hipSpMV[opA].spmvBuffer));
      } else PetscCheck(hipsparsestruct->nrows == 0, PETSC_COMM_SELF, PETSC_ERR_SUP, "MAT_HIPSPARSE_ELL and MAT_HIPSPARSE_HYB are not supported");

      PetscCall(PetscLogGpuTimeEnd());

      if (opA == HIPSPARSE_OPERATION_NON_TRANSPOSE) {
        if (yy != nullptr) {                          /* MatMultAdd: zz = A*xx + yy */
          if (compressed == PETSC_TRUE) {             /* A is compressed. We first copy yy to zz, then ScatterAdd the work vector to zz */
            PetscCall(VecSeq_HIP::Copy(yy, zz));      /* zz = yy */
          } else if (zz != yy) {                      /* A is not compressed. zz already contains A*xx, and we just need to add yy */
            PetscCall(VecSeq_HIP::AXPY(zz, 1.0, yy)); /* zz += yy */
          }
        } else if (compressed == PETSC_TRUE) { /* MatMult: zz = A*xx. A is compressed, so we zero zz first, then ScatterAdd the work vector to zz */
          PetscCall(VecSeq_HIP::Set(zz, 0));
        }

        /* ScatterAdd the result from work vector into the full vector when A is compressed */
        if (compressed == PETSC_TRUE) {
          PetscCall(PetscLogGpuTimeBegin());
          /* I wanted to make this for_each asynchronous but failed. thrust::async::for_each() returns an event (internally registered)
             and in the destructor of the scope, it will call hipStreamSynchronize() on this stream. One has to store all events to
             prevent that. So I just add a ScatterAdd kernel.
           */
          PetscInt n = matstruct->cprowIndices->size();
          hipLaunchKernelGGL(ScatterAdd, dim3((n + 255) / 256), dim3(256), 0, stream, n, matstruct->cprowIndices->data().get(), hipsparsestruct->workVector->data().get(), zarray);
          PetscCall(PetscLogGpuTimeEnd());
        }
      } else {
        if (yy != nullptr && yy != zz) PetscCall(VecSeq_HIP::AXPY(zz, 1.0, yy)); /* zz += yy */
      }
      PetscCall(VecHIPRestoreArrayRead(xx, (const PetscScalar **)&xarray));
      if (yy == zz) PetscCall(VecHIPRestoreArray(zz, &zarray));
      else PetscCall(VecHIPRestoreArrayWrite(zz, &zarray));
    } catch (char *ex) {
      SETERRQ(PETSC_COMM_SELF, PETSC_ERR_LIB, "HIPSPARSE error: %s", ex);
    }
    if (yy != nullptr) PetscCall(PetscLogGpuFlops(2.0 * a->nz));
    else PetscCall(PetscLogGpuFlops(2.0 * a->nz - a->nonzerorowcnt));
    PetscCall(PetscDeviceContextSynchronizeIfWithBarrier_Internal(dctx));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatMultTransposeAdd_SeqAIJHIPSPARSE(Mat A, Vec xx, Vec yy, Vec zz)
{
  PetscFunctionBegin;
  PetscCall(MatMultAddKernel_SeqAIJHIPSPARSE(A, xx, yy, zz, PETSC_TRUE, PETSC_FALSE));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatAssemblyEnd_SeqAIJHIPSPARSE(Mat A, MatAssemblyType mode)
{
  PetscFunctionBegin;
  PetscCall(MatSeqAIJHIPSPARSE_CUPM_t::AssemblyEnd(A, mode));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  MatCreateSeqAIJHIPSPARSE - Creates a sparse matrix in `MATAIJHIPSPARSE` (compressed row) format.
  This matrix will ultimately pushed down to AMD GPUs and use the HIPSPARSE library for calculations.

  Collective

  Input Parameters:
+ comm - MPI communicator, set to `PETSC_COMM_SELF`
. m    - number of rows
. n    - number of columns
. nz   - number of nonzeros per row (same for all rows), ignored if `nnz` is set
- nnz  - array containing the number of nonzeros in the various rows (possibly different for each row) or `NULL`

  Output Parameter:
. A - the matrix

  Level: intermediate

  Notes:
  It is recommended that one use the `MatCreate()`, `MatSetType()` and/or `MatSetFromOptions()`,
  `MatXXXXSetPreallocation()` paradgm instead of this routine directly.
  [MatXXXXSetPreallocation() is, for example, `MatSeqAIJSetPreallocation`]

  The AIJ format (compressed row storage), is fully compatible with standard Fortran
  storage.  That is, the stored row and column indices can begin at
  either one (as in Fortran) or zero.

  Specify the preallocated storage with either `nz` or `nnz` (not both).
  Set `nz` = `PETSC_DEFAULT` and `nnz` = `NULL` for PETSc to control dynamic memory
  allocation.

.seealso: [](ch_matrices), `Mat`, `MatCreate()`, `MatCreateAIJ()`, `MatSetValues()`, `MatSeqAIJSetColumnIndices()`, `MatCreateSeqAIJWithArrays()`, `MATSEQAIJHIPSPARSE`, `MATAIJHIPSPARSE`
@*/
PetscErrorCode MatCreateSeqAIJHIPSPARSE(MPI_Comm comm, PetscInt m, PetscInt n, PetscInt nz, const PetscInt nnz[], Mat *A)
{
  return MatSeqAIJHIPSPARSE_CUPM_t::CreateSeqAIJ(comm, m, n, nz, nnz, A);
}

static PetscErrorCode MatDestroy_SeqAIJHIPSPARSE(Mat A)
{
  return MatSeqAIJHIPSPARSE_CUPM_t::Destroy(A);
}

static PetscErrorCode MatDuplicate_SeqAIJHIPSPARSE(Mat A, MatDuplicateOption cpvalues, Mat *B)
{
  PetscFunctionBegin;
  PetscCall(MatSeqAIJHIPSPARSE_CUPM_t::Duplicate(A, cpvalues, B));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatAXPY_SeqAIJHIPSPARSE(Mat Y, PetscScalar a, Mat X, MatStructure str)
{
  Mat_SeqAIJ          *x = (Mat_SeqAIJ *)X->data, *y = (Mat_SeqAIJ *)Y->data;
  Mat_SeqAIJHIPSPARSE *cy;
  Mat_SeqAIJHIPSPARSE *cx;
  CsrMatrix           *csry, *csrx;
  PetscDeviceContext   dctx;
  hipStream_t          stream;
  hipsparseHandle_t    handle;

  PetscFunctionBegin;
  PetscCall(MatSeqAIJHIPSPARSE_CUPM_t::GetSparseHandles_(&dctx, &handle, &stream));
  {
    const SparsePointerModeGuard pointer_mode{handle, HIPSPARSE_POINTER_MODE_HOST};

    cy = (Mat_SeqAIJHIPSPARSE *)Y->spptr;
    cx = (Mat_SeqAIJHIPSPARSE *)X->spptr;
    if (X->ops->axpy != Y->ops->axpy) {
      PetscCall(MatSeqAIJHIPSPARSEInvalidateTranspose(Y, PETSC_FALSE));
      PetscCall(MatAXPY_SeqAIJ(Y, a, X, str));
      PetscFunctionReturn(PETSC_SUCCESS);
    }
    /* if we are here, it means both matrices are bound to GPU */
    PetscCall(MatSeqAIJHIPSPARSECopyToGPU(Y));
    PetscCall(MatSeqAIJHIPSPARSECopyToGPU(X));
    PetscCheck(cy->format == MAT_HIPSPARSE_CSR, PetscObjectComm((PetscObject)Y), PETSC_ERR_GPU, "only MAT_HIPSPARSE_CSR supported");
    PetscCheck(cx->format == MAT_HIPSPARSE_CSR, PetscObjectComm((PetscObject)X), PETSC_ERR_GPU, "only MAT_HIPSPARSE_CSR supported");
    csry = (CsrMatrix *)cy->mat->mat;
    csrx = (CsrMatrix *)cx->mat->mat;
    /* see if we can turn this into a cublas axpy */
    if (str != SAME_NONZERO_PATTERN && x->nz == y->nz && x->compressedrow.use == PETSC_FALSE && y->compressedrow.use == PETSC_FALSE) {
      bool eq;

      PetscCallThrust(eq = thrust::equal(thrust::device.on(stream), csry->row_offsets->begin(), csry->row_offsets->end(), csrx->row_offsets->begin()));
      if (eq) PetscCallThrust(eq = thrust::equal(thrust::device.on(stream), csry->column_indices->begin(), csry->column_indices->end(), csrx->column_indices->begin()));
      if (eq) str = SAME_NONZERO_PATTERN;
    }
    /* spgeam is buggy with one column */
    if (Y->cmap->n == 1 && str != SAME_NONZERO_PATTERN) str = DIFFERENT_NONZERO_PATTERN;

#if !PetscDefined(USE_64BIT_INDICES) // hipsparseScsrgeam2 etc. do not support 64bit indices
    if (str == SUBSET_NONZERO_PATTERN) {
      PetscScalar       *ay, b = 1.0;
      const PetscScalar *ax;
      size_t             bufferSize;
      void              *buffer;

      PetscCall(MatSeqAIJHIPSPARSEGetArrayRead(X, &ax));
      PetscCall(MatSeqAIJHIPSPARSEGetArray(Y, &ay));
      PetscCallHIPSPARSE(hipsparse_csr_spgeam_bufferSize(handle, Y->rmap->n, Y->cmap->n, &a, cx->mat->descr, x->nz, ax, csrx->row_offsets->data().get(), csrx->column_indices->data().get(), &b, cy->mat->descr, y->nz, ay, csry->row_offsets->data().get(),
                                                         csry->column_indices->data().get(), cy->mat->descr, ay, csry->row_offsets->data().get(), csry->column_indices->data().get(), &bufferSize));
      PetscCallHIP(hipMalloc(&buffer, bufferSize));
      PetscCall(PetscLogGpuTimeBegin());
      PetscCallHIPSPARSE(hipsparse_csr_spgeam(handle, Y->rmap->n, Y->cmap->n, &a, cx->mat->descr, x->nz, ax, csrx->row_offsets->data().get(), csrx->column_indices->data().get(), &b, cy->mat->descr, y->nz, ay, csry->row_offsets->data().get(),
                                              csry->column_indices->data().get(), cy->mat->descr, ay, csry->row_offsets->data().get(), csry->column_indices->data().get(), buffer));
      PetscCall(PetscLogGpuFlops(x->nz + y->nz));
      PetscCall(PetscLogGpuTimeEnd());
      PetscCallHIP(hipFree(buffer));

      PetscCall(MatSeqAIJHIPSPARSERestoreArrayRead(X, &ax));
      PetscCall(MatSeqAIJHIPSPARSERestoreArray(Y, &ay));
    } else
#endif
      if (str == SAME_NONZERO_PATTERN) {
      PetscCall(MatSeqAIJHIPSPARSE_CUPM_t::AXPY_SameNZ(Y, a, X));
    } else {
      PetscCall(MatSeqAIJHIPSPARSEInvalidateTranspose(Y, PETSC_FALSE));
      PetscCall(MatAXPY_SeqAIJ(Y, a, X, str));
    }
    PetscCall(PetscDeviceContextSynchronizeIfWithBarrier_Internal(dctx));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatScale_SeqAIJHIPSPARSE(Mat Y, PetscScalar a)
{
  PetscFunctionBegin;
  PetscCall(MatSeqAIJHIPSPARSE_CUPM_t::Scale(Y, a));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatGetDiagonal_SeqAIJHIPSPARSE(Mat A, Vec diag)
{
  PetscFunctionBegin;
  PetscCall(MatSeqAIJHIPSPARSE_CUPM_t::GetDiagonal(A, diag));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatGetRowSumAbs_SeqAIJHIPSPARSE(Mat A, Vec v)
{
  PetscFunctionBegin;
  PetscCall(MatSeqAIJHIPSPARSE_CUPM_t::GetRowSumAbs(A, v));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatDiagonalScale_SeqAIJHIPSPARSE(Mat A, Vec ll, Vec rr)
{
  PetscFunctionBegin;
  PetscCall(MatSeqAIJHIPSPARSE_CUPM_t::DiagonalScale(A, ll, rr));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatZeroEntries_SeqAIJHIPSPARSE(Mat A)
{
  PetscFunctionBegin;
  PetscCall(MatSeqAIJHIPSPARSE_CUPM_t::ZeroEntries(A));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatGetCurrentMemType_SeqAIJHIPSPARSE(Mat A, PetscMemType *m)
{
  PetscFunctionBegin;
  PetscCall(MatSeqAIJHIPSPARSE_CUPM_t::GetCurrentMemType(A, m));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatBindToCPU_SeqAIJHIPSPARSE(Mat A, PetscBool flg)
{
  Mat_SeqAIJ *a = (Mat_SeqAIJ *)A->data;

  PetscFunctionBegin;
  if (A->factortype != MAT_FACTOR_NONE) {
    A->boundtocpu = flg;
    PetscFunctionReturn(PETSC_SUCCESS);
  }
  if (flg == PETSC_TRUE) {
    PetscCall(MatSeqAIJHIPSPARSECopyFromGPU(A));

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
    PetscCall(PetscObjectComposeFunction((PetscObject)A, "MatProductSetFromOptions_seqaijhipsparse_seqdensehip_C", NULL));
    PetscCall(PetscObjectComposeFunction((PetscObject)A, "MatProductSetFromOptions_seqaijhipsparse_seqdense_C", NULL));
    PetscCall(PetscObjectComposeFunction((PetscObject)A, "MatSetPreallocationCOO_C", NULL));
    PetscCall(PetscObjectComposeFunction((PetscObject)A, "MatSetValuesCOO_C", NULL));
    PetscCall(PetscObjectComposeFunction((PetscObject)A, "MatProductSetFromOptions_seqaijhipsparse_seqaijhipsparse_C", NULL));
  } else {
    A->ops->scale                     = MatScale_SeqAIJHIPSPARSE;
    A->ops->getdiagonal               = MatGetDiagonal_SeqAIJHIPSPARSE;
    A->ops->getrowsumabs              = MatGetRowSumAbs_SeqAIJHIPSPARSE;
    A->ops->diagonalscale             = MatDiagonalScale_SeqAIJHIPSPARSE;
    A->ops->axpy                      = MatAXPY_SeqAIJHIPSPARSE;
    A->ops->zeroentries               = MatZeroEntries_SeqAIJHIPSPARSE;
    A->ops->mult                      = MatMult_SeqAIJHIPSPARSE;
    A->ops->multadd                   = MatMultAdd_SeqAIJHIPSPARSE;
    A->ops->multtranspose             = MatMultTranspose_SeqAIJHIPSPARSE;
    A->ops->multtransposeadd          = MatMultTransposeAdd_SeqAIJHIPSPARSE;
    A->ops->multhermitiantranspose    = MatMultHermitianTranspose_SeqAIJHIPSPARSE;
    A->ops->multhermitiantransposeadd = MatMultHermitianTransposeAdd_SeqAIJHIPSPARSE;
    A->ops->productsetfromoptions     = MatProductSetFromOptions_SeqAIJHIPSPARSE;
    A->ops->getcurrentmemtype         = MatGetCurrentMemType_SeqAIJHIPSPARSE;
    a->ops->getarray                  = MatSeqAIJGetArray_SeqAIJHIPSPARSE;
    a->ops->restorearray              = MatSeqAIJRestoreArray_SeqAIJHIPSPARSE;
    a->ops->getarrayread              = MatSeqAIJGetArrayRead_SeqAIJHIPSPARSE;
    a->ops->restorearrayread          = MatSeqAIJRestoreArrayRead_SeqAIJHIPSPARSE;
    a->ops->getarraywrite             = MatSeqAIJGetArrayWrite_SeqAIJHIPSPARSE;
    a->ops->restorearraywrite         = MatSeqAIJRestoreArrayWrite_SeqAIJHIPSPARSE;
    a->ops->getcsrandmemtype          = MatSeqAIJGetCSRAndMemType_SeqAIJHIPSPARSE;

    PetscCall(PetscObjectComposeFunction((PetscObject)A, "MatSeqAIJCopySubArray_C", MatSeqAIJCopySubArray_SeqAIJHIPSPARSE));
    PetscCall(PetscObjectComposeFunction((PetscObject)A, "MatProductSetFromOptions_seqaijhipsparse_seqdensehip_C", MatProductSetFromOptions_SeqAIJHIPSPARSE));
    PetscCall(PetscObjectComposeFunction((PetscObject)A, "MatProductSetFromOptions_seqaijhipsparse_seqdense_C", MatProductSetFromOptions_SeqAIJHIPSPARSE));
    PetscCall(PetscObjectComposeFunction((PetscObject)A, "MatSetPreallocationCOO_C", MatSetPreallocationCOO_SeqAIJHIPSPARSE));
    PetscCall(PetscObjectComposeFunction((PetscObject)A, "MatSetValuesCOO_C", MatSetValuesCOO_SeqAIJHIPSPARSE));
    PetscCall(PetscObjectComposeFunction((PetscObject)A, "MatProductSetFromOptions_seqaijhipsparse_seqaijhipsparse_C", MatProductSetFromOptions_SeqAIJHIPSPARSE));
  }
  A->boundtocpu = flg;
  a->inode.use  = (flg == PETSC_TRUE && a->inode.size_csr != nullptr) ? PETSC_TRUE : PETSC_FALSE;
  PetscFunctionReturn(PETSC_SUCCESS);
}

PETSC_INTERN PetscErrorCode MatConvert_SeqAIJ_SeqAIJHIPSPARSE(Mat A, MatType mtype, MatReuse reuse, Mat *newmat)
{
  Mat B;

  PetscFunctionBegin;
  PetscCall(PetscDeviceInitialize(PETSC_DEVICE_HIP)); /* first use of HIPSPARSE may be via MatConvert */
  if (reuse == MAT_INITIAL_MATRIX) {
    PetscCall(MatDuplicate(A, MAT_COPY_VALUES, newmat));
  } else if (reuse == MAT_REUSE_MATRIX) {
    PetscCall(MatCopy(A, *newmat, SAME_NONZERO_PATTERN));
  }
  B = *newmat;
  PetscCall(PetscFree(B->defaultvectype));
  PetscCall(PetscStrallocpy(VECHIP, &B->defaultvectype));
  if (reuse != MAT_REUSE_MATRIX && B->spptr == nullptr) {
    if (B->factortype == MAT_FACTOR_NONE) {
      Mat_SeqAIJHIPSPARSE *spptr;
      PetscCall(PetscNew(&spptr));
      spptr->format  = MAT_HIPSPARSE_CSR;
      spptr->spmvAlg = HIPSPARSE_SPMV_ALG_DEFAULT;
      spptr->spmmAlg = HIPSPARSE_SPMM_CSR_ALG1; /* default, only support column-major dense matrix B */
      //spptr->csr2cscAlg = HIPSPARSE_CSR2CSC_ALG1;

      B->spptr = spptr;
    } else {
      Mat_SeqAIJHIPSPARSETriFactors *spptr;

      PetscCall(PetscNew(&spptr));
      B->spptr = spptr;
    }
    B->offloadmask = PETSC_OFFLOAD_UNALLOCATED;
  }
  B->ops->assemblyend       = MatAssemblyEnd_SeqAIJHIPSPARSE;
  B->ops->destroy           = MatDestroy_SeqAIJHIPSPARSE;
  B->ops->setoption         = MatSetOption_SeqAIJHIPSPARSE;
  B->ops->setfromoptions    = MatSetFromOptions_SeqAIJHIPSPARSE;
  B->ops->bindtocpu         = MatBindToCPU_SeqAIJHIPSPARSE;
  B->ops->duplicate         = MatDuplicate_SeqAIJHIPSPARSE;
  B->ops->getcurrentmemtype = MatGetCurrentMemType_SeqAIJHIPSPARSE;

  PetscCall(MatBindToCPU_SeqAIJHIPSPARSE(B, PETSC_FALSE));
  PetscCall(PetscObjectChangeTypeName((PetscObject)B, MATSEQAIJHIPSPARSE));
  PetscCall(PetscObjectComposeFunction((PetscObject)B, "MatHIPSPARSESetFormat_C", MatHIPSPARSESetFormat_SeqAIJHIPSPARSE));
#if PetscDefined(HAVE_HYPRE)
  PetscCall(PetscObjectComposeFunction((PetscObject)B, "MatConvert_seqaijhipsparse_hypre_C", MatConvert_AIJ_HYPRE));
#endif
  PetscCall(PetscObjectComposeFunction((PetscObject)B, "MatHIPSPARSESetUseCPUSolve_C", MatHIPSPARSESetUseCPUSolve_SeqAIJHIPSPARSE));
  PetscFunctionReturn(PETSC_SUCCESS);
}

PETSC_EXTERN PetscErrorCode MatCreate_SeqAIJHIPSPARSE(Mat B)
{
  PetscFunctionBegin;
  PetscCall(MatCreate_SeqAIJ(B));
  PetscCall(MatConvert_SeqAIJ_SeqAIJHIPSPARSE(B, MATSEQAIJHIPSPARSE, MAT_INPLACE_MATRIX, &B));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*MC
  MATSEQAIJHIPSPARSE - MATAIJHIPSPARSE = "(seq)aijhipsparse" - A matrix type to be used for sparse matrices on AMD GPUs

  A matrix type whose data resides on AMD GPUs. These matrices can be in either CSR, ELL, or Hybrid format.
  All matrix calculations are performed on AMD/NVIDIA GPUs using the HIPSPARSE library.

  Options Database Keys:
+ -mat_type aijhipsparse                           - sets the matrix type to `MATSEQAIJHIPSPARSE`
. -mat_hipsparse_storage_format (csr|ell|hyb)      - sets the storage format of matrices (for `MatMult()` and factors in `MatSolve()`).
. -mat_hipsparse_mult_storage_format (csr|ell|hyb) - sets the storage format of matrices (for `MatMult()`)
- -mat_hipsparse_use_cpu_solve (true|false)        - do `MatSolve()` on the CPU

  Level: beginner

.seealso: [](ch_matrices), `Mat`, `MatCreateSeqAIJHIPSPARSE()`, `MATAIJHIPSPARSE`, `MatCreateAIJHIPSPARSE()`, `MatHIPSPARSESetFormat()`, `MatHIPSPARSEStorageFormat`, `MatHIPSPARSEFormatOperation`
M*/

PETSC_INTERN PetscErrorCode MatSolverTypeRegister_HIPSPARSE(void)
{
  PetscFunctionBegin;
  PetscCall(MatSolverTypeRegister(MATSOLVERHIPSPARSE, MATSEQAIJHIPSPARSE, MAT_FACTOR_LU, MatGetFactor_seqaijhipsparse_hipsparse));
  PetscCall(MatSolverTypeRegister(MATSOLVERHIPSPARSE, MATSEQAIJHIPSPARSE, MAT_FACTOR_CHOLESKY, MatGetFactor_seqaijhipsparse_hipsparse));
  PetscCall(MatSolverTypeRegister(MATSOLVERHIPSPARSE, MATSEQAIJHIPSPARSE, MAT_FACTOR_ILU, MatGetFactor_seqaijhipsparse_hipsparse));
  PetscCall(MatSolverTypeRegister(MATSOLVERHIPSPARSE, MATSEQAIJHIPSPARSE, MAT_FACTOR_ICC, MatGetFactor_seqaijhipsparse_hipsparse));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatSeqAIJHIPSPARSE_Destroy(Mat mat)
{
  Mat_SeqAIJHIPSPARSE *cusp = static_cast<Mat_SeqAIJHIPSPARSE *>(mat->spptr);

  PetscFunctionBegin;
  if (cusp != nullptr) {
    PetscCall(MatSeqAIJHIPSPARSEMultStruct_Destroy(&cusp->mat, cusp->format));
    PetscCall(MatSeqAIJHIPSPARSEMultStruct_Destroy(&cusp->matTranspose, cusp->format));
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

static PetscErrorCode MatSeqAIJHIPSPARSEMultStruct_Destroy(Mat_SeqAIJHIPSPARSEMultStruct **matstruct, MatHIPSPARSEStorageFormat format)
{
  CsrMatrix *mat;

  PetscFunctionBegin;
  if (*matstruct != nullptr) {
    if ((*matstruct)->mat != nullptr) {
#if !defined(CUDART_VERSION) || CUDART_VERSION < 11000
      if (format == MAT_HIPSPARSE_ELL || format == MAT_HIPSPARSE_HYB) {
        hipsparseHybMat_t hybMat = (hipsparseHybMat_t)(*matstruct)->mat;
        PetscCallHIPSPARSE(hipsparseDestroyHybMat(hybMat));
      } else
#endif
      {
        mat = (CsrMatrix *)(*matstruct)->mat;
        PetscCall(CsrMatrix_Destroy(&mat));
      }
    }
    if ((*matstruct)->descr != nullptr) PetscCallHIPSPARSE(hipsparseDestroyMatDescr((*matstruct)->descr));
    delete (*matstruct)->cprowIndices;
    PetscCallHIP(hipFree((*matstruct)->alpha_one));
    PetscCallHIP(hipFree((*matstruct)->beta_zero));
    PetscCallHIP(hipFree((*matstruct)->beta_one));

    Mat_SeqAIJHIPSPARSEMultStruct *mdata = *matstruct;
    if (mdata->matDescr != nullptr) PetscCallHIPSPARSE(hipsparseDestroySpMat(mdata->matDescr));
    for (int i = 0; i < 3; i++) {
      if (mdata->hipSpMV[i].initialized == PETSC_TRUE) {
        PetscCallHIP(hipFree(mdata->hipSpMV[i].spmvBuffer));
        PetscCallHIPSPARSE(hipsparseDestroyDnVec(mdata->hipSpMV[i].vecXDescr));
        PetscCallHIPSPARSE(hipsparseDestroyDnVec(mdata->hipSpMV[i].vecYDescr));
        PetscCallHIPSPARSE(hipsparseDestroySpMat(mdata->hipSpMV[i].matDescr));
      }
      if (mdata->matDescr_SpMM[i] != nullptr) PetscCallHIPSPARSE(hipsparseDestroySpMat(mdata->matDescr_SpMM[i]));
    }
    delete *matstruct;
    *matstruct = NULL;
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode MatSeqAIJHIPSPARSETriFactors_Reset(Mat_SeqAIJHIPSPARSETriFactors_p *trifactors)
{
  Mat_SeqAIJHIPSPARSETriFactors *fs = *trifactors;

  PetscFunctionBegin;
  if (fs != nullptr) {
    delete fs->rpermIndices;
    delete fs->cpermIndices;
    fs->rpermIndices  = NULL;
    fs->cpermIndices  = NULL;
    fs->init_dev_prop = PETSC_FALSE;
    PetscCallHIP(hipFree(fs->csrRowPtr));
    PetscCallHIP(hipFree(fs->csrColIdx));
    PetscCallHIP(hipFree(fs->csrRowPtr32));
    PetscCallHIP(hipFree(fs->csrColIdx32));
    PetscCallHIP(hipFree(fs->csrVal));
    PetscCallHIP(hipFree(fs->diag));
    PetscCallHIP(hipFree(fs->X));
    PetscCallHIP(hipFree(fs->Y));
    // PetscCallHIP(hipFree(fs->factBuffer_M)); /* No needed since factBuffer_M shares with one of spsvBuffer_L/U */
    PetscCallHIP(hipFree(fs->spsvBuffer_L));
    PetscCallHIP(hipFree(fs->spsvBuffer_U));
    PetscCallHIP(hipFree(fs->spsvBuffer_Lt));
    PetscCallHIP(hipFree(fs->spsvBuffer_Ut));
    PetscCallHIPSPARSE(hipsparseDestroyMatDescr(fs->matDescr_M));
    if (fs->spMatDescr_L != nullptr) PetscCallHIPSPARSE(hipsparseDestroySpMat(fs->spMatDescr_L));
    if (fs->spMatDescr_U != nullptr) PetscCallHIPSPARSE(hipsparseDestroySpMat(fs->spMatDescr_U));
    if (fs->spMatDescr_Lt != nullptr) PetscCallHIPSPARSE(hipsparseDestroySpMat(fs->spMatDescr_Lt));
    if (fs->spMatDescr_Ut != nullptr) PetscCallHIPSPARSE(hipsparseDestroySpMat(fs->spMatDescr_Ut));
    fs->spMatDescr_Lt = fs->spMatDescr_Ut = NULL;
    PetscCallHIPSPARSE(hipsparseSpSV_destroyDescr(fs->spsvDescr_L));
    PetscCallHIPSPARSE(hipsparseSpSV_destroyDescr(fs->spsvDescr_Lt));
    PetscCallHIPSPARSE(hipsparseSpSV_destroyDescr(fs->spsvDescr_U));
    PetscCallHIPSPARSE(hipsparseSpSV_destroyDescr(fs->spsvDescr_Ut));
    if (fs->dnVecDescr_X != nullptr) PetscCallHIPSPARSE(hipsparseDestroyDnVec(fs->dnVecDescr_X));
    if (fs->dnVecDescr_Y != nullptr) PetscCallHIPSPARSE(hipsparseDestroyDnVec(fs->dnVecDescr_Y));
    PetscCallHIPSPARSE(hipsparseDestroyCsrilu02Info(fs->ilu0Info_M));
    PetscCallHIPSPARSE(hipsparseDestroyCsric02Info(fs->ic0Info_M));
    PetscCall(PetscFree(fs->csrRowPtr_h));
    PetscCall(PetscFree(fs->csrVal_h));
    PetscCall(PetscFree(fs->diag_h));
    fs->createdTransposeSpSVDescr    = PETSC_FALSE;
    fs->updatedTransposeSpSVAnalysis = PETSC_FALSE;
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatSeqAIJHIPSPARSETriFactors_Destroy(Mat_SeqAIJHIPSPARSETriFactors **trifactors)
{
  PetscFunctionBegin;
  if (*trifactors != nullptr) {
    PetscCall(MatSeqAIJHIPSPARSETriFactors_Reset(trifactors));
    PetscCall(PetscFree(*trifactors));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatSeqAIJHIPSPARSEInvalidateTranspose(Mat A, PetscBool destroy)
{
  Mat_SeqAIJHIPSPARSE *cusp = (Mat_SeqAIJHIPSPARSE *)A->spptr;

  PetscFunctionBegin;
  PetscCheckTypeName(A, MATSEQAIJHIPSPARSE);
  if (cusp == nullptr) PetscFunctionReturn(PETSC_SUCCESS);
  if (destroy == PETSC_TRUE) {
    PetscCall(MatSeqAIJHIPSPARSEMultStruct_Destroy(&cusp->matTranspose, cusp->format));
    delete cusp->csr2csc_i;
    cusp->csr2csc_i = NULL;
  }
  A->transupdated = PETSC_FALSE;
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatSetPreallocationCOO_SeqAIJHIPSPARSE(Mat mat, PetscCount coo_n, PetscInt coo_i[], PetscInt coo_j[])
{
  PetscFunctionBegin;
  PetscCall(MatSeqAIJHIPSPARSE_CUPM_t::SetPreallocationCOO(mat, coo_n, coo_i, coo_j));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatSetValuesCOO_SeqAIJHIPSPARSE(Mat A, const PetscScalar v[], InsertMode imode)
{
  PetscFunctionBegin;
  PetscCall(MatSeqAIJHIPSPARSE_CUPM_t::SetValuesCOO(A, v, imode));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  MatSeqAIJHIPSPARSEGetIJ - returns the device row storage `i` and `j` indices for `MATSEQAIJHIPSPARSE` matrices.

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

.seealso: [](ch_matrices), `Mat`, `MatSeqAIJHIPSPARSERestoreIJ()`, `MatSeqAIJHIPSPARSEGetArrayRead()`
@*/
PetscErrorCode MatSeqAIJHIPSPARSEGetIJ(Mat A, PetscBool compressed, const PetscInt *i[], const PetscInt *j[])
{
  PetscFunctionBegin;
  PetscCall(MatSeqAIJHIPSPARSE_CUPM_t::GetIJ(A, compressed, i, j));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  MatSeqAIJHIPSPARSERestoreIJ - restore the device row storage `i` and `j` indices obtained with `MatSeqAIJHIPSPARSEGetIJ()`

  Not Collective

  Input Parameters:
+ A          - the matrix
. compressed - `PETSC_TRUE` or `PETSC_FALSE` indicating the matrix data structure should be always returned in compressed form
. i          - the CSR row pointers
- j          - the CSR column indices

  Level: developer

.seealso: [](ch_matrices), `Mat`, `MatSeqAIJHIPSPARSEGetIJ()`
@*/
PetscErrorCode MatSeqAIJHIPSPARSERestoreIJ(Mat A, PetscBool compressed, const PetscInt *i[], const PetscInt *j[])
{
  PetscFunctionBegin;
  PetscCall(MatSeqAIJHIPSPARSE_CUPM_t::RestoreIJ(A, compressed, i, j));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  MatSeqAIJHIPSPARSEGetArrayRead - gives read-only access to the array where the device data for a `MATSEQAIJHIPSPARSE` matrix is stored

  Not Collective

  Input Parameter:
. A - a `MATSEQAIJHIPSPARSE` matrix

  Output Parameter:
. a - pointer to the device data

  Level: developer

  Note:
  May trigger host-device copies if the up-to-date matrix data is on host

.seealso: [](ch_matrices), `Mat`, `MatSeqAIJHIPSPARSEGetArray()`, `MatSeqAIJHIPSPARSEGetArrayWrite()`, `MatSeqAIJHIPSPARSERestoreArrayRead()`
@*/
PetscErrorCode MatSeqAIJHIPSPARSEGetArrayRead(Mat A, const PetscScalar *a[])
{
  return MatSeqAIJHIPSPARSE_CUPM_t::GetArrayRead(A, a);
}

/*@
  MatSeqAIJHIPSPARSERestoreArrayRead - restore the read-only access array obtained from `MatSeqAIJHIPSPARSEGetArrayRead()`

  Not Collective

  Input Parameters:
+ A - a `MATSEQAIJHIPSPARSE` matrix
- a - pointer to the device data

  Level: developer

.seealso: [](ch_matrices), `Mat`, `MatSeqAIJHIPSPARSEGetArrayRead()`
@*/
PetscErrorCode MatSeqAIJHIPSPARSERestoreArrayRead(Mat A, const PetscScalar *a[])
{
  return MatSeqAIJHIPSPARSE_CUPM_t::RestoreArrayRead(A, a);
}

/*@
  MatSeqAIJHIPSPARSEGetArray - gives read-write access to the array where the device data for a `MATSEQAIJHIPSPARSE` matrix is stored

  Not Collective

  Input Parameter:
. A - a `MATSEQAIJHIPSPARSE` matrix

  Output Parameter:
. a - pointer to the device data

  Level: developer

  Note:
  May trigger host-device copies if up-to-date matrix data is on host

.seealso: [](ch_matrices), `Mat`, `MatSeqAIJHIPSPARSEGetArrayRead()`, `MatSeqAIJHIPSPARSEGetArrayWrite()`, `MatSeqAIJHIPSPARSERestoreArray()`
@*/
PetscErrorCode MatSeqAIJHIPSPARSEGetArray(Mat A, PetscScalar *a[])
{
  return MatSeqAIJHIPSPARSE_CUPM_t::GetArray(A, a);
}
/*@
  MatSeqAIJHIPSPARSERestoreArray - restore the read-write access array obtained from `MatSeqAIJHIPSPARSEGetArray()`

  Not Collective

  Input Parameters:
+ A - a `MATSEQAIJHIPSPARSE` matrix
- a - pointer to the device data

  Level: developer

.seealso: [](ch_matrices), `Mat`, `MatSeqAIJHIPSPARSEGetArray()`
@*/
PetscErrorCode MatSeqAIJHIPSPARSERestoreArray(Mat A, PetscScalar *a[])
{
  return MatSeqAIJHIPSPARSE_CUPM_t::RestoreArray(A, a);
}

/*@
  MatSeqAIJHIPSPARSEGetArrayWrite - gives write access to the array where the device data for a `MATSEQAIJHIPSPARSE` matrix is stored

  Not Collective

  Input Parameter:
. A - a `MATSEQAIJHIPSPARSE` matrix

  Output Parameter:
. a - pointer to the device data

  Level: developer

  Note:
  Does not trigger host-device copies and flags data validity on the GPU

.seealso: [](ch_matrices), `Mat`, `MatSeqAIJHIPSPARSEGetArray()`, `MatSeqAIJHIPSPARSEGetArrayRead()`, `MatSeqAIJHIPSPARSERestoreArrayWrite()`
@*/
PetscErrorCode MatSeqAIJHIPSPARSEGetArrayWrite(Mat A, PetscScalar *a[])
{
  return MatSeqAIJHIPSPARSE_CUPM_t::GetArrayWrite(A, a);
}

/*@
  MatSeqAIJHIPSPARSERestoreArrayWrite - restore the write-only access array obtained from `MatSeqAIJHIPSPARSEGetArrayWrite()`

  Not Collective

  Input Parameters:
+ A - a `MATSEQAIJHIPSPARSE` matrix
- a - pointer to the device data

  Level: developer

.seealso: [](ch_matrices), `Mat`, `MatSeqAIJHIPSPARSEGetArrayWrite()`
@*/
PetscErrorCode MatSeqAIJHIPSPARSERestoreArrayWrite(Mat A, PetscScalar *a[])
{
  return MatSeqAIJHIPSPARSE_CUPM_t::RestoreArrayWrite(A, a);
}

struct IJCompare4 {
  __host__ __device__ inline bool operator()(const thrust::tuple<int, int, PetscScalar, int> &t1, const thrust::tuple<int, int, PetscScalar, int> &t2)
  {
    if (thrust::get<0>(t1) < thrust::get<0>(t2)) return true;
    if (thrust::get<0>(t1) == thrust::get<0>(t2)) return thrust::get<1>(t1) < thrust::get<1>(t2);
    return false;
  }
};

struct Shift {
  int _shift;

  Shift(int shift) : _shift(shift) { }
  __host__ __device__ inline int operator()(const int &c) { return c + _shift; }
};

/* merges two SeqAIJHIPSPARSE matrices A, B by concatenating their rows. [A';B']' operation in MATLAB notation */
PetscErrorCode MatSeqAIJHIPSPARSEMergeMats(Mat A, Mat B, MatReuse reuse, Mat *C)
{
  Mat_SeqAIJ                    *a = (Mat_SeqAIJ *)A->data, *b = (Mat_SeqAIJ *)B->data, *c;
  Mat_SeqAIJHIPSPARSE           *Acusp = (Mat_SeqAIJHIPSPARSE *)A->spptr, *Bcusp = (Mat_SeqAIJHIPSPARSE *)B->spptr, *Ccusp;
  Mat_SeqAIJHIPSPARSEMultStruct *Cmat;
  CsrMatrix                     *Acsr, *Bcsr, *Ccsr;
  PetscInt                       Annz, Bnnz;
  PetscInt                       i, m, n, zero = 0;
  PetscDeviceContext             dctx;
  hipStream_t                    stream;

  PetscFunctionBegin;
  PetscValidHeaderSpecific(A, MAT_CLASSID, 1);
  PetscValidHeaderSpecific(B, MAT_CLASSID, 2);
  PetscAssertPointer(C, 4);
  PetscCheckTypeName(A, MATSEQAIJHIPSPARSE);
  PetscCheckTypeName(B, MATSEQAIJHIPSPARSE);
  PetscCheck(A->rmap->n == B->rmap->n, PETSC_COMM_SELF, PETSC_ERR_ARG_SIZ, "Invalid number or rows %" PetscInt_FMT " != %" PetscInt_FMT, A->rmap->n, B->rmap->n);
  PetscCheck(reuse != MAT_INPLACE_MATRIX, PETSC_COMM_SELF, PETSC_ERR_SUP, "MAT_INPLACE_MATRIX not supported");
  PetscCheck(Acusp->format != MAT_HIPSPARSE_ELL && Acusp->format != MAT_HIPSPARSE_HYB, PETSC_COMM_SELF, PETSC_ERR_SUP, "Not implemented");
  PetscCheck(Bcusp->format != MAT_HIPSPARSE_ELL && Bcusp->format != MAT_HIPSPARSE_HYB, PETSC_COMM_SELF, PETSC_ERR_SUP, "Not implemented");
  PetscCall(MatSeqAIJHIPSPARSE_CUPM_t::GetHandles_(&dctx, &stream));
  if (reuse == MAT_INITIAL_MATRIX) {
    m = A->rmap->n;
    n = A->cmap->n + B->cmap->n;
    PetscCall(MatCreate(PETSC_COMM_SELF, C));
    PetscCall(MatSetSizes(*C, m, n, m, n));
    PetscCall(MatSetType(*C, MATSEQAIJHIPSPARSE));
    c                       = (Mat_SeqAIJ *)(*C)->data;
    Ccusp                   = (Mat_SeqAIJHIPSPARSE *)(*C)->spptr;
    Cmat                    = new Mat_SeqAIJHIPSPARSEMultStruct;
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
    PetscCallHIPSPARSE(hipsparseCreateMatDescr(&Cmat->descr));
    PetscCallHIPSPARSE(hipsparseSetMatIndexBase(Cmat->descr, HIPSPARSE_INDEX_BASE_ZERO));
    PetscCallHIPSPARSE(hipsparseSetMatType(Cmat->descr, HIPSPARSE_MATRIX_TYPE_GENERAL));
    PetscCallHIP(hipMalloc((void **)&Cmat->alpha_one, sizeof(PetscScalar)));
    PetscCallHIP(hipMalloc((void **)&Cmat->beta_zero, sizeof(PetscScalar)));
    PetscCallHIP(hipMalloc((void **)&Cmat->beta_one, sizeof(PetscScalar)));
    PetscCallHIP(hipMemcpyAsync(Cmat->alpha_one, &PETSC_HIPSPARSE_ONE, sizeof(PetscScalar), hipMemcpyHostToDevice, stream));
    PetscCallHIP(hipMemcpyAsync(Cmat->beta_zero, &PETSC_HIPSPARSE_ZERO, sizeof(PetscScalar), hipMemcpyHostToDevice, stream));
    PetscCallHIP(hipMemcpyAsync(Cmat->beta_one, &PETSC_HIPSPARSE_ONE, sizeof(PetscScalar), hipMemcpyHostToDevice, stream));
    PetscCall(MatSeqAIJHIPSPARSECopyToGPU(A));
    PetscCall(MatSeqAIJHIPSPARSECopyToGPU(B));
    PetscCheck(Acusp->mat != nullptr, PETSC_COMM_SELF, PETSC_ERR_COR, "Missing Mat_SeqAIJHIPSPARSEMultStruct");
    PetscCheck(Bcusp->mat != nullptr, PETSC_COMM_SELF, PETSC_ERR_COR, "Missing Mat_SeqAIJHIPSPARSEMultStruct");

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
          PetscCallHIP(hipMemcpyAsync(Acusp->rowoffsets_gpu->data().get(), a->i, (A->rmap->n + 1) * sizeof(*a->i), hipMemcpyHostToDevice, stream));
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
          PetscCallHIP(hipMemcpyAsync(Bcusp->rowoffsets_gpu->data().get(), b->i, (B->rmap->n + 1) * sizeof(*b->i), hipMemcpyHostToDevice, stream));
          PetscCall(PetscLogCpuToGpu((B->rmap->n + 1) * sizeof(PetscInt)));
        }
        Broff = Bcusp->rowoffsets_gpu;
      } else Broff = Bcsr->row_offsets;
      PetscCall(PetscLogGpuTimeBegin());
      // Implement cusparseXcsr2coo() with Thrust, as the former doesn't support 64-bit indices.
      PetscCallThrust(thrust::for_each(thrust::device.on(stream), thrust::counting_iterator<PetscInt>(0), thrust::counting_iterator<PetscInt>(m), Csr2coo(Aroff->data().get(), Acoo->data().get())));
      PetscCallThrust(thrust::for_each(thrust::device.on(stream), thrust::counting_iterator<PetscInt>(0), thrust::counting_iterator<PetscInt>(m), Csr2coo(Broff->data().get(), Bcoo->data().get())));

      /* Issues when using bool with large matrices on SUMMIT 10.2.89 */
      auto Aperm = thrust::make_constant_iterator(1);
      auto Bperm = thrust::make_constant_iterator(0);
      auto Bcib  = thrust::make_transform_iterator(Bcsr->column_indices->begin(), Shift(A->cmap->n));
      auto Bcie  = thrust::make_transform_iterator(Bcsr->column_indices->end(), Shift(A->cmap->n));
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
      thrust::advance(p2, Annz);
      PetscCallThrust(thrust::merge(thrust::device.on(stream), Azb, Aze, Bzb, Bze, Czb, IJCompare4())); // put nonzeros in A and B to C in sorted order (by row and then by column)
      auto cci = thrust::make_counting_iterator(zero);
      auto cce = thrust::make_counting_iterator(c->nz);
#if THRUST_VERSION < 200800
      auto pred = thrust::identity<int>();
#else
      auto pred = ::internal::identity();
#endif
      PetscCallThrust(thrust::copy_if(thrust::device.on(stream), cci, cce, wPerm->begin(), p1, pred));
      PetscCallThrust(thrust::remove_copy_if(thrust::device.on(stream), cci, cce, wPerm->begin(), p2, pred));
      // Implement a simplified hipsparseXcoo2csr() with Thrust (assuming the row indices are already sorted), as the former doesn't support 64-bit indices.
      PetscCallThrust(thrust::lower_bound(thrust::device.on(stream), Ccoo->begin(), Ccoo->end(), thrust::counting_iterator<PetscInt>(0), thrust::counting_iterator<PetscInt>(m + 1), Ccsr->row_offsets->begin()));
      PetscCall(PetscLogGpuTimeEnd());
      delete wPerm;
      delete Acoo;
      delete Bcoo;
      delete Ccoo;
      PetscCallHIPSPARSE(hipsparseCreateCsr(&Cmat->matDescr, Ccsr->num_rows, Ccsr->num_cols, Ccsr->num_entries, Ccsr->row_offsets->data().get(), Ccsr->column_indices->data().get(), Ccsr->values->data().get(), csrRowOffsetsType, csrColIndType, HIPSPARSE_INDEX_BASE_ZERO, hipsparse_scalartype));
      if (A->form_explicit_transpose == PETSC_TRUE && B->form_explicit_transpose == PETSC_TRUE) { /* if A and B have the transpose, generate C transpose too */
        PetscCall(MatSeqAIJHIPSPARSEFormExplicitTranspose(A));
        PetscCall(MatSeqAIJHIPSPARSEFormExplicitTranspose(B));
        PetscBool                      AT = Acusp->matTranspose != nullptr ? PETSC_TRUE : PETSC_FALSE, BT = Bcusp->matTranspose != nullptr ? PETSC_TRUE : PETSC_FALSE;
        Mat_SeqAIJHIPSPARSEMultStruct *CmatT = new Mat_SeqAIJHIPSPARSEMultStruct;
        CsrMatrix                     *CcsrT = new CsrMatrix;
        CsrMatrix                     *AcsrT = AT == PETSC_TRUE ? (CsrMatrix *)Acusp->matTranspose->mat : NULL;
        CsrMatrix                     *BcsrT = BT == PETSC_TRUE ? (CsrMatrix *)Bcusp->matTranspose->mat : NULL;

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
          PetscCallThrust(rT = thrust::copy(thrust::device.on(stream), AcsrT->row_offsets->begin(), AcsrT->row_offsets->end(), rT));
          thrust::advance(rT, -1);
        }
        if (BT == PETSC_TRUE) {
          auto titb = thrust::make_transform_iterator(BcsrT->row_offsets->begin(), Shift(a->nz));
          auto tite = thrust::make_transform_iterator(BcsrT->row_offsets->end(), Shift(a->nz));
          PetscCallThrust(thrust::copy(thrust::device.on(stream), titb, tite, rT));
        }
        auto cT = CcsrT->column_indices->begin();
        if (AT == PETSC_TRUE) PetscCallThrust(cT = thrust::copy(thrust::device.on(stream), AcsrT->column_indices->begin(), AcsrT->column_indices->end(), cT));
        if (BT == PETSC_TRUE) PetscCallThrust(thrust::copy(thrust::device.on(stream), BcsrT->column_indices->begin(), BcsrT->column_indices->end(), cT));
        auto vT = CcsrT->values->begin();
        if (AT == PETSC_TRUE) PetscCallThrust(vT = thrust::copy(thrust::device.on(stream), AcsrT->values->begin(), AcsrT->values->end(), vT));
        if (BT == PETSC_TRUE) PetscCallThrust(thrust::copy(thrust::device.on(stream), BcsrT->values->begin(), BcsrT->values->end(), vT));
        PetscCall(PetscLogGpuTimeEnd());

        PetscCallHIPSPARSE(hipsparseCreateMatDescr(&CmatT->descr));
        PetscCallHIPSPARSE(hipsparseSetMatIndexBase(CmatT->descr, HIPSPARSE_INDEX_BASE_ZERO));
        PetscCallHIPSPARSE(hipsparseSetMatType(CmatT->descr, HIPSPARSE_MATRIX_TYPE_GENERAL));
        PetscCallHIP(hipMalloc((void **)&CmatT->alpha_one, sizeof(PetscScalar)));
        PetscCallHIP(hipMalloc((void **)&CmatT->beta_zero, sizeof(PetscScalar)));
        PetscCallHIP(hipMalloc((void **)&CmatT->beta_one, sizeof(PetscScalar)));
        PetscCallHIP(hipMemcpyAsync(CmatT->alpha_one, &PETSC_HIPSPARSE_ONE, sizeof(PetscScalar), hipMemcpyHostToDevice, stream));
        PetscCallHIP(hipMemcpyAsync(CmatT->beta_zero, &PETSC_HIPSPARSE_ZERO, sizeof(PetscScalar), hipMemcpyHostToDevice, stream));
        PetscCallHIP(hipMemcpyAsync(CmatT->beta_one, &PETSC_HIPSPARSE_ONE, sizeof(PetscScalar), hipMemcpyHostToDevice, stream));
        PetscCallHIPSPARSE(hipsparseCreateCsr(&CmatT->matDescr, CcsrT->num_rows, CcsrT->num_cols, CcsrT->num_entries, CcsrT->row_offsets->data().get(), CcsrT->column_indices->data().get(), CcsrT->values->data().get(), csrRowOffsetsType, csrColIndType, HIPSPARSE_INDEX_BASE_ZERO, hipsparse_scalartype));
        Ccusp->matTranspose = CmatT;
      }
    }

    c->free_a = PETSC_TRUE;
    PetscCall(PetscShmgetAllocateArray(c->nz, sizeof(PetscInt), (void **)&c->j));
    PetscCall(PetscShmgetAllocateArray(m + 1, sizeof(PetscInt), (void **)&c->i));
    c->free_ij = PETSC_TRUE;
    PetscCallHIP(hipMemcpyAsync(c->i, Ccsr->row_offsets->data().get(), Ccsr->row_offsets->size() * sizeof(PetscInt), hipMemcpyDeviceToHost, stream));
    PetscCallHIP(hipMemcpyAsync(c->j, Ccsr->column_indices->data().get(), Ccsr->column_indices->size() * sizeof(PetscInt), hipMemcpyDeviceToHost, stream));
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
      Ccusp = (Mat_SeqAIJHIPSPARSE *)(*C)->spptr;
      PetscCheck(Ccusp->coords != nullptr, PETSC_COMM_SELF, PETSC_ERR_COR, "Missing coords");
      PetscCheck(Ccusp->format != MAT_HIPSPARSE_ELL && Ccusp->format != MAT_HIPSPARSE_HYB, PETSC_COMM_SELF, PETSC_ERR_SUP, "Not implemented");
      PetscCheck(Ccusp->nonzerostate == (*C)->nonzerostate, PETSC_COMM_SELF, PETSC_ERR_COR, "Wrong nonzerostate");
      PetscCall(MatSeqAIJHIPSPARSECopyToGPU(A));
      PetscCall(MatSeqAIJHIPSPARSECopyToGPU(B));
      PetscCheck(Acusp->mat != nullptr, PETSC_COMM_SELF, PETSC_ERR_COR, "Missing Mat_SeqAIJHIPSPARSEMultStruct");
      PetscCheck(Bcusp->mat != nullptr, PETSC_COMM_SELF, PETSC_ERR_COR, "Missing Mat_SeqAIJHIPSPARSEMultStruct");
      Acsr = (CsrMatrix *)Acusp->mat->mat;
      Bcsr = (CsrMatrix *)Bcusp->mat->mat;
      Ccsr = (CsrMatrix *)Ccusp->mat->mat;
      PetscCheck(Acsr->num_entries == (PetscInt)Acsr->values->size(), PETSC_COMM_SELF, PETSC_ERR_COR, "A nnz %" PetscInt_FMT " != %" PetscInt_FMT, Acsr->num_entries, (PetscInt)Acsr->values->size());
      PetscCheck(Bcsr->num_entries == (PetscInt)Bcsr->values->size(), PETSC_COMM_SELF, PETSC_ERR_COR, "B nnz %" PetscInt_FMT " != %" PetscInt_FMT, Bcsr->num_entries, (PetscInt)Bcsr->values->size());
      PetscCheck(Ccsr->num_entries == (PetscInt)Ccsr->values->size(), PETSC_COMM_SELF, PETSC_ERR_COR, "C nnz %" PetscInt_FMT " != %" PetscInt_FMT, Ccsr->num_entries, (PetscInt)Ccsr->values->size());
      PetscCheck(Ccsr->num_entries == Acsr->num_entries + Bcsr->num_entries, PETSC_COMM_SELF, PETSC_ERR_COR, "C nnz %" PetscInt_FMT " != %" PetscInt_FMT " + %" PetscInt_FMT, Ccsr->num_entries, Acsr->num_entries, Bcsr->num_entries);
      PetscCheck(Ccusp->coords->size() == Ccsr->values->size(), PETSC_COMM_SELF, PETSC_ERR_COR, "permSize %" PetscInt_FMT " != %" PetscInt_FMT, (PetscInt)Ccusp->coords->size(), (PetscInt)Ccsr->values->size());
      auto pmid = Ccusp->coords->begin();
      thrust::advance(pmid, Acsr->num_entries);
      PetscCall(PetscLogGpuTimeBegin());
      auto zibait = thrust::make_zip_iterator(thrust::make_tuple(Acsr->values->begin(), thrust::make_permutation_iterator(Ccsr->values->begin(), Ccusp->coords->begin())));
      auto zieait = thrust::make_zip_iterator(thrust::make_tuple(Acsr->values->end(), thrust::make_permutation_iterator(Ccsr->values->begin(), pmid)));
      PetscCallThrust(thrust::for_each(thrust::device.on(stream), zibait, zieait, VecHIPEquals()));
      auto zibbit = thrust::make_zip_iterator(thrust::make_tuple(Bcsr->values->begin(), thrust::make_permutation_iterator(Ccsr->values->begin(), pmid)));
      auto ziebit = thrust::make_zip_iterator(thrust::make_tuple(Bcsr->values->end(), thrust::make_permutation_iterator(Ccsr->values->begin(), Ccusp->coords->end())));
      PetscCallThrust(thrust::for_each(thrust::device.on(stream), zibbit, ziebit, VecHIPEquals()));
      PetscCall(MatSeqAIJHIPSPARSEInvalidateTranspose(*C, PETSC_FALSE));
      if (A->form_explicit_transpose == PETSC_TRUE && B->form_explicit_transpose == PETSC_TRUE && (*C)->form_explicit_transpose == PETSC_TRUE) {
        PetscCheck(Ccusp->matTranspose != nullptr, PETSC_COMM_SELF, PETSC_ERR_COR, "Missing transpose Mat_SeqAIJHIPSPARSEMultStruct");
        PetscBool  AT = Acusp->matTranspose != nullptr ? PETSC_TRUE : PETSC_FALSE, BT = Bcusp->matTranspose != nullptr ? PETSC_TRUE : PETSC_FALSE;
        CsrMatrix *AcsrT = AT == PETSC_TRUE ? (CsrMatrix *)Acusp->matTranspose->mat : NULL;
        CsrMatrix *BcsrT = BT == PETSC_TRUE ? (CsrMatrix *)Bcusp->matTranspose->mat : NULL;
        CsrMatrix *CcsrT = (CsrMatrix *)Ccusp->matTranspose->mat;
        auto       vT    = CcsrT->values->begin();
        if (AT == PETSC_TRUE) PetscCallThrust(vT = thrust::copy(thrust::device.on(stream), AcsrT->values->begin(), AcsrT->values->end(), vT));
        if (BT == PETSC_TRUE) PetscCallThrust(thrust::copy(thrust::device.on(stream), BcsrT->values->begin(), BcsrT->values->end(), vT));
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

static PetscErrorCode MatSeqAIJCopySubArray_SeqAIJHIPSPARSE(Mat A, PetscInt n, const PetscInt idx[], PetscScalar v[])
{
  PetscFunctionBegin;
  PetscCall(MatSeqAIJHIPSPARSE_CUPM_t::CopySubArray(A, n, idx, v));
  PetscFunctionReturn(PETSC_SUCCESS);
}
