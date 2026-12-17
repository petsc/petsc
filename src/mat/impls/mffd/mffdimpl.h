/*
    This file should be included in NEW routines that compute the
    differencing parameter for finite difference based matrix-free
    methods.  For example, such routines can compute h for use in
    Jacobian-vector products of the form

                       F(x+ha) - F(x)
          F'(u)a  ~=  ----------------
                            h
*/
#pragma once

#include <petscmat.h> /*I  "petscmat.h"   I*/
#include <petsc/private/petscimpl.h>

/*E
  MatMFFDDirection - Direction status reported by a `MATMFFD` differencing method

  Values:
+ `MATMFFD_DIRECTION_VALID`   - use the step returned by the method
. `MATMFFD_DIRECTION_ZERO`    - return zero without evaluating the function
- `MATMFFD_DIRECTION_INVALID` - flag the product or report a nonfinite direction norm

  Level: developer

  Note:
  When a method reuses the previous step, it returns `MATMFFD_DIRECTION_VALID` without computing a new norm.

.seealso: [](ch_matrices), `MatMFFD`, `MATMFFD_DS`, `MATMFFD_WP`, `MatMFFDSetPeriod()`, `MatMult()`
E*/
typedef enum {
  MATMFFD_DIRECTION_VALID,
  MATMFFD_DIRECTION_ZERO,
  MATMFFD_DIRECTION_INVALID
} MatMFFDDirection;

/*E
  MatMFFDFunctionState - Source and validity of the function value at the base point of a `MATMFFD` matrix

  Values:
+ `MATMFFD_F_INVALID`   - no valid value is available, though storage may exist
. `MATMFFD_F_COMPUTED`  - `MatMult()` evaluated the function at the base point
. `MATMFFD_F_AUTOMATIC` - assembly selected the `SNES` residual automatically
- `MATMFFD_F_PROVIDED`  - the caller supplied the value or forced reuse of the `SNES` residual

  Level: developer

  Note:
  `MatMFFDSetFunction()` invalidates computed and automatically selected values. The caller is responsible
  for keeping a provided value consistent with the function.

.seealso: [](ch_matrices), `MatMFFD`, `MatMFFDSetBase()`, `MatMFFDSetFunction()`, `MatCreateSNESMF()`, `MatSNESMFSetReuseBase()`
E*/
typedef enum {
  MATMFFD_F_INVALID,
  MATMFFD_F_COMPUTED,
  MATMFFD_F_AUTOMATIC,
  MATMFFD_F_PROVIDED
} MatMFFDFunctionState;

// PetscClangLinter pragma disable: -fdoc-internal-linkage
/*@
  MatMFFDClassifyDirection - Classifies a `MATMFFD` differencing direction from its norm

  Not Collective; No Fortran Support

  Input Parameter:
. norm - the norm or squared norm of the direction

  Level: developer

  Note:
  Returns `MATMFFD_DIRECTION_ZERO` for a zero norm, `MATMFFD_DIRECTION_INVALID` for an infinite or NaN norm,
  and `MATMFFD_DIRECTION_VALID` otherwise.

.seealso: [](ch_matrices), `MATMFFD`, `MatMFFDDirection`, `MATMFFD_DS`, `MATMFFD_WP`
@*/
static inline MatMFFDDirection MatMFFDClassifyDirection(PetscReal norm)
{
  if (norm == 0.0) return MATMFFD_DIRECTION_ZERO;
  if (PetscIsInfOrNanReal(norm) == PETSC_TRUE) return MATMFFD_DIRECTION_INVALID;
  return MATMFFD_DIRECTION_VALID;
}

// PetscClangLinter pragma disable: -fdoc-internal-linkage
/*@
  MatMFFDInheritVecType - Sets the vector type of a `MATMFFD` matrix from the type of a function vector

  Collective; No Fortran Support

  Input Parameters:
+ J - the `MATMFFD` matrix
- F - a vector with the row layout of `J`, such as the function value at the base point

  Level: developer

  Note:
  `J` inherits the type of `F` only if its vector type is `VECSTANDARD` and `F` is not a `VECNEST`.

.seealso: [](ch_matrices), `MATMFFD`, `MatGetVecType()`, `MatSetVecType()`, `MatMFFDSetBase()`, `MatCreateSNESMF()`
@*/
static inline PetscErrorCode MatMFFDInheritVecType(Mat J, Vec F)
{
  VecType   vtype;
  PetscBool standard, nest;

  PetscFunctionBegin;
  PetscCall(MatGetVecType(J, &vtype));
  PetscCall(PetscStrcmp(vtype, VECSTANDARD, &standard));
  // Do not use VECNEST as the default vector type because VecSetType() cannot create it.
  PetscCall(PetscObjectTypeCompare((PetscObject)F, VECNEST, &nest));
  if (standard == PETSC_TRUE && nest == PETSC_FALSE) {
    PetscCall(VecGetType(F, &vtype));
    PetscCall(MatSetVecType(J, vtype));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*
 Table of functions that manage the computation and understanding
 of the parameter for finite difference based matrix-free computations
*/
struct _MFOps {
  PetscErrorCode (*compute)(MatMFFD, Vec, Vec, PetscScalar *, MatMFFDDirection *);
  PetscErrorCode (*view)(MatMFFD, PetscViewer);
  PetscErrorCode (*destroy)(MatMFFD);
  PetscErrorCode (*setfromoptions)(MatMFFD, PetscOptionItems);
};

/* context for default matrix-free SNES */
struct _p_MatMFFD {
  PETSCHEADER(struct _MFOps);
  MatMFFDStencil   stencil;
  Vec              w;         /* scaled direction during DS step selection, then perturbed base point */
  Vec              weights;   /* reciprocals of typical variable magnitudes */
  Vec              scaled_u;  /* scaled base for DS step selection */
  Vec              fminus;    /* second sample for centered differencing */
  PetscReal        error_rel; /* square root of relative error in computing function */
  PetscScalar      currenth;  /* last differencing parameter h used */
  PetscScalar     *historyh;  /* history of differencing parameter h */
  PetscInt         ncurrenth, maxcurrenth;
  void            *hctx;
  Mat              mat;             /* back reference to shell matrix that contains this */
  PetscInt         recomputeperiod; /* how often the h is recomputed; default to 1 */
  PetscInt         count;           /* used by recomputeperiod */
  MatMFFDCheckhFn *checkh;
  void            *checkhctx; /* optional context used by MatMFFDSetCheckh() */

  MatMFFDFn           *func;      /* function used for matrix-free */
  void                *funcctx;   /* the context for the function */
  Vec                  current_f; /* location of F(u); used with F(u+h) */
  MatMFFDFunctionState current_f_state;
  Vec                  current_u; /* location of u; used with F(u+h) */

  MatMFFDiFn     *funci;        /* Evaluates func_[i]() */
  MatMFFDiBaseFn *funcisetbase; /* Sets base for future evaluations of func_[i]() */

  PetscErrorCode (*checkdomainerror)(MatMFFD, PetscBool *, PetscBool);
  PetscCtx  ctx;        /* this is used by MatCreateSNESMF() to store the SNES object */
  PetscBool usecomplex; /* use the Lyness complex number trick to compute the matrix-vector product */
};

PETSC_EXTERN PetscFunctionList MatMFFDList;
PETSC_EXTERN PetscBool         MatMFFDRegisterAllCalled;
PETSC_EXTERN PetscErrorCode    MatMFFDRegisterAll(void);

PETSC_INTERN PetscErrorCode                MatMFFDCompute_DS(MatMFFD, Vec, Vec, PetscScalar *, MatMFFDDirection *);
PETSC_INTERN PetscErrorCode                MatMFFDCompute_WP(MatMFFD, Vec, Vec, PetscScalar *, MatMFFDDirection *);
PETSC_SINGLE_LIBRARY_INTERN PetscErrorCode MatSetFromOptions_MFFD(Mat, PetscOptionItems);
