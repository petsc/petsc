/*
   This file contains routines for sorting integers and doubles with a permutation array.
 */
#include <petsc/private/petscimpl.h> /*I "petscsys.h" I*/

#define SWAP(a, b, t) \
  do { \
    t = a; \
    a = b; \
    b = t; \
  } while (0)

#if PetscDefined(USE_DEBUG)
  #define PetscCheckIdentity(n, idx) \
    do { \
      for (PetscInt i = 0; i < (n); ++i) PetscCheck((idx)[i] == i, PETSC_COMM_SELF, PETSC_ERR_ARG_WRONG, "Input array needs to be initialized to 0:%" PetscInt_FMT, (n) - 1); \
    } while (0)
#else
  #define PetscCheckIdentity(n, idx) (void)0
#endif

static PetscErrorCode PetscSortIntWithPermutation_Private(const PetscInt v[], PetscInt vdx[], PetscInt right)
{
  PetscInt tmp, vl, last;

  PetscFunctionBegin;
  if (right <= 1) {
    if (right == 1) {
      if (v[vdx[0]] > v[vdx[1]]) SWAP(vdx[0], vdx[1], tmp);
    }
    PetscFunctionReturn(PETSC_SUCCESS);
  }
  SWAP(vdx[0], vdx[right / 2], tmp);
  vl   = v[vdx[0]];
  last = 0;
  for (PetscInt i = 1; i <= right; i++) {
    if (v[vdx[i]] < vl) {
      last++;
      SWAP(vdx[last], vdx[i], tmp);
    }
  }
  SWAP(vdx[0], vdx[last], tmp);
  PetscCall(PetscSortIntWithPermutation_Private(v, vdx, last - 1));
  PetscCall(PetscSortIntWithPermutation_Private(v, vdx + last + 1, right - (last + 1)));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  PetscSortIntWithPermutation - Computes the permutation of `PetscInt` that gives
  a sorted sequence.

  Not Collective

  Input Parameters:
+ n   - number of values to sort
. i   - values to sort
- idx - permutation array. Must be initialized to 0:`n`-1 on input.

  Level: intermediate

  Note:
  On output, `i` is unchanged and `idx[j]` is the position of the `j`th smallest `PetscInt` in `i`.

.seealso: `PetscSortInt()`, `PetscSortRealWithPermutation()`, `PetscSortIntWithArray()`
 @*/
PetscErrorCode PetscSortIntWithPermutation(PetscInt n, const PetscInt i[], PetscInt idx[])
{
  PetscInt tmp, ik;

  PetscFunctionBegin;
  if (n > 0) {
    PetscAssertPointer(i, 2);
    PetscAssertPointer(idx, 3);
    PetscCheckIdentity(n, idx);
  }
  if (n < 8) {
    for (PetscInt k = 0; k < n; k++) {
      ik = i[idx[k]];
      for (PetscInt j = k + 1; j < n; j++) {
        if (ik > i[idx[j]]) {
          SWAP(idx[k], idx[j], tmp);
          ik = i[idx[k]];
        }
      }
    }
  } else PetscCall(PetscSortIntWithPermutation_Private(i, idx, n - 1));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode PetscSortRealWithPermutation_Private(const PetscReal v[], PetscInt vdx[], PetscInt right)
{
  PetscReal vl;
  PetscInt  tmp, last;

  PetscFunctionBegin;
  if (right <= 1) {
    if (right == 1) {
      if (v[vdx[0]] > v[vdx[1]]) SWAP(vdx[0], vdx[1], tmp);
    }
    PetscFunctionReturn(PETSC_SUCCESS);
  }
  SWAP(vdx[0], vdx[right / 2], tmp);
  vl   = v[vdx[0]];
  last = 0;
  for (PetscInt i = 1; i <= right; i++) {
    if (v[vdx[i]] < vl) {
      last++;
      SWAP(vdx[last], vdx[i], tmp);
    }
  }
  SWAP(vdx[0], vdx[last], tmp);
  PetscCall(PetscSortRealWithPermutation_Private(v, vdx, last - 1));
  PetscCall(PetscSortRealWithPermutation_Private(v, vdx + last + 1, right - (last + 1)));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  PetscSortRealWithPermutation - Computes the permutation of `PetscReal` that gives
  a sorted sequence.

  Not Collective

  Input Parameters:
+ n   - number of values to sort
. i   - values to sort
- idx - permutation array. Must be initialized to 0:`n`-1 on input.

  Level: intermediate

  Note:
  On output, `i` is unchanged and `idx[j]` is the position of the `j`th smallest `PetscReal` in `i`.

.seealso: `PetscSortReal()`, `PetscSortIntWithPermutation()`
 @*/
PetscErrorCode PetscSortRealWithPermutation(PetscInt n, const PetscReal i[], PetscInt idx[])
{
  PetscInt  tmp;
  PetscReal ik;

  PetscFunctionBegin;
  if (n > 0) {
    PetscAssertPointer(i, 2);
    PetscAssertPointer(idx, 3);
    PetscCheckIdentity(n, idx);
  }
  if (n < 8) {
    for (PetscInt k = 0; k < n; k++) {
      ik = i[idx[k]];
      for (PetscInt j = k + 1; j < n; j++) {
        if (ik > i[idx[j]]) {
          SWAP(idx[k], idx[j], tmp);
          ik = i[idx[k]];
        }
      }
    }
  } else PetscCall(PetscSortRealWithPermutation_Private(i, idx, n - 1));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode PetscSortStrWithPermutation_Private(const char *v[], PetscInt vdx[], PetscInt right)
{
  PetscInt    tmp, last;
  PetscBool   gt;
  const char *vl;

  PetscFunctionBegin;
  if (right <= 1) {
    if (right == 1) {
      PetscCall(PetscStrgrt(v[vdx[0]], v[vdx[1]], &gt));
      if (gt == PETSC_TRUE) SWAP(vdx[0], vdx[1], tmp);
    }
    PetscFunctionReturn(PETSC_SUCCESS);
  }
  SWAP(vdx[0], vdx[right / 2], tmp);
  vl   = v[vdx[0]];
  last = 0;
  for (PetscInt i = 1; i <= right; i++) {
    PetscCall(PetscStrgrt(vl, v[vdx[i]], &gt));
    if (gt == PETSC_TRUE) {
      last++;
      SWAP(vdx[last], vdx[i], tmp);
    }
  }
  SWAP(vdx[0], vdx[last], tmp);
  PetscCall(PetscSortStrWithPermutation_Private(v, vdx, last - 1));
  PetscCall(PetscSortStrWithPermutation_Private(v, vdx + last + 1, right - (last + 1)));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  PetscSortStrWithPermutation - Computes the permutation of strings that gives
  a sorted sequence.

  Not Collective, No Fortran Support

  Input Parameters:
+ n   - number of values to sort
. i   - values to sort
- idx - permutation array. Must be initialized to 0:`n`-1 on input.

  Level: intermediate

  Note:
  On output, `i` is unchanged and `idx[j]` is the position of the `j`th smallest `char *` in `i`.

.seealso: `PetscSortInt()`, `PetscSortRealWithPermutation()`
 @*/
PetscErrorCode PetscSortStrWithPermutation(PetscInt n, const char *i[], PetscInt idx[])
{
  PetscInt    tmp;
  const char *ik;
  PetscBool   gt;

  PetscFunctionBegin;
  if (n > 0) {
    PetscAssertPointer(i, 2);
    PetscAssertPointer(idx, 3);
    PetscCheckIdentity(n, idx);
  }
  if (n < 8) {
    for (PetscInt k = 0; k < n; k++) {
      ik = i[idx[k]];
      for (PetscInt j = k + 1; j < n; j++) {
        PetscCall(PetscStrgrt(ik, i[idx[j]], &gt));
        if (gt == PETSC_TRUE) {
          SWAP(idx[k], idx[j], tmp);
          ik = i[idx[k]];
        }
      }
    }
  } else PetscCall(PetscSortStrWithPermutation_Private(i, idx, n - 1));
  PetscFunctionReturn(PETSC_SUCCESS);
}
