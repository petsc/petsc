#include <petsc/private/vecimpl.h> /*I   "petscvec.h"  I*/

/*@
  VecWhichEqual - Creates an index set containing the indices
  where the vectors `Vec1` and `Vec2` have identical elements.

  Collective

  Input Parameters:
+ Vec1 - the first vector to compare
- Vec2 - the second two vector to compare

  Output Parameter:
. S - The index set containing the indices i where vec1[i] == vec2[i]

  Level: advanced

  Note:
  The two vectors must have the same parallel layout

.seealso: `Vec`
@*/
PetscErrorCode VecWhichEqual(Vec Vec1, Vec Vec2, IS *S)
{
  PetscInt           i, n_same = 0;
  PetscInt           n, low, high;
  PetscInt          *same = NULL;
  const PetscScalar *v1, *v2;

  PetscFunctionBegin;
  PetscValidHeaderSpecific(Vec1, VEC_CLASSID, 1);
  PetscValidHeaderSpecific(Vec2, VEC_CLASSID, 2);
  PetscCheckSameComm(Vec1, 1, Vec2, 2);
  VecCheckSameSize(Vec1, 1, Vec2, 2);

  PetscCall(VecGetOwnershipRange(Vec1, &low, &high));
  PetscCall(VecGetLocalSize(Vec1, &n));
  if (n > 0) {
    if (Vec1 == Vec2) {
      PetscCall(VecGetArrayRead(Vec1, &v1));
      v2 = v1;
    } else {
      PetscCall(VecGetArrayRead(Vec1, &v1));
      PetscCall(VecGetArrayRead(Vec2, &v2));
    }

    PetscCall(PetscMalloc1(n, &same));

    for (i = 0; i < n; ++i) {
      if (v1[i] == v2[i]) {
        same[n_same] = low + i;
        ++n_same;
      }
    }

    if (Vec1 == Vec2) {
      PetscCall(VecRestoreArrayRead(Vec1, &v1));
    } else {
      PetscCall(VecRestoreArrayRead(Vec1, &v1));
      PetscCall(VecRestoreArrayRead(Vec2, &v2));
    }
  }
  PetscCall(ISCreateGeneral(PetscObjectComm((PetscObject)Vec1), n_same, same, PETSC_OWN_POINTER, S));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  VecWhichLessThan - Creates an index set containing the indices
  where the vectors `Vec1` < `Vec2`

  Collective

  Input Parameters:
+ Vec1 - the first vector to compare
- Vec2 - the second vector to compare

  Output Parameter:
. S - The index set containing the indices i where vec1[i] < vec2[i]

  Level: advanced

  Notes:
  The two vectors must have the same parallel layout

  For complex numbers this only compares the real part

.seealso: `Vec`
@*/
PetscErrorCode VecWhichLessThan(Vec Vec1, Vec Vec2, IS *S)
{
  PetscInt           i, n_lt = 0;
  PetscInt           n, low, high;
  PetscInt          *lt = NULL;
  const PetscScalar *v1, *v2;

  PetscFunctionBegin;
  PetscValidHeaderSpecific(Vec1, VEC_CLASSID, 1);
  PetscValidHeaderSpecific(Vec2, VEC_CLASSID, 2);
  PetscCheckSameComm(Vec1, 1, Vec2, 2);
  VecCheckSameSize(Vec1, 1, Vec2, 2);

  PetscCall(VecGetOwnershipRange(Vec1, &low, &high));
  PetscCall(VecGetLocalSize(Vec1, &n));
  if (n > 0) {
    if (Vec1 == Vec2) {
      PetscCall(VecGetArrayRead(Vec1, &v1));
      v2 = v1;
    } else {
      PetscCall(VecGetArrayRead(Vec1, &v1));
      PetscCall(VecGetArrayRead(Vec2, &v2));
    }

    PetscCall(PetscMalloc1(n, &lt));

    for (i = 0; i < n; ++i) {
      if (PetscRealPart(v1[i]) < PetscRealPart(v2[i])) {
        lt[n_lt] = low + i;
        ++n_lt;
      }
    }

    if (Vec1 == Vec2) {
      PetscCall(VecRestoreArrayRead(Vec1, &v1));
    } else {
      PetscCall(VecRestoreArrayRead(Vec1, &v1));
      PetscCall(VecRestoreArrayRead(Vec2, &v2));
    }
  }
  PetscCall(ISCreateGeneral(PetscObjectComm((PetscObject)Vec1), n_lt, lt, PETSC_OWN_POINTER, S));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  VecWhichGreaterThan - Creates an index set containing the indices
  where the vectors `Vec1` > `Vec2`

  Collective

  Input Parameters:
+ Vec1 - the first vector to compare
- Vec2 - the second vector to compare

  Output Parameter:
. S - The index set containing the indices i where vec1[i] > vec2[i]

  Level: advanced

  Notes:
  The two vectors must have the same parallel layout

  For complex numbers this only compares the real part

.seealso: `Vec`
@*/
PetscErrorCode VecWhichGreaterThan(Vec Vec1, Vec Vec2, IS *S)
{
  PetscInt           i, n_gt = 0;
  PetscInt           n, low, high;
  PetscInt          *gt = NULL;
  const PetscScalar *v1, *v2;

  PetscFunctionBegin;
  PetscValidHeaderSpecific(Vec1, VEC_CLASSID, 1);
  PetscValidHeaderSpecific(Vec2, VEC_CLASSID, 2);
  PetscCheckSameComm(Vec1, 1, Vec2, 2);
  VecCheckSameSize(Vec1, 1, Vec2, 2);

  PetscCall(VecGetOwnershipRange(Vec1, &low, &high));
  PetscCall(VecGetLocalSize(Vec1, &n));
  if (n > 0) {
    if (Vec1 == Vec2) {
      PetscCall(VecGetArrayRead(Vec1, &v1));
      v2 = v1;
    } else {
      PetscCall(VecGetArrayRead(Vec1, &v1));
      PetscCall(VecGetArrayRead(Vec2, &v2));
    }

    PetscCall(PetscMalloc1(n, &gt));

    for (i = 0; i < n; ++i) {
      if (PetscRealPart(v1[i]) > PetscRealPart(v2[i])) {
        gt[n_gt] = low + i;
        ++n_gt;
      }
    }

    if (Vec1 == Vec2) {
      PetscCall(VecRestoreArrayRead(Vec1, &v1));
    } else {
      PetscCall(VecRestoreArrayRead(Vec1, &v1));
      PetscCall(VecRestoreArrayRead(Vec2, &v2));
    }
  }
  PetscCall(ISCreateGeneral(PetscObjectComm((PetscObject)Vec1), n_gt, gt, PETSC_OWN_POINTER, S));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  VecWhichBetween - Creates an index set containing the indices
  where  `VecLow` < `V` < `VecHigh`

  Collective

  Input Parameters:
+ VecLow  - lower bound
. V       - Vector to compare
- VecHigh - higher bound

  Output Parameter:
. S - The index set containing the indices i where veclow[i] < v[i] < vechigh[i]

  Level: advanced

  Notes:
  The vectors must have the same parallel layout

  For complex numbers this only compares the real part

.seealso: `Vec`
@*/
PetscErrorCode VecWhichBetween(Vec VecLow, Vec V, Vec VecHigh, IS *S)
{
  PetscInt           i, n_vm = 0;
  PetscInt           n, low, high;
  PetscInt          *vm = NULL;
  const PetscScalar *v1, *v2, *vmiddle;

  PetscFunctionBegin;
  PetscValidHeaderSpecific(VecLow, VEC_CLASSID, 1);
  PetscValidHeaderSpecific(V, VEC_CLASSID, 2);
  PetscValidHeaderSpecific(VecHigh, VEC_CLASSID, 3);
  PetscCheckSameComm(V, 2, VecLow, 1);
  PetscCheckSameComm(V, 2, VecHigh, 3);
  VecCheckSameSize(V, 2, VecLow, 1);
  VecCheckSameSize(V, 2, VecHigh, 3);

  PetscCall(VecGetOwnershipRange(VecLow, &low, &high));
  PetscCall(VecGetLocalSize(VecLow, &n));
  if (n > 0) {
    PetscCall(VecGetArrayRead(VecLow, &v1));
    if (VecLow != VecHigh) {
      PetscCall(VecGetArrayRead(VecHigh, &v2));
    } else {
      v2 = v1;
    }
    if (V != VecLow && V != VecHigh) {
      PetscCall(VecGetArrayRead(V, &vmiddle));
    } else if (V == VecLow) {
      vmiddle = v1;
    } else {
      vmiddle = v2;
    }

    PetscCall(PetscMalloc1(n, &vm));

    for (i = 0; i < n; ++i) {
      if (PetscRealPart(v1[i]) < PetscRealPart(vmiddle[i]) && PetscRealPart(vmiddle[i]) < PetscRealPart(v2[i])) {
        vm[n_vm] = low + i;
        ++n_vm;
      }
    }

    PetscCall(VecRestoreArrayRead(VecLow, &v1));
    if (VecLow != VecHigh) PetscCall(VecRestoreArrayRead(VecHigh, &v2));
    if (V != VecLow && V != VecHigh) PetscCall(VecRestoreArrayRead(V, &vmiddle));
  }
  PetscCall(ISCreateGeneral(PetscObjectComm((PetscObject)V), n_vm, vm, PETSC_OWN_POINTER, S));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  VecWhichBetweenOrEqual - Creates an index set containing the indices
  where  `VecLow` <= `V` <= `VecHigh`

  Collective

  Input Parameters:
+ VecLow  - lower bound
. V       - Vector to compare
- VecHigh - higher bound

  Output Parameter:
. S - The index set containing the indices i where veclow[i] <= v[i] <= vechigh[i]

  Level: advanced

.seealso: `Vec`
@*/
PetscErrorCode VecWhichBetweenOrEqual(Vec VecLow, Vec V, Vec VecHigh, IS *S)
{
  PetscInt           i, n_vm = 0;
  PetscInt           n, low, high;
  PetscInt          *vm = NULL;
  const PetscScalar *v1, *v2, *vmiddle;

  PetscFunctionBegin;
  PetscValidHeaderSpecific(VecLow, VEC_CLASSID, 1);
  PetscValidHeaderSpecific(V, VEC_CLASSID, 2);
  PetscValidHeaderSpecific(VecHigh, VEC_CLASSID, 3);
  PetscCheckSameComm(V, 2, VecLow, 1);
  PetscCheckSameComm(V, 2, VecHigh, 3);
  VecCheckSameSize(V, 2, VecLow, 1);
  VecCheckSameSize(V, 2, VecHigh, 3);

  PetscCall(VecGetOwnershipRange(VecLow, &low, &high));
  PetscCall(VecGetLocalSize(VecLow, &n));
  if (n > 0) {
    PetscCall(VecGetArrayRead(VecLow, &v1));
    if (VecLow != VecHigh) {
      PetscCall(VecGetArrayRead(VecHigh, &v2));
    } else {
      v2 = v1;
    }
    if (V != VecLow && V != VecHigh) {
      PetscCall(VecGetArrayRead(V, &vmiddle));
    } else if (V == VecLow) {
      vmiddle = v1;
    } else {
      vmiddle = v2;
    }

    PetscCall(PetscMalloc1(n, &vm));

    for (i = 0; i < n; ++i) {
      if (PetscRealPart(v1[i]) <= PetscRealPart(vmiddle[i]) && PetscRealPart(vmiddle[i]) <= PetscRealPart(v2[i])) {
        vm[n_vm] = low + i;
        ++n_vm;
      }
    }

    PetscCall(VecRestoreArrayRead(VecLow, &v1));
    if (VecLow != VecHigh) PetscCall(VecRestoreArrayRead(VecHigh, &v2));
    if (V != VecLow && V != VecHigh) PetscCall(VecRestoreArrayRead(V, &vmiddle));
  }
  PetscCall(ISCreateGeneral(PetscObjectComm((PetscObject)V), n_vm, vm, PETSC_OWN_POINTER, S));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  VecWhichInactive - Creates an `IS` based on a set of vectors

  Collective

  Input Parameters:
+ VecLow  - lower bound
. V       - Vector to compare
. D       - Direction to compare
. VecHigh - higher bound
- Strong  - indicator for applying strongly inactive test

  Output Parameter:
. S - The index set containing the indices i where the bound is inactive

  Level: advanced

  Notes:
  Creates an index set containing the indices where one of the following holds\:
.vb
  - VecLow(i)  < V(i) < VecHigh(i)
  - VecLow(i)  = V(i) and D(i) <= 0 (< 0 when Strong is true)
  - VecHigh(i) = V(i) and D(i) >= 0 (> 0 when Strong is true)
.ve

.seealso: `Vec`
@*/
PetscErrorCode VecWhichInactive(Vec VecLow, Vec V, Vec D, Vec VecHigh, PetscBool Strong, IS *S)
{
  PetscInt           i, n_vm = 0;
  PetscInt           n, low, high;
  PetscInt          *vm = NULL;
  const PetscScalar *v1, *v2, *v, *d;

  PetscFunctionBegin;
  if (VecLow == NULL && VecHigh == NULL) {
    PetscCall(VecGetOwnershipRange(V, &low, &high));
    PetscCall(ISCreateStride(PetscObjectComm((PetscObject)V), high - low, low, 1, S));
    PetscFunctionReturn(PETSC_SUCCESS);
  }
  PetscValidHeaderSpecific(VecLow, VEC_CLASSID, 1);
  PetscValidHeaderSpecific(V, VEC_CLASSID, 2);
  PetscValidHeaderSpecific(D, VEC_CLASSID, 3);
  PetscValidHeaderSpecific(VecHigh, VEC_CLASSID, 4);
  PetscCheckSameComm(V, 2, VecLow, 1);
  PetscCheckSameComm(V, 2, D, 3);
  PetscCheckSameComm(V, 2, VecHigh, 4);
  VecCheckSameSize(V, 2, VecLow, 1);
  VecCheckSameSize(V, 2, D, 3);
  VecCheckSameSize(V, 2, VecHigh, 4);

  PetscCall(VecGetOwnershipRange(VecLow, &low, &high));
  PetscCall(VecGetLocalSize(VecLow, &n));
  if (n > 0) {
    PetscCall(VecGetArrayRead(VecLow, &v1));
    if (VecLow != VecHigh) {
      PetscCall(VecGetArrayRead(VecHigh, &v2));
    } else {
      v2 = v1;
    }
    if (V != VecLow && V != VecHigh) {
      PetscCall(VecGetArrayRead(V, &v));
    } else if (V == VecLow) {
      v = v1;
    } else {
      v = v2;
    }
    if (D != VecLow && D != VecHigh && D != V) {
      PetscCall(VecGetArrayRead(D, &d));
    } else if (D == VecLow) {
      d = v1;
    } else if (D == VecHigh) {
      d = v2;
    } else {
      d = v;
    }

    PetscCall(PetscMalloc1(n, &vm));

    if (Strong == PETSC_TRUE) {
      for (i = 0; i < n; ++i) {
        if (PetscRealPart(v1[i]) < PetscRealPart(v[i]) && PetscRealPart(v[i]) < PetscRealPart(v2[i])) {
          vm[n_vm] = low + i;
          ++n_vm;
        } else if (PetscRealPart(v1[i]) == PetscRealPart(v[i]) && PetscRealPart(d[i]) < 0) {
          vm[n_vm] = low + i;
          ++n_vm;
        } else if (PetscRealPart(v2[i]) == PetscRealPart(v[i]) && PetscRealPart(d[i]) > 0) {
          vm[n_vm] = low + i;
          ++n_vm;
        }
      }
    } else {
      for (i = 0; i < n; ++i) {
        if (PetscRealPart(v1[i]) < PetscRealPart(v[i]) && PetscRealPart(v[i]) < PetscRealPart(v2[i])) {
          vm[n_vm] = low + i;
          ++n_vm;
        } else if (PetscRealPart(v1[i]) == PetscRealPart(v[i]) && PetscRealPart(d[i]) <= 0) {
          vm[n_vm] = low + i;
          ++n_vm;
        } else if (PetscRealPart(v2[i]) == PetscRealPart(v[i]) && PetscRealPart(d[i]) >= 0) {
          vm[n_vm] = low + i;
          ++n_vm;
        }
      }
    }

    PetscCall(VecRestoreArrayRead(VecLow, &v1));
    if (VecLow != VecHigh) PetscCall(VecRestoreArrayRead(VecHigh, &v2));
    if (V != VecLow && V != VecHigh) PetscCall(VecRestoreArrayRead(V, &v));
    if (D != VecLow && D != VecHigh && D != V) PetscCall(VecRestoreArrayRead(D, &d));
  }
  PetscCall(ISCreateGeneral(PetscObjectComm((PetscObject)V), n_vm, vm, PETSC_OWN_POINTER, S));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  VecISAXPY - Adds a reduced vector to the appropriate elements of a full-space vector.
  vfull[is[i]] += alpha*vreduced[i]

  Logically Collective

  Input Parameters:
+ vfull    - the full-space vector
. is       - the index set for the reduced space
. alpha    - the scalar coefficient
- vreduced - the reduced-space vector

  Output Parameter:
. vfull - the sum of the full-space vector and reduced-space vector

  Level: advanced

  Notes:
  The index set identifies entries in the global vector.
  Negative indices are skipped; indices outside the ownership range of `vfull` will raise an error.

.seealso: `VecISCopy()`, `VecISSet()`, `VecAXPY()`
@*/
PetscErrorCode VecISAXPY(Vec vfull, IS is, PetscScalar alpha, Vec vreduced)
{
  PetscInt  nfull, nreduced;
  PetscBool sorted = PETSC_FALSE;

  PetscFunctionBegin;
  PetscValidHeaderSpecific(vfull, VEC_CLASSID, 1);
  PetscValidHeaderSpecific(is, IS_CLASSID, 2);
  PetscCheckSameComm(vfull, 1, is, 2);
  PetscValidLogicalCollectiveScalar(vfull, alpha, 3);
  PetscValidHeaderSpecific(vreduced, VEC_CLASSID, 4);
  PetscCall(ISGetSize(is, &nfull));
  if (!nfull) PetscFunctionReturn(PETSC_SUCCESS);
  PetscCall(VecGetSize(vfull, &nfull));
  PetscCall(VecGetSize(vreduced, &nreduced));
  if (nfull == nreduced) PetscCall(ISGetInfo(is, IS_SORTED, IS_GLOBAL, PETSC_TRUE, &sorted));
  if (sorted == PETSC_TRUE) PetscCall(VecAXPY(vfull, alpha, vreduced));
  else {
    PetscScalar       *y;
    const PetscScalar *x;
    PetscInt           i, n, m, rstart, rend;
    const PetscInt    *id;

    PetscCall(VecGetArray(vfull, &y));
    PetscCall(VecGetArrayRead(vreduced, &x));
    PetscCall(ISGetIndices(is, &id));
    PetscCall(ISGetLocalSize(is, &n));
    PetscCall(VecGetLocalSize(vreduced, &m));
    PetscCheck(m == n, PETSC_COMM_SELF, PETSC_ERR_SUP, "IS local length %" PetscInt_FMT " not equal to Vec local length %" PetscInt_FMT, n, m);
    PetscCall(VecGetOwnershipRange(vfull, &rstart, &rend));
    y = PetscSafePointerPlusOffset(y, -rstart);
    for (i = 0; i < n; ++i) {
      if (id[i] < 0) continue;
      PetscCheck(id[i] >= rstart && id[i] < rend, PETSC_COMM_SELF, PETSC_ERR_SUP, "Only owned values supported");
      y[id[i]] += alpha * x[i];
    }
    y = PetscSafePointerPlusOffset(y, rstart);
    PetscCall(ISRestoreIndices(is, &id));
    PetscCall(VecRestoreArray(vfull, &y));
    PetscCall(VecRestoreArrayRead(vreduced, &x));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  VecISCopy - Copies between a reduced vector and the appropriate elements of a full-space vector.

  Logically Collective

  Input Parameters:
+ vfull    - the full-space vector
. is       - the index set for the reduced space
. mode     - the direction of copying, `SCATTER_FORWARD` or `SCATTER_REVERSE`
- vreduced - the reduced-space vector

  Output Parameter:
. vfull - the sum of the full-space vector and reduced-space vector

  Level: advanced

  Notes:
  The index set identifies entries in the global vector.
  Negative indices are skipped; indices outside the ownership range of `vfull` will raise an error.
.vb
    mode == SCATTER_FORWARD: vfull[is[i]] = vreduced[i]
    mode == SCATTER_REVERSE: vreduced[i] = vfull[is[i]]
.ve

.seealso: `VecISSet()`, `VecISAXPY()`, `VecCopy()`
@*/
PetscErrorCode VecISCopy(Vec vfull, IS is, ScatterMode mode, Vec vreduced)
{
  PetscInt  nfull, nreduced;
  PetscBool sorted = PETSC_FALSE;

  PetscFunctionBegin;
  PetscValidHeaderSpecific(vfull, VEC_CLASSID, 1);
  PetscValidHeaderSpecific(is, IS_CLASSID, 2);
  PetscCheckSameComm(vfull, 1, is, 2);
  PetscValidLogicalCollectiveEnum(vfull, mode, 3);
  PetscValidHeaderSpecific(vreduced, VEC_CLASSID, 4);
  PetscCall(ISGetSize(is, &nfull));
  if (!nfull) PetscFunctionReturn(PETSC_SUCCESS);
  PetscCall(VecGetSize(vfull, &nfull));
  PetscCall(VecGetSize(vreduced, &nreduced));
  if (nfull == nreduced) PetscCall(ISGetInfo(is, IS_SORTED, IS_GLOBAL, PETSC_TRUE, &sorted));
  if (sorted == PETSC_TRUE) {
    if (mode == SCATTER_FORWARD) {
      PetscCall(VecCopy(vreduced, vfull));
    } else {
      PetscCall(VecCopy(vfull, vreduced));
    }
  } else {
    const PetscInt *id;
    PetscInt        i, n, m, rstart, rend;

    PetscCall(ISGetIndices(is, &id));
    PetscCall(ISGetLocalSize(is, &n));
    PetscCall(VecGetLocalSize(vreduced, &m));
    PetscCall(VecGetOwnershipRange(vfull, &rstart, &rend));
    PetscCheck(m == n, PETSC_COMM_SELF, PETSC_ERR_SUP, "IS local length %" PetscInt_FMT " not equal to Vec local length %" PetscInt_FMT, n, m);
    if (mode == SCATTER_FORWARD) {
      PetscScalar       *y;
      const PetscScalar *x;

      PetscCall(VecGetArray(vfull, &y));
      PetscCall(VecGetArrayRead(vreduced, &x));
      y = PetscSafePointerPlusOffset(y, -rstart);
      for (i = 0; i < n; ++i) {
        if (id[i] < 0) continue;
        PetscCheck(id[i] >= rstart && id[i] < rend, PETSC_COMM_SELF, PETSC_ERR_SUP, "Only owned values supported");
        y[id[i]] = x[i];
      }
      y = PetscSafePointerPlusOffset(y, rstart);
      PetscCall(VecRestoreArrayRead(vreduced, &x));
      PetscCall(VecRestoreArray(vfull, &y));
    } else if (mode == SCATTER_REVERSE) {
      PetscScalar       *x;
      const PetscScalar *y;

      PetscCall(VecGetArrayRead(vfull, &y));
      PetscCall(VecGetArray(vreduced, &x));
      for (i = 0; i < n; ++i) {
        if (id[i] < 0) continue;
        PetscCheck(id[i] >= rstart && id[i] < rend, PETSC_COMM_SELF, PETSC_ERR_SUP, "Only owned values supported");
        x[i] = y[id[i] - rstart];
      }
      PetscCall(VecRestoreArray(vreduced, &x));
      PetscCall(VecRestoreArrayRead(vfull, &y));
    } else SETERRQ(PetscObjectComm((PetscObject)vfull), PETSC_ERR_ARG_WRONG, "Only forward or reverse modes are legal");
    PetscCall(ISRestoreIndices(is, &id));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  ISComplementVec - Creates the complement of the index set relative to a layout defined by a `Vec`

  Collective

  Input Parameters:
+ S - a PETSc `IS`
- V - the reference vector space

  Output Parameter:
. T - the complement of S

  Level: advanced

.seealso: `IS`, `Vec`, `ISCreateGeneral()`
@*/
PetscErrorCode ISComplementVec(IS S, Vec V, IS *T)
{
  PetscInt start, end;

  PetscFunctionBegin;
  PetscCall(VecGetOwnershipRange(V, &start, &end));
  PetscCall(ISComplement(S, start, end, T));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  VecISSet - Sets the elements of a vector, specified by an index set, to a constant

  Logically Collective

  Input Parameters:
+ V - the vector
. S - index set for the locations in the vector
- c - the constant

  Level: advanced

  Notes:
  The index set identifies entries in the global vector.
  Negative indices are skipped; indices outside the ownership range of V will raise an error.

.seealso: `VecISCopy()`, `VecISAXPY()`, `VecISShift()`, `VecSet()`
@*/
PetscErrorCode VecISSet(Vec V, IS S, PetscScalar c)
{
  PetscInt        nloc, low, high, i;
  const PetscInt *s;
  PetscScalar    *v;

  PetscFunctionBegin;
  PetscValidHeaderSpecific(V, VEC_CLASSID, 1);
  PetscValidHeaderSpecific(S, IS_CLASSID, 2);
  PetscCheckSameComm(V, 1, S, 2);
  PetscCall(ISGetSize(S, &nloc));
  if (nloc) {
    PetscCall(VecGetOwnershipRange(V, &low, &high));
    PetscCall(ISGetLocalSize(S, &nloc));
    PetscCall(ISGetIndices(S, &s));
    PetscCall(VecGetArray(V, &v));
    for (i = 0; i < nloc; ++i) {
      if (s[i] < 0) continue;
      PetscCheck(s[i] >= low && s[i] < high, PETSC_COMM_SELF, PETSC_ERR_SUP, "Only owned values supported");
      v[s[i] - low] = c;
    }
    PetscCall(ISRestoreIndices(S, &s));
    PetscCall(VecRestoreArray(V, &v));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  VecISShift - Shifts the elements of a vector, specified by an index set, by a constant

  Logically Collective

  Input Parameters:
+ V - the vector
. S - index set for the locations in the vector
- c - the constant

  Level: advanced

  Notes:
  The index set identifies entries in the global vector.
  Negative indices are skipped; indices outside the ownership range of V will raise an error.

.seealso: `VecISCopy()`, `VecISAXPY()`, `VecISSet()`, `VecShift()`
@*/
PetscErrorCode VecISShift(Vec V, IS S, PetscScalar c)
{
  PetscInt        nloc, low, high, i;
  const PetscInt *s;
  PetscScalar    *v;

  PetscFunctionBegin;
  PetscValidHeaderSpecific(V, VEC_CLASSID, 1);
  PetscValidHeaderSpecific(S, IS_CLASSID, 2);
  PetscCheckSameComm(V, 1, S, 2);
  PetscCall(ISGetSize(S, &nloc));
  if (nloc) {
    PetscCall(VecGetOwnershipRange(V, &low, &high));
    PetscCall(ISGetLocalSize(S, &nloc));
    PetscCall(ISGetIndices(S, &s));
    PetscCall(VecGetArray(V, &v));
    for (i = 0; i < nloc; ++i) {
      if (s[i] < 0) continue;
      PetscCheck(s[i] >= low && s[i] < high, PETSC_COMM_SELF, PETSC_ERR_SUP, "Only owned values supported");
      v[s[i] - low] += c;
    }
    PetscCall(ISRestoreIndices(S, &s));
    PetscCall(VecRestoreArray(V, &v));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  VecBoundGradientProjection - Projects vector according to this definition.
  If XL[i] < X[i] < XU[i], then GP[i] = G[i];
  If X[i] <= XL[i], then GP[i] = min(G[i],0);
  If X[i] >= XU[i], then GP[i] = max(G[i],0);

  Input Parameters:
+ G  - current gradient vector
. X  - current solution vector with XL[i] <= X[i] <= XU[i]
. XL - lower bounds
- XU - upper bounds

  Output Parameter:
. GP - gradient projection vector

  Level: advanced

  Note:
  `GP` may be the same vector as `G`

  For complex numbers only the real part is used in the bounds.

.seealso: `Vec`
@*/
PetscErrorCode VecBoundGradientProjection(Vec G, Vec X, Vec XL, Vec XU, Vec GP)
{
  PetscInt           n, i;
  const PetscScalar *xptr, *xlptr, *xuptr;
  PetscScalar       *gptr, *gpptr;
  PetscScalar        xval, gpval;

  /* Project variables at the lower and upper bound */
  PetscFunctionBegin;
  PetscValidHeaderSpecific(G, VEC_CLASSID, 1);
  PetscValidHeaderSpecific(X, VEC_CLASSID, 2);
  if (XL != NULL) PetscValidHeaderSpecific(XL, VEC_CLASSID, 3);
  if (XU != NULL) PetscValidHeaderSpecific(XU, VEC_CLASSID, 4);
  PetscValidHeaderSpecific(GP, VEC_CLASSID, 5);
  if (XL == NULL && XU == NULL) {
    PetscCall(VecCopy(G, GP));
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  PetscCall(VecGetLocalSize(X, &n));

  PetscCall(VecGetArrayRead(X, &xptr));
  PetscCall(VecGetArrayRead(XL, &xlptr));
  PetscCall(VecGetArrayRead(XU, &xuptr));
  PetscCall(VecGetArrayPair(G, GP, &gptr, &gpptr));

  for (i = 0; i < n; ++i) {
    gpval = gptr[i];
    xval  = xptr[i];
    if (PetscRealPart(gpval) > 0.0 && PetscRealPart(xval) <= PetscRealPart(xlptr[i])) {
      gpval = 0.0;
    } else if (PetscRealPart(gpval) < 0.0 && PetscRealPart(xval) >= PetscRealPart(xuptr[i])) {
      gpval = 0.0;
    }
    gpptr[i] = gpval;
  }

  PetscCall(VecRestoreArrayRead(X, &xptr));
  PetscCall(VecRestoreArrayRead(XL, &xlptr));
  PetscCall(VecRestoreArrayRead(XU, &xuptr));
  PetscCall(VecRestoreArrayPair(G, GP, &gptr, &gpptr));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  VecStepMaxBounded - See below

  Collective

  Input Parameters:
+ X  - vector with no negative entries
. XL - lower bounds
. XU - upper bounds
- DX - step direction, can have negative, positive or zero entries

  Output Parameter:
. stepmax - minimum value so that X[i] + stepmax*DX[i] <= XL[i]  or  XU[i] <= X[i] + stepmax*DX[i]

  Level: intermediate

.seealso: `Vec`
@*/
PetscErrorCode VecStepMaxBounded(Vec X, Vec DX, Vec XL, Vec XU, PetscReal *stepmax)
{
  PetscInt           i, nn;
  const PetscScalar *xx, *dx, *xl, *xu;

  PetscFunctionBegin;
  PetscValidHeaderSpecific(X, VEC_CLASSID, 1);
  PetscValidHeaderSpecific(DX, VEC_CLASSID, 2);
  PetscValidHeaderSpecific(XL, VEC_CLASSID, 3);
  PetscValidHeaderSpecific(XU, VEC_CLASSID, 4);

  *stepmax = 0;
  PetscCall(VecGetArrayRead(X, &xx));
  PetscCall(VecGetArrayRead(XL, &xl));
  PetscCall(VecGetArrayRead(XU, &xu));
  PetscCall(VecGetArrayRead(DX, &dx));
  PetscCall(VecGetLocalSize(X, &nn));
  for (i = 0; i < nn; i++) {
    if (PetscRealPart(dx[i]) > 0) {
      *stepmax = PetscMax(*stepmax, PetscRealPart((xu[i] - xx[i]) / dx[i]));
    } else if (PetscRealPart(dx[i]) < 0) {
      *stepmax = PetscMax(*stepmax, PetscRealPart((xl[i] - xx[i]) / dx[i]));
    }
  }
  PetscCall(VecRestoreArrayRead(X, &xx));
  PetscCall(VecRestoreArrayRead(XL, &xl));
  PetscCall(VecRestoreArrayRead(XU, &xu));
  PetscCall(VecRestoreArrayRead(DX, &dx));
  PetscCallMPI(MPIU_Allreduce(MPI_IN_PLACE, stepmax, 1, MPIU_REAL, MPIU_MAX, PetscObjectComm((PetscObject)X)));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  VecStepBoundInfo - See below

  Collective

  Input Parameters:
+ X  - vector with no negative entries
. XL - lower bounds
. XU - upper bounds
- DX - step direction, can have negative, positive or zero entries

  Output Parameters:
+ boundmin - (may be `NULL` this it is not computed) maximum value so that   XL[i] <= X[i] + boundmax*DX[i] <= XU[i]
. wolfemin - (may be `NULL` this it is not computed)
- boundmax - (may be `NULL` this it is not computed) minimum value so that X[i] + boundmax*DX[i] <= XL[i]  or  XU[i] <= X[i] + boundmax*DX[i]

  Level: advanced

  Note:
  For complex numbers only compares the real part

.seealso: `Vec`
@*/
PetscErrorCode VecStepBoundInfo(Vec X, Vec DX, Vec XL, Vec XU, PetscReal *boundmin, PetscReal *wolfemin, PetscReal *boundmax)
{
  PetscInt           n, i;
  const PetscScalar *x, *xl, *xu, *dx;
  PetscReal          t, localmin, localwolfemin, localmax;
  PetscReal         *min  = boundmin != NULL ? boundmin : &localmin;
  PetscReal         *wmin = wolfemin != NULL ? wolfemin : &localwolfemin;
  PetscReal         *max  = boundmax != NULL ? boundmax : &localmax;
  MPI_Comm           comm;

  PetscFunctionBegin;
  PetscValidHeaderSpecific(X, VEC_CLASSID, 1);
  PetscValidHeaderSpecific(XL, VEC_CLASSID, 3);
  PetscValidHeaderSpecific(XU, VEC_CLASSID, 4);
  PetscValidHeaderSpecific(DX, VEC_CLASSID, 2);

  *min  = PETSC_INFINITY;
  *wmin = PETSC_INFINITY;
  *max  = -1;
  PetscCall(VecGetArrayRead(X, &x));
  PetscCall(VecGetArrayRead(XL, &xl));
  PetscCall(VecGetArrayRead(XU, &xu));
  PetscCall(VecGetArrayRead(DX, &dx));
  PetscCall(VecGetLocalSize(X, &n));
  for (i = 0; i < n; ++i) {
    if (PetscRealPart(dx[i]) > 0 && PetscRealPart(xu[i]) < PETSC_INFINITY) {
      t    = PetscRealPart((xu[i] - x[i]) / dx[i]);
      *min = PetscMin(t, *min);
      if (*min > 0) *wmin = PetscMin(t, *wmin);
      *max = PetscMax(t, *max);
    } else if (PetscRealPart(dx[i]) < 0 && PetscRealPart(xl[i]) > PETSC_NINFINITY) {
      t    = PetscRealPart((xl[i] - x[i]) / dx[i]);
      *min = PetscMin(t, *min);
      if (*min > 0) *wmin = PetscMin(t, *wmin);
      *max = PetscMax(t, *max);
    }
  }

  PetscCall(VecRestoreArrayRead(X, &x));
  PetscCall(VecRestoreArrayRead(XL, &xl));
  PetscCall(VecRestoreArrayRead(XU, &xu));
  PetscCall(VecRestoreArrayRead(DX, &dx));
  PetscCall(PetscObjectGetComm((PetscObject)X, &comm));

  if (boundmin != NULL) {
    PetscCallMPI(MPIU_Allreduce(MPI_IN_PLACE, boundmin, 1, MPIU_REAL, MPIU_MIN, comm));
    PetscCall(PetscInfo(X, "Step Bound Info: Closest Bound: %20.19e\n", (double)*boundmin));
  }
  if (wolfemin != NULL) {
    PetscCallMPI(MPIU_Allreduce(MPI_IN_PLACE, wolfemin, 1, MPIU_REAL, MPIU_MIN, comm));
    PetscCall(PetscInfo(X, "Step Bound Info: Wolfe: %20.19e\n", (double)*wolfemin));
  }
  if (boundmax != NULL) {
    PetscCallMPI(MPIU_Allreduce(MPI_IN_PLACE, boundmax, 1, MPIU_REAL, MPIU_MAX, comm));
    if (*boundmax < 0) *boundmax = PETSC_INFINITY;
    PetscCall(PetscInfo(X, "Step Bound Info: Max: %20.19e\n", (double)*boundmax));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  VecStepMax - Returns the largest value so that x[i] + step*DX[i] >= 0 for all i

  Collective

  Input Parameters:
+ X  - vector with no negative entries
- DX - a step direction, can have negative, positive or zero entries

  Output Parameter:
. step - largest value such that x[i] + step*DX[i] >= 0 for all i

  Level: advanced

  Note:
  For complex numbers only compares the real part

.seealso: `Vec`
@*/
PetscErrorCode VecStepMax(Vec X, Vec DX, PetscReal *step)
{
  PetscInt           i, nn;
  const PetscScalar *xx, *dx;

  PetscFunctionBegin;
  PetscValidHeaderSpecific(X, VEC_CLASSID, 1);
  PetscValidHeaderSpecific(DX, VEC_CLASSID, 2);

  *step = PETSC_INFINITY;
  PetscCall(VecGetLocalSize(X, &nn));
  PetscCall(VecGetArrayRead(X, &xx));
  PetscCall(VecGetArrayRead(DX, &dx));
  for (i = 0; i < nn; ++i) {
    PetscCheck(PetscRealPart(xx[i]) >= 0, PETSC_COMM_SELF, PETSC_ERR_ARG_OUTOFRANGE, "Vector must be positive");
    if (PetscRealPart(dx[i]) < 0) *step = PetscMin(*step, PetscRealPart(-xx[i] / dx[i]));
  }
  PetscCall(VecRestoreArrayRead(X, &xx));
  PetscCall(VecRestoreArrayRead(DX, &dx));
  PetscCallMPI(MPIU_Allreduce(MPI_IN_PLACE, step, 1, MPIU_REAL, MPIU_MIN, PetscObjectComm((PetscObject)X)));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  VecPow - Replaces each component of a vector by $x_i^p$

  Logically Collective

  Input Parameters:
+ v - the vector
- p - the exponent to use on each element

  Level: intermediate

  Note:
  This handles negative values, in infinity, and NaN in the expected IEEE floating pointing manner. For example, the square root of a negative real number is NaN
  and 1/0.0 is infinity.

.seealso: `Vec`
@*/
PetscErrorCode VecPow(Vec v, PetscScalar p)
{
  PetscInt     n, i;
  PetscScalar *v1;

  PetscFunctionBegin;
  PetscValidHeaderSpecific(v, VEC_CLASSID, 1);

  PetscCall(VecGetArray(v, &v1));
  PetscCall(VecGetLocalSize(v, &n));

  if (1.0 == p) {
  } else if (-1.0 == p) {
    for (i = 0; i < n; ++i) v1[i] = 1.0 / v1[i];
  } else if (0.0 == p) {
    for (i = 0; i < n; ++i) {
      /*  Not-a-number left alone
          Infinity set to one  */
      if (PetscIsNanScalar(v1[i]) == PETSC_FALSE) v1[i] = 1.0;
    }
  } else if (0.5 == p) {
    for (i = 0; i < n; ++i) v1[i] = PetscSqrtScalar(v1[i]);
  } else if (-0.5 == p) {
    for (i = 0; i < n; ++i) v1[i] = 1.0 / PetscSqrtScalar(v1[i]);
  } else if (2.0 == p) {
    for (i = 0; i < n; ++i) v1[i] *= v1[i];
  } else if (-2.0 == p) {
    for (i = 0; i < n; ++i) v1[i] = 1.0 / (v1[i] * v1[i]);
  } else {
    for (i = 0; i < n; ++i) v1[i] = PetscPowScalar(v1[i], p);
  }
  PetscCall(VecRestoreArray(v, &v1));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  VecMedian - Computes the componentwise median of three vectors
  and stores the result in this vector.  Used primarily for projecting
  a vector within upper and lower bounds.

  Logically Collective

  Input Parameters:
+ Vec1 - The first vector
. Vec2 - The second vector
- Vec3 - The third vector

  Output Parameter:
. VMedian - The median vector (this can be any one of the input vectors)

  Level: advanced

.seealso: `Vec`
@*/
PetscErrorCode VecMedian(Vec Vec1, Vec Vec2, Vec Vec3, Vec VMedian)
{
  PetscInt           i, n, low1, high1;
  const PetscScalar *v1, *v2, *v3;
  PetscScalar       *vmed;

  PetscFunctionBegin;
  if (Vec1 != NULL) PetscValidHeaderSpecific(Vec1, VEC_CLASSID, 1);
  PetscValidHeaderSpecific(Vec2, VEC_CLASSID, 2);
  if (Vec3 != NULL) PetscValidHeaderSpecific(Vec3, VEC_CLASSID, 3);
  PetscValidHeaderSpecific(VMedian, VEC_CLASSID, 4);

  if (Vec1 == NULL && Vec3 == NULL) {
    PetscCall(VecCopy(Vec2, VMedian));
    PetscFunctionReturn(PETSC_SUCCESS);
  }
  if (Vec1 == Vec2 || Vec1 == Vec3) {
    PetscCall(VecCopy(Vec1, VMedian));
    PetscFunctionReturn(PETSC_SUCCESS);
  }
  if (Vec2 == Vec3) {
    PetscCall(VecCopy(Vec2, VMedian));
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  /* Assert that Vec1 != Vec2 and Vec2 != Vec3 */
  PetscValidType(Vec1, 1);
  PetscValidType(Vec2, 2);
  PetscValidType(Vec3, 3);
  PetscValidType(VMedian, 4);
  PetscCheckSameComm(Vec1, 1, Vec2, 2);
  PetscCheckSameComm(Vec1, 1, Vec3, 3);
  PetscCheckSameComm(Vec1, 1, VMedian, 4);
  VecCheckSameSize(Vec1, 1, Vec2, 2);
  VecCheckSameSize(Vec1, 1, Vec3, 3);
  VecCheckSameSize(Vec1, 1, VMedian, 4);

  PetscCall(VecGetOwnershipRange(Vec1, &low1, &high1));
  PetscCall(VecGetLocalSize(Vec1, &n));
  if (n > 0) {
    PetscCall(VecGetArray(VMedian, &vmed));
    if (Vec1 != VMedian) {
      PetscCall(VecGetArrayRead(Vec1, &v1));
    } else {
      v1 = vmed;
    }
    if (Vec2 != VMedian) {
      PetscCall(VecGetArrayRead(Vec2, &v2));
    } else {
      v2 = vmed;
    }
    if (Vec3 != VMedian) {
      PetscCall(VecGetArrayRead(Vec3, &v3));
    } else {
      v3 = vmed;
    }

    for (i = 0; i < n; ++i) vmed[i] = PetscMax(PetscMax(PetscMin(PetscRealPart(v1[i]), PetscRealPart(v2[i])), PetscMin(PetscRealPart(v1[i]), PetscRealPart(v3[i]))), PetscMin(PetscRealPart(v2[i]), PetscRealPart(v3[i])));

    PetscCall(VecRestoreArray(VMedian, &vmed));
    if (VMedian != Vec1) PetscCall(VecRestoreArrayRead(Vec1, &v1));
    if (VMedian != Vec2) PetscCall(VecRestoreArrayRead(Vec2, &v2));
    if (VMedian != Vec3) PetscCall(VecRestoreArrayRead(Vec3, &v3));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}
