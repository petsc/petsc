#include <petsc/private/dmpleximpl.h> /*I      "petscdmplex.h"   I*/

/*@
  DMPlexGetPolytopeParameterizations - Return the number of unique parameterizations of a specific cell type

  Not Collective; No Fortran support

  Input Parameters:
+ dm - The `DMPLEX`
- ct - The cell type to get parameterizations for

  Output Parameters:
+ num_parameterizations - Number of unique parameterizations of the cell type
- parameterizations     - Array of the parameters for each unique cell type variant and its respective count, interleaved as [p0, c0, p1, c1, ...] in increasing order of the parameter, size is `2 * num_parameterizations`, may be `NULL`

  Level: advanced

  Notes:
  Currently only valid for cell types whose parameterization is the same as the cone size.

  For `DM_POLYTOPE_NGON`, the parameter corresponds to the number of vertices or edges (both are the same value).

  Return `parameterizations` with `DMPlexRestorePolytopeParameterizations()`.

.seealso: [](ch_unstructured), `DM`, `DMPLEX`, `DM_POLYTOPE_NGON`, `DMPlexRestorePolytopeParameterizations()`
@*/
PetscErrorCode DMPlexGetPolytopeParameterizations(DM dm, DMPolytopeType ct, PetscInt *num_parameterizations, const PetscInt *parameterizations[])
{
  PetscInt   ctstart, ctend, array_size;
  PetscInt   num_params = 0;
  PetscInt  *params;
  PetscHMapI table;

  PetscFunctionBegin;
  PetscValidHeaderSpecific(dm, DM_CLASSID, 1);
  PetscAssertPointer(num_parameterizations, 3);
  PetscCall(DMPlexGetCellTypeStratum(dm, ct, &ctstart, &ctend));
  if (ctstart < 0) {
    *num_parameterizations = 0;
    if (parameterizations != NULL) *parameterizations = NULL;
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  PetscCall(PetscHMapICreateWithSize(10, &table));
  for (PetscInt p = ctstart; p < ctend; p++) {
    PetscInt       cone_size;
    DMPolytopeType p_ct;

    PetscCall(DMPlexGetCellType(dm, p, &p_ct));
    if (p_ct != ct) continue;
    // cone size is the number of edges (if interpolated) or vertices, which are the same number either way
    PetscCall(DMPlexGetConeSize(dm, p, &cone_size));
    PetscCall(PetscHMapISetWithMode(table, cone_size, 1, ADD_VALUES));
  }

  PetscCall(PetscHMapIGetSize(table, &num_params));
  array_size = 2 * num_params;
  PetscCall(DMGetWorkArray(dm, array_size, MPIU_INT, &params));
  {
    PetscInt *keys, *vals;
    PetscInt  offset_dummy = 0;

    PetscCall(PetscCalloc2(num_params, &keys, num_params, &vals));
    PetscCall(PetscHMapIGetPairs(table, &offset_dummy, keys, vals));
    PetscCall(PetscSortIntWithArray(num_params, keys, vals));
    for (PetscInt i = 0; i < num_params; i++) {
      params[i * 2 + 0] = keys[i];
      params[i * 2 + 1] = vals[i];
    }
    PetscCall(PetscFree2(keys, vals));
  }
  PetscCall(PetscHMapIDestroy(&table));

  *num_parameterizations = num_params;
  if (parameterizations != NULL) *parameterizations = params;
  else PetscCall(DMRestoreWorkArray(dm, array_size, MPIU_INT, &params));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  DMPlexRestorePolytopeParameterizations - Restore the array returned by `DMPlexGetPolytopeParameterizations()`

  Not Collective; No Fortran support

  Input Parameters:
+ dm                    - The `DMPLEX`
. ct                    - The cell type to get parameterizations for
. num_parameterizations - Number of unique parameterizations of the cell type
- parameterizations     - Pointer obtained from `DMPlexGetPolytopeParameterizations()`

  Level: advanced

.seealso: [](ch_unstructured), `DM`, `DMPLEX`, `DM_POLYTOPE_NGON`, `DMPlexGetPolytopeParameterizations()`
@*/
PetscErrorCode DMPlexRestorePolytopeParameterizations(DM dm, DMPolytopeType ct, PetscInt *num_parameterizations, const PetscInt *parameterizations[])
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(dm, DM_CLASSID, 1);
  if (parameterizations != NULL) PetscCall(DMRestoreWorkArray(dm, -1, MPIU_INT, parameterizations));
  if (num_parameterizations != NULL) *num_parameterizations = 0;
  PetscFunctionReturn(PETSC_SUCCESS);
}
