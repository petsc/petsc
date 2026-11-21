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

// Retrieve orientation struct for NGON if it's been built, otherwise build it
static inline PetscErrorCode DMPolytopeGetOrientationNgon_Private(PetscInt coneSize, DMPolytopeOrientation *ornt)
{
  DMPolytopeOrientation _ornt = DMPolytopeParameterizedOrientations;

  PetscFunctionBegin;
  while (_ornt != NULL && !(_ornt->ct == DM_POLYTOPE_NGON && _ornt->param == coneSize)) _ornt = _ornt->next;
  if (_ornt == NULL) {
    /* If r_j is a rotation and s is a flip, then
       o = 0 -> r_0 (identity)
       o > 0 -> r_o (pure rotations)
       o < 0 -> r_(-o - 1) s (rotations followed by a flip) */
    DMPolytopeOrientation new_ornt;
    PetscInt              num_arrangements = 2 * coneSize;

    PetscCall(DMInitializePackage()); // Registers DMPolytopeParameterizedOrientationsDestroy_Private() with PetscFinalize()
    PetscCall(PetscNew(&new_ornt));
    new_ornt->ct    = DM_POLYTOPE_NGON;
    new_ornt->param = coneSize;
    PetscCall(PetscCalloc2(num_arrangements * (2 * coneSize), &new_ornt->arrangements, num_arrangements * coneSize, &new_ornt->vertex_arrangements));
    for (PetscInt o_idx = 0; o_idx < 2 * coneSize; o_idx++) {
      PetscInt       o            = o_idx - coneSize;
      PetscInt       start_edge   = o >= 0 ? o : PetscModuloInt(coneSize - 2 + (-o), coneSize);
      PetscInt       start_vertex = o >= 0 ? o : (-o) - 1;
      const PetscInt sign         = o >= 0 ? 1 : -1;
      const PetscInt orient       = o >= 0 ? 0 : -1;
      PetscInt      *o_arr        = &new_ornt->arrangements[o_idx * (2 * coneSize)];
      PetscInt      *o_vert       = &new_ornt->vertex_arrangements[o_idx * coneSize];

      for (PetscInt s = 0; s < coneSize; s++) {
        o_arr[s * 2 + 0] = PetscModuloInt(start_edge, coneSize);
        o_arr[s * 2 + 1] = orient;
        start_edge += sign;

        o_vert[s] = PetscModuloInt(start_vertex, coneSize);
        start_vertex += sign;
      }
    }
    new_ornt->next                      = DMPolytopeParameterizedOrientations;
    DMPolytopeParameterizedOrientations = new_ornt;
    _ornt                               = new_ornt;
  }
  *ornt = _ornt;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  DMPolytopeTypeParameterizedGetArrangement - Get the arrangement of the cone for a cell type in a specific orientation

  Not Collective; No Fortran support

  Input Parameters:
+ ct    - Polytope to get arrangements for
. param - Parameter for parameterized cell types (e.g. `DM_POLYTOPE_NGON`), otherwise ignored
- o     - Orientation to get arrangements of

  Output Parameter:
. arrangement - The points and point orientations of the cone of `ct` in the `o` orientation, interleaved as pairs [p0, o0, p1, o1, ...], size is 2 * `DMPolytopeTypeParameterizedGetConeSize()`

  Level: advanced

  Notes:
  This is similar to `DMPolytopeTypeGetArrangement()`, but is also valid for parameterized cell types, such as `DM_POLYTOPE_NGON`.
  PETSc owns `arrangement`. Do not free it. It remains valid until `PetscFinalize()`.

.seealso: [](ch_unstructured), `DM`, `DMPLEX`, `DM_POLYTOPE_NGON`, `DMPolytopeTypeParameterizedGetVertexArrangement()`, `DMPlexGetPolytopeParameterizations()`
@*/
PetscErrorCode DMPolytopeTypeParameterizedGetArrangement(DMPolytopeType ct, PetscInt param, PetscInt o, const PetscInt **arrangement)
{
  DMPolytopeOrientation ornt  = NULL;
  PetscInt              o_idx = o + param;

  PetscFunctionBeginHot;
  if (ct != DM_POLYTOPE_NGON) {
    *arrangement = DMPolytopeTypeGetArrangement(ct, o);
    PetscFunctionReturn(PETSC_SUCCESS);
  }
  PetscCall(DMPolytopeGetOrientationNgon_Private(param, &ornt));
  *arrangement = &ornt->arrangements[o_idx * (2 * param)];
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  DMPolytopeTypeParameterizedGetVertexArrangement - Get the arrangement of the vertices for a cell type in a specific orientation

  Not Collective; No Fortran support

  Input Parameters:
+ ct    - Polytope to get arrangements for
. param - Parameter for parameterized cell types (e.g. `DM_POLYTOPE_NGON`), otherwise ignored
- o     - Orientation to get arrangements of

  Output Parameter:
. arrangement - The vertex points of `ct` in the `o` orientation, size is `DMPolytopeTypeParameterizedGetNumVertices()`

  Level: advanced

  Notes:
  This is similar to `DMPolytopeTypeGetVertexArrangement()`, but is also valid for parameterized cell types, such as `DM_POLYTOPE_NGON`.
  PETSc owns `arrangement`. Do not free it. It remains valid until `PetscFinalize()`.

.seealso: [](ch_unstructured), `DM`, `DMPLEX`, `DM_POLYTOPE_NGON`, `DMPolytopeTypeParameterizedGetArrangement()`, `DMPlexGetPolytopeParameterizations()`
@*/
PetscErrorCode DMPolytopeTypeParameterizedGetVertexArrangement(DMPolytopeType ct, PetscInt param, PetscInt o, const PetscInt **arrangement)
{
  DMPolytopeOrientation ornt  = NULL;
  PetscInt              o_idx = o + param;

  PetscFunctionBeginHot;
  if (ct != DM_POLYTOPE_NGON) {
    *arrangement = DMPolytopeTypeGetVertexArrangement(ct, o);
    PetscFunctionReturn(PETSC_SUCCESS);
  }
  PetscCall(DMPolytopeGetOrientationNgon_Private(param, &ornt));
  *arrangement = &ornt->vertex_arrangements[o_idx * param];
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode DMPolytopeParameterizedOrientationsDestroy_Private(void)
{
  DMPolytopeOrientation ornt_list = DMPolytopeParameterizedOrientations;

  PetscFunctionBegin;
  while (ornt_list != NULL) {
    DMPolytopeOrientation next = ornt_list->next;

    PetscCall(PetscFree2(ornt_list->arrangements, ornt_list->vertex_arrangements));
    PetscCall(PetscFree(ornt_list));
    ornt_list = next;
  }
  DMPolytopeParameterizedOrientations = NULL;
  PetscFunctionReturn(PETSC_SUCCESS);
}
