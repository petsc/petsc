#include <petsc/private/dmpleximpl.h>  /*I      "petscdmplex.h"    I*/
#include <petsc/private/dmlabelimpl.h> /*I      "petscdmlabel.h"   I*/
#include <petscsf.h>

static PetscErrorCode DMPlexCellIsHybrid_Internal(DM dm, PetscInt p, PetscBool *isHybrid)
{
  DMPolytopeType ct;

  PetscFunctionBegin;
  PetscCall(DMPlexGetCellType(dm, p, &ct));
  switch (ct) {
  case DM_POLYTOPE_POINT_PRISM_TENSOR:
  case DM_POLYTOPE_SEG_PRISM_TENSOR:
  case DM_POLYTOPE_TRI_PRISM_TENSOR:
  case DM_POLYTOPE_QUAD_PRISM_TENSOR:
    *isHybrid = PETSC_TRUE;
    break;
  default:
    *isHybrid = PETSC_FALSE;
    break;
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode DMPlexGetTensorPrismBounds_Internal(DM dm, PetscInt dim, PetscInt *cStart, PetscInt *cEnd)
{
  DMLabel ctLabel;

  PetscFunctionBegin;
  if (cStart != NULL) *cStart = -1;
  if (cEnd != NULL) *cEnd = -1;
  PetscCall(DMPlexGetCellTypeLabel(dm, &ctLabel));
  switch (dim) {
  case 1:
    PetscCall(DMLabelGetStratumBounds(ctLabel, DM_POLYTOPE_POINT_PRISM_TENSOR, cStart, cEnd));
    break;
  case 2:
    PetscCall(DMLabelGetStratumBounds(ctLabel, DM_POLYTOPE_SEG_PRISM_TENSOR, cStart, cEnd));
    break;
  case 3:
    PetscCall(DMLabelGetStratumBounds(ctLabel, DM_POLYTOPE_TRI_PRISM_TENSOR, cStart, cEnd));
    if (*cStart < 0) PetscCall(DMLabelGetStratumBounds(ctLabel, DM_POLYTOPE_QUAD_PRISM_TENSOR, cStart, cEnd));
    break;
  default:
    PetscFunctionReturn(PETSC_SUCCESS);
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode DMPlexMarkBoundaryFaces_Internal(DM dm, PetscInt val, PetscInt cellHeight, DMLabel label, PetscBool missing_only)
{
  PetscInt           depth, pStart, pEnd, fStart, fEnd, f, supportSize, nroots = -1, nleaves = -1, defval;
  PetscSF            sf;
  const PetscSFNode *iremote = NULL;
  const PetscInt    *ilocal  = NULL;
  PetscInt          *leafData;

  PetscFunctionBegin;
  PetscCall(DMPlexGetChart(dm, &pStart, &pEnd));
  PetscCall(DMPlexGetDepth(dm, &depth));
  if (depth >= cellHeight + 1) {
    PetscCall(DMPlexGetHeightStratum(dm, cellHeight + 1, &fStart, &fEnd));
  } else {
    /* Note DMPlexGetHeightStratum() returns fStart, fEnd = pStart, pEnd */
    /* if height > depth, which is not what we want here.                */
    fStart = 0;
    fEnd   = 0;
  }
  PetscCall(DMLabelGetDefaultValue(label, &defval));
  PetscCall(PetscCalloc1(pEnd - pStart, &leafData));
  leafData = PetscSafePointerPlusOffset(leafData, -pStart);
  PetscCall(DMGetPointSF(dm, &sf));
  if (sf != NULL) PetscCall(PetscSFGetGraph(sf, &nroots, &nleaves, &ilocal, &iremote));
  if (sf != NULL && nroots >= 0) {
    PetscInt        cStart, cEnd, c, i;
    PetscInt       *rootData, *rootData1, *cellOwners, hasTwoSupportCells = -2;
    const PetscInt *support;
    PetscMPIInt     rank;

    PetscCallMPI(MPI_Comm_rank(PetscObjectComm((PetscObject)dm), &rank));
    PetscCall(DMPlexGetHeightStratum(dm, cellHeight, &cStart, &cEnd));
    PetscCall(PetscCalloc3(pEnd - pStart, &rootData, pEnd - pStart, &rootData1, cEnd - cStart, &cellOwners));
    rootData -= pStart;
    rootData1 -= pStart;
    for (c = cStart; c < cEnd; ++c) cellOwners[c - cStart] = rank;
    for (i = 0; i < nleaves; ++i) {
      c = ilocal != NULL ? ilocal[i] : i;
      if (c >= cStart && c < cEnd) cellOwners[c - cStart] = iremote[i].rank;
    }
    for (f = fStart; f < fEnd; ++f) {
      PetscCall(DMPlexGetSupportSize(dm, f, &supportSize));
      if (supportSize == 1) {
        PetscCall(DMPlexGetSupport(dm, f, &support));
        leafData[f] = cellOwners[support[0] - cStart];
      } else {
        /* TODO: When using DMForest, we could have a parent facet (a coarse facet)     */
        /*       supportSize of which alone does not tell us if it is an interior       */
        /*       facet or an exterior facet. Those facets can be identified by checking */
        /*       if they are in the parent tree. We should probably skip those parent   */
        /*       facets here, which will allow for including the following check, and   */
        /*       see if they are exterior facets or not afterwards by checking if the   */
        /*       children are exterior or not.                                          */
        /* PetscCheck(supportSize == 2, PETSC_COMM_SELF, PETSC_ERR_PLIB, "Invalid facet support size (%" PetscInt_FMT ") on facet (%" PetscInt_FMT ")", supportSize, f); */
        leafData[f] = hasTwoSupportCells; /* some negative PetscInt */
      }
      rootData[f]  = leafData[f];
      rootData1[f] = leafData[f];
    }
    PetscCall(PetscSFReduceBegin(sf, MPIU_INT, leafData, rootData, MPI_MIN));
    PetscCall(PetscSFReduceBegin(sf, MPIU_INT, leafData, rootData1, MPI_MAX));
    PetscCall(PetscSFReduceEnd(sf, MPIU_INT, leafData, rootData, MPI_MIN));
    PetscCall(PetscSFReduceEnd(sf, MPIU_INT, leafData, rootData1, MPI_MAX));
    for (f = fStart; f < fEnd; ++f) {
      /* Store global support size of f.                                                    */
      /* Facet f is an interior facet if and only if one of the following two is satisfied: */
      /* 1. supportSize is 2 on some rank.                                                  */
      /* 2. supportSize is 1 on any rank that can see f, but f is on a partition boundary;  */
      /*    i.e., rootData[f] < rootData1[f].                                               */
      rootData[f] = (rootData[f] == hasTwoSupportCells || (rootData[f] < rootData1[f])) ? 2 : 1;
      leafData[f] = rootData[f];
    }
    PetscCall(PetscSFBcastBegin(sf, MPIU_INT, rootData, leafData, MPI_REPLACE));
    PetscCall(PetscSFBcastEnd(sf, MPIU_INT, rootData, leafData, MPI_REPLACE));
    rootData += pStart;
    rootData1 += pStart;
    PetscCall(PetscFree3(rootData, rootData1, cellOwners));
  } else {
    for (f = fStart; f < fEnd; ++f) {
      PetscCall(DMPlexGetSupportSize(dm, f, &supportSize));
      leafData[f] = supportSize;
    }
  }
  for (f = fStart; f < fEnd; ++f) {
    if (leafData[f] == 1) {
      if (val < 0) {
        PetscInt *closure = NULL;
        PetscInt  clSize, cl, cval;

        PetscAssert(missing_only == PETSC_FALSE, PETSC_COMM_SELF, PETSC_ERR_SUP, "Not implemented");
        PetscCall(DMPlexGetTransitiveClosure(dm, f, PETSC_TRUE, &clSize, &closure));
        for (cl = 0; cl < clSize * 2; cl += 2) {
          PetscCall(DMLabelGetValue(label, closure[cl], &cval));
          if (cval < 0) continue;
          PetscCall(DMLabelSetValue(label, f, cval));
          break;
        }
        if (cl == clSize * 2) PetscCall(DMLabelSetValue(label, f, 1));
        PetscCall(DMPlexRestoreTransitiveClosure(dm, f, PETSC_TRUE, &clSize, &closure));
      } else {
        if (missing_only == PETSC_TRUE) {
          PetscInt fval;
          PetscCall(DMLabelGetValue(label, f, &fval));
          if (fval != defval) PetscCall(DMLabelClearValue(label, f, fval));
          else PetscCall(DMLabelSetValue(label, f, val));
        } else {
          PetscCall(DMLabelSetValue(label, f, val));
        }
      }
    } else {
      /* TODO: See the above comment on DMForest */
      /* PetscCheck(leafData[f] == 2, PETSC_COMM_SELF, PETSC_ERR_PLIB, "Invalid facet support size (%" PetscInt_FMT ") on facet (%" PetscInt_FMT ")", leafData[f], f); */
    }
  }
  leafData = PetscSafePointerPlusOffset(leafData, pStart);
  PetscCall(PetscFree(leafData));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  DMPlexMarkBoundaryFaces - Mark all faces on the boundary

  Collective

  Input Parameters:
+ dm  - The original `DM`
- val - The marker value, or `PETSC_DETERMINE` to use some value in the closure (or 1 if none are found)

  Output Parameter:
. label - The `DMLabel` marking boundary faces with the given value

  Level: developer

  Note:
  This function will use the point `PetscSF` from the input `DM` and the ownership of the support cells to exclude points on the partition boundary from being marked. If you also wish to mark the partition boundary, you can use `DMSetPointSF()` to temporarily set it to `NULL`, and then reset it to the original object after the call.

  In DMForest there can be facets support sizes of which alone can not determine whether they are on the boundary. Currently, this function is not guaranteed to produce the correct result in such case.

.seealso: [](ch_unstructured), `DM`, `DMPLEX`, `DMLabelCreate()`, `DMCreateLabel()`
@*/
PetscErrorCode DMPlexMarkBoundaryFaces(DM dm, PetscInt val, DMLabel label)
{
  DM                     plex;
  DMPlexInterpolatedFlag flg;

  PetscFunctionBegin;
  PetscValidHeaderSpecific(dm, DM_CLASSID, 1);
  PetscCall(DMConvert(dm, DMPLEX, &plex));
  PetscCall(DMPlexIsInterpolated(plex, &flg));
  PetscCheck(flg == DMPLEX_INTERPOLATED_FULL, PETSC_COMM_SELF, PETSC_ERR_ARG_WRONG, "DM is not fully interpolated on this rank");
  PetscCall(DMPlexMarkBoundaryFaces_Internal(plex, val, 0, label, PETSC_FALSE));
  PetscCall(DMDestroy(&plex));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode DMPlexLabelComplete_Internal(DM dm, DMLabel label, PetscBool completeCells, PetscBool useCone)
{
  IS              valueIS;
  PetscSF         sfPoint;
  const PetscInt *values;
  PetscInt        numValues, v, cStart, cEnd, nroots;

  PetscFunctionBegin;
  PetscCall(DMLabelGetNumValues(label, &numValues));
  PetscCall(DMLabelGetValueIS(label, &valueIS));
  PetscCall(DMPlexGetHeightStratum(dm, 0, &cStart, &cEnd));
  PetscCall(ISGetIndices(valueIS, &values));
  for (v = 0; v < numValues; ++v) {
    IS              pointIS;
    const PetscInt *points;
    PetscInt        numPoints;

    PetscCall(DMLabelGetStratumSize(label, values[v], &numPoints));
    PetscCall(DMLabelGetStratumIS(label, values[v], &pointIS));
    PetscCall(ISGetIndices(pointIS, &points));
    for (PetscInt p = 0; p < numPoints; ++p) {
      PetscInt  q       = points[p];
      PetscInt *closure = NULL;
      PetscInt  closureSize;

      if (cStart <= q && q < cEnd && completeCells == PETSC_FALSE) { /* skip cells */
        continue;
      }
      PetscCall(DMPlexGetTransitiveClosure(dm, q, useCone, &closureSize, &closure));
      for (PetscInt c = 0; c < closureSize * 2; c += 2) PetscCall(DMLabelSetValue(label, closure[c], values[v]));
      PetscCall(DMPlexRestoreTransitiveClosure(dm, q, useCone, &closureSize, &closure));
    }
    PetscCall(ISRestoreIndices(pointIS, &points));
    PetscCall(ISDestroy(&pointIS));
  }
  PetscCall(ISRestoreIndices(valueIS, &values));
  PetscCall(ISDestroy(&valueIS));
  PetscCall(DMGetPointSF(dm, &sfPoint));
  PetscCall(PetscSFGetGraph(sfPoint, &nroots, NULL, NULL, NULL));
  if (nroots >= 0) {
    DMLabel         lblRoots, lblLeaves;
    IS              valueIS, pointIS;
    const PetscInt *values;
    PetscInt        numValues, v;

    /* Pull point contributions from remote leaves into local roots */
    PetscCall(DMLabelGather(label, sfPoint, &lblLeaves));
    PetscCall(DMLabelGetValueIS(lblLeaves, &valueIS));
    PetscCall(ISGetLocalSize(valueIS, &numValues));
    PetscCall(ISGetIndices(valueIS, &values));
    for (v = 0; v < numValues; ++v) {
      const PetscInt value = values[v];

      PetscCall(DMLabelGetStratumIS(lblLeaves, value, &pointIS));
      PetscCall(DMLabelInsertIS(label, pointIS, value));
      PetscCall(ISDestroy(&pointIS));
    }
    PetscCall(ISRestoreIndices(valueIS, &values));
    PetscCall(ISDestroy(&valueIS));
    PetscCall(DMLabelDestroy(&lblLeaves));
    /* Push point contributions from roots into remote leaves */
    PetscCall(DMLabelDistribute(label, sfPoint, &lblRoots));
    PetscCall(DMLabelGetValueIS(lblRoots, &valueIS));
    PetscCall(ISGetLocalSize(valueIS, &numValues));
    PetscCall(ISGetIndices(valueIS, &values));
    for (v = 0; v < numValues; ++v) {
      const PetscInt value = values[v];

      PetscCall(DMLabelGetStratumIS(lblRoots, value, &pointIS));
      PetscCall(DMLabelInsertIS(label, pointIS, value));
      PetscCall(ISDestroy(&pointIS));
    }
    PetscCall(ISRestoreIndices(valueIS, &values));
    PetscCall(ISDestroy(&valueIS));
    PetscCall(DMLabelDestroy(&lblRoots));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  DMPlexLabelComplete - Starting with a label marking points, we add their transitive closure

  Input Parameters:
+ dm    - The `DM`
- label - A `DMLabel` marking the points

  Output Parameter:
. label - A `DMLabel` marking all points in the transitive closure

  Level: developer

.seealso: [](ch_unstructured), `DM`, `DMPLEX`, `DMPlexLabelCohesiveComplete()`
@*/
PetscErrorCode DMPlexLabelComplete(DM dm, DMLabel label)
{
  PetscFunctionBegin;
  PetscCall(DMPlexLabelComplete_Internal(dm, label, PETSC_TRUE, PETSC_TRUE));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  DMPlexLabelCompleteStar - Starting with a label marking points, we add their star

  Input Parameters:
+ dm    - The `DM`
- label - A `DMLabel` marking the points

  Output Parameter:
. label - A `DMLabel` marking all points in the star

  Level: developer

.seealso: [](ch_unstructured), `DM`, `DMPLEX`, `DMPlexLabelComplete()`
@*/
PetscErrorCode DMPlexLabelCompleteStar(DM dm, DMLabel label)
{
  PetscFunctionBegin;
  PetscCall(DMPlexLabelComplete_Internal(dm, label, PETSC_TRUE, PETSC_FALSE));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscInt    label_defval_private = -1;
static PetscInt    label_errval_private = -2;
static void MPIAPI label_value_check(void *a, void *b, int *len, MPI_Datatype *datatype)
{
  const int N = *len;

  if (*datatype == MPIU_INT) {
    PetscInt *A = (PetscInt *)a;
    PetscInt *B = (PetscInt *)b;

    for (int i = 0; i < N; i++) {
      // Propagate errors
      if (A[i] == label_errval_private || B[i] == label_errval_private) {
        B[i] = label_errval_private;
        continue;
      }
      // Default values do not propagate
      if (A[i] == label_defval_private) continue;
      // Override default values
      if (B[i] == label_defval_private) {
        B[i] = A[i];
        continue;
      }
      B[i] = A[i] != B[i] ? label_errval_private : B[i];
    }
  }
}

/*@
  DMPlexCheckLabel - Check that points matched by the pointSF have the same value in the label

  Input Parameters:
+ dm       - The `DM`
. reduceop - The MPI reduction operation to use for comparison, or `MPI_OP_NULL` for the default
- label    - A `DMLabel` marking the points

  Level: advanced

.seealso: [](ch_unstructured), `DM`, `DMPLEX`, `DMPlexLabelCohesiveComplete()`
@*/
PetscErrorCode DMPlexCheckLabel(DM dm, MPI_Op reduceop, DMLabel label)
{
  PetscSF            sf;
  IS                 valueIS;
  MPI_Op             lreduceop = reduceop;
  const PetscInt    *leaves, *values, *degree;
  const PetscSFNode *remotes;
  PetscInt          *rvalues, *lvalues;
  PetscInt           Nr, Nl, Nv;
  PetscBool          gmismatch = PETSC_FALSE;
  MPI_Comm           comm;
  PetscMPIInt        rank;

  PetscFunctionBegin;
  PetscCall(PetscObjectGetComm((PetscObject)dm, &comm));
  PetscCallMPI(MPI_Comm_rank(comm, &rank));
  PetscCall(DMLabelGetDefaultValue(label, &label_defval_private));
  label_errval_private = label_defval_private - 1;

  PetscCall(DMLabelGetValueIS(label, &valueIS));
  PetscCall(ISGetLocalSize(valueIS, &Nv));
  PetscCall(ISGetIndices(valueIS, &values));
  for (PetscInt v = 0; v < Nv; ++v) {
    PetscCheck(values[v] != label_errval_private, PETSC_COMM_SELF, PETSC_ERR_ARG_OUTOFRANGE, "Label value %" PetscInt_FMT " matches the choice for the error value", values[v]);
  }

  PetscCall(DMGetPointSF(dm, &sf));
  PetscCall(PetscSFGetGraph(sf, &Nr, &Nl, &leaves, &remotes));
  PetscCall(PetscSFComputeDegreeBegin(sf, &degree));
  PetscCall(PetscSFComputeDegreeEnd(sf, &degree));
  PetscCall(PetscMalloc2(Nr, &rvalues, Nr, &lvalues));
  PetscCall(PetscSFView(sf, NULL));

  for (PetscInt l = 0; l < Nl; ++l) PetscCall(DMLabelGetValue(label, leaves[l], &lvalues[leaves[l]]));
  for (PetscInt r = 0; r < Nr; ++r) rvalues[r] = label_defval_private;
  if (reduceop == MPI_OP_NULL) PetscCallMPI(MPI_Op_create(label_value_check, PETSC_TRUE, &lreduceop));
  PetscCall(PetscSFReduceBegin(sf, MPIU_INT, lvalues, rvalues, lreduceop));
  PetscCall(PetscSFReduceEnd(sf, MPIU_INT, lvalues, rvalues, lreduceop));
  if (reduceop == MPI_OP_NULL) PetscCallMPI(MPI_Op_free(&lreduceop));

  PetscCall(ISGetIndices(valueIS, &values));
  for (PetscInt i = 0; i < Nv; ++i) {
    const PetscInt  val = values[i];
    IS              stratumIS;
    const PetscInt *points;
    PetscInt        Ns;

    PetscCall(DMLabelGetStratumIS(label, val, &stratumIS));
    PetscCall(ISGetLocalSize(stratumIS, &Ns));
    PetscCall(ISGetIndices(stratumIS, &points));
    for (PetscInt s = 0; s < Ns; ++s) {
      const PetscInt point = points[s];
      PetscInt       val;

      // Check only shared points
      if (degree[point]) {
        PetscCall(DMLabelGetValue(label, point, &val));
        if (val != rvalues[point]) {
          PetscCall(PetscPrintf(PETSC_COMM_SELF, "[%d]Label value mismatch (%" PetscInt_FMT " != %" PetscInt_FMT ") at point %" PetscInt_FMT "\n", rank, val, rvalues[point], point));
          gmismatch = PETSC_TRUE;
        }
      }
    }
    PetscCall(ISRestoreIndices(stratumIS, &points));
    PetscCall(ISDestroy(&stratumIS));
  }
  PetscCall(ISRestoreIndices(valueIS, &values));
  PetscCall(ISDestroy(&valueIS));
  PetscCall(PetscFree2(rvalues, lvalues));
  PetscCallMPI(MPIU_Allreduce(MPI_IN_PLACE, &gmismatch, 1, MPI_C_BOOL, MPI_LOR, comm));
  PetscCheck(gmismatch == PETSC_FALSE, comm, PETSC_ERR_ARG_WRONG, "Label value mismatch detected");
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  DMPlexReconcileLabel - Force points matched by the pointSF to have the same value in the label

  Input Parameters:
+ dm       - The `DM`
. reduceop - The MPI reduction operation to use for comparison, or `MPI_OP_NULL` to use the root value
. newValue - Value to additionally give to newly added points, or `PETSC_DETERMINE` use only the normal value
- label    - A `DMLabel` marking the points

  Level: advanced

  Note:
  Newly added values can come from isolated embedded surface points on processes without a surface face.

.seealso: [](ch_unstructured), `DM`, `DMPLEX`, `DMPlexLabelCohesiveComplete()`
@*/
PetscErrorCode DMPlexReconcileLabel(DM dm, MPI_Op reduceop, PetscInt newValue, DMLabel label)
{
  const PetscInt     debug  = ((DM_Plex *)dm->data)->printCohesive;
  const PetscInt     shift3 = 300;
  PetscSF            sf;
  IS                 valueIS;
  const PetscInt    *leaves, *values, *degree;
  const PetscSFNode *remotes;
  PetscInt          *rvalues, *lvalues;
  PetscInt           Nr, Nl, Nv;
  MPI_Comm           comm;
  PetscMPIInt        rank;
  PetscViewer        viewer = NULL, selfviewer = NULL;

  PetscFunctionBegin;
  PetscCall(PetscObjectGetComm((PetscObject)dm, &comm));
  PetscCallMPI(MPI_Comm_rank(comm, &rank));
  PetscCall(DMGetPointSF(dm, &sf));
  PetscCall(PetscSFGetGraph(sf, &Nr, &Nl, &leaves, &remotes));
  if (Nr < 0) PetscFunctionReturn(PETSC_SUCCESS);
  PetscCall(DMViewFromOptions(dm, NULL, "-reconcile_view"));
  PetscCall(PetscSFViewFromOptions(sf, NULL, "-reconcile_view"));
  PetscCall(DMLabelViewFromOptions(label, NULL, "-reconcile_view"));
  PetscCall(DMLabelGetValueIS(label, &valueIS));
  PetscCall(ISGetLocalSize(valueIS, &Nv));
  PetscCall(ISGetIndices(valueIS, &values));

  PetscCall(PetscSFComputeDegreeBegin(sf, &degree));
  PetscCall(PetscSFComputeDegreeEnd(sf, &degree));
  PetscCall(PetscMalloc2(Nr, &rvalues, Nr, &lvalues));
  for (PetscInt i = 0; i < Nr; ++i) rvalues[i] = -1;
  // First set root values of shared points
  PetscCall(ISGetIndices(valueIS, &values));
  for (PetscInt i = 0; i < Nv; ++i) {
    const PetscInt  val = values[i];
    IS              stratumIS;
    const PetscInt *points;
    PetscInt        Ns;

    PetscCall(DMLabelGetStratumIS(label, val, &stratumIS));
    if (stratumIS == NULL) continue;
    PetscCall(ISGetLocalSize(stratumIS, &Ns));
    PetscCall(ISGetIndices(stratumIS, &points));
    // Set shared points
    for (PetscInt s = 0; s < Ns; ++s) {
      if (degree[points[s]]) PetscCall(DMLabelGetValue(label, points[s], &rvalues[points[s]]));
    }
    PetscCall(ISRestoreIndices(stratumIS, &points));
    PetscCall(ISDestroy(&stratumIS));
  }
  if (debug) {
    viewer = PETSC_VIEWER_STDOUT_(PetscObjectComm((PetscObject)dm));
    PetscCall(PetscViewerASCIIPushSynchronized(viewer));
    PetscCall(PetscViewerGetSubViewer(viewer, PETSC_COMM_SELF, &selfviewer));
  }
  // Reduce in leaf values
  if (reduceop != MPI_OP_NULL) {
    for (PetscInt l = 0; l < Nl; ++l) PetscCall(DMLabelGetValue(label, leaves[l], &lvalues[leaves[l]]));
    PetscCall(PetscSFReduceBegin(sf, MPIU_INT, lvalues, rvalues, reduceop));
    PetscCall(PetscSFReduceEnd(sf, MPIU_INT, lvalues, rvalues, reduceop));
    // Update root values
    for (PetscInt i = 0; i < Nv; ++i) {
      const PetscInt  val = values[i];
      IS              stratumIS;
      const PetscInt *points;
      PetscInt        Ns;

      PetscCall(DMLabelGetStratumIS(label, val, &stratumIS));
      if (stratumIS == NULL) continue;
      PetscCall(ISGetLocalSize(stratumIS, &Ns));
      PetscCall(ISGetIndices(stratumIS, &points));
      // Set shared points
      for (PetscInt s = 0; s < Ns; ++s) {
        const PetscInt point = points[s];

        if (degree[point]) {
          PetscInt val;

          PetscCall(DMLabelGetValue(label, point, &val));
          // Do not discard or push ghost designation
          if (val != rvalues[point] && val < shift3 && rvalues[point] < shift3) {
            PetscCall(DMLabelClearValue(label, point, val));
            PetscCall(DMLabelSetValue(label, point, rvalues[point]));
            if (debug > 4) PetscCall(PetscViewerASCIIPrintf(selfviewer, "[%d]Added label value for shared point %" PetscInt_FMT ": %" PetscInt_FMT "\n", rank, point, rvalues[point]));
          }
        }
      }
      PetscCall(ISRestoreIndices(stratumIS, &points));
      PetscCall(ISDestroy(&stratumIS));
    }
  }
  // Check for root values which were not labeled, but now are
  for (PetscInt point = 0; point < Nr; ++point) {
    if (degree[point]) {
      PetscInt val;

      PetscCall(DMLabelGetValue(label, point, &val));
      if (val == -1 && val != rvalues[point]) {
        if (newValue != PETSC_DETERMINE) PetscCall(DMLabelSetValue(label, point, newValue));
        PetscCall(DMLabelSetValue(label, point, rvalues[point]));
        if (debug > 4) PetscCall(PetscViewerASCIIPrintf(selfviewer, "[%d]Added label value for root %" PetscInt_FMT ": %" PetscInt_FMT "\n", rank, point, rvalues[point]));
      }
    }
  }
  // Broadcast root values to leaves
  PetscCall(PetscSFBcastBegin(sf, MPIU_INT, rvalues, lvalues, MPI_REPLACE));
  PetscCall(PetscSFBcastEnd(sf, MPIU_INT, rvalues, lvalues, MPI_REPLACE));
  // Update leaf values
  for (PetscInt l = 0; l < Nl; ++l) {
    const PetscInt point = leaves != NULL ? leaves[l] : l;
    PetscInt       val;

    PetscCall(DMLabelGetValue(label, point, &val));
    // Do not discard or push ghost designation
    if (val != lvalues[point] && val < shift3 && lvalues[point] < shift3) {
      PetscCall(DMLabelClearValue(label, point, val));
      PetscCall(DMLabelSetValue(label, point, lvalues[point]));
      if (debug > 4)
        PetscCall(PetscViewerASCIIPrintf(selfviewer, "[%d]Changed label value for point %" PetscInt_FMT " (%" PetscInt_FMT ", %" PetscInt_FMT "): %" PetscInt_FMT " -> %" PetscInt_FMT "\n", rank, point, remotes[l].index, remotes[l].rank, val, lvalues[point]));
      // Indicate that the point was changed using the rvalues array
      rvalues[point] = 400;
    }
  }
  // Catch changes that might have needed more communication rounds
  for (PetscInt l = 0; l < Nl; ++l) {
    const PetscInt point = leaves != NULL ? leaves[l] : l;
    PetscInt       val;

    PetscCall(DMLabelGetValue(label, point, &val));
    // If edge became a fault edge, check for unsplit vertices
    if (rvalues[point] == 400 && val == 1) {
      const PetscInt *cone;
      PetscInt        cS, valA, valB;

      PetscCall(DMPlexGetCone(dm, point, &cone));
      PetscCall(DMPlexGetConeSize(dm, point, &cS));
      PetscCheck(cS == 2, PETSC_COMM_SELF, PETSC_ERR_ARG_WRONGSTATE, "Cone size for edge %" PetscInt_FMT " should be 2", point);
      PetscCall(DMLabelGetValue(label, cone[0], &valA));
      PetscCall(DMLabelGetValue(label, cone[1], &valB));
      if (valA == 200 && valB == 200) {
        PetscCall(DMLabelClearValue(label, point, val));
        PetscCall(DMLabelSetValue(label, point, 201));
        if (debug > 4) PetscCall(PetscViewerASCIIPrintf(selfviewer, "[%d]Changed label value for point %" PetscInt_FMT " since it became a fault point: %" PetscInt_FMT " -> 201\n", rank, point, val));
      }
    }
    // If vertices were unsplit, check for unsplit edges
    if (rvalues[point] == 400 && val == 200) {
      const PetscInt *supp;
      PetscInt        sS;

      PetscCall(DMPlexGetSupport(dm, point, &supp));
      PetscCall(DMPlexGetSupportSize(dm, point, &sS));
      for (PetscInt s = 0; s < sS; ++s) {
        PetscInt sval;

        PetscCall(DMLabelGetValue(label, supp[s], &sval));
        if (sval == 1) {
          const PetscInt *cone;
          PetscInt        cS, valA, valB;

          PetscCall(DMPlexGetCone(dm, supp[s], &cone));
          PetscCall(DMPlexGetConeSize(dm, supp[s], &cS));
          PetscCheck(cS == 2, PETSC_COMM_SELF, PETSC_ERR_ARG_WRONG, "Edge %" PetscInt_FMT " has cone size %" PetscInt_FMT " != 2", supp[s], cS);
          PetscCall(DMLabelGetValue(label, cone[0], &valA));
          PetscCall(DMLabelGetValue(label, cone[1], &valB));
          if (valA == 200 && valB == 200) {
            PetscCall(DMLabelClearValue(label, supp[s], sval));
            PetscCall(DMLabelSetValue(label, supp[s], 201));
            if (debug > 4) PetscCall(PetscViewerASCIIPrintf(selfviewer, "[%d]Changed label value for point %" PetscInt_FMT " due to change in cone point %" PetscInt_FMT ": %" PetscInt_FMT " -> 201\n", rank, supp[s], point, val));
          }
        }
      }
    }
  }
  if (debug) {
    PetscCall(PetscViewerRestoreSubViewer(viewer, PETSC_COMM_SELF, &selfviewer));
    PetscCall(PetscViewerASCIIPopSynchronized(viewer));
  }

  if (debug) {
    const char *name;

    PetscCall(PetscViewerASCIIPushSynchronized(viewer));
    PetscCall(PetscViewerGetSubViewer(viewer, PETSC_COMM_SELF, &selfviewer));
    PetscCall(PetscObjectGetName((PetscObject)label, &name));
    PetscCall(PetscViewerASCIIPrintf(selfviewer, "[%d]: Reconciled label %s\n", rank, name));
    PetscCall(DMLabelView(label, selfviewer));
    PetscCall(PetscViewerRestoreSubViewer(viewer, PETSC_COMM_SELF, &selfviewer));
    PetscCall(PetscViewerASCIIPopSynchronized(viewer));
  }
  PetscCall(ISRestoreIndices(valueIS, &values));
  PetscCall(ISDestroy(&valueIS));
  PetscCall(PetscFree2(rvalues, lvalues));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  DMPlexLabelAddCells - Starting with a label marking points on a surface, we add a cell for each point

  Input Parameters:
+ dm    - The `DM`
- label - A `DMLabel` marking the surface points

  Output Parameter:
. label - A `DMLabel` incorporating cells

  Level: developer

  Note:
  The cells allow FEM boundary conditions to be applied using the cell geometry

.seealso: [](ch_unstructured), `DM`, `DMPLEX`, `DMPlexLabelAddFaceCells()`, `DMPlexLabelComplete()`, `DMPlexLabelCohesiveComplete()`
@*/
PetscErrorCode DMPlexLabelAddCells(DM dm, DMLabel label)
{
  IS              valueIS;
  const PetscInt *values;
  PetscInt        numValues, v, csStart, csEnd, chStart, chEnd;

  PetscFunctionBegin;
  PetscCall(DMPlexGetSimplexOrBoxCells(dm, 0, &csStart, &csEnd));
  PetscCall(DMPlexGetHeightStratum(dm, 0, &chStart, &chEnd));
  PetscCall(DMLabelGetNumValues(label, &numValues));
  PetscCall(DMLabelGetValueIS(label, &valueIS));
  PetscCall(ISGetIndices(valueIS, &values));
  for (v = 0; v < numValues; ++v) {
    IS              pointIS;
    const PetscInt *points;
    PetscInt        numPoints, p;

    PetscCall(DMLabelGetStratumSize(label, values[v], &numPoints));
    PetscCall(DMLabelGetStratumIS(label, values[v], &pointIS));
    PetscCall(ISGetIndices(pointIS, &points));
    for (p = 0; p < numPoints; ++p) {
      const PetscInt point   = points[p];
      PetscInt      *closure = NULL;
      PetscInt       closureSize, cl, h, cStart, cEnd;
      DMPolytopeType ct;

      // If the point is a hybrid, allow hybrid cells
      PetscCall(DMPlexGetCellType(dm, point, &ct));
      PetscCall(DMPlexGetPointHeight(dm, point, &h));
      if (DMPolytopeTypeIsHybrid(ct) == PETSC_TRUE) {
        cStart = chStart;
        cEnd   = chEnd;
      } else {
        cStart = csStart;
        cEnd   = csEnd;
      }

      PetscCall(DMPlexGetTransitiveClosure(dm, points[p], PETSC_FALSE, &closureSize, &closure));
      for (cl = closureSize - 1; cl > 0; --cl) {
        const PetscInt cell = closure[cl * 2];
        if (cell >= cStart && cell < cEnd) {
          PetscCall(DMLabelSetValue(label, cell, values[v]));
          break;
        }
      }
      PetscCall(DMPlexRestoreTransitiveClosure(dm, points[p], PETSC_FALSE, &closureSize, &closure));
    }
    PetscCall(ISRestoreIndices(pointIS, &points));
    PetscCall(ISDestroy(&pointIS));
  }
  PetscCall(ISRestoreIndices(valueIS, &values));
  PetscCall(ISDestroy(&valueIS));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  DMPlexLabelAddFaceCells - Starting with a label marking faces on a surface, we add a cell for each face

  Input Parameters:
+ dm    - The `DM`
- label - A `DMLabel` marking the surface points

  Output Parameter:
. label - A `DMLabel` incorporating cells

  Level: developer

  Note:
  The cells allow FEM boundary conditions to be applied using the cell geometry

.seealso: [](ch_unstructured), `DM`, `DMPLEX`, `DMPlexLabelAddCells()`, `DMPlexLabelComplete()`, `DMPlexLabelCohesiveComplete()`
@*/
PetscErrorCode DMPlexLabelAddFaceCells(DM dm, DMLabel label)
{
  IS              valueIS;
  const PetscInt *values;
  PetscInt        numValues, v, cStart, cEnd, fStart, fEnd;

  PetscFunctionBegin;
  PetscCall(DMPlexGetSimplexOrBoxCells(dm, 0, &cStart, &cEnd));
  PetscCall(DMPlexGetHeightStratum(dm, 1, &fStart, &fEnd));
  PetscCall(DMLabelGetNumValues(label, &numValues));
  PetscCall(DMLabelGetValueIS(label, &valueIS));
  PetscCall(ISGetIndices(valueIS, &values));
  for (v = 0; v < numValues; ++v) {
    IS              pointIS;
    const PetscInt *points;
    PetscInt        numPoints, p;

    PetscCall(DMLabelGetStratumSize(label, values[v], &numPoints));
    PetscCall(DMLabelGetStratumIS(label, values[v], &pointIS));
    PetscCall(ISGetIndices(pointIS, &points));
    for (p = 0; p < numPoints; ++p) {
      const PetscInt face    = points[p];
      PetscInt      *closure = NULL;
      PetscInt       closureSize;

      if (face < fStart || face >= fEnd) continue;
      PetscCall(DMPlexGetTransitiveClosure(dm, face, PETSC_FALSE, &closureSize, &closure));
      for (PetscInt cl = closureSize - 1; cl > 0; --cl) {
        const PetscInt cell = closure[cl * 2];
        if (cell >= cStart && cell < cEnd) {
          PetscCall(DMLabelSetValue(label, cell, values[v]));
          break;
        }
      }
      PetscCall(DMPlexRestoreTransitiveClosure(dm, face, PETSC_FALSE, &closureSize, &closure));
    }
    PetscCall(ISRestoreIndices(pointIS, &points));
    PetscCall(ISDestroy(&pointIS));
  }
  PetscCall(ISRestoreIndices(valueIS, &values));
  PetscCall(ISDestroy(&valueIS));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  DMPlexLabelClearCells - Remove cells from a label

  Input Parameters:
+ dm    - The `DM`
- label - A `DMLabel` marking surface points and their adjacent cells

  Output Parameter:
. label - A `DMLabel` without cells

  Level: developer

  Note:
  This undoes `DMPlexLabelAddCells()` or `DMPlexLabelAddFaceCells()`

.seealso: [](ch_unstructured), `DM`, `DMPLEX`, `DMPlexLabelComplete()`, `DMPlexLabelCohesiveComplete()`, `DMPlexLabelAddCells()`
@*/
PetscErrorCode DMPlexLabelClearCells(DM dm, DMLabel label)
{
  IS              valueIS;
  const PetscInt *values;
  PetscInt        numValues, v, cStart, cEnd;

  PetscFunctionBegin;
  PetscCall(DMPlexGetSimplexOrBoxCells(dm, 0, &cStart, &cEnd));
  PetscCall(DMLabelGetNumValues(label, &numValues));
  PetscCall(DMLabelGetValueIS(label, &valueIS));
  PetscCall(ISGetIndices(valueIS, &values));
  for (v = 0; v < numValues; ++v) {
    IS              pointIS;
    const PetscInt *points;
    PetscInt        numPoints, p;

    PetscCall(DMLabelGetStratumSize(label, values[v], &numPoints));
    PetscCall(DMLabelGetStratumIS(label, values[v], &pointIS));
    PetscCall(ISGetIndices(pointIS, &points));
    for (p = 0; p < numPoints; ++p) {
      PetscInt point = points[p];

      if (point >= cStart && point < cEnd) PetscCall(DMLabelClearValue(label, point, values[v]));
    }
    PetscCall(ISRestoreIndices(pointIS, &points));
    PetscCall(ISDestroy(&pointIS));
  }
  PetscCall(ISRestoreIndices(valueIS, &values));
  PetscCall(ISDestroy(&valueIS));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* take (oldEnd, added) pairs, ordered by height and convert them to (oldstart, newstart) pairs, ordered by ascending
 * index (skipping first, which is (0,0)) */
static inline PetscErrorCode DMPlexShiftPointSetUp_Internal(PetscInt depth, PetscInt depthShift[])
{
  PetscInt d, off = 0;

  PetscFunctionBegin;
  /* sort by (oldend): yes this is an O(n^2) sort, we expect depth <= 3 */
  for (d = 0; d < depth; d++) {
    PetscInt firstd     = d;
    PetscInt firstStart = depthShift[2 * d];
    PetscInt e;

    for (e = d + 1; e <= depth; e++) {
      if (depthShift[2 * e] < firstStart) {
        firstd     = e;
        firstStart = depthShift[2 * d];
      }
    }
    if (firstd != d) {
      PetscInt swap[2];

      e                     = firstd;
      swap[0]               = depthShift[2 * d];
      swap[1]               = depthShift[2 * d + 1];
      depthShift[2 * d]     = depthShift[2 * e];
      depthShift[2 * d + 1] = depthShift[2 * e + 1];
      depthShift[2 * e]     = swap[0];
      depthShift[2 * e + 1] = swap[1];
    }
  }
  /* convert (oldstart, added) to (oldstart, newstart) */
  for (d = 0; d <= depth; d++) {
    off += depthShift[2 * d + 1];
    depthShift[2 * d + 1] = depthShift[2 * d] + off;
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* depthShift is a list of (old, new) pairs */
static inline PetscInt DMPlexShiftPoint_Internal(PetscInt p, PetscInt depth, PetscInt depthShift[])
{
  PetscInt d;
  PetscInt newOff = 0;

  for (d = 0; d <= depth; d++) {
    if (p < depthShift[2 * d]) return p + newOff;
    else newOff = depthShift[2 * d + 1] - depthShift[2 * d];
  }
  return p + newOff;
}

/* depthShift is a list of (old, new) pairs */
static inline PetscInt DMPlexShiftPointInverse_Internal(PetscInt p, PetscInt depth, PetscInt depthShift[])
{
  PetscInt d;
  PetscInt newOff = 0;

  for (d = 0; d <= depth; d++) {
    if (p < depthShift[2 * d + 1]) return p + newOff;
    else newOff = depthShift[2 * d] - depthShift[2 * d + 1];
  }
  return p + newOff;
}

static PetscErrorCode DMPlexShiftSizes_Internal(DM dm, PetscInt depthShift[], DM dmNew)
{
  PetscInt depth = 0, d, pStart, pEnd, p;
  DMLabel  depthLabel;

  PetscFunctionBegin;
  PetscCall(DMPlexGetDepth(dm, &depth));
  if (depth < 0) PetscFunctionReturn(PETSC_SUCCESS);
  /* Step 1: Expand chart */
  PetscCall(DMPlexGetChart(dm, &pStart, &pEnd));
  pEnd = DMPlexShiftPoint_Internal(pEnd, depth, depthShift);
  PetscCall(DMPlexSetChart(dmNew, pStart, pEnd));
  PetscCall(DMCreateLabel(dmNew, "depth"));
  PetscCall(DMPlexGetDepthLabel(dmNew, &depthLabel));
  PetscCall(DMCreateLabel(dmNew, "celltype"));
  /* Step 2: Set cone and support sizes */
  for (d = 0; d <= depth; ++d) {
    PetscInt pStartNew, pEndNew;
    IS       pIS;

    PetscCall(DMPlexGetDepthStratum(dm, d, &pStart, &pEnd));
    pStartNew = DMPlexShiftPoint_Internal(pStart, depth, depthShift);
    pEndNew   = DMPlexShiftPoint_Internal(pEnd, depth, depthShift);
    PetscCall(ISCreateStride(PETSC_COMM_SELF, pEndNew - pStartNew, pStartNew, 1, &pIS));
    PetscCall(DMLabelSetStratumIS(depthLabel, d, pIS));
    PetscCall(ISDestroy(&pIS));
    for (p = pStart; p < pEnd; ++p) {
      PetscInt       newp = DMPlexShiftPoint_Internal(p, depth, depthShift);
      PetscInt       size;
      DMPolytopeType ct;

      PetscCall(DMPlexGetConeSize(dm, p, &size));
      PetscCall(DMPlexSetConeSize(dmNew, newp, size));
      PetscCall(DMPlexGetSupportSize(dm, p, &size));
      PetscCall(DMPlexSetSupportSize(dmNew, newp, size));
      PetscCall(DMPlexGetCellType(dm, p, &ct));
      PetscCall(DMPlexSetCellType(dmNew, newp, ct));
    }
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode DMPlexShiftPoints_Internal(DM dm, PetscInt depthShift[], DM dmNew)
{
  PetscInt *newpoints;
  PetscInt  depth = 0, maxConeSize, maxSupportSize, maxConeSizeNew, maxSupportSizeNew, pStart, pEnd, p;

  PetscFunctionBegin;
  PetscCall(DMPlexGetDepth(dm, &depth));
  if (depth < 0) PetscFunctionReturn(PETSC_SUCCESS);
  PetscCall(DMPlexGetMaxSizes(dm, &maxConeSize, &maxSupportSize));
  PetscCall(DMPlexGetMaxSizes(dmNew, &maxConeSizeNew, &maxSupportSizeNew));
  PetscCall(PetscMalloc1(PetscMax(PetscMax(maxConeSize, maxSupportSize), PetscMax(maxConeSizeNew, maxSupportSizeNew)), &newpoints));
  /* Step 5: Set cones and supports */
  PetscCall(DMPlexGetChart(dm, &pStart, &pEnd));
  for (p = pStart; p < pEnd; ++p) {
    const PetscInt *points = NULL, *orientations = NULL;
    PetscInt        size, sizeNew, i, newp = DMPlexShiftPoint_Internal(p, depth, depthShift);

    PetscCall(DMPlexGetConeSize(dm, p, &size));
    PetscCall(DMPlexGetCone(dm, p, &points));
    PetscCall(DMPlexGetConeOrientation(dm, p, &orientations));
    for (i = 0; i < size; ++i) newpoints[i] = DMPlexShiftPoint_Internal(points[i], depth, depthShift);
    PetscCall(DMPlexSetCone(dmNew, newp, newpoints));
    PetscCall(DMPlexSetConeOrientation(dmNew, newp, orientations));
    PetscCall(DMPlexGetSupportSize(dm, p, &size));
    PetscCall(DMPlexGetSupportSize(dmNew, newp, &sizeNew));
    PetscCall(DMPlexGetSupport(dm, p, &points));
    for (i = 0; i < size; ++i) newpoints[i] = DMPlexShiftPoint_Internal(points[i], depth, depthShift);
    for (i = size; i < sizeNew; ++i) newpoints[i] = 0;
    PetscCall(DMPlexSetSupport(dmNew, newp, newpoints));
  }
  PetscCall(PetscFree(newpoints));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode DMPlexShiftCoordinates_Internal(DM dm, PetscInt depthShift[], DM dmNew)
{
  PetscSection coordSection, newCoordSection;
  Vec          coordinates, newCoordinates;
  PetscScalar *coords, *newCoords;
  PetscInt     coordSize, sStart, sEnd;
  PetscInt     dim, depth = 0, cStart, cEnd, cStartNew, cEndNew, c, vStart, vEnd, vStartNew, vEndNew, v;
  PetscBool    hasCells;

  PetscFunctionBegin;
  PetscCall(DMGetCoordinateDim(dm, &dim));
  PetscCall(DMSetCoordinateDim(dmNew, dim));
  PetscCall(DMPlexGetDepth(dm, &depth));
  /* Step 8: Convert coordinates */
  PetscCall(DMPlexGetDepthStratum(dm, 0, &vStart, &vEnd));
  PetscCall(DMPlexGetHeightStratum(dm, 0, &cStart, &cEnd));
  PetscCall(DMPlexGetDepthStratum(dmNew, 0, &vStartNew, &vEndNew));
  PetscCall(DMPlexGetHeightStratum(dmNew, 0, &cStartNew, &cEndNew));
  PetscCall(DMGetCoordinateSection(dm, &coordSection));
  PetscCall(PetscSectionCreate(PetscObjectComm((PetscObject)dm), &newCoordSection));
  PetscCall(PetscSectionSetNumFields(newCoordSection, 1));
  PetscCall(PetscSectionSetFieldComponents(newCoordSection, 0, dim));
  PetscCall(PetscSectionGetChart(coordSection, &sStart, &sEnd));
  hasCells = sStart == cStart ? PETSC_TRUE : PETSC_FALSE;
  PetscCall(PetscSectionSetChart(newCoordSection, hasCells == PETSC_TRUE ? cStartNew : vStartNew, vEndNew));
  if (hasCells == PETSC_TRUE) {
    for (c = cStart; c < cEnd; ++c) {
      PetscInt cNew = DMPlexShiftPoint_Internal(c, depth, depthShift), dof;

      PetscCall(PetscSectionGetDof(coordSection, c, &dof));
      PetscCall(PetscSectionSetDof(newCoordSection, cNew, dof));
      PetscCall(PetscSectionSetFieldDof(newCoordSection, cNew, 0, dof));
    }
  }
  for (v = vStartNew; v < vEndNew; ++v) {
    PetscCall(PetscSectionSetDof(newCoordSection, v, dim));
    PetscCall(PetscSectionSetFieldDof(newCoordSection, v, 0, dim));
  }
  PetscCall(PetscSectionSetUp(newCoordSection));
  PetscCall(DMSetCoordinateSection(dmNew, PETSC_DETERMINE, newCoordSection));
  PetscCall(PetscSectionGetStorageSize(newCoordSection, &coordSize));
  PetscCall(VecCreate(PETSC_COMM_SELF, &newCoordinates));
  PetscCall(PetscObjectSetName((PetscObject)newCoordinates, "coordinates"));
  PetscCall(VecSetSizes(newCoordinates, coordSize, PETSC_DETERMINE));
  PetscCall(VecSetBlockSize(newCoordinates, dim));
  PetscCall(VecSetType(newCoordinates, VECSTANDARD));
  PetscCall(DMSetCoordinatesLocal(dmNew, newCoordinates));
  PetscCall(DMGetCoordinatesLocal(dm, &coordinates));
  PetscCall(VecGetArray(coordinates, &coords));
  PetscCall(VecGetArray(newCoordinates, &newCoords));
  if (hasCells == PETSC_TRUE) {
    for (c = cStart; c < cEnd; ++c) {
      PetscInt cNew = DMPlexShiftPoint_Internal(c, depth, depthShift), dof, off, noff, d;

      PetscCall(PetscSectionGetDof(coordSection, c, &dof));
      PetscCall(PetscSectionGetOffset(coordSection, c, &off));
      PetscCall(PetscSectionGetOffset(newCoordSection, cNew, &noff));
      for (d = 0; d < dof; ++d) newCoords[noff + d] = coords[off + d];
    }
  }
  for (v = vStart; v < vEnd; ++v) {
    PetscInt dof, off, noff, d;

    PetscCall(PetscSectionGetDof(coordSection, v, &dof));
    PetscCall(PetscSectionGetOffset(coordSection, v, &off));
    PetscCall(PetscSectionGetOffset(newCoordSection, DMPlexShiftPoint_Internal(v, depth, depthShift), &noff));
    for (d = 0; d < dof; ++d) newCoords[noff + d] = coords[off + d];
  }
  PetscCall(VecRestoreArray(coordinates, &coords));
  PetscCall(VecRestoreArray(newCoordinates, &newCoords));
  PetscCall(VecDestroy(&newCoordinates));
  PetscCall(PetscSectionDestroy(&newCoordSection));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode DMPlexShiftSF_Single(DM dm, PetscInt depthShift[], PetscSF sf, PetscSF sfNew)
{
  const PetscSFNode *remotePoints;
  PetscSFNode       *gremotePoints;
  const PetscInt    *localPoints;
  PetscInt          *glocalPoints, *newLocation, *newRemoteLocation;
  PetscInt           numRoots, numLeaves, l, pStart, pEnd, depth = 0, totShift = 0;

  PetscFunctionBegin;
  PetscCall(DMPlexGetDepth(dm, &depth));
  PetscCall(DMPlexGetChart(dm, &pStart, &pEnd));
  PetscCall(PetscSFGetGraph(sf, &numRoots, &numLeaves, &localPoints, &remotePoints));
  totShift = DMPlexShiftPoint_Internal(pEnd, depth, depthShift) - pEnd;
  if (numRoots >= 0) {
    PetscCall(PetscMalloc2(numRoots, &newLocation, pEnd - pStart, &newRemoteLocation));
    for (l = 0; l < numRoots; ++l) newLocation[l] = DMPlexShiftPoint_Internal(l, depth, depthShift);
    PetscCall(PetscSFBcastBegin(sf, MPIU_INT, newLocation, newRemoteLocation, MPI_REPLACE));
    PetscCall(PetscSFBcastEnd(sf, MPIU_INT, newLocation, newRemoteLocation, MPI_REPLACE));
    PetscCall(PetscMalloc1(numLeaves, &glocalPoints));
    PetscCall(PetscMalloc1(numLeaves, &gremotePoints));
    for (l = 0; l < numLeaves; ++l) {
      glocalPoints[l]        = DMPlexShiftPoint_Internal(localPoints[l], depth, depthShift);
      gremotePoints[l].rank  = remotePoints[l].rank;
      gremotePoints[l].index = newRemoteLocation[localPoints[l]];
    }
    PetscCall(PetscFree2(newLocation, newRemoteLocation));
    PetscCall(PetscSFSetGraph(sfNew, numRoots + totShift, numLeaves, glocalPoints, PETSC_OWN_POINTER, gremotePoints, PETSC_OWN_POINTER));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode DMPlexShiftSF_Internal(DM dm, PetscInt depthShift[], DM dmNew)
{
  PetscSF   sfPoint, sfPointNew;
  PetscBool useNatural;

  PetscFunctionBegin;
  /* Step 9: Convert pointSF */
  PetscCall(DMGetPointSF(dm, &sfPoint));
  PetscCall(DMGetPointSF(dmNew, &sfPointNew));
  PetscCall(DMPlexShiftSF_Single(dm, depthShift, sfPoint, sfPointNew));
  /* Step 9b: Convert naturalSF */
  PetscCall(DMGetUseNatural(dm, &useNatural));
  if (useNatural == PETSC_TRUE) {
    PetscSF sfNat, sfNatNew;

    PetscCall(DMSetUseNatural(dmNew, useNatural));
    PetscCall(DMGetNaturalSF(dm, &sfNat));
    PetscCall(DMGetNaturalSF(dmNew, &sfNatNew));
    PetscCall(DMPlexShiftSF_Single(dm, depthShift, sfNat, sfNatNew));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode DMPlexShiftLabels_Internal(DM dm, PetscInt depthShift[], DM dmNew)
{
  PetscInt depth = 0, numLabels, l;

  PetscFunctionBegin;
  PetscCall(DMPlexGetDepth(dm, &depth));
  /* Step 10: Convert labels */
  PetscCall(DMGetNumLabels(dm, &numLabels));
  for (l = 0; l < numLabels; ++l) {
    DMLabel         label, newlabel;
    const char     *lname;
    PetscBool       isDepth, isDim;
    IS              valueIS;
    const PetscInt *values;
    PetscInt        numValues, val;

    PetscCall(DMGetLabelName(dm, l, &lname));
    PetscCall(PetscStrcmp(lname, "depth", &isDepth));
    if (isDepth == PETSC_TRUE) continue;
    PetscCall(PetscStrcmp(lname, "dim", &isDim));
    if (isDim == PETSC_TRUE) continue;
    PetscCall(DMCreateLabel(dmNew, lname));
    PetscCall(DMGetLabel(dm, lname, &label));
    PetscCall(DMGetLabel(dmNew, lname, &newlabel));
    PetscCall(DMLabelGetDefaultValue(label, &val));
    PetscCall(DMLabelSetDefaultValue(newlabel, val));
    PetscCall(DMLabelGetValueIS(label, &valueIS));
    PetscCall(ISGetLocalSize(valueIS, &numValues));
    PetscCall(ISGetIndices(valueIS, &values));
    for (val = 0; val < numValues; ++val) {
      IS              pointIS;
      const PetscInt *points;
      PetscInt        numPoints, p;

      PetscCall(DMLabelGetStratumIS(label, values[val], &pointIS));
      PetscCall(ISGetLocalSize(pointIS, &numPoints));
      PetscCall(ISGetIndices(pointIS, &points));
      for (p = 0; p < numPoints; ++p) {
        const PetscInt newpoint = DMPlexShiftPoint_Internal(points[p], depth, depthShift);

        PetscCall(DMLabelSetValue(newlabel, newpoint, values[val]));
      }
      PetscCall(ISRestoreIndices(pointIS, &points));
      PetscCall(ISDestroy(&pointIS));
    }
    PetscCall(ISRestoreIndices(valueIS, &values));
    PetscCall(ISDestroy(&valueIS));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode DMPlexCreateVTKLabel_Internal(DM dm, PetscBool createGhostLabel, DM dmNew)
{
  PetscSF            sfPoint;
  DMLabel            vtkLabel, ghostLabel = NULL;
  const PetscSFNode *leafRemote;
  const PetscInt    *leafLocal;
  PetscInt           cellHeight, cStart, cEnd, c, fStart, fEnd, f, numLeaves, l;
  PetscMPIInt        rank;

  PetscFunctionBegin;
  /* Step 11: Make label for output (vtk) and to mark ghost points (ghost) */
  PetscCallMPI(MPI_Comm_rank(PetscObjectComm((PetscObject)dm), &rank));
  PetscCall(DMGetPointSF(dm, &sfPoint));
  PetscCall(DMPlexGetVTKCellHeight(dmNew, &cellHeight));
  PetscCall(DMPlexGetHeightStratum(dm, cellHeight, &cStart, &cEnd));
  PetscCall(PetscSFGetGraph(sfPoint, NULL, &numLeaves, &leafLocal, &leafRemote));
  PetscCall(DMCreateLabel(dmNew, "vtk"));
  PetscCall(DMGetLabel(dmNew, "vtk", &vtkLabel));
  if (createGhostLabel == PETSC_TRUE) {
    PetscCall(DMCreateLabel(dmNew, "ghost"));
    PetscCall(DMGetLabel(dmNew, "ghost", &ghostLabel));
  }
  for (l = 0, c = cStart; l < numLeaves && c < cEnd; ++l, ++c) {
    for (; c < leafLocal[l] && c < cEnd; ++c) PetscCall(DMLabelSetValue(vtkLabel, c, 1));
    if (leafLocal[l] >= cEnd) break;
    if (leafRemote[l].rank == rank) PetscCall(DMLabelSetValue(vtkLabel, c, 1));
    else if (ghostLabel != NULL) PetscCall(DMLabelSetValue(ghostLabel, c, 2));
  }
  for (; c < cEnd; ++c) PetscCall(DMLabelSetValue(vtkLabel, c, 1));
  if (ghostLabel != NULL) {
    PetscCall(DMPlexGetHeightStratum(dmNew, 1, &fStart, &fEnd));
    for (f = fStart; f < fEnd; ++f) {
      PetscInt numCells;

      PetscCall(DMPlexGetSupportSize(dmNew, f, &numCells));
      if (numCells < 2) PetscCall(DMLabelSetValue(ghostLabel, f, 1));
      else {
        const PetscInt *cells = NULL;
        PetscInt        vA, vB;

        PetscCall(DMPlexGetSupport(dmNew, f, &cells));
        PetscCall(DMLabelGetValue(vtkLabel, cells[0], &vA));
        PetscCall(DMLabelGetValue(vtkLabel, cells[1], &vB));
        if (vA != 1 && vB != 1) PetscCall(DMLabelSetValue(ghostLabel, f, 1));
      }
    }
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode DMPlexShiftTree_Internal(DM dm, PetscInt depthShift[], DM dmNew)
{
  DM           refTree;
  PetscSection pSec;
  PetscInt    *parents, *childIDs;

  PetscFunctionBegin;
  PetscCall(DMPlexGetReferenceTree(dm, &refTree));
  PetscCall(DMPlexSetReferenceTree(dmNew, refTree));
  PetscCall(DMPlexGetTree(dm, &pSec, &parents, &childIDs, NULL, NULL));
  if (pSec != NULL) {
    PetscInt     p, pStart, pEnd, *parentsShifted, pStartShifted, pEndShifted, depth;
    PetscInt    *childIDsShifted;
    PetscSection pSecShifted;

    PetscCall(PetscSectionGetChart(pSec, &pStart, &pEnd));
    PetscCall(DMPlexGetDepth(dm, &depth));
    pStartShifted = DMPlexShiftPoint_Internal(pStart, depth, depthShift);
    pEndShifted   = DMPlexShiftPoint_Internal(pEnd, depth, depthShift);
    PetscCall(PetscMalloc2(pEndShifted - pStartShifted, &parentsShifted, pEndShifted - pStartShifted, &childIDsShifted));
    PetscCall(PetscSectionCreate(PetscObjectComm((PetscObject)dmNew), &pSecShifted));
    PetscCall(PetscSectionSetChart(pSecShifted, pStartShifted, pEndShifted));
    for (p = pStartShifted; p < pEndShifted; p++) {
      /* start off assuming no children */
      PetscCall(PetscSectionSetDof(pSecShifted, p, 0));
    }
    for (p = pStart; p < pEnd; p++) {
      PetscInt dof;
      PetscInt pNew = DMPlexShiftPoint_Internal(p, depth, depthShift);

      PetscCall(PetscSectionGetDof(pSec, p, &dof));
      PetscCall(PetscSectionSetDof(pSecShifted, pNew, dof));
    }
    PetscCall(PetscSectionSetUp(pSecShifted));
    for (p = pStart; p < pEnd; p++) {
      PetscInt dof;
      PetscInt pNew = DMPlexShiftPoint_Internal(p, depth, depthShift);

      PetscCall(PetscSectionGetDof(pSec, p, &dof));
      if (dof) {
        PetscInt off, offNew;

        PetscCall(PetscSectionGetOffset(pSec, p, &off));
        PetscCall(PetscSectionGetOffset(pSecShifted, pNew, &offNew));
        parentsShifted[offNew]  = DMPlexShiftPoint_Internal(parents[off], depth, depthShift);
        childIDsShifted[offNew] = childIDs[off];
      }
    }
    PetscCall(DMPlexSetTree(dmNew, pSecShifted, parentsShifted, childIDsShifted));
    PetscCall(PetscFree2(parentsShifted, childIDsShifted));
    PetscCall(PetscSectionDestroy(&pSecShifted));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode DMPlexConstructGhostCells_Internal(DM dm, DMLabel label, PetscInt *numGhostCells, DM gdm)
{
  PetscSF          sf;
  IS               valueIS;
  const PetscInt  *values, *leaves;
  PetscInt        *depthShift;
  PetscInt         d, depth = 0, nleaves, loc, Ng, numFS, fs, fStart, fEnd, ghostCell, cEnd, c;
  const PetscReal *maxCell, *Lstart, *L;

  PetscFunctionBegin;
  PetscCall(DMGetPointSF(dm, &sf));
  PetscCall(PetscSFGetGraph(sf, NULL, &nleaves, &leaves, NULL));
  nleaves = PetscMax(0, nleaves);
  PetscCall(DMPlexGetHeightStratum(dm, 1, &fStart, &fEnd));
  /* Count ghost cells */
  PetscCall(DMLabelGetValueIS(label, &valueIS));
  PetscCall(ISGetLocalSize(valueIS, &numFS));
  PetscCall(ISGetIndices(valueIS, &values));
  Ng = 0;
  for (fs = 0; fs < numFS; ++fs) {
    IS              faceIS;
    const PetscInt *faces;
    PetscInt        numFaces, f, numBdFaces = 0;

    PetscCall(DMLabelGetStratumIS(label, values[fs], &faceIS));
    PetscCall(ISGetLocalSize(faceIS, &numFaces));
    PetscCall(ISGetIndices(faceIS, &faces));
    for (f = 0; f < numFaces; ++f) {
      PetscInt numChildren;

      PetscCall(PetscFindInt(faces[f], nleaves, leaves, &loc));
      PetscCall(DMPlexGetTreeChildren(dm, faces[f], &numChildren, NULL));
      /* non-local and ancestors points don't get to register ghosts */
      if (loc >= 0 || numChildren) continue;
      if (faces[f] >= fStart && faces[f] < fEnd) ++numBdFaces;
    }
    Ng += numBdFaces;
    PetscCall(ISRestoreIndices(faceIS, &faces));
    PetscCall(ISDestroy(&faceIS));
  }
  PetscCall(DMPlexGetDepth(dm, &depth));
  PetscCall(PetscMalloc1(2 * (depth + 1), &depthShift));
  for (d = 0; d <= depth; d++) {
    PetscInt dEnd;

    PetscCall(DMPlexGetDepthStratum(dm, d, NULL, &dEnd));
    depthShift[2 * d]     = dEnd;
    depthShift[2 * d + 1] = 0;
  }
  if (depth >= 0) depthShift[2 * depth + 1] = Ng;
  PetscCall(DMPlexShiftPointSetUp_Internal(depth, depthShift));
  PetscCall(DMPlexShiftSizes_Internal(dm, depthShift, gdm));
  /* Step 3: Set cone/support sizes for new points */
  PetscCall(DMPlexGetHeightStratum(dm, 0, NULL, &cEnd));
  for (c = cEnd; c < cEnd + Ng; ++c) PetscCall(DMPlexSetConeSize(gdm, c, 1));
  for (fs = 0; fs < numFS; ++fs) {
    IS              faceIS;
    const PetscInt *faces;
    PetscInt        numFaces;

    PetscCall(DMLabelGetStratumIS(label, values[fs], &faceIS));
    PetscCall(ISGetLocalSize(faceIS, &numFaces));
    PetscCall(ISGetIndices(faceIS, &faces));
    for (PetscInt f = 0; f < numFaces; ++f) {
      PetscInt size, numChildren;

      PetscCall(PetscFindInt(faces[f], nleaves, leaves, &loc));
      PetscCall(DMPlexGetTreeChildren(dm, faces[f], &numChildren, NULL));
      if (loc >= 0 || numChildren) continue;
      if (faces[f] < fStart || faces[f] >= fEnd) continue;
      PetscCall(DMPlexGetSupportSize(dm, faces[f], &size));
      PetscCheck(size == 1, PETSC_COMM_SELF, PETSC_ERR_ARG_WRONG, "DM has boundary face %" PetscInt_FMT " with %" PetscInt_FMT " support cells", faces[f], size);
      PetscCall(DMPlexSetSupportSize(gdm, faces[f] + Ng, 2));
    }
    PetscCall(ISRestoreIndices(faceIS, &faces));
    PetscCall(ISDestroy(&faceIS));
  }
  /* Step 4: Setup ghosted DM */
  PetscCall(DMSetUp(gdm));
  PetscCall(DMPlexShiftPoints_Internal(dm, depthShift, gdm));
  /* Step 6: Set cones and supports for new points */
  ghostCell = cEnd;
  for (fs = 0; fs < numFS; ++fs) {
    IS              faceIS;
    const PetscInt *faces;
    PetscInt        numFaces;

    PetscCall(DMLabelGetStratumIS(label, values[fs], &faceIS));
    PetscCall(ISGetLocalSize(faceIS, &numFaces));
    PetscCall(ISGetIndices(faceIS, &faces));
    for (PetscInt f = 0; f < numFaces; ++f) {
      PetscInt newFace = faces[f] + Ng, numChildren;

      PetscCall(PetscFindInt(faces[f], nleaves, leaves, &loc));
      PetscCall(DMPlexGetTreeChildren(dm, faces[f], &numChildren, NULL));
      if (loc >= 0 || numChildren) continue;
      if (faces[f] < fStart || faces[f] >= fEnd) continue;
      PetscCall(DMPlexSetCone(gdm, ghostCell, &newFace));
      PetscCall(DMPlexInsertSupport(gdm, newFace, 1, ghostCell));
      ++ghostCell;
    }
    PetscCall(ISRestoreIndices(faceIS, &faces));
    PetscCall(ISDestroy(&faceIS));
  }
  PetscCall(ISRestoreIndices(valueIS, &values));
  PetscCall(ISDestroy(&valueIS));
  PetscCall(DMPlexShiftCoordinates_Internal(dm, depthShift, gdm));
  PetscCall(DMPlexShiftSF_Internal(dm, depthShift, gdm));
  PetscCall(DMPlexShiftLabels_Internal(dm, depthShift, gdm));
  PetscCall(DMPlexCreateVTKLabel_Internal(dm, PETSC_TRUE, gdm));
  PetscCall(DMPlexShiftTree_Internal(dm, depthShift, gdm));
  PetscCall(PetscFree(depthShift));
  for (c = cEnd; c < cEnd + Ng; ++c) PetscCall(DMPlexSetCellType(gdm, c, DM_POLYTOPE_FV_GHOST));
  /* Step 7: Periodicity */
  PetscCall(DMGetPeriodicity(dm, &maxCell, &Lstart, &L));
  PetscCall(DMSetPeriodicity(gdm, maxCell, Lstart, L));
  if (numGhostCells != NULL) *numGhostCells = Ng;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  DMPlexConstructGhostCells - Construct ghost cells which connect to every boundary face

  Collective

  Input Parameters:
+ dm        - The original `DM`
- labelName - The label specifying the boundary faces, or "Face Sets" if this is `NULL`

  Output Parameters:
+ numGhostCells - The number of ghost cells added to the `DM`
- dmGhosted     - The new `DM`

  Level: developer

  Note:
  If no label exists of that name, one will be created marking all boundary faces

.seealso: [](ch_unstructured), `DM`, `DMPLEX`, `DMCreate()`
@*/
PetscErrorCode DMPlexConstructGhostCells(DM dm, const char labelName[], PetscInt *numGhostCells, DM *dmGhosted)
{
  DM          gdm;
  DMLabel     label;
  const char *name = labelName != NULL ? labelName : "Face Sets";
  PetscInt    dim, Ng = 0;
  PetscBool   useCone, useClosure;

  PetscFunctionBegin;
  PetscValidHeaderSpecific(dm, DM_CLASSID, 1);
  if (numGhostCells != NULL) PetscAssertPointer(numGhostCells, 3);
  PetscAssertPointer(dmGhosted, 4);
  PetscCall(DMCreate(PetscObjectComm((PetscObject)dm), &gdm));
  PetscCall(DMSetType(gdm, DMPLEX));
  PetscCall(DMGetDimension(dm, &dim));
  PetscCall(DMSetDimension(gdm, dim));
  PetscCall(DMGetBasicAdjacency(dm, &useCone, &useClosure));
  PetscCall(DMSetBasicAdjacency(gdm, useCone, useClosure));
  PetscCall(DMGetLabel(dm, name, &label));
  if (label == NULL) {
    /* Get label for boundary faces */
    PetscCall(DMCreateLabel(dm, name));
    PetscCall(DMGetLabel(dm, name, &label));
    PetscCall(DMPlexMarkBoundaryFaces(dm, 1, label));
  }
  PetscCall(DMPlexConstructGhostCells_Internal(dm, label, &Ng, gdm));
  PetscCall(DMCopyDisc(dm, gdm));
  PetscCall(DMPlexCopy_Internal(dm, PETSC_TRUE, PETSC_TRUE, gdm));
  gdm->setfromoptionscalled = dm->setfromoptionscalled;
  if (numGhostCells != NULL) *numGhostCells = Ng;
  *dmGhosted = gdm;
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode DivideCells_Private(DM dm, DMLabel label, DMPlexPointQueue queue)
{
  const PetscInt debug = ((DM_Plex *)dm->data)->printCohesive;
  const PetscInt shift = 100;
  PetscInt       dim, d, *pStart, *pEnd;
  MPI_Comm       comm;
  PetscMPIInt    rank;

  PetscFunctionBegin;
  PetscCall(PetscObjectGetComm((PetscObject)dm, &comm));
  PetscCallMPI(MPI_Comm_rank(comm, &rank));
  PetscCall(DMGetDimension(dm, &dim));
  PetscCall(PetscMalloc2(dim, &pStart, dim, &pEnd));
  for (d = 0; d < dim; ++d) PetscCall(DMPlexGetDepthStratum(dm, d, &pStart[d], &pEnd[d]));
  while (DMPlexPointQueueEmpty(queue) == PETSC_FALSE) {
    PetscInt  cell    = -1;
    PetscInt *closure = NULL;
    PetscInt  closureSize, cl, cval, depth;

    PetscCall(DMPlexPointQueueDequeue(queue, &cell));
    PetscCall(DMLabelGetValue(label, cell, &cval));
    PetscCall(DMPlexGetPointDepth(dm, cell, &depth));
    if (debug) PetscCall(PetscSynchronizedPrintf(comm, "[%d]Dequeued fault cell %" PetscInt_FMT " depth %" PetscInt_FMT "\n", rank, cell, depth));
    PetscCall(DMPlexGetTransitiveClosure(dm, cell, PETSC_TRUE, &closureSize, &closure));
    /* Mark points in the cell closure that touch the fault */
    for (d = 0; d < dim; ++d) {
      for (cl = 0; cl < closureSize * 2; cl += 2) {
        const PetscInt clp = closure[cl];
        PetscInt       clval;

        if (clp < pStart[d] || clp >= pEnd[d]) continue;
        PetscCall(DMLabelGetValue(label, clp, &clval));
        if (clval == -1) {
          const PetscInt *cone;
          PetscInt        coneSize;

          /* If a cone point touches the fault, then this point touches the fault */
          PetscCall(DMPlexGetCone(dm, clp, &cone));
          PetscCall(DMPlexGetConeSize(dm, clp, &coneSize));
          for (PetscInt c = 0; c < coneSize; ++c) {
            PetscInt cpval;

            PetscCall(DMLabelGetValue(label, cone[c], &cpval));
            if (cpval != -1) {
              PetscInt dep;

              PetscCall(DMPlexGetPointDepth(dm, clp, &dep));
              clval = cval < 0 ? -(shift + dep) : shift + dep;
              PetscCall(DMLabelSetValue(label, clp, clval));
              if (debug) PetscCall(PetscSynchronizedPrintf(comm, "[%d]Labeled point %" PetscInt_FMT " with value %" PetscInt_FMT "\n", rank, clp, clval));
              break;
            }
          }
        }
        /* Mark neighbor cells through marked faces (these cells must also touch the fault) */
        if (d == dim - 1 && clval != -1) {
          const PetscInt *support;
          PetscInt        supportSize, s, nval;

          PetscCall(DMPlexGetSupport(dm, clp, &support));
          PetscCall(DMPlexGetSupportSize(dm, clp, &supportSize));
          for (s = 0; s < supportSize; ++s) {
            PetscCall(DMLabelGetValue(label, support[s], &nval));
            if (nval == -1) {
              PetscCall(DMLabelSetValue(label, support[s], clval < 0 ? clval - 1 : clval + 1));
              PetscCall(DMPlexPointQueueEnqueue(queue, support[s]));
              if (debug) {
                PetscCall(PetscSynchronizedPrintf(comm, "[%d]Neighbor: Labeled point %" PetscInt_FMT " with value %" PetscInt_FMT " (%" PetscInt_FMT ")\n", rank, support[s], clval < 0 ? clval - 1 : clval + 1, clval));
                PetscCall(PetscSynchronizedPrintf(comm, "[%d]Enqueued point %" PetscInt_FMT "\n", rank, support[s]));
              }
            }
          }
        }
      }
    }
    PetscCall(DMPlexRestoreTransitiveClosure(dm, cell, PETSC_TRUE, &closureSize, &closure));
  }
  PetscCall(PetscFree2(pStart, pEnd));
  PetscFunctionReturn(PETSC_SUCCESS);
}

typedef struct {
  DM               dm;
  DMPlexPointQueue queue;
} PointDivision;

static PetscErrorCode divideCell(DMLabel label, PetscInt p, PetscInt val, PetscCtx ctx)
{
  PointDivision  *div   = (PointDivision *)ctx;
  PetscInt        cval  = val < 0 ? val - 1 : val + 1;
  const PetscInt  debug = ((DM_Plex *)div->dm->data)->printCohesive;
  const PetscInt *support;
  PetscInt        supportSize, s;
  PetscMPIInt     rank;

  PetscFunctionBegin;
  PetscCallMPI(MPI_Comm_rank(PetscObjectComm((PetscObject)div->dm), &rank));
  if (0 <= val && val < 100) {
    if (debug) PetscCall(PetscSynchronizedPrintf(PetscObjectComm((PetscObject)div->dm), "[%d]DivideCell: Ignored fault point %" PetscInt_FMT " with value %" PetscInt_FMT "\n", rank, p, val));
    PetscFunctionReturn(PETSC_SUCCESS);
  }
  PetscCall(DMPlexGetSupport(div->dm, p, &support));
  PetscCall(DMPlexGetSupportSize(div->dm, p, &supportSize));
  for (s = 0; s < supportSize; ++s) {
    PetscCall(DMLabelSetValue(label, support[s], cval));
    PetscCall(DMPlexPointQueueEnqueue(div->queue, support[s]));
    if (debug) PetscCall(PetscSynchronizedPrintf(PetscObjectComm((PetscObject)div->dm), "[%d]DivideCell: Enqueued point %" PetscInt_FMT " from parent %" PetscInt_FMT " with value %" PetscInt_FMT "\n", rank, support[s], p, cval));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

static void MPIAPI DMPlexLabelCohesiveValueMerge_Private(void *a, void *b, int *len, MPI_Datatype *datatype)
{
  const int N = *len;

  if (*datatype == MPIU_INT) {
    PetscInt *A = (PetscInt *)a;
    PetscInt *B = (PetscInt *)b;

    for (int i = 0; i < N; i++) {
      // 1. Default values do not propagate
      if (A[i] == -1) continue;
      // 2. Override default values
      if (B[i] == -1) {
        B[i] = A[i];
        continue;
      }
      // 3. Prefer surface points
      if (0 <= B[i] && B[i] < 100) continue;
      if (0 <= A[i] && A[i] < 100) {
        B[i] = A[i];
        continue;
      }
      // 4. Default to max
      B[i] = PetscMax(A[i], B[i]);
    }
  }
}

/* Mark cells by label propagation */
static PetscErrorCode DMPlexLabelFaultHalo(DM dm, DMLabel faultLabel)
{
  const PetscInt   debug = ((DM_Plex *)dm->data)->printCohesive;
  const PetscInt   shift = 100;
  DMPlexPointQueue queue = NULL;
  PointDivision    div;
  PetscSF          pointSF;
  IS               pointIS;
  const PetscInt  *points;
  PetscBool        empty;
  PetscInt         dim, n;
  PetscMPIInt      rank;
  MPI_Op           reduceop;

  PetscFunctionBegin;
  PetscCallMPI(MPI_Comm_rank(PetscObjectComm((PetscObject)dm), &rank));
  PetscCallMPI(MPI_Op_create(DMPlexLabelCohesiveValueMerge_Private, PETSC_TRUE, &reduceop));
  PetscCall(DMGetDimension(dm, &dim));
  PetscCall(DMPlexPointQueueCreate(1024, &queue));
  div.dm    = dm;
  div.queue = queue;
  /* Enqueue cells on fault */
  PetscCall(DMLabelGetStratumIS(faultLabel, shift + dim, &pointIS));
  if (pointIS != NULL) {
    PetscCall(ISGetLocalSize(pointIS, &n));
    PetscCall(ISGetIndices(pointIS, &points));
    for (PetscInt i = 0; i < n; ++i) {
      PetscCall(DMPlexPointQueueEnqueue(queue, points[i]));
      if (debug) PetscCall(PetscSynchronizedPrintf(PetscObjectComm((PetscObject)dm), "[%d]Init: Enqueued point %" PetscInt_FMT " with value %" PetscInt_FMT "\n", rank, points[i], shift + dim));
    }
    PetscCall(ISRestoreIndices(pointIS, &points));
    PetscCall(ISDestroy(&pointIS));
  }
  PetscCall(DMLabelGetStratumIS(faultLabel, -(shift + dim), &pointIS));
  if (pointIS != NULL) {
    PetscCall(ISGetLocalSize(pointIS, &n));
    PetscCall(ISGetIndices(pointIS, &points));
    for (PetscInt i = 0; i < n; ++i) {
      PetscCall(DMPlexPointQueueEnqueue(queue, points[i]));
      if (debug) PetscCall(PetscSynchronizedPrintf(PetscObjectComm((PetscObject)dm), "[%d]Init: Enqueued point %" PetscInt_FMT " with value %" PetscInt_FMT "\n", rank, points[i], -(shift + dim)));
    }
    PetscCall(ISRestoreIndices(pointIS, &points));
    PetscCall(ISDestroy(&pointIS));
  }
  if (debug) PetscCall(PetscSynchronizedFlush(PetscObjectComm((PetscObject)dm), NULL));

  PetscCall(DMGetPointSF(dm, &pointSF));
  PetscCall(DMLabelPropagateBegin(faultLabel, pointSF));
  /* While edge queue is not empty: */
  PetscCall(DMPlexPointQueueEmptyCollective((PetscObject)dm, queue, &empty));
  while (empty == PETSC_FALSE) {
    PetscCall(DivideCells_Private(dm, faultLabel, queue));
    PetscCall(DMLabelPropagatePush(faultLabel, pointSF, reduceop, divideCell, &div));
    PetscCall(DMPlexPointQueueEmptyCollective((PetscObject)dm, queue, &empty));
    if (debug) PetscCall(PetscSynchronizedFlush(PetscObjectComm((PetscObject)dm), NULL));
  }
  PetscCall(DMLabelPropagateEnd(faultLabel, pointSF));
  PetscCall(DMPlexPointQueueDestroy(&queue));
  if (debug) PetscCall(PetscSynchronizedFlush(PetscObjectComm((PetscObject)dm), NULL));
  PetscCallMPI(MPI_Op_free(&reduceop));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*
  We are adding three kinds of points here:
    Replicated:     Copies of points which exist in the mesh, such as vertices identified across a fault
    Non-replicated: Points which exist on the fault, but are not replicated
    Ghost:          These are shared fault faces which are not owned by this process. These do not produce hybrid cells and do not replicate
    Hybrid:         Entirely new points, such as cohesive cells

  When creating subsequent cohesive cells, we shift the old hybrid cells to the end of the numbering at
  each depth so that the new split/hybrid points can be inserted as a block.
*/
static PetscErrorCode DMPlexConstructCohesiveCells_Internal(DM dm, DMLabel label, DMLabel splitLabel, DM sdm)
{
  MPI_Comm         comm;
  IS               valueIS;
  PetscInt         numSP = 0; /* The number of depths for which we have replicated points */
  const PetscInt  *values;    /* List of depths for which we have replicated points */
  IS              *splitIS;
  IS              *unsplitIS;
  IS               ghostIS;
  PetscInt        *numSplitPoints;     /* The number of replicated points at each depth */
  PetscInt        *numUnsplitPoints;   /* The number of non-replicated points at each depth which still give rise to hybrid points */
  PetscInt        *numHybridPoints;    /* The number of new hybrid points at each depth */
  PetscInt        *numHybridPointsOld; /* The number of existing hybrid points at each depth */
  PetscInt         numGhostPoints;     /* The number of unowned, shared fault faces */
  const PetscInt **splitPoints;        /* Replicated points for each depth */
  const PetscInt **unsplitPoints;      /* Non-replicated points for each depth */
  const PetscInt  *ghostPoints;        /* Ghost fault faces */
  PetscSection     coordSection;
  Vec              coordinates;
  PetscScalar     *coords;
  PetscInt        *depthMax;   /* The first hybrid point at each depth in the original mesh */
  PetscInt        *depthEnd;   /* The point limit at each depth in the original mesh */
  PetscInt        *depthShift; /* Number of replicated+hybrid points at each depth */
  PetscInt        *pMaxNew;    /* The first replicated point at each depth in the new mesh, hybrids come after this */
  PetscInt        *coneNew, *coneONew, *supportNew;
  PetscInt         shift = 100, shift2 = 200, depth = 0, dep, dim, d, sp, maxConeSize, maxSupportSize, maxConeSizeNew, maxSupportSizeNew, numLabels, vStart, vEnd, pEnd, p, v;

  PetscFunctionBegin;
  PetscCall(PetscObjectGetComm((PetscObject)dm, &comm));
  PetscCall(DMGetDimension(dm, &dim));
  PetscCall(DMPlexGetDepth(dm, &depth));
  PetscCall(DMPlexGetDepthStratum(dm, 0, &vStart, &vEnd));
  /* We do not want this label automatically computed, instead we compute it here */
  PetscCall(DMCreateLabel(sdm, "celltype"));
  /* Count split points and add cohesive cells */
  PetscCall(DMPlexGetMaxSizes(dm, &maxConeSize, &maxSupportSize));
  PetscCall(PetscMalloc5(depth + 1, &depthMax, depth + 1, &depthEnd, 2 * (depth + 1), &depthShift, depth + 1, &pMaxNew, depth + 1, &numHybridPointsOld));
  PetscCall(PetscMalloc7(depth + 1, &splitIS, depth + 1, &unsplitIS, depth + 1, &numSplitPoints, depth + 1, &numUnsplitPoints, depth + 1, &numHybridPoints, depth + 1, &splitPoints, depth + 1, &unsplitPoints));
  for (d = 0; d <= depth; ++d) {
    PetscCall(DMPlexGetDepthStratum(dm, d, NULL, &pMaxNew[d]));
    PetscCall(DMPlexGetTensorPrismBounds_Internal(dm, d, &depthMax[d], NULL));
    depthEnd[d]           = pMaxNew[d];
    depthMax[d]           = depthMax[d] < 0 ? depthEnd[d] : depthMax[d];
    numSplitPoints[d]     = 0;
    numUnsplitPoints[d]   = 0;
    numHybridPoints[d]    = 0;
    numHybridPointsOld[d] = depthMax[d] < 0 ? 0 : depthEnd[d] - depthMax[d];
    splitPoints[d]        = NULL;
    unsplitPoints[d]      = NULL;
    splitIS[d]            = NULL;
    unsplitIS[d]          = NULL;
    /* we are shifting the existing hybrid points with the stratum behind them, so
     * the split comes at the end of the normal points, i.e., at depthMax[d] */
    depthShift[2 * d]     = depthMax[d];
    depthShift[2 * d + 1] = 0;
  }
  numGhostPoints = 0;
  ghostPoints    = NULL;
  if (label != NULL) {
    PetscCall(DMLabelGetValueIS(label, &valueIS));
    PetscCall(ISGetLocalSize(valueIS, &numSP));
    PetscCall(ISGetIndices(valueIS, &values));
  }
  for (sp = 0; sp < numSP; ++sp) {
    const PetscInt dep = values[sp];

    if (dep < 0 || dep > depth) continue;
    PetscCall(DMLabelGetStratumIS(label, dep, &splitIS[dep]));
    if (splitIS[dep] != NULL) {
      PetscCall(ISGetLocalSize(splitIS[dep], &numSplitPoints[dep]));
      PetscCall(ISGetIndices(splitIS[dep], &splitPoints[dep]));
    }
    PetscCall(DMLabelGetStratumIS(label, shift2 + dep, &unsplitIS[dep]));
    if (unsplitIS[dep] != NULL) {
      PetscCall(ISGetLocalSize(unsplitIS[dep], &numUnsplitPoints[dep]));
      PetscCall(ISGetIndices(unsplitIS[dep], &unsplitPoints[dep]));
    }
  }
  PetscCall(DMLabelGetStratumIS(label, shift2 + dim - 1, &ghostIS));
  if (ghostIS != NULL) {
    PetscCall(ISGetLocalSize(ghostIS, &numGhostPoints));
    PetscCall(ISGetIndices(ghostIS, &ghostPoints));
  }
  /* Calculate number of hybrid points */
  for (d = 1; d <= depth; ++d) numHybridPoints[d] = numSplitPoints[d - 1] + numUnsplitPoints[d - 1]; /* There is a hybrid cell/face/edge for every split face/edge/vertex   */
  for (d = 0; d <= depth; ++d) depthShift[2 * d + 1] = numSplitPoints[d] + numHybridPoints[d];
  PetscCall(DMPlexShiftPointSetUp_Internal(depth, depthShift));
  /* the end of the points in this stratum that come before the new points:
   * shifting pMaxNew[d] gets the new start of the next stratum, then count back the old hybrid points and the newly
   * added points */
  for (d = 0; d <= depth; ++d) pMaxNew[d] = DMPlexShiftPoint_Internal(pMaxNew[d], depth, depthShift) - (numHybridPointsOld[d] + numSplitPoints[d] + numHybridPoints[d]);
  PetscCall(DMPlexShiftSizes_Internal(dm, depthShift, sdm));
  /* Step 3: Set cone/support sizes for new points */
  for (dep = 0; dep <= depth; ++dep) {
    for (p = 0; p < numSplitPoints[dep]; ++p) {
      const PetscInt  oldp   = splitPoints[dep][p];
      const PetscInt  newp   = DMPlexShiftPoint_Internal(oldp, depth, depthShift) /*oldp + depthOffset[dep]*/;
      const PetscInt  splitp = p + pMaxNew[dep];
      const PetscInt *support;
      DMPolytopeType  ct;
      PetscInt        coneSize, supportSize, qf, qn, qp, e;

      PetscCall(DMPlexGetConeSize(dm, oldp, &coneSize));
      PetscCall(DMPlexSetConeSize(sdm, splitp, coneSize));
      PetscCall(DMPlexGetSupportSize(dm, oldp, &supportSize));
      PetscCall(DMPlexSetSupportSize(sdm, splitp, supportSize));
      PetscCall(DMPlexGetCellType(dm, oldp, &ct));
      PetscCall(DMPlexSetCellType(sdm, splitp, ct));
      if (dep == depth - 1) {
        const PetscInt hybcell = p + pMaxNew[dep + 1] + numSplitPoints[dep + 1];

        /* Add cohesive cells, they are prisms */
        PetscCall(DMPlexSetConeSize(sdm, hybcell, 2 + coneSize));
        switch (coneSize) {
        case 2:
          PetscCall(DMPlexSetCellType(sdm, hybcell, DM_POLYTOPE_SEG_PRISM_TENSOR));
          break;
        case 3:
          PetscCall(DMPlexSetCellType(sdm, hybcell, DM_POLYTOPE_TRI_PRISM_TENSOR));
          break;
        case 4:
          PetscCall(DMPlexSetCellType(sdm, hybcell, DM_POLYTOPE_QUAD_PRISM_TENSOR));
          break;
        }
        /* Shared fault faces with only one support cell now have two with the cohesive cell */
        /*   TODO Check thaat oldp has rootdegree == 1 */
        if (supportSize == 1) {
          const PetscInt *support;
          PetscInt        val;

          PetscCall(DMPlexGetSupport(dm, oldp, &support));
          PetscCall(DMLabelGetValue(label, support[0], &val));
          if (val < 0) PetscCall(DMPlexSetSupportSize(sdm, splitp, 2));
          else PetscCall(DMPlexSetSupportSize(sdm, newp, 2));
        }
      } else if (dep == 0) {
        const PetscInt hybedge = p + pMaxNew[dep + 1] + numSplitPoints[dep + 1];

        PetscCall(DMPlexGetSupport(dm, oldp, &support));
        for (e = 0, qn = 0, qp = 0, qf = 0; e < supportSize; ++e) {
          PetscInt val;

          PetscCall(DMLabelGetValue(label, support[e], &val));
          if (val == 1) ++qf;
          if ((val == 1) || (val == (shift + 1))) ++qn;
          if ((val == 1) || (val == -(shift + 1))) ++qp;
        }
        /* Split old vertex: Edges into original vertex and new cohesive edge */
        PetscCall(DMPlexSetSupportSize(sdm, newp, qn + 1));
        /* Split new vertex: Edges into split vertex and new cohesive edge */
        PetscCall(DMPlexSetSupportSize(sdm, splitp, qp + 1));
        /* Add hybrid edge */
        PetscCall(DMPlexSetConeSize(sdm, hybedge, 2));
        PetscCall(DMPlexSetSupportSize(sdm, hybedge, qf));
        PetscCall(DMPlexSetCellType(sdm, hybedge, DM_POLYTOPE_POINT_PRISM_TENSOR));
      } else if (dep == dim - 2) {
        const PetscInt hybface = p + pMaxNew[dep + 1] + numSplitPoints[dep + 1];

        PetscCall(DMPlexGetSupport(dm, oldp, &support));
        for (e = 0, qn = 0, qp = 0, qf = 0; e < supportSize; ++e) {
          PetscInt val;

          PetscCall(DMLabelGetValue(label, support[e], &val));
          if (val == dim - 1) ++qf;
          if ((val == dim - 1) || (val == (shift + dim - 1))) ++qn;
          if ((val == dim - 1) || (val == -(shift + dim - 1))) ++qp;
        }
        /* Split old edge: Faces into original edge and cohesive face (positive side?) */
        PetscCall(DMPlexSetSupportSize(sdm, newp, qn + 1));
        /* Split new edge: Faces into split edge and cohesive face (negative side?) */
        PetscCall(DMPlexSetSupportSize(sdm, splitp, qp + 1));
        /* Add hybrid face */
        PetscCall(DMPlexSetConeSize(sdm, hybface, 4));
        PetscCall(DMPlexSetSupportSize(sdm, hybface, qf));
        PetscCall(DMPlexSetCellType(sdm, hybface, DM_POLYTOPE_SEG_PRISM_TENSOR));
      }
    }
  }
  for (dep = 0; dep <= depth; ++dep) {
    for (p = 0; p < numUnsplitPoints[dep]; ++p) {
      const PetscInt  oldp = unsplitPoints[dep][p];
      const PetscInt  newp = DMPlexShiftPoint_Internal(oldp, depth, depthShift) /*oldp + depthOffset[dep]*/;
      const PetscInt *support;
      PetscInt        coneSize, supportSize, qf, e, s;

      PetscCall(DMPlexGetConeSize(dm, oldp, &coneSize));
      PetscCall(DMPlexGetSupportSize(dm, oldp, &supportSize));
      PetscCall(DMPlexGetSupport(dm, oldp, &support));
      if (dep == 0) {
        const PetscInt hybedge = p + pMaxNew[dep + 1] + numSplitPoints[dep + 1] + numSplitPoints[dep];

        /* Unsplit vertex: Edges into original vertex, split edges, and new cohesive edge twice */
        for (s = 0, qf = 0; s < supportSize; ++s, ++qf) {
          PetscCall(PetscFindInt(support[s], numSplitPoints[dep + 1], splitPoints[dep + 1], &e));
          if (e >= 0) ++qf;
        }
        PetscCall(DMPlexSetSupportSize(sdm, newp, qf + 2));
        /* Add hybrid edge */
        PetscCall(DMPlexSetConeSize(sdm, hybedge, 2));
        for (e = 0, qf = 0; e < supportSize; ++e) {
          PetscInt val;

          PetscCall(DMLabelGetValue(label, support[e], &val));
          /* Split and unsplit edges produce hybrid faces */
          if (val == 1) ++qf;
          if (val == (shift2 + 1)) ++qf;
        }
        PetscCall(DMPlexSetSupportSize(sdm, hybedge, qf));
        PetscCall(DMPlexSetCellType(sdm, hybedge, DM_POLYTOPE_POINT_PRISM_TENSOR));
      } else if (dep == dim - 2) {
        const PetscInt hybface = p + pMaxNew[dep + 1] + numSplitPoints[dep + 1] + numSplitPoints[dep];
        PetscInt       val;

        for (e = 0, qf = 0; e < supportSize; ++e) {
          PetscCall(DMLabelGetValue(label, support[e], &val));
          if (val == dim - 1) qf += 2;
          else ++qf;
        }
        /* Unsplit edge: Faces into original edge, split face, and cohesive face twice */
        PetscCall(DMPlexSetSupportSize(sdm, newp, qf + 2));
        /* Add hybrid face */
        for (e = 0, qf = 0; e < supportSize; ++e) {
          PetscCall(DMLabelGetValue(label, support[e], &val));
          if (val == dim - 1) ++qf;
        }
        PetscCall(DMPlexSetConeSize(sdm, hybface, 4));
        PetscCall(DMPlexSetSupportSize(sdm, hybface, qf));
        PetscCall(DMPlexSetCellType(sdm, hybface, DM_POLYTOPE_SEG_PRISM_TENSOR));
      }
    }
  }
  /* Step 4: Setup split DM */
  PetscCall(DMSetUp(sdm));
  PetscCall(DMPlexShiftPoints_Internal(dm, depthShift, sdm));
  PetscCall(DMPlexGetMaxSizes(sdm, &maxConeSizeNew, &maxSupportSizeNew));
  PetscCall(PetscMalloc3(PetscMax(maxConeSize, maxConeSizeNew) * 3, &coneNew, PetscMax(maxConeSize, maxConeSizeNew) * 3, &coneONew, PetscMax(maxSupportSize, maxSupportSizeNew), &supportNew));
  /* Step 6: Set cones and supports for new points */
  for (dep = 0; dep <= depth; ++dep) {
    for (p = 0; p < numSplitPoints[dep]; ++p) {
      const PetscInt  oldp   = splitPoints[dep][p];
      const PetscInt  newp   = DMPlexShiftPoint_Internal(oldp, depth, depthShift) /*oldp + depthOffset[dep]*/;
      const PetscInt  splitp = p + pMaxNew[dep];
      const PetscInt *cone, *support, *ornt;
      DMPolytopeType  ct;
      PetscInt        coneSize, supportSize, q, qf, qn, qp, v, e, s;

      PetscCall(DMPlexGetCellType(dm, oldp, &ct));
      PetscCall(DMPlexGetConeSize(dm, oldp, &coneSize));
      PetscCall(DMPlexGetCone(dm, oldp, &cone));
      PetscCall(DMPlexGetConeOrientation(dm, oldp, &ornt));
      PetscCall(DMPlexGetSupportSize(dm, oldp, &supportSize));
      PetscCall(DMPlexGetSupport(dm, oldp, &support));
      if (dep == depth - 1) {
        PetscBool       hasUnsplit = PETSC_FALSE;
        const PetscInt  hybcell    = p + pMaxNew[dep + 1] + numSplitPoints[dep + 1];
        const PetscInt *supportF;

        coneONew[0] = coneONew[1] = -1000;
        /* Split face:       copy in old face to new face to start */
        PetscCall(DMPlexGetSupport(sdm, newp, &supportF));
        PetscCall(DMPlexSetSupport(sdm, splitp, supportF));
        /* Split old face:   old vertices/edges in cone so no change */
        /* Split new face:   new vertices/edges in cone */
        for (q = 0; q < coneSize; ++q) {
          PetscCall(PetscFindInt(cone[q], numSplitPoints[dep - 1], splitPoints[dep - 1], &v));
          if (v < 0) {
            PetscCall(PetscFindInt(cone[q], numUnsplitPoints[dep - 1], unsplitPoints[dep - 1], &v));
            PetscCheck(v >= 0, PETSC_COMM_SELF, PETSC_ERR_ARG_WRONG, "Could not locate point %" PetscInt_FMT " in split or unsplit points of depth %" PetscInt_FMT, cone[q], dep - 1);
            coneNew[2 + q] = DMPlexShiftPoint_Internal(cone[q], depth, depthShift) /*cone[q] + depthOffset[dep-1]*/;
            hasUnsplit     = PETSC_TRUE;
          } else {
            coneNew[2 + q] = v + pMaxNew[dep - 1];
            if (dep > 1) {
              const PetscInt *econe;
              PetscInt        econeSize, r, vs, vu;

              PetscCall(DMPlexGetConeSize(dm, cone[q], &econeSize));
              PetscCall(DMPlexGetCone(dm, cone[q], &econe));
              for (r = 0; r < econeSize; ++r) {
                PetscCall(PetscFindInt(econe[r], numSplitPoints[dep - 2], splitPoints[dep - 2], &vs));
                PetscCall(PetscFindInt(econe[r], numUnsplitPoints[dep - 2], unsplitPoints[dep - 2], &vu));
                if (vs >= 0) continue;
                PetscCheck(vu >= 0, PETSC_COMM_SELF, PETSC_ERR_ARG_WRONG, "Could not locate point %" PetscInt_FMT " in split or unsplit points of depth %" PetscInt_FMT, econe[r], dep - 2);
                hasUnsplit = PETSC_TRUE;
              }
            }
          }
        }
        PetscCall(DMPlexSetCone(sdm, splitp, &coneNew[2]));
        PetscCall(DMPlexSetConeOrientation(sdm, splitp, ornt));
        /* Face support */
        PetscInt vals[2];

        PetscCall(DMLabelGetValue(label, support[0], &vals[0]));
        if (supportSize > 1) PetscCall(DMLabelGetValue(label, support[1], &vals[1]));
        else vals[1] = -vals[0];
        PetscCheck(vals[0] * vals[1] < 0, PETSC_COMM_SELF, PETSC_ERR_PLIB, "Invalid support labels %" PetscInt_FMT " %" PetscInt_FMT, vals[0], vals[1]);

        for (s = 0; s < 2; ++s) {
          if (s >= supportSize) {
            if (vals[s] < 0) {
              /* Ghost old face:   Replace negative side cell with cohesive cell */
              PetscCall(DMPlexInsertSupport(sdm, newp, s, hybcell));
            } else {
              /* Ghost new face:   Replace positive side cell with cohesive cell */
              PetscCall(DMPlexInsertSupport(sdm, splitp, s, hybcell));
            }
          } else {
            if (vals[s] < 0) {
              /* Split old face:   Replace negative side cell with cohesive cell */
              PetscCall(DMPlexInsertSupport(sdm, newp, s, hybcell));
            } else {
              /* Split new face:   Replace positive side cell with cohesive cell */
              PetscCall(DMPlexInsertSupport(sdm, splitp, s, hybcell));
            }
          }
        }
        /* Get orientation for cohesive face using the positive side cell */
        {
          const PetscInt *ncone, *nconeO;
          PetscInt        nconeSize, nc, ocell;
          PetscBool       flip = PETSC_FALSE;

          if (supportSize > 1) {
            ocell = vals[0] < 0 ? support[1] : support[0];
          } else {
            ocell = support[0];
            flip  = vals[0] < 0 ? PETSC_TRUE : PETSC_FALSE;
          }
          PetscCall(DMPlexGetConeSize(dm, ocell, &nconeSize));
          PetscCall(DMPlexGetCone(dm, ocell, &ncone));
          PetscCall(DMPlexGetConeOrientation(dm, ocell, &nconeO));
          for (nc = 0; nc < nconeSize; ++nc) {
            if (ncone[nc] == oldp) {
              coneONew[0] = flip == PETSC_TRUE ? -(nconeO[nc] + 1) : nconeO[nc];
              break;
            }
          }
          PetscCheck(nc < nconeSize, PETSC_COMM_SELF, PETSC_ERR_ARG_WRONG, "Could not locate face %" PetscInt_FMT " in neighboring cell %" PetscInt_FMT, oldp, ocell);
        }
        /* Cohesive cell:    Old and new split face, then new cohesive faces */
        {
          const PetscInt No = DMPolytopeTypeGetNumArrangements(ct) / 2;
          PetscCheck(coneONew[0] >= -No && coneONew[0] < No, PETSC_COMM_SELF, PETSC_ERR_PLIB, "Invalid %s orientation %" PetscInt_FMT, DMPolytopeTypes[ct], coneONew[0]);
        }
        const PetscInt *arr = DMPolytopeTypeGetArrangement(ct, coneONew[0]);

        coneNew[0]  = newp; /* Extracted negative side orientation above */
        coneNew[1]  = splitp;
        coneONew[1] = coneONew[0];
        for (q = 0; q < coneSize; ++q) {
          /* Hybrid faces must follow order from oriented end face */
          const PetscInt qa = arr[q * 2 + 0];
          const PetscInt qo = arr[q * 2 + 1];
          DMPolytopeType ft = dep == 2 ? DM_POLYTOPE_SEGMENT : DM_POLYTOPE_POINT;

          PetscCall(PetscFindInt(cone[qa], numSplitPoints[dep - 1], splitPoints[dep - 1], &v));
          if (v < 0) {
            PetscCall(PetscFindInt(cone[qa], numUnsplitPoints[dep - 1], unsplitPoints[dep - 1], &v));
            coneNew[2 + q] = v + pMaxNew[dep] + numSplitPoints[dep] + numSplitPoints[dep - 1];
          } else {
            coneNew[2 + q] = v + pMaxNew[dep] + numSplitPoints[dep];
          }
          coneONew[2 + q] = DMPolytopeTypeComposeOrientation(ft, qo, ornt[qa]);
        }
        PetscCall(DMPlexSetCone(sdm, hybcell, coneNew));
        PetscCall(DMPlexSetConeOrientation(sdm, hybcell, coneONew));
        /* Label the hybrid cells on the boundary of the split */
        if (hasUnsplit == PETSC_TRUE) PetscCall(DMLabelSetValue(label, -hybcell, dim));
      } else if (dep == 0) {
        const PetscInt hybedge = p + pMaxNew[dep + 1] + numSplitPoints[dep + 1];

        /* Split old vertex: Edges in old split faces and new cohesive edge */
        for (e = 0, qn = 0; e < supportSize; ++e) {
          PetscInt val;

          PetscCall(DMLabelGetValue(label, support[e], &val));
          if ((val == 1) || (val == (shift + 1))) supportNew[qn++] = DMPlexShiftPoint_Internal(support[e], depth, depthShift) /*support[e] + depthOffset[dep+1]*/;
        }
        supportNew[qn] = hybedge;
        PetscCall(DMPlexSetSupport(sdm, newp, supportNew));
        /* Split new vertex: Edges in new split faces and new cohesive edge */
        for (e = 0, qp = 0; e < supportSize; ++e) {
          PetscInt val, edge;

          PetscCall(DMLabelGetValue(label, support[e], &val));
          if (val == 1) {
            PetscCall(PetscFindInt(support[e], numSplitPoints[dep + 1], splitPoints[dep + 1], &edge));
            PetscCheck(edge >= 0, comm, PETSC_ERR_ARG_WRONG, "Edge %" PetscInt_FMT " is not a split edge", support[e]);
            supportNew[qp++] = edge + pMaxNew[dep + 1];
          } else if (val == -(shift + 1)) {
            supportNew[qp++] = DMPlexShiftPoint_Internal(support[e], depth, depthShift) /*support[e] + depthOffset[dep+1]*/;
          }
        }
        supportNew[qp] = hybedge;
        PetscCall(DMPlexSetSupport(sdm, splitp, supportNew));
        /* Hybrid edge:    Old and new split vertex */
        coneNew[0] = newp;
        coneNew[1] = splitp;
        PetscCall(DMPlexSetCone(sdm, hybedge, coneNew));
        for (e = 0, qf = 0; e < supportSize; ++e) {
          PetscInt val, edge;

          PetscCall(DMLabelGetValue(label, support[e], &val));
          if (val == 1) {
            PetscCall(PetscFindInt(support[e], numSplitPoints[dep + 1], splitPoints[dep + 1], &edge));
            PetscCheck(edge >= 0, comm, PETSC_ERR_ARG_WRONG, "Edge %" PetscInt_FMT " is not a split edge", support[e]);
            supportNew[qf++] = edge + pMaxNew[dep + 2] + numSplitPoints[dep + 2];
          }
        }
        PetscCall(DMPlexSetSupport(sdm, hybedge, supportNew));
      } else if (dep == dim - 2) {
        const PetscInt hybface = p + pMaxNew[dep + 1] + numSplitPoints[dep + 1];

        /* Split old edge:   old vertices in cone so no change */
        /* Split new edge:   new vertices in cone */
        for (q = 0; q < coneSize; ++q) {
          PetscCall(PetscFindInt(cone[q], numSplitPoints[dep - 1], splitPoints[dep - 1], &v));
          if (v < 0) {
            PetscCall(PetscFindInt(cone[q], numUnsplitPoints[dep - 1], unsplitPoints[dep - 1], &v));
            PetscCheck(v >= 0, PETSC_COMM_SELF, PETSC_ERR_ARG_WRONG, "Could not locate point %" PetscInt_FMT " in split or unsplit points of depth %" PetscInt_FMT, cone[q], dep - 1);
            coneNew[q] = DMPlexShiftPoint_Internal(cone[q], depth, depthShift) /*cone[q] + depthOffset[dep-1]*/;
          } else {
            coneNew[q] = v + pMaxNew[dep - 1];
          }
        }
        PetscCall(DMPlexSetCone(sdm, splitp, coneNew));
        /* Split old edge: Faces in positive side cells and old split faces */
        for (e = 0, q = 0; e < supportSize; ++e) {
          PetscInt val;

          PetscCall(DMLabelGetValue(label, support[e], &val));
          if (val == dim - 1) {
            supportNew[q++] = DMPlexShiftPoint_Internal(support[e], depth, depthShift) /*support[e] + depthOffset[dep+1]*/;
          } else if (val == (shift + dim - 1)) {
            supportNew[q++] = DMPlexShiftPoint_Internal(support[e], depth, depthShift) /*support[e] + depthOffset[dep+1]*/;
          }
        }
        supportNew[q++] = p + pMaxNew[dep + 1] + numSplitPoints[dep + 1];
        PetscCall(DMPlexSetSupport(sdm, newp, supportNew));
        /* Split new edge: Faces in negative side cells and new split faces */
        for (e = 0, q = 0; e < supportSize; ++e) {
          PetscInt val, face;

          PetscCall(DMLabelGetValue(label, support[e], &val));
          if (val == dim - 1) {
            PetscCall(PetscFindInt(support[e], numSplitPoints[dep + 1], splitPoints[dep + 1], &face));
            PetscCheck(face >= 0, comm, PETSC_ERR_ARG_WRONG, "Face %" PetscInt_FMT " is not a split face", support[e]);
            supportNew[q++] = face + pMaxNew[dep + 1];
          } else if (val == -(shift + dim - 1)) {
            supportNew[q++] = DMPlexShiftPoint_Internal(support[e], depth, depthShift) /*support[e] + depthOffset[dep+1]*/;
          }
        }
        supportNew[q++] = p + pMaxNew[dep + 1] + numSplitPoints[dep + 1];
        PetscCall(DMPlexSetSupport(sdm, splitp, supportNew));
        /* Hybrid face */
        coneNew[0] = newp;
        coneNew[1] = splitp;
        for (v = 0; v < coneSize; ++v) {
          PetscInt vertex;
          PetscCall(PetscFindInt(cone[v], numSplitPoints[dep - 1], splitPoints[dep - 1], &vertex));
          if (vertex < 0) {
            PetscCall(PetscFindInt(cone[v], numUnsplitPoints[dep - 1], unsplitPoints[dep - 1], &vertex));
            PetscCheck(vertex >= 0, PETSC_COMM_SELF, PETSC_ERR_ARG_WRONG, "Could not locate point %" PetscInt_FMT " in split or unsplit points of depth %" PetscInt_FMT, cone[v], dep - 1);
            coneNew[2 + v] = vertex + pMaxNew[dep] + numSplitPoints[dep] + numSplitPoints[dep - 1];
          } else {
            coneNew[2 + v] = vertex + pMaxNew[dep] + numSplitPoints[dep];
          }
        }
        PetscCall(DMPlexSetCone(sdm, hybface, coneNew));
        for (e = 0, qf = 0; e < supportSize; ++e) {
          PetscInt val, face;

          PetscCall(DMLabelGetValue(label, support[e], &val));
          if (val == dim - 1) {
            PetscCall(PetscFindInt(support[e], numSplitPoints[dep + 1], splitPoints[dep + 1], &face));
            PetscCheck(face >= 0, comm, PETSC_ERR_ARG_WRONG, "Face %" PetscInt_FMT " is not a split face", support[e]);
            supportNew[qf++] = face + pMaxNew[dep + 2] + numSplitPoints[dep + 2];
          }
        }
        PetscCall(DMPlexSetSupport(sdm, hybface, supportNew));
      }
    }
  }
  for (dep = 0; dep <= depth; ++dep) {
    for (p = 0; p < numUnsplitPoints[dep]; ++p) {
      const PetscInt  oldp = unsplitPoints[dep][p];
      const PetscInt  newp = DMPlexShiftPoint_Internal(oldp, depth, depthShift) /*oldp + depthOffset[dep]*/;
      const PetscInt *cone, *support;
      PetscInt        coneSize, supportSize, supportSizeNew, q, qf, e, f, s;

      PetscCall(DMPlexGetConeSize(dm, oldp, &coneSize));
      PetscCall(DMPlexGetCone(dm, oldp, &cone));
      PetscCall(DMPlexGetSupportSize(dm, oldp, &supportSize));
      PetscCall(DMPlexGetSupport(dm, oldp, &support));
      if (dep == 0) {
        const PetscInt hybedge = p + pMaxNew[dep + 1] + numSplitPoints[dep + 1] + numSplitPoints[dep];

        /* Unsplit vertex */
        PetscCall(DMPlexGetSupportSize(sdm, newp, &supportSizeNew));
        for (s = 0, q = 0; s < supportSize; ++s) {
          supportNew[q++] = DMPlexShiftPoint_Internal(support[s], depth, depthShift) /*support[s] + depthOffset[dep+1]*/;
          PetscCall(PetscFindInt(support[s], numSplitPoints[dep + 1], splitPoints[dep + 1], &e));
          if (e >= 0) supportNew[q++] = e + pMaxNew[dep + 1];
        }
        supportNew[q++] = hybedge;
        supportNew[q++] = hybedge;
        PetscCheck(q == supportSizeNew, comm, PETSC_ERR_ARG_WRONG, "Support size %" PetscInt_FMT " != %" PetscInt_FMT " for vertex %" PetscInt_FMT, q, supportSizeNew, newp);
        PetscCall(DMPlexSetSupport(sdm, newp, supportNew));
        /* Hybrid edge */
        coneNew[0] = newp;
        coneNew[1] = newp;
        PetscCall(DMPlexSetCone(sdm, hybedge, coneNew));
        for (e = 0, qf = 0; e < supportSize; ++e) {
          PetscInt val, edge;

          PetscCall(DMLabelGetValue(label, support[e], &val));
          if (val == 1) {
            PetscCall(PetscFindInt(support[e], numSplitPoints[dep + 1], splitPoints[dep + 1], &edge));
            PetscCheck(edge >= 0, comm, PETSC_ERR_ARG_WRONG, "Edge %" PetscInt_FMT " is not a split edge", support[e]);
            supportNew[qf++] = edge + pMaxNew[dep + 2] + numSplitPoints[dep + 2];
          } else if (val == (shift2 + 1)) {
            PetscCall(PetscFindInt(support[e], numUnsplitPoints[dep + 1], unsplitPoints[dep + 1], &edge));
            PetscCheck(edge >= 0, comm, PETSC_ERR_ARG_WRONG, "Edge %" PetscInt_FMT " is not a unsplit edge", support[e]);
            supportNew[qf++] = edge + pMaxNew[dep + 2] + numSplitPoints[dep + 2] + numSplitPoints[dep + 1];
          }
        }
        PetscCall(DMPlexSetSupport(sdm, hybedge, supportNew));
      } else if (dep == dim - 2) {
        const PetscInt hybface = p + pMaxNew[dep + 1] + numSplitPoints[dep + 1] + numSplitPoints[dep];

        /* Unsplit edge: Faces into original edge, split face, and hybrid face twice */
        for (f = 0, qf = 0; f < supportSize; ++f) {
          PetscInt val, face;

          PetscCall(DMLabelGetValue(label, support[f], &val));
          if (val == dim - 1) {
            PetscCall(PetscFindInt(support[f], numSplitPoints[dep + 1], splitPoints[dep + 1], &face));
            PetscCheck(face >= 0, comm, PETSC_ERR_ARG_WRONG, "Face %" PetscInt_FMT " is not a split face", support[f]);
            supportNew[qf++] = DMPlexShiftPoint_Internal(support[f], depth, depthShift) /*support[f] + depthOffset[dep+1]*/;
            supportNew[qf++] = face + pMaxNew[dep + 1];
          } else {
            supportNew[qf++] = DMPlexShiftPoint_Internal(support[f], depth, depthShift) /*support[f] + depthOffset[dep+1]*/;
          }
        }
        supportNew[qf++] = hybface;
        supportNew[qf++] = hybface;
        PetscCall(DMPlexGetSupportSize(sdm, newp, &supportSizeNew));
        PetscCheck(qf == supportSizeNew, PETSC_COMM_SELF, PETSC_ERR_PLIB, "Support size for unsplit edge %" PetscInt_FMT " is %" PetscInt_FMT " != %" PetscInt_FMT, newp, qf, supportSizeNew);
        PetscCall(DMPlexSetSupport(sdm, newp, supportNew));
        /* Add hybrid face */
        coneNew[0] = newp;
        coneNew[1] = newp;
        PetscCall(PetscFindInt(cone[0], numUnsplitPoints[dep - 1], unsplitPoints[dep - 1], &v));
        PetscCheck(v >= 0, comm, PETSC_ERR_ARG_WRONG, "Vertex %" PetscInt_FMT " is not an unsplit vertex", cone[0]);
        coneNew[2] = v + pMaxNew[dep] + numSplitPoints[dep] + numSplitPoints[dep - 1];
        PetscCall(PetscFindInt(cone[1], numUnsplitPoints[dep - 1], unsplitPoints[dep - 1], &v));
        PetscCheck(v >= 0, comm, PETSC_ERR_ARG_WRONG, "Vertex %" PetscInt_FMT " is not an unsplit vertex", cone[1]);
        coneNew[3] = v + pMaxNew[dep] + numSplitPoints[dep] + numSplitPoints[dep - 1];
        PetscCall(DMPlexSetCone(sdm, hybface, coneNew));
        for (f = 0, qf = 0; f < supportSize; ++f) {
          PetscInt val, face;

          PetscCall(DMLabelGetValue(label, support[f], &val));
          if (val == dim - 1) {
            PetscCall(PetscFindInt(support[f], numSplitPoints[dep + 1], splitPoints[dep + 1], &face));
            supportNew[qf++] = face + pMaxNew[dep + 2] + numSplitPoints[dep + 2];
          }
        }
        PetscCall(DMPlexGetSupportSize(sdm, hybface, &supportSizeNew));
        PetscCheck(qf == supportSizeNew, PETSC_COMM_SELF, PETSC_ERR_PLIB, "Support size for hybrid face %" PetscInt_FMT " is %" PetscInt_FMT " != %" PetscInt_FMT, hybface, qf, supportSizeNew);
        PetscCall(DMPlexSetSupport(sdm, hybface, supportNew));
      }
    }
  }
  /* Step 6b: Replace split points in negative side cones */
  for (sp = 0; sp < numSP; ++sp) {
    PetscInt        dep = values[sp];
    IS              pIS;
    PetscInt        numPoints;
    const PetscInt *points;

    if (dep >= 0) continue;
    PetscCall(DMLabelGetStratumIS(label, dep, &pIS));
    if (pIS == NULL) continue;
    dep = -dep - shift;
    PetscCall(ISGetLocalSize(pIS, &numPoints));
    PetscCall(ISGetIndices(pIS, &points));
    for (p = 0; p < numPoints; ++p) {
      const PetscInt  oldp = points[p];
      const PetscInt  newp = DMPlexShiftPoint_Internal(oldp, depth, depthShift) /*depthOffset[dep] + oldp*/;
      const PetscInt *cone;
      PetscInt        coneSize;
      /* PetscBool       replaced = PETSC_FALSE; */

      /* Negative edge: replace split vertex */
      /* Negative cell: replace split face */
      PetscCall(DMPlexGetConeSize(sdm, newp, &coneSize));
      PetscCall(DMPlexGetCone(sdm, newp, &cone));
      for (PetscInt c = 0; c < coneSize; ++c) {
        const PetscInt coldp = DMPlexShiftPointInverse_Internal(cone[c], depth, depthShift);
        PetscInt       csplitp, cp, val;

        PetscCall(DMLabelGetValue(label, coldp, &val));
        if (val == dep - 1) {
          PetscCall(PetscFindInt(coldp, numSplitPoints[dep - 1], splitPoints[dep - 1], &cp));
          PetscCheck(cp >= 0, comm, PETSC_ERR_ARG_WRONG, "Point %" PetscInt_FMT " is not a split point of dimension %" PetscInt_FMT, oldp, dep - 1);
          csplitp = pMaxNew[dep - 1] + cp;
          PetscCall(DMPlexInsertCone(sdm, newp, c, csplitp));
          /* replaced = PETSC_TRUE; */
        }
      }
      /* Cells with only a vertex or edge on the submesh have no replacement */
      /* PetscCheck(replaced,comm, PETSC_ERR_ARG_WRONG, "The cone of point %d does not contain split points", oldp); */
    }
    PetscCall(ISRestoreIndices(pIS, &points));
    PetscCall(ISDestroy(&pIS));
  }
  PetscCall(DMPlexReorderCohesiveSupports(sdm));
  /* Step 7: Coordinates */
  PetscCall(DMPlexShiftCoordinates_Internal(dm, depthShift, sdm));
  PetscCall(DMGetCoordinateSection(sdm, &coordSection));
  PetscCall(DMGetCoordinatesLocal(sdm, &coordinates));
  PetscCall(VecGetArray(coordinates, &coords));
  for (v = 0; v < (numSplitPoints != NULL ? numSplitPoints[0] : 0); ++v) {
    const PetscInt newp   = DMPlexShiftPoint_Internal(splitPoints[0][v], depth, depthShift) /*depthOffset[0] + splitPoints[0][v]*/;
    const PetscInt splitp = pMaxNew[0] + v;
    PetscInt       dof, off, soff, d;

    PetscCall(PetscSectionGetDof(coordSection, newp, &dof));
    PetscCall(PetscSectionGetOffset(coordSection, newp, &off));
    PetscCall(PetscSectionGetOffset(coordSection, splitp, &soff));
    for (d = 0; d < dof; ++d) coords[soff + d] = coords[off + d];
  }
  PetscCall(VecRestoreArray(coordinates, &coords));
  /* Step 8: SF, if I can figure this out we can split the mesh in parallel */
  PetscCall(DMPlexShiftSF_Internal(dm, depthShift, sdm));
  /*   TODO We need to associate the ghost points with the correct replica */
  /* Step 9: Labels */
  PetscCall(DMPlexShiftLabels_Internal(dm, depthShift, sdm));
  PetscCall(DMPlexCreateVTKLabel_Internal(dm, PETSC_FALSE, sdm));
  PetscCall(DMGetNumLabels(sdm, &numLabels));
  for (dep = 0; dep <= depth; ++dep) {
    for (p = 0; p < numSplitPoints[dep]; ++p) {
      const PetscInt newp   = DMPlexShiftPoint_Internal(splitPoints[dep][p], depth, depthShift) /*depthOffset[dep] + splitPoints[dep][p]*/;
      const PetscInt splitp = pMaxNew[dep] + p;

      if (splitLabel != NULL) {
        const PetscInt val = 100 + dep;

        PetscCall(DMLabelSetValue(splitLabel, newp, val));
        PetscCall(DMLabelSetValue(splitLabel, splitp, -val));
      }
      for (PetscInt l = 0; l < numLabels; ++l) {
        DMLabel     mlabel;
        const char *lname;
        PetscInt    val;
        PetscBool   isDepth;

        PetscCall(DMGetLabelName(sdm, l, &lname));
        PetscCall(PetscStrcmp(lname, "depth", &isDepth));
        if (isDepth == PETSC_TRUE) continue;
        PetscCall(DMGetLabel(sdm, lname, &mlabel));
        PetscCall(DMLabelGetValue(mlabel, newp, &val));
        if (val >= 0) PetscCall(DMLabelSetValue(mlabel, splitp, val));
      }
    }
  }
  for (sp = 0; sp < numSP; ++sp) {
    const PetscInt dep = values[sp];

    if (dep < 0 || dep > depth) continue;
    if (splitIS[dep] != NULL) PetscCall(ISRestoreIndices(splitIS[dep], &splitPoints[dep]));
    PetscCall(ISDestroy(&splitIS[dep]));
    if (unsplitIS[dep] != NULL) PetscCall(ISRestoreIndices(unsplitIS[dep], &unsplitPoints[dep]));
    PetscCall(ISDestroy(&unsplitIS[dep]));
  }
  if (ghostIS != NULL) PetscCall(ISRestoreIndices(ghostIS, &ghostPoints));
  PetscCall(ISDestroy(&ghostIS));
  if (label != NULL) {
    PetscCall(ISRestoreIndices(valueIS, &values));
    PetscCall(ISDestroy(&valueIS));
  }
  for (d = 0; d <= depth; ++d) {
    PetscCall(DMPlexGetDepthStratum(sdm, d, NULL, &pEnd));
    pMaxNew[d] = pEnd - numHybridPoints[d] - numHybridPointsOld[d];
  }
  PetscCall(PetscFree3(coneNew, coneONew, supportNew));
  PetscCall(PetscFree5(depthMax, depthEnd, depthShift, pMaxNew, numHybridPointsOld));
  PetscCall(PetscFree7(splitIS, unsplitIS, numSplitPoints, numUnsplitPoints, numHybridPoints, splitPoints, unsplitPoints));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  DMPlexConstructCohesiveCells - Construct cohesive cells which split the face along an internal interface

  Collective

  Input Parameters:
+ dm    - The original `DM`
- label - The `DMLabel` specifying the boundary faces (this could be auto-generated)

  Output Parameters:
+ splitLabel - The `DMLabel` containing the split points, or `NULL` if no output is desired
- dmSplit    - The new `DM`

  Level: developer

.seealso: [](ch_unstructured), `DM`, `DMPLEX`, `DMCreate()`, `DMPlexLabelCohesiveComplete()`
@*/
PetscErrorCode DMPlexConstructCohesiveCells(DM dm, DMLabel label, DMLabel splitLabel, DM *dmSplit)
{
  DM       sdm;
  PetscInt dim;

  PetscFunctionBegin;
  PetscValidHeaderSpecific(dm, DM_CLASSID, 1);
  PetscAssertPointer(dmSplit, 4);
  PetscCall(DMCreate(PetscObjectComm((PetscObject)dm), &sdm));
  PetscCall(DMSetType(sdm, DMPLEX));
  PetscCall(DMGetDimension(dm, &dim));
  PetscCall(DMSetDimension(sdm, dim));
  switch (dim) {
  case 2:
  case 3:
    PetscCall(DMPlexConstructCohesiveCells_Internal(dm, label, splitLabel, sdm));
    break;
  default:
    SETERRQ(PetscObjectComm((PetscObject)dm), PETSC_ERR_ARG_OUTOFRANGE, "Cannot construct cohesive cells for dimension %" PetscInt_FMT, dim);
  }
  *dmSplit = sdm;
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode ViewCohesiveLabel_Static(MPI_Comm comm, DMLabel label)
{
  PetscViewer viewer;

  PetscFunctionBegin;
  PetscCall(PetscViewerGetSubViewer(PETSC_VIEWER_STDOUT_(comm), PETSC_COMM_SELF, &viewer));
  PetscCall(DMLabelView(label, viewer));
  PetscCall(PetscViewerRestoreSubViewer(PETSC_VIEWER_STDOUT_(comm), PETSC_COMM_SELF, &viewer));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* Returns the side of the surface for a given cell with a face on the surface */
static PetscErrorCode GetSurfaceSide_Static(DM dm, DM subdm, PetscInt numSubpoints, const PetscInt *subpoints, PetscInt cell, PetscInt face, PetscBool *pos)
{
  const PetscInt *cone, *ornt;
  PetscInt        dim, coneSize, c;

  PetscFunctionBegin;
  *pos = PETSC_TRUE;
  PetscCall(DMGetDimension(dm, &dim));
  PetscCall(DMPlexGetConeSize(dm, cell, &coneSize));
  PetscCall(DMPlexGetCone(dm, cell, &cone));
  PetscCall(DMPlexGetConeOrientation(dm, cell, &ornt));
  for (c = 0; c < coneSize; ++c) {
    if (cone[c] == face) {
      PetscInt o = ornt[c];

      if (subdm != NULL) {
        const PetscInt *subcone, *subornt;
        PetscInt        subpoint, subface, subconeSize, sc;

        PetscCall(PetscFindInt(cell, numSubpoints, subpoints, &subpoint));
        PetscCall(PetscFindInt(face, numSubpoints, subpoints, &subface));
        PetscCall(DMPlexGetConeSize(subdm, subpoint, &subconeSize));
        PetscCall(DMPlexGetCone(subdm, subpoint, &subcone));
        PetscCall(DMPlexGetConeOrientation(subdm, subpoint, &subornt));
        for (sc = 0; sc < subconeSize; ++sc) {
          if (subcone[sc] == subface) {
            o = subornt[0];
            break;
          }
        }
        PetscCheck(sc < subconeSize, PETSC_COMM_SELF, PETSC_ERR_ARG_WRONG, "Could not find subpoint %" PetscInt_FMT " (%" PetscInt_FMT ") in cone for subpoint %" PetscInt_FMT " (%" PetscInt_FMT ")", subface, face, subpoint, cell);
      }
      if (o >= 0) *pos = PETSC_TRUE;
      else *pos = PETSC_FALSE;
      break;
    }
  }
  PetscCheck(c != coneSize, PetscObjectComm((PetscObject)dm), PETSC_ERR_ARG_WRONG, "Cell %" PetscInt_FMT " in split face %" PetscInt_FMT " support does not have it in the cone", cell, face);
  PetscFunctionReturn(PETSC_SUCCESS);
}

// This combines information about impinging cells connected to an impinging face:
//     1: Positive
//    -1: Negative
//     0: Mismatch (positive and negative)
//   with reduction operation
//     1 +  1 =  1
//     0 +  0 =  0
//    -1 + -1 = -1
//     0 +  1 =  0
//     0 + -1 =  0
//     1 + -1 =  0
static PetscInt SurfaceEdgeCombine_Private(PetscInt sideA, PetscInt sideB)
{
  if (sideA == sideB) return sideA;
  return 0;
}

static void MPIAPI SurfaceEdgeReduce_Private(void *a, void *b, int *len, MPI_Datatype *datatype)
{
  const int N = *len;

  if (*datatype == MPIU_INT) {
    PetscInt *A = (PetscInt *)a;
    PetscInt *B = (PetscInt *)b;

    for (int i = 0; i < N; ++i) B[i] = SurfaceEdgeCombine_Private(A[i], B[i]);
  }
}

// If a face impinging on the fault divides two cells of different sides, then the fault face it impinges on must be unsplit
static PetscErrorCode CheckFaultEdge_Private(DM dm, DMLabel label)
{
  const PetscInt  debug  = ((DM_Plex *)dm->data)->printCohesive;
  const PetscInt  shift  = 100;
  const PetscInt  shift2 = 200;
  PetscSF         sf;
  const PetscInt *leaves;
  PetscInt       *rside, *lside;
  MPI_Op          sidereduceop;
  PetscInt        Nr, Nl, pStart, pEnd;
  IS              facePosIS, faceNegIS, dimIS = NULL;
  const PetscInt *points = NULL;
  PetscInt        dim, numPoints = 0;
  PetscMPIInt     rank, size;

  PetscFunctionBegin;
  PetscCallMPI(MPI_Comm_rank(PetscObjectComm((PetscObject)dm), &rank));
  PetscCallMPI(MPI_Comm_size(PetscObjectComm((PetscObject)dm), &size));
  PetscCall(DMGetDimension(dm, &dim));
  PetscCall(DMGetPointSF(dm, &sf));
  PetscCall(PetscSFGetGraph(sf, &Nr, &Nl, &leaves, NULL));
  // If any faces touching the fault divide cells on either side,
  //   either split them, or unsplit the connection
  PetscCall(DMLabelGetStratumIS(label, shift + dim - 1, &facePosIS));
  PetscCall(DMLabelGetStratumIS(label, -(shift + dim - 1), &faceNegIS));
  if (facePosIS != NULL && faceNegIS != NULL) {
    PetscCall(ISExpand(facePosIS, faceNegIS, &dimIS));
  } else if (facePosIS != NULL && faceNegIS == NULL) {
    PetscCall(PetscObjectReference((PetscObject)facePosIS));
    dimIS = facePosIS;
  } else if (facePosIS == NULL && faceNegIS != NULL) {
    PetscCall(PetscObjectReference((PetscObject)faceNegIS));
    dimIS = faceNegIS;
  }
  PetscCall(ISDestroy(&facePosIS));
  PetscCall(ISDestroy(&faceNegIS));
  if (dimIS != NULL) {
    PetscCall(ISGetLocalSize(dimIS, &numPoints));
    PetscCall(ISGetIndices(dimIS, &points));
  }
  PetscCall(DMPlexGetChart(dm, &pStart, &pEnd));
  PetscCall(PetscCalloc2(PetscMax(Nr, pEnd - pStart), &rside, PetscMax(Nr, pEnd - pStart), &lside));
  // Put information for internal and root points into rside, and leaves into lside
  for (PetscInt p = 0; p < numPoints; ++p) {
    const PetscInt  point = points[p];
    const PetscInt *supp;
    PetscInt        l = -1, sS, val, fval, side;

    if (leaves != NULL) PetscCall(PetscFindInt(point, Nl, leaves, &l));
    PetscCall(DMPlexGetSupport(dm, point, &supp));
    PetscCall(DMPlexGetSupportSize(dm, point, &sS));
    PetscCall(DMLabelGetValue(label, point, &fval));
    if (!sS) continue;
    PetscCall(DMLabelGetValue(label, supp[0], &val));
    PetscCheck(val != -1, PETSC_COMM_SELF, PETSC_ERR_ARG_WRONGSTATE, "Impinging cell %" PetscInt_FMT " for face %" PetscInt_FMT " (%" PetscInt_FMT ") is not in cohesive label", supp[0], point, fval);
    side = val < 0 ? -1 : 1;
    for (PetscInt s = 1; s < sS; ++s) {
      PetscCall(DMLabelGetValue(label, supp[s], &val));
      PetscCheck(val != -1, PETSC_COMM_SELF, PETSC_ERR_ARG_WRONGSTATE, "Impinging cell %" PetscInt_FMT " for face %" PetscInt_FMT " (%" PetscInt_FMT ") is not in cohesive label", supp[s], point, fval);
      side = SurfaceEdgeCombine_Private(val < 0 ? -1 : 1, side);
    }
    if (l < 0) rside[point] = side;
    else lside[point] = side;
    if (debug) {
      PetscInt valA, valB;

      if (sS == 1) {
        PetscCall(DMLabelGetValue(label, supp[0], &valA));
        PetscCall(PetscSynchronizedPrintf(PetscObjectComm((PetscObject)dm), "[%d]Point %" PetscInt_FMT " is impinging (side %" PetscInt_FMT ", %" PetscInt_FMT ":%" PetscInt_FMT ")\n", rank, point, side, supp[0], valA));
      } else if (sS == 2) {
        PetscCall(DMLabelGetValue(label, supp[0], &valA));
        PetscCall(DMLabelGetValue(label, supp[1], &valB));
        PetscCall(PetscSynchronizedPrintf(PetscObjectComm((PetscObject)dm), "[%d]Point %" PetscInt_FMT " is impinging (side %" PetscInt_FMT ", %" PetscInt_FMT ":%" PetscInt_FMT ", %" PetscInt_FMT ":%" PetscInt_FMT ")\n", rank, point, side, supp[0], valA, supp[1], valB));
      } else {
        PetscCall(PetscSynchronizedPrintf(PetscObjectComm((PetscObject)dm), "[%d]Point %" PetscInt_FMT " is impinging (side %" PetscInt_FMT ")\n", rank, point, side));
      }
    }
  }
  if (size > 1) {
    PetscCallMPI(MPI_Op_create(SurfaceEdgeReduce_Private, PETSC_TRUE, &sidereduceop));
    PetscCall(PetscSFReduceBegin(sf, MPIU_INT, lside, rside, sidereduceop));
    PetscCall(PetscSFReduceEnd(sf, MPIU_INT, lside, rside, sidereduceop));
    PetscCallMPI(MPI_Op_free(&sidereduceop));
    PetscCall(PetscSFBcastBegin(sf, MPIU_INT, rside, lside, MPI_REPLACE));
    PetscCall(PetscSFBcastEnd(sf, MPIU_INT, rside, lside, MPI_REPLACE));
  }
  for (PetscInt p = 0; p < numPoints; ++p) {
    const PetscInt point   = points[p];
    PetscInt       l       = -1;
    PetscInt      *closure = NULL;
    PetscInt       clSize, pdepth, val;

    if (leaves != NULL) PetscCall(PetscFindInt(point, Nl, leaves, &l));
    if (l < 0 && rside[point]) continue;
    if (l >= 0 && lside[point]) continue;
    // Unsplit the incident faces and their closures
    PetscCall(DMPlexGetTransitiveClosure(dm, point, PETSC_TRUE, &clSize, &closure));
    for (PetscInt cl = 0; cl < clSize * 2; cl += 2) {
      PetscCall(DMLabelGetValue(label, closure[cl], &val));
      if (debug) PetscCall(PetscSynchronizedPrintf(PetscObjectComm((PetscObject)dm), "[%d]  Point %" PetscInt_FMT ":%" PetscInt_FMT "\n", rank, closure[cl], val));
      if (val >= 0 && val <= dim) {
        if (debug) PetscCall(PetscSynchronizedPrintf(PetscObjectComm((PetscObject)dm), "[%d]  Point %" PetscInt_FMT " is being unsplit\n", rank, closure[cl]));
        PetscCall(DMPlexGetPointDepth(dm, closure[cl], &pdepth));
        PetscCall(DMLabelClearValue(label, closure[cl], val));
        PetscCall(DMLabelSetValue(label, closure[cl], shift2 + pdepth));
      }
    }
    PetscCall(DMPlexRestoreTransitiveClosure(dm, point, PETSC_TRUE, &clSize, &closure));
  }
  PetscCall(PetscFree2(rside, lside));
  if (dimIS != NULL) PetscCall(ISRestoreIndices(dimIS, &points));
  PetscCall(ISDestroy(&dimIS));
  if (debug) PetscCall(PetscSynchronizedFlush(PetscObjectComm((PetscObject)dm), NULL));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*
  DMPlexLabelCohesiveValueReduce_Private - Make label values consistent over the distributed mesh

  Not collective

  Input Parameters:
+ a        - The value to be reduced in
. len      - The number of values
- datatype - The value datatype

  Output Parameters:
. b - The existing value on input, the combined value on output

  Level: Developer

  Notes:
  The possible label values are
  -1       - Not set
  d        - Point of dimension d on the surface
  100+d    - Point of dimension d impinging on the positive side of the surface (d > 0)
  -(100+d) - Point of dimension d impinging on the negative side of the surface (d > 0)
  200+d    - Point of dimension d on the surface is not split
  300+d

  Rules for combination:
    Default values:
      1. a is default, keep b
      2. b is default, override with a
    Checks
      3. dimension a must equal dimension b
    Unsplit points
      4. unsplit points are preferred
    Fault points
      5. fault points override impinging points
    Ghost points
      6. if a is a ghost, leave b unchanged
      7. if b is a ghost, override with a
    Orientation
      8. Do not propagate only orientation
*/
static void MPIAPI DMPlexLabelCohesiveValueReduce_Private(void *a, void *b, int *len, MPI_Datatype *datatype)
{
  const int N = *len;

  if (*datatype == MPIU_INT) {
    PetscInt *A = (PetscInt *)a;
    PetscInt *B = (PetscInt *)b;

    for (int i = 0; i < N; i++) {
      // 1. Default values do not propagate
      if (A[i] == -1) continue;
      // 2. Override default values
      if (B[i] == -1) {
        B[i] = A[i];
        continue;
      }
      {
        const PetscInt dimA = A[i] < -100 ? -(A[i] + 100) : (A[i] >= 300 ? A[i] - 300 : (A[i] >= 200 ? A[i] - 200 : (A[i] > 100 ? A[i] - 100 : A[i])));
        const PetscInt dimB = B[i] < -100 ? -(B[i] + 100) : (B[i] >= 300 ? B[i] - 300 : (B[i] >= 200 ? B[i] - 200 : (B[i] > 100 ? B[i] - 100 : B[i])));

        // 3. Dimensions must match
        if (dimA != dimB) {
          printf("ERROR DMPlexLabelCohesiveValueReduce_Private() dimension mismatch, A[%d] = %" PetscInt_FMT ", B[%d] = %" PetscInt_FMT "\n", i, A[i], i, B[i]);
          MPI_Abort(MPI_COMM_WORLD, 1);
        }
        // 4. Unsplit points are preferred
        if (A[i] >= 200) {
          B[i] = A[i];
          continue;
        }
        if (B[i] >= 200) continue;
        // 5. Surface points are preferred
        if (0 <= A[i] && A[i] < 100) {
          B[i] = A[i];
          continue;
        }
        if (0 <= B[i] && B[i] < 100) continue;
        // 6. Ignore ghosts
        if (A[i] >= 300) continue;
        // 7. Ignore ghosts
        if (B[i] >= 300) {
          B[i] = A[i];
          continue;
        }
        // 8. Processes can disagree about the surface side on the boundary
        if (A[i] == -B[i]) continue;
      }
      // Error
      if (A[i] != B[i]) {
        printf("ERROR DMPlexLabelCohesiveValueReduce_Private(), A[%d] = %" PetscInt_FMT ", B[%d] = %" PetscInt_FMT "\n", i, A[i], i, B[i]);
        MPI_Abort(MPI_COMM_WORLD, 1);
      }
    }
  }
}

/*@
  DMPlexLabelCohesiveComplete - Starting with a label marking points on an internal surface, we add all other mesh pieces
  to complete the surface

  Input Parameters:
+ dm     - The `DM`
. label  - A `DMLabel` marking the surface
. blabel - A `DMLabel` marking the vertices on the boundary which will not be duplicated, or `NULL` to find them automatically
. bvalue - Value of `DMLabel` marking the vertices on the boundary
. flip   - Flag to flip the submesh normal and replace points on the other side
- subdm  - The `DM` associated with the label, or `NULL`

  Output Parameter:
. label - A `DMLabel` marking all surface points

  Level: developer

  Note:
  The vertices in blabel are called "unsplit" in the terminology from hybrid cell creation.

  Points are marked with their dimension, combined with a shift based on the type of interaction with the surface. For points on the surface itself, the shift is zero. Mesh points impinging on the surface have a shift of 100, and then are negated for points on the negative side of the fault. Points on the surface boundary, called unsplit, are shifted by 200. Cells on the surface that are not owned by this process are shifted by 300.

.seealso: [](ch_unstructured), `DM`, `DMPLEX`, `DMPlexConstructCohesiveCells()`, `DMPlexLabelComplete()`
@*/
PetscErrorCode DMPlexLabelCohesiveComplete(DM dm, DMLabel label, DMLabel blabel, PetscInt bvalue, PetscBool flip, DM subdm)
{
  const PetscInt  debug  = ((DM_Plex *)dm->data)->printCohesive;
  const PetscInt  shift  = 100;
  const PetscInt  shift2 = 200;
  DMLabel         depthLabel;
  IS              dimIS, subpointIS  = NULL;
  const PetscInt *points, *subpoints = NULL;
  const PetscInt  rev = flip == PETSC_TRUE ? -1 : 1;
  PetscInt        dim, depth, numPoints, numSubpoints = 0, p, val;
  MPI_Comm        comm;
  PetscMPIInt     rank;

  PetscFunctionBegin;
  PetscCall(PetscObjectGetComm((PetscObject)dm, &comm));
  PetscCallMPI(MPI_Comm_rank(comm, &rank));
  if (debug) PetscCall(ViewCohesiveLabel_Static(comm, label));
  PetscCall(DMPlexGetDepth(dm, &depth));
  PetscCall(DMGetDimension(dm, &dim));
  PetscCall(DMPlexGetDepthLabel(dm, &depthLabel));
  if (subdm != NULL) {
    PetscCall(DMPlexGetSubpointIS(subdm, &subpointIS));
    if (subpointIS != NULL) {
      PetscCall(ISGetLocalSize(subpointIS, &numSubpoints));
      PetscCall(ISGetIndices(subpointIS, &subpoints));
    }
  }
  /* Mark cell on the fault, and its faces which touch the fault: cell orientation for face gives the side of the fault */
  PetscCall(DMLabelGetStratumIS(label, dim - 1, &dimIS));
  if (dimIS == NULL) goto divide;
  PetscCall(ISGetLocalSize(dimIS, &numPoints));
  PetscCall(ISGetIndices(dimIS, &points));
  for (p = 0; p < numPoints; ++p) { /* Loop over fault faces */
    const PetscInt *support;
    PetscInt        supportSize, s;

    PetscCall(DMPlexGetSupportSize(dm, points[p], &supportSize));
#if 0
    if (supportSize != 2) {
      const PetscInt *lp;
      PetscInt        Nlp, pind;

      /* Check that for a cell with a single support face, that face is in the SF */
      /*   THis check only works for the remote side. We would need root side information */
      PetscCall(PetscSFGetGraph(dm->sf, NULL, &Nlp, &lp, NULL));
      PetscCall(PetscFindInt(points[p], Nlp, lp, &pind));
      PetscCheck(pind >= 0,PetscObjectComm((PetscObject) dm), PETSC_ERR_ARG_WRONG, "Split face %" PetscInt_FMT " has %" PetscInt_FMT " != 2 supports, and the face is not shared with another process", points[p], supportSize);
    }
#endif
    PetscCall(DMPlexGetSupport(dm, points[p], &support));
    for (s = 0; s < supportSize; ++s) {
      PetscInt *closure = NULL;
      PetscInt  clSize;
      PetscBool pos;

      PetscCall(GetSurfaceSide_Static(dm, subdm, numSubpoints, subpoints, support[s], points[p], &pos));
      if (pos == PETSC_TRUE) PetscCall(DMLabelSetValue(label, support[s], rev * (shift + dim)));
      else PetscCall(DMLabelSetValue(label, support[s], -rev * (shift + dim)));
      if (debug) PetscCall(PetscSynchronizedPrintf(comm, "[%d] Cell %" PetscInt_FMT " on %s side\n", rank, support[s], pos == PETSC_TRUE ? "positive" : "negative"));
      if (rev < 0) pos = pos == PETSC_FALSE ? PETSC_TRUE : PETSC_FALSE;
      /* Put closure touching the fault in the label */
      PetscCall(DMPlexGetTransitiveClosure(dm, support[s], PETSC_TRUE, &clSize, &closure));
      for (PetscInt cl = 0; cl < clSize * 2; cl += 2) {
        const PetscInt point = closure[cl];

        PetscCall(DMLabelGetValue(label, point, &val));
        if (val == -1) {
          PetscInt *fclosure = NULL;
          PetscInt  fclSize;

          PetscCall(DMPlexGetTransitiveClosure(dm, point, PETSC_TRUE, &fclSize, &fclosure));
          for (PetscInt fcl = 0; fcl < fclSize * 2; fcl += 2) {
            const PetscInt clp  = fclosure[fcl];
            PetscInt       bval = -1;

            PetscCall(DMLabelGetValue(label, clp, &val));
            if (blabel != NULL) PetscCall(DMLabelGetValue(blabel, clp, &bval));
            if (val >= 0 && val < dim && bval < 0) {
              PetscInt pdepth;

              PetscCall(DMPlexGetPointDepth(dm, point, &pdepth));
              PetscCall(DMLabelSetValue(label, point, pos == PETSC_TRUE ? shift + pdepth : -(shift + pdepth)));
              if (debug) PetscCall(PetscSynchronizedPrintf(comm, "[%d]   Closure point %" PetscInt_FMT " on %s side\n", rank, point, pos == PETSC_TRUE ? "positive" : "negative"));
              break;
            }
          }
          PetscCall(DMPlexRestoreTransitiveClosure(dm, point, PETSC_TRUE, &fclSize, &fclosure));
        }
      }
      PetscCall(DMPlexRestoreTransitiveClosure(dm, support[s], PETSC_TRUE, &clSize, &closure));
    }
  }
  PetscCall(ISRestoreIndices(dimIS, &points));
  PetscCall(ISDestroy(&dimIS));
  /* Mark boundary points as unsplit */
  if (blabel != NULL) {
    IS bdIS;

    PetscCall(DMLabelGetStratumIS(blabel, bvalue, &bdIS));
    numPoints = 0;
    points    = NULL;
    if (bdIS != NULL) {
      PetscCall(ISGetLocalSize(bdIS, &numPoints));
      PetscCall(ISGetIndices(bdIS, &points));
    }
    for (p = 0; p < numPoints; ++p) {
      const PetscInt point = points[p];
      PetscInt       val, bval;

      PetscCall(DMLabelGetValue(blabel, point, &bval));
      if (bval >= 0) {
        PetscCall(DMLabelGetValue(label, point, &val));
        if (val < 0 || val > dim) {
          /* This could be a point added from splitting a vertex on an adjacent fault, otherwise its just wrong */
          PetscCall(DMLabelClearValue(blabel, point, bval));
        }
      }
    }
    for (p = 0; p < numPoints; ++p) {
      const PetscInt point = points[p];
      PetscInt       val, bval;

      PetscCall(DMLabelGetValue(blabel, point, &bval));
      if (bval >= 0) {
        const PetscInt *cone, *support;
        PetscInt        coneSize, supportSize, s, valA, valB, valE;

        /* Mark as unsplit */
        PetscCall(DMLabelGetValue(label, point, &val));
        PetscCheck(val >= 0 && val <= dim, PETSC_COMM_SELF, PETSC_ERR_PLIB, "Point %" PetscInt_FMT " has label value %" PetscInt_FMT ", should be part of the fault", point, val);
        PetscCall(DMLabelClearValue(label, point, val));
        PetscCall(DMLabelSetValue(label, point, shift2 + val));
        if (debug) PetscCall(PetscSynchronizedPrintf(comm, "[%d] Marked point %" PetscInt_FMT " as unsplit\n", rank, point));
        /* Check for cross-edge
             A cross-edge has endpoints which are both on the boundary of the surface, but the edge itself is not. */
        if (val != 0) continue;
        PetscCall(DMPlexGetSupport(dm, point, &support));
        PetscCall(DMPlexGetSupportSize(dm, point, &supportSize));
        for (s = 0; s < supportSize; ++s) {
          PetscCall(DMPlexGetCone(dm, support[s], &cone));
          PetscCall(DMPlexGetConeSize(dm, support[s], &coneSize));
          PetscCheck(coneSize == 2, PETSC_COMM_SELF, PETSC_ERR_PLIB, "Edge %" PetscInt_FMT " has %" PetscInt_FMT " vertices != 2", support[s], coneSize);
          PetscCall(DMLabelGetValue(blabel, cone[0], &valA));
          PetscCall(DMLabelGetValue(blabel, cone[1], &valB));
          PetscCall(DMLabelGetValue(blabel, support[s], &valE));
          if (valE < 0 && valA >= 0 && valB >= 0 && cone[0] != cone[1]) PetscCall(DMLabelSetValue(blabel, support[s], 2));
        }
      }
    }
    if (bdIS != NULL) PetscCall(ISRestoreIndices(bdIS, &points));
    PetscCall(ISDestroy(&bdIS));
  }
divide:
  if (debug) PetscCall(PetscSynchronizedFlush(comm, NULL));
  if (subpointIS != NULL) PetscCall(ISRestoreIndices(subpointIS, &subpoints));
  if (debug) PetscCall(ViewCohesiveLabel_Static(comm, label));
  PetscCall(DMPlexLabelFaultHalo(dm, label));
  PetscCall(CheckFaultEdge_Private(dm, label));
  {
    MPI_Op          reduceop;
    IS              newpointIS;
    const PetscInt  newValue = 1000;
    const PetscInt *newpoints;
    PetscInt        n, defVal;

    PetscCallMPI(MPI_Op_create(DMPlexLabelCohesiveValueReduce_Private, PETSC_TRUE, &reduceop));
    PetscCall(DMPlexReconcileLabel(dm, reduceop, newValue, label));
    // New points may have connected points
    PetscCall(DMLabelGetDefaultValue(label, &defVal));
    PetscCall(DMLabelGetStratumIS(label, newValue, &newpointIS));
    if (newpointIS != NULL) {
      PetscCall(ISGetLocalSize(newpointIS, &n));
      PetscCall(ISGetIndices(newpointIS, &newpoints));
      for (PetscInt i = 0; i < n; ++i) {
        PetscBool      found   = PETSC_FALSE;
        const PetscInt point   = newpoints[i];
        PetscInt      *closure = NULL;
        PetscInt       clSize;
        PetscInt       val;

        PetscCall(DMLabelClearValue(label, point, newValue));
        PetscCall(DMLabelGetValue(label, point, &val));
        // Find point on fault
        PetscCall(DMPlexGetTransitiveClosure(dm, point, PETSC_TRUE, &clSize, &closure));
        for (PetscInt cl = 0; cl < clSize * 2; cl += 2) {
          PetscInt cval;

          PetscCall(DMLabelGetValue(label, closure[cl], &cval));
          PetscCheck(cval != newValue, PETSC_COMM_SELF, PETSC_ERR_PLIB, "New label cone point %" PetscInt_FMT " (%" PetscInt_FMT ") is also new", closure[cl], cval);
          if (0 <= cval && cval < 100) {
            PetscInt *star = NULL;
            PetscInt  stSize;

            found = PETSC_TRUE;
            // Add star of fault point to label
            PetscCall(DMPlexGetTransitiveClosure(dm, closure[cl], PETSC_FALSE, &stSize, &star));
            for (PetscInt st = 0; st < stSize * 2; st += 2) {
              PetscInt sval, pdepth;

              PetscCall(DMLabelGetValue(label, star[st], &sval));
              if (sval == defVal) {
                PetscCall(DMPlexGetPointDepth(dm, star[st], &pdepth));
                PetscCall(DMLabelSetValue(label, star[st], val >= 0 ? shift + pdepth : -shift - pdepth));
                if (debug) PetscCall(PetscSynchronizedPrintf(comm, "[%d]Marked connected point %" PetscInt_FMT " with %" PetscInt_FMT "\n", rank, star[st], val >= 0 ? shift + pdepth : -shift - pdepth));
              }
            }
            PetscCall(DMPlexRestoreTransitiveClosure(dm, closure[cl], PETSC_FALSE, &stSize, &star));
          }
        }
        PetscCall(DMPlexRestoreTransitiveClosure(dm, point, PETSC_TRUE, &clSize, &closure));
        if (found == PETSC_FALSE) {
          PetscInt *dclosure = NULL;
          PetscInt  dclSize;

          PetscCall(PetscPrintf(PETSC_COMM_SELF, "[%d] Unconnected point %" PetscInt_FMT " (%" PetscInt_FMT ")\n", rank, point, val));
          PetscCall(DMPlexGetTransitiveClosure(dm, point, PETSC_TRUE, &dclSize, &dclosure));
          for (PetscInt cl = 0; cl < dclSize * 2; cl += 2) {
            PetscInt cval;

            PetscCall(DMLabelGetValue(label, dclosure[cl], &cval));
            PetscCall(PetscPrintf(PETSC_COMM_SELF, "[%d]  cl point %" PetscInt_FMT " (%" PetscInt_FMT ")\n", rank, dclosure[cl], cval));
          }
          PetscCall(DMPlexRestoreTransitiveClosure(dm, point, PETSC_TRUE, &dclSize, &dclosure));
        }
        PetscCheck(found == PETSC_TRUE, PETSC_COMM_SELF, PETSC_ERR_ARG_WRONG, "New label point %" PetscInt_FMT " (%" PetscInt_FMT ") must be connected to fault", point, val);
      }
      PetscCall(ISRestoreIndices(newpointIS, &newpoints));
      PetscCall(ISDestroy(&newpointIS));
    }
    PetscCall(DMPlexReconcileLabel(dm, reduceop, PETSC_DETERMINE, label));
    PetscCallMPI(MPI_Op_free(&reduceop));
  }
  if (debug) PetscCall(ViewCohesiveLabel_Static(comm, label));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  DMPlexLabelCohesiveCheck - Check that impinging points are on the correct side of the surface

  Collective

  Input Parameters:
+ dm      - The `DM`
. label   - The `DMLabel` defining the embedded surface
- bdlabel - Optional label indicating the true boundary of the surface, or `NULL`

  Level: advanced

.seealso: [](ch_unstructured), `DM`, `DMPLEX`, `DMPlexLabelCohesiveComplete()`
@*/
PetscErrorCode DMPlexLabelCohesiveCheck(DM dm, DMLabel label, DMLabel bdlabel)
{
  PetscReal   baseFaultNormal[3], faceFaultNormal[3];
  PetscInt    dim, cdim;
  PetscBool   fail = PETSC_FALSE;
  MPI_Comm    comm;
  PetscMPIInt rank;

  PetscFunctionBegin;
  PetscCall(PetscObjectGetComm((PetscObject)dm, &comm));
  PetscCallMPI(MPI_Comm_rank(comm, &rank));
  PetscCall(DMGetDimension(dm, &dim));
  PetscCall(DMGetCoordinateDim(dm, &cdim));
  // Determine fault normal
  {
    PetscReal   vol;
    PetscInt    fStart;
    PetscMPIInt frank = -1;

    PetscCall(DMLabelGetStratumBounds(label, dim - 1, &fStart, NULL));
    if (fStart >= 0) {
      frank = rank;
      PetscCall(DMPlexComputeCellGeometryFVM(dm, fStart, &vol, NULL, baseFaultNormal));
    }
    PetscCallMPI(MPIU_Allreduce(MPI_IN_PLACE, &frank, 1, MPI_INT, MPI_MAX, comm));
    PetscCallMPI(MPI_Bcast(baseFaultNormal, 3, MPIU_REAL, frank, comm));
  }
  // Check that the impinging points agree with their closures
  // Check that impinging points are geometrically on the correct side
  for (PetscInt d = 1; d <= dim; ++d) {
    for (PetscInt s = -1; s <= 1; s += 2) {
      const PetscInt  pval = s * (100 + d);
      IS              impIS;
      const PetscInt *points;
      PetscInt        n;

      PetscCall(DMLabelGetStratumIS(label, pval, &impIS));
      if (impIS == NULL) continue;
      PetscCall(ISGetLocalSize(impIS, &n));
      PetscCall(ISGetIndices(impIS, &points));
      for (PetscInt i = 0; i < n; ++i) {
        const PetscInt point   = points[i];
        PetscInt      *closure = NULL;
        PetscInt       fface   = -1;
        DMPolytopeType ct;
        PetscReal      sense, vol, centroid[3], fcentroid[3];
        PetscInt       clSize, val, fpoint = -1, fval = 0, unsplit;

        // Ignore edges/faces with clamped points in the cone
        PetscCall(DMPlexGetCellType(dm, point, &ct));
        PetscCall(DMPlexCellUnsplitVertices_Internal(dm, point, ct, &unsplit));
        if (unsplit) continue;
        PetscCall(DMPlexComputeCellGeometryFVM(dm, point, &vol, centroid, NULL));
        PetscCall(DMPlexGetTransitiveClosure(dm, point, PETSC_TRUE, &clSize, &closure));
        // Find fault point, prefer split points
        for (PetscInt cl = 0; cl < clSize * 2; cl += 2) {
          PetscCall(DMLabelGetValue(label, closure[cl], &val));
          if (val >= 0 && val <= dim) {
            fpoint = closure[cl];
            fval   = val;
            break;
          }
          if (val >= 200 && val <= 200 + dim) {
            fpoint = closure[cl];
            fval   = val;
          }
        }
        // If the ONLY part of the fault it touches is unsplit, then an impinging point can disagree with its closure
        for (PetscInt cl = 0; cl < clSize * 2; cl += 2) {
          if (fval >= 200) continue;
          PetscCall(DMLabelGetValue(label, closure[cl], &val));
          if ((val < -100 && pval > 100) || (val > 100 && pval < -100)) {
            PetscInt *cclosure = NULL;
            PetscInt  cclSize, clval;
            PetscBool unsplit = PETSC_FALSE;

            PetscCall(DMPlexGetTransitiveClosure(dm, closure[cl], PETSC_TRUE, &cclSize, &cclosure));
            for (PetscInt ccl = 0; ccl < cclSize * 2; ccl += 2) {
              PetscCall(DMLabelGetValue(label, cclosure[ccl], &clval));
              if (clval >= 0 && clval <= dim) {
                unsplit = PETSC_FALSE;
                break;
              }
              if (clval >= 200 && clval <= 200 + dim) unsplit = PETSC_TRUE;
            }
            PetscCall(DMPlexRestoreTransitiveClosure(dm, closure[cl], PETSC_TRUE, &cclSize, &cclosure));
            if (unsplit == PETSC_FALSE) {
              PetscCall(PetscPrintf(PETSC_COMM_SELF, "[%d]%s Impinging point %" PetscInt_FMT " (%" PetscInt_FMT ") disagrees with closure point %" PetscInt_FMT " (%" PetscInt_FMT ")\n", rank, s < 0 ? "Negative" : "Positive", point, pval, closure[cl], val));
              fail = PETSC_TRUE;
            }
          }
        }
        PetscCall(DMPlexRestoreTransitiveClosure(dm, point, PETSC_TRUE, &clSize, &closure));
        PetscCheck(fpoint >= 0, PETSC_COMM_SELF, PETSC_ERR_ARG_WRONGSTATE, "Impinging points %" PetscInt_FMT " has no closure point on the fault", point);
        // Points connected to the clamped boundary might violate the geometric condition
        if (fval >= 200) continue;
        PetscCall(DMPlexComputeCellGeometryFVM(dm, fpoint, &vol, fcentroid, NULL));
        for (PetscInt e = 0; e < cdim; ++e) centroid[e] -= fcentroid[e];
        sense = -s * DMPlex_DotRealD_Internal(cdim, centroid, baseFaultNormal);
        // If test fails, try to find a more local normal
        if (sense <= 0) {
          PetscInt *star = NULL;
          PetscInt  stSize, stval;

          PetscCall(DMPlexGetTransitiveClosure(dm, fpoint, PETSC_FALSE, &stSize, &star));
          for (PetscInt st = 0; st < stSize * 2; st += 2) {
            PetscCall(DMLabelGetValue(label, star[st], &stval));
            if (stval == dim - 1) {
              PetscBool diff = PETSC_FALSE;

              fface = star[st];
              PetscCall(DMPlexComputeCellGeometryFVM(dm, fface, &vol, NULL, faceFaultNormal));
              for (PetscInt e = 0; e < dim; ++e) {
                if (PetscAbsReal(faceFaultNormal[e] - baseFaultNormal[e]) > PETSC_SMALL) {
                  diff = PETSC_TRUE;
                  break;
                }
              }
              if (diff == PETSC_TRUE) break;
              else fface = -1;
            }
          }
          PetscCall(DMPlexRestoreTransitiveClosure(dm, fpoint, PETSC_FALSE, &stSize, &star));
          if (fface >= 0) {
            sense = -s * DMPlex_DotRealD_Internal(cdim, centroid, faceFaultNormal);
          }
        }
        if (sense <= 0) {
          PetscCall(PetscPrintf(PETSC_COMM_SELF, "[%d]%s Impinging point %" PetscInt_FMT " fault point %" PetscInt_FMT " sense %g\n", rank, s < 0 ? "Negative" : "Positive", point, fpoint, (double)sense));
          PetscCall(PetscPrintf(PETSC_COMM_SELF, "[%d]  Fault Normal: (", rank));
          for (PetscInt e = 0; e < cdim; ++e) {
            if (e > 0) PetscCall(PetscPrintf(PETSC_COMM_SELF, ", "));
            PetscCall(PetscPrintf(PETSC_COMM_SELF, "%g", fface < 0 ? (double)baseFaultNormal[e] : (double)faceFaultNormal[e]));
          }
          PetscCall(PetscPrintf(PETSC_COMM_SELF, ")\n"));
          PetscCall(PetscPrintf(PETSC_COMM_SELF, "[%d]  Point Centroid: (", rank));
          for (PetscInt e = 0; e < cdim; ++e) {
            if (e > 0) PetscCall(PetscPrintf(PETSC_COMM_SELF, ", "));
            PetscCall(PetscPrintf(PETSC_COMM_SELF, "%g", (double)(centroid[e] + fcentroid[e])));
          }
          PetscCall(PetscPrintf(PETSC_COMM_SELF, ")\n"));
          PetscCall(PetscPrintf(PETSC_COMM_SELF, "[%d]  Fault Centroid: (", rank));
          for (PetscInt e = 0; e < cdim; ++e) {
            if (e > 0) PetscCall(PetscPrintf(PETSC_COMM_SELF, ", "));
            PetscCall(PetscPrintf(PETSC_COMM_SELF, "%g", (double)fcentroid[e]));
          }
          PetscCall(PetscPrintf(PETSC_COMM_SELF, ")\n"));
          fail = PETSC_TRUE;
        }
      }
      PetscCall(ISRestoreIndices(impIS, &points));
      PetscCall(ISDestroy(&impIS));
    }
  }
  // If a boundary is provided, check that it matches the boundary we calculate
  if (bdlabel != NULL) {
    IS              unsplitIS, valIS;
    const PetscInt *points, *vals;
    PetscInt        n, Nv, val;

    PetscCall(DMLabelGetStratumIS(label, 201, &unsplitIS));
    if (unsplitIS != NULL) {
      PetscCall(ISGetLocalSize(unsplitIS, &n));
      PetscCall(ISGetIndices(unsplitIS, &points));
      for (PetscInt i = 0; i < n; ++i) {
        const PetscInt point = points[i];

        PetscCall(DMLabelGetValue(bdlabel, point, &val));
        if (val < 0) {
          PetscCall(PetscPrintf(PETSC_COMM_SELF, "[%d]Unsplit edge %" PetscInt_FMT " is not in the boundary label\n", rank, point));
          fail = PETSC_TRUE;
        }
      }
      PetscCall(ISRestoreIndices(unsplitIS, &points));
    }
    PetscCall(ISDestroy(&unsplitIS));

    PetscCall(DMLabelGetValueIS(bdlabel, &valIS));
    PetscCall(ISGetLocalSize(valIS, &Nv));
    PetscCall(ISGetIndices(valIS, &vals));
    for (PetscInt v = 0; v < Nv; ++v) {
      PetscCall(DMLabelGetStratumIS(bdlabel, vals[v], &unsplitIS));
      if (unsplitIS != NULL) {
        PetscCall(ISGetLocalSize(unsplitIS, &n));
        PetscCall(ISGetIndices(unsplitIS, &points));
        for (PetscInt i = 0; i < n; ++i) {
          const PetscInt point = points[i];

          PetscCall(DMLabelGetValue(label, point, &val));
          if (val != 201) {
            PetscCall(PetscPrintf(PETSC_COMM_SELF, "[%d]Unsplit edge %" PetscInt_FMT " has wrong value %" PetscInt_FMT " != 201\n", rank, point, val));
            fail = PETSC_TRUE;
          }
        }
        PetscCall(ISRestoreIndices(unsplitIS, &points));
      }
    }
    PetscCall(ISRestoreIndices(valIS, &vals));
    PetscCall(ISDestroy(&unsplitIS));
    PetscCall(ISDestroy(&valIS));
  }
  PetscCallMPI(MPIU_Allreduce(MPI_IN_PLACE, &fail, 1, MPI_C_BOOL, MPI_LOR, comm));
  PetscCheck(fail == PETSC_FALSE, comm, PETSC_ERR_ARG_WRONG, "Invalid cohesive label");
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* Check that no cell have all vertices on the fault */
static PetscErrorCode DMPlexCheckValidSubmesh_Private(DM dm, DMLabel label, DM subdm)
{
  IS              subpointIS;
  const PetscInt *dmpoints;
  PetscInt        defaultValue, cStart, cEnd, c, vStart, vEnd;

  PetscFunctionBegin;
  if (label == NULL) PetscFunctionReturn(PETSC_SUCCESS);
  PetscCall(DMLabelGetDefaultValue(label, &defaultValue));
  PetscCall(DMPlexGetSubpointIS(subdm, &subpointIS));
  if (subpointIS == NULL) PetscFunctionReturn(PETSC_SUCCESS);
  PetscCall(DMPlexGetHeightStratum(subdm, 0, &cStart, &cEnd));
  PetscCall(DMPlexGetDepthStratum(dm, 0, &vStart, &vEnd));
  PetscCall(ISGetIndices(subpointIS, &dmpoints));
  for (c = cStart; c < cEnd; ++c) {
    PetscBool invalidCell = PETSC_TRUE;
    PetscInt *closure     = NULL;
    PetscInt  closureSize, cl;

    PetscCall(DMPlexGetTransitiveClosure(dm, dmpoints[c], PETSC_TRUE, &closureSize, &closure));
    for (cl = 0; cl < closureSize * 2; cl += 2) {
      PetscInt value = 0;

      if (closure[cl] < vStart || closure[cl] >= vEnd) continue;
      PetscCall(DMLabelGetValue(label, closure[cl], &value));
      if (value == defaultValue) {
        invalidCell = PETSC_FALSE;
        break;
      }
    }
    PetscCall(DMPlexRestoreTransitiveClosure(dm, dmpoints[c], PETSC_TRUE, &closureSize, &closure));
    if (invalidCell == PETSC_TRUE) {
      PetscCall(ISRestoreIndices(subpointIS, &dmpoints));
      PetscCall(ISDestroy(&subpointIS));
      PetscCall(DMDestroy(&subdm));
      SETERRQ(PETSC_COMM_SELF, PETSC_ERR_ARG_WRONG, "Ambiguous submesh. Cell %" PetscInt_FMT " has all of its vertices on the submesh.", dmpoints[c]);
    }
  }
  PetscCall(ISRestoreIndices(subpointIS, &dmpoints));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  DMPlexCreateHybridMesh - Create a mesh with hybrid cells along an internal interface

  Collective

  Input Parameters:
+ dm      - The original `DM`
. label   - The label specifying the interface vertices
. bdlabel - The optional label specifying the interface boundary vertices
- bdvalue - Value of optional label specifying the interface boundary vertices

  Output Parameters:
+ hybridLabel - The label fully marking the interface, or `NULL` if no output is desired
. splitLabel  - The label containing the split points, or `NULL` if no output is desired
. dmInterface - The new interface `DM`, or `NULL`
- dmHybrid    - The new `DM` with cohesive cells

  Level: developer

  Note:
  The hybridLabel indicates what parts of the original mesh impinged on the division surface. For points
  directly on the division surface, they are labeled with their dimension, so an edge 7 on the division surface would be
  7 (1) in hybridLabel. For points that impinge from the positive side, they are labeled with 100+dim, so an edge 6 with
  one vertex 3 on the surface would be 6 (101) and 3 (0) in hybridLabel. If an edge 9 from the negative side of the
  surface also hits vertex 3, it would be 9 (-101) in hybridLabel.

  The splitLabel indicates what points in the new hybrid mesh were the result of splitting points in the original
  mesh. The label value is $\pm 100+dim$ for each point. For example, if two edges 10 and 14 in the hybrid resulting from
  splitting an edge in the original mesh, you would have 10 (101) and 14 (-101) in the splitLabel.

  The dmInterface is a `DM` built from the original division surface. It has a label which can be retrieved using
  `DMPlexGetSubpointMap()` which maps each point back to the point in the surface of the original mesh.

.seealso: [](ch_unstructured), `DM`, `DMPLEX`, `DMPlexConstructCohesiveCells()`, `DMPlexLabelCohesiveComplete()`, `DMPlexGetSubpointMap()`, `DMCreate()`
@*/
PetscErrorCode DMPlexCreateHybridMesh(DM dm, DMLabel label, DMLabel bdlabel, PetscInt bdvalue, DMLabel *hybridLabel, DMLabel *splitLabel, DM *dmInterface, DM *dmHybrid)
{
  DM       idm;
  DMLabel  subpointMap, hlabel, slabel = NULL;
  PetscInt dim;

  PetscFunctionBegin;
  PetscValidHeaderSpecific(dm, DM_CLASSID, 1);
  if (label != NULL) PetscAssertPointer(label, 2);
  if (bdlabel != NULL) PetscAssertPointer(bdlabel, 3);
  if (hybridLabel != NULL) PetscAssertPointer(hybridLabel, 5);
  if (splitLabel != NULL) PetscAssertPointer(splitLabel, 6);
  if (dmInterface != NULL) PetscAssertPointer(dmInterface, 7);
  PetscAssertPointer(dmHybrid, 8);
  PetscCall(DMGetDimension(dm, &dim));
  PetscCall(DMPlexCreateSubmesh(dm, label, 1, PETSC_FALSE, &idm));
  PetscCall(DMPlexCheckValidSubmesh_Private(dm, label, idm));
  PetscCall(DMPlexOrient(idm));
  PetscCall(DMPlexGetSubpointMap(idm, &subpointMap));
  PetscCall(DMLabelDuplicate(subpointMap, &hlabel));
  PetscCall(DMLabelClearStratum(hlabel, dim));
  if (splitLabel != NULL) {
    const char *name;
    char        sname[PETSC_MAX_PATH_LEN];

    PetscCall(PetscObjectGetName((PetscObject)hlabel, &name));
    PetscCall(PetscStrncpy(sname, name, sizeof(sname)));
    PetscCall(PetscStrlcat(sname, " split", sizeof(sname)));
    PetscCall(DMLabelCreate(PETSC_COMM_SELF, sname, &slabel));
  }
  PetscCall(DMPlexLabelCohesiveComplete(dm, hlabel, bdlabel, bdvalue, PETSC_FALSE, idm));
  if (dmInterface != NULL) {
    *dmInterface = idm;
  } else PetscCall(DMDestroy(&idm));
  PetscCall(DMPlexConstructCohesiveCells(dm, hlabel, slabel, dmHybrid));
  PetscCall(DMPlexCopy_Internal(dm, PETSC_TRUE, PETSC_TRUE, *dmHybrid));
  if (hybridLabel != NULL) *hybridLabel = hlabel;
  else PetscCall(DMLabelDestroy(&hlabel));
  if (splitLabel != NULL) *splitLabel = slabel;
  {
    DM      cdm;
    DMLabel ctLabel;

    /* We need to somehow share the celltype label with the coordinate dm */
    PetscCall(DMGetCoordinateDM(*dmHybrid, &cdm));
    PetscCall(DMPlexGetCellTypeLabel(*dmHybrid, &ctLabel));
    PetscCall(DMSetLabel(cdm, ctLabel));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* Here we need the explicit assumption that:

     For any marked cell, the marked vertices constitute a single face
*/
static PetscErrorCode DMPlexMarkSubmesh_Uninterpolated(DM dm, DMLabel vertexLabel, PetscInt value, DMLabel subpointMap, PetscInt *numFaces, PetscInt *nFV, DM subdm)
{
  IS              subvertexIS = NULL;
  const PetscInt *subvertices;
  PetscInt       *pStart, *pEnd, pSize;
  PetscInt        depth, dim, d, numSubVerticesInitial = 0, v;

  PetscFunctionBegin;
  *numFaces = 0;
  *nFV      = 0;
  PetscCall(DMPlexGetDepth(dm, &depth));
  PetscCall(DMGetDimension(dm, &dim));
  pSize = PetscMax(depth, dim) + 1;
  PetscCall(PetscMalloc2(pSize, &pStart, pSize, &pEnd));
  for (d = 0; d <= depth; ++d) PetscCall(DMPlexGetSimplexOrBoxCells(dm, depth - d, &pStart[d], &pEnd[d]));
  /* Loop over initial vertices and mark all faces in the collective star() */
  if (vertexLabel != NULL) PetscCall(DMLabelGetStratumIS(vertexLabel, value, &subvertexIS));
  if (subvertexIS != NULL) {
    PetscCall(ISGetSize(subvertexIS, &numSubVerticesInitial));
    PetscCall(ISGetIndices(subvertexIS, &subvertices));
  }
  for (v = 0; v < numSubVerticesInitial; ++v) {
    const PetscInt vertex = subvertices[v];
    PetscInt      *star   = NULL;
    PetscInt       starSize, s, numCells = 0, c;

    PetscCall(DMPlexGetTransitiveClosure(dm, vertex, PETSC_FALSE, &starSize, &star));
    for (s = 0; s < starSize * 2; s += 2) {
      const PetscInt point = star[s];
      if (point >= pStart[depth] && point < pEnd[depth]) star[numCells++] = point;
    }
    for (c = 0; c < numCells; ++c) {
      const PetscInt cell    = star[c];
      PetscInt      *closure = NULL;
      PetscInt       closureSize, cl;
      PetscInt       cellLoc, numCorners = 0, faceSize = 0;

      PetscCall(DMLabelGetValue(subpointMap, cell, &cellLoc));
      if (cellLoc == 2) continue;
      PetscCheck(cellLoc < 0, PetscObjectComm((PetscObject)dm), PETSC_ERR_PLIB, "Cell %" PetscInt_FMT " has dimension %" PetscInt_FMT " in the surface label", cell, cellLoc);
      PetscCall(DMPlexGetTransitiveClosure(dm, cell, PETSC_TRUE, &closureSize, &closure));
      for (cl = 0; cl < closureSize * 2; cl += 2) {
        const PetscInt point = closure[cl];
        PetscInt       vertexLoc;

        if (point >= pStart[0] && point < pEnd[0]) {
          ++numCorners;
          PetscCall(DMLabelGetValue(vertexLabel, point, &vertexLoc));
          if (vertexLoc == value) closure[faceSize++] = point;
        }
      }
      if (!*nFV) PetscCall(DMPlexGetNumFaceVertices(dm, dim, numCorners, nFV));
      PetscCheck(faceSize <= *nFV, PetscObjectComm((PetscObject)dm), PETSC_ERR_ARG_WRONG, "Invalid submesh: Too many vertices %" PetscInt_FMT " of an element on the surface", faceSize);
      if (faceSize == *nFV) {
        const PetscInt *cells = NULL;
        PetscInt        numCells;

        ++(*numFaces);
        for (cl = 0; cl < faceSize; ++cl) PetscCall(DMLabelSetValue(subpointMap, closure[cl], 0));
        PetscCall(DMPlexGetJoin(dm, faceSize, closure, &numCells, &cells));
        for (PetscInt nc = 0; nc < numCells; ++nc) PetscCall(DMLabelSetValue(subpointMap, cells[nc], 2));
        PetscCall(DMPlexRestoreJoin(dm, faceSize, closure, &numCells, &cells));
      }
      PetscCall(DMPlexRestoreTransitiveClosure(dm, cell, PETSC_TRUE, &closureSize, &closure));
    }
    PetscCall(DMPlexRestoreTransitiveClosure(dm, vertex, PETSC_FALSE, &starSize, &star));
  }
  if (subvertexIS != NULL) PetscCall(ISRestoreIndices(subvertexIS, &subvertices));
  PetscCall(ISDestroy(&subvertexIS));
  PetscCall(PetscFree2(pStart, pEnd));
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode DMPlexMarkSubmesh_Interpolated(DM dm, DMLabel vertexLabel, PetscInt value, PetscBool markedFaces, PetscBool addCells, DMLabel subpointMap, DM subdm)
{
  IS              subvertexIS = NULL;
  const PetscInt *subvertices;
  PetscInt       *pStart, *pEnd;
  PetscInt        dim, d, numSubVerticesInitial = 0, v;

  PetscFunctionBegin;
  PetscCall(DMGetDimension(dm, &dim));
  PetscCall(PetscMalloc2(dim + 1, &pStart, dim + 1, &pEnd));
  for (d = 0; d <= dim; ++d) PetscCall(DMPlexGetSimplexOrBoxCells(dm, dim - d, &pStart[d], &pEnd[d]));
  /* Loop over initial vertices and mark all faces in the collective star() */
  if (vertexLabel != NULL) {
    PetscCall(DMLabelGetStratumIS(vertexLabel, value, &subvertexIS));
    if (subvertexIS != NULL) {
      PetscCall(ISGetSize(subvertexIS, &numSubVerticesInitial));
      PetscCall(ISGetIndices(subvertexIS, &subvertices));
    }
  }
  for (v = 0; v < numSubVerticesInitial; ++v) {
    const PetscInt vertex = subvertices[v];
    PetscInt      *star   = NULL;
    PetscInt       starSize, s, numFaces = 0, f;

    PetscCall(DMPlexGetTransitiveClosure(dm, vertex, PETSC_FALSE, &starSize, &star));
    for (s = 0; s < starSize * 2; s += 2) {
      const PetscInt point = star[s];
      PetscInt       faceLoc;

      if (point >= pStart[dim - 1] && point < pEnd[dim - 1]) {
        if (markedFaces == PETSC_TRUE) {
          PetscCall(DMLabelGetValue(vertexLabel, point, &faceLoc));
          if (faceLoc < 0) continue;
        }
        star[numFaces++] = point;
      }
    }
    for (f = 0; f < numFaces; ++f) {
      const PetscInt face    = star[f];
      PetscInt      *closure = NULL;
      PetscInt       closureSize, c;
      PetscInt       faceLoc;

      PetscCall(DMLabelGetValue(subpointMap, face, &faceLoc));
      if (faceLoc == dim - 1) continue;
      PetscCheck(faceLoc < 0, PetscObjectComm((PetscObject)dm), PETSC_ERR_PLIB, "Face %" PetscInt_FMT " has dimension %" PetscInt_FMT " in the surface label", face, faceLoc);
      PetscCall(DMPlexGetTransitiveClosure(dm, face, PETSC_TRUE, &closureSize, &closure));
      for (c = 0; c < closureSize * 2; c += 2) {
        const PetscInt point = closure[c];
        PetscInt       vertexLoc;

        if (point >= pStart[0] && point < pEnd[0]) {
          PetscCall(DMLabelGetValue(vertexLabel, point, &vertexLoc));
          if (vertexLoc != value) break;
        }
      }
      if (c == closureSize * 2) {
        const PetscInt *support;
        PetscInt        supportSize;

        for (c = 0; c < closureSize * 2; c += 2) {
          const PetscInt point = closure[c];

          for (d = 0; d < dim; ++d) {
            if (point >= pStart[d] && point < pEnd[d]) {
              PetscCall(DMLabelSetValue(subpointMap, point, d));
              break;
            }
          }
        }
        PetscCall(DMPlexGetSupportSize(dm, face, &supportSize));
        PetscCall(DMPlexGetSupport(dm, face, &support));
        if (addCells == PETSC_TRUE)
          for (PetscInt s = 0; s < supportSize; ++s) PetscCall(DMLabelSetValue(subpointMap, support[s], dim));
      }
      PetscCall(DMPlexRestoreTransitiveClosure(dm, face, PETSC_TRUE, &closureSize, &closure));
    }
    PetscCall(DMPlexRestoreTransitiveClosure(dm, vertex, PETSC_FALSE, &starSize, &star));
  }
  if (subvertexIS != NULL) PetscCall(ISRestoreIndices(subvertexIS, &subvertices));
  PetscCall(ISDestroy(&subvertexIS));
  PetscCall(PetscFree2(pStart, pEnd));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode DMPlexMarkCohesiveSubmesh_Uninterpolated(DM dm, PetscBool hasLagrange, const char labelname[], PetscInt value, DMLabel subpointMap, PetscInt *numFaces, PetscInt *nFV, PetscInt *subCells[], DM subdm)
{
  DMLabel         label = NULL;
  const PetscInt *cone;
  PetscInt        dim, cMax, cEnd, c, subc = 0, p, coneSize = -1;

  PetscFunctionBegin;
  *numFaces = 0;
  *nFV      = 0;
  if (labelname != NULL) PetscCall(DMGetLabel(dm, labelname, &label));
  *subCells = NULL;
  PetscCall(DMGetDimension(dm, &dim));
  PetscCall(DMPlexGetTensorPrismBounds_Internal(dm, dim, &cMax, &cEnd));
  if (cMax < 0) PetscFunctionReturn(PETSC_SUCCESS);
  if (label != NULL) {
    for (c = cMax; c < cEnd; ++c) {
      PetscInt val;

      PetscCall(DMLabelGetValue(label, c, &val));
      if (val == value) {
        ++(*numFaces);
        PetscCall(DMPlexGetConeSize(dm, c, &coneSize));
      }
    }
  } else {
    *numFaces = cEnd - cMax;
    PetscCall(DMPlexGetConeSize(dm, cMax, &coneSize));
  }
  PetscCall(PetscMalloc1(*numFaces * 2, subCells));
  if (!*numFaces) PetscFunctionReturn(PETSC_SUCCESS);
  *nFV = hasLagrange == PETSC_TRUE ? coneSize / 3 : coneSize / 2;
  for (c = cMax; c < cEnd; ++c) {
    const PetscInt *cells;
    PetscInt        numCells;

    if (label != NULL) {
      PetscInt val;

      PetscCall(DMLabelGetValue(label, c, &val));
      if (val != value) continue;
    }
    PetscCall(DMPlexGetCone(dm, c, &cone));
    for (p = 0; p < *nFV; ++p) PetscCall(DMLabelSetValue(subpointMap, cone[p], 0));
    /* Negative face */
    PetscCall(DMPlexGetJoin(dm, *nFV, cone, &numCells, &cells));
    /* Not true in parallel
    PetscCheck(numCells == 2,PETSC_COMM_SELF, PETSC_ERR_ARG_WRONG, "Cohesive cells should separate two cells"); */
    for (p = 0; p < numCells; ++p) {
      PetscCall(DMLabelSetValue(subpointMap, cells[p], 2));
      (*subCells)[subc++] = cells[p];
    }
    PetscCall(DMPlexRestoreJoin(dm, *nFV, cone, &numCells, &cells));
    /* Positive face is not included */
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode DMPlexMarkCohesiveSubmesh_Interpolated(DM dm, DMLabel label, PetscInt value, DMLabel subpointMap, DM subdm)
{
  PetscInt *pStart, *pEnd;
  PetscInt  dim, cMax, cEnd, c, d;

  PetscFunctionBegin;
  PetscCall(DMGetDimension(dm, &dim));
  PetscCall(DMPlexGetTensorPrismBounds_Internal(dm, dim, &cMax, &cEnd));
  if (cMax < 0) PetscFunctionReturn(PETSC_SUCCESS);
  PetscCall(PetscMalloc2(dim + 1, &pStart, dim + 1, &pEnd));
  for (d = 0; d <= dim; ++d) PetscCall(DMPlexGetDepthStratum(dm, d, &pStart[d], &pEnd[d]));
  for (c = cMax; c < cEnd; ++c) {
    const PetscInt *cone;
    PetscInt       *closure = NULL;
    PetscInt        fconeSize, coneSize, closureSize, cl, val;

    if (label != NULL) {
      PetscCall(DMLabelGetValue(label, c, &val));
      if (val != value) continue;
    }
    PetscCall(DMPlexGetConeSize(dm, c, &coneSize));
    PetscCall(DMPlexGetCone(dm, c, &cone));
    PetscCall(DMPlexGetConeSize(dm, cone[0], &fconeSize));
    PetscCheck(coneSize == (fconeSize ? fconeSize : 1) + 2, PETSC_COMM_SELF, PETSC_ERR_ARG_WRONG, "Cohesive cells should separate two cells");
    /* Negative face */
    PetscCall(DMPlexGetTransitiveClosure(dm, cone[0], PETSC_TRUE, &closureSize, &closure));
    for (cl = 0; cl < closureSize * 2; cl += 2) {
      const PetscInt point = closure[cl];

      for (d = 0; d <= dim; ++d) {
        if (point >= pStart[d] && point < pEnd[d]) {
          PetscCall(DMLabelSetValue(subpointMap, point, d));
          break;
        }
      }
    }
    PetscCall(DMPlexRestoreTransitiveClosure(dm, cone[0], PETSC_TRUE, &closureSize, &closure));
    /* Cells -- positive face is not included */
    for (cl = 0; cl < 1; ++cl) {
      const PetscInt *support;
      PetscInt        supportSize;

      PetscCall(DMPlexGetSupportSize(dm, cone[cl], &supportSize));
      /* PetscCheck(supportSize == 2,PETSC_COMM_SELF, PETSC_ERR_ARG_WRONG, "Cohesive faces should separate two cells"); */
      PetscCall(DMPlexGetSupport(dm, cone[cl], &support));
      for (PetscInt s = 0; s < supportSize; ++s) PetscCall(DMLabelSetValue(subpointMap, support[s], dim));
    }
  }
  PetscCall(PetscFree2(pStart, pEnd));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode DMPlexGetFaceOrientation(DM dm, PetscInt cell, PetscInt numCorners, PetscInt indices[], PetscInt oppositeVertex, PetscInt origVertices[], PetscInt faceVertices[], PetscBool *posOriented)
{
  MPI_Comm       comm;
  PetscBool      posOrient = PETSC_FALSE;
  const PetscInt debug     = 0;
  PetscInt       cellDim, faceSize, f;

  PetscFunctionBegin;
  PetscCall(PetscObjectGetComm((PetscObject)dm, &comm));
  PetscCall(DMGetDimension(dm, &cellDim));
  if (debug) PetscCall(PetscPrintf(comm, "cellDim: %" PetscInt_FMT " numCorners: %" PetscInt_FMT "\n", cellDim, numCorners));

  if (cellDim == 1 && numCorners == 2) {
    /* Triangle */
    faceSize  = numCorners - 1;
    posOrient = !(oppositeVertex % 2) ? PETSC_TRUE : PETSC_FALSE;
  } else if (cellDim == 2 && numCorners == 3) {
    /* Triangle */
    faceSize  = numCorners - 1;
    posOrient = !(oppositeVertex % 2) ? PETSC_TRUE : PETSC_FALSE;
  } else if (cellDim == 3 && numCorners == 4) {
    /* Tetrahedron */
    faceSize  = numCorners - 1;
    posOrient = (oppositeVertex % 2) ? PETSC_TRUE : PETSC_FALSE;
  } else if (cellDim == 1 && numCorners == 3) {
    /* Quadratic line */
    faceSize  = 1;
    posOrient = PETSC_TRUE;
  } else if (cellDim == 2 && numCorners == 4) {
    /* Quads */
    faceSize = 2;
    if (indices[1] > indices[0] && indices[1] - indices[0] == 1) {
      posOrient = PETSC_TRUE;
    } else if (indices[0] == 3 && indices[1] == 0) {
      posOrient = PETSC_TRUE;
    } else {
      PetscCheck((indices[0] > indices[1] && indices[0] - indices[1] == 1) || (indices[0] == 0 && indices[1] == 3), comm, PETSC_ERR_ARG_WRONG, "Invalid quad crossedge");
      posOrient = PETSC_FALSE;
    }
  } else if (cellDim == 2 && numCorners == 6) {
    /* Quadratic triangle (I hate this) */
    /* Edges are determined by the first 2 vertices (corners of edges) */
    const PetscInt faceSizeTri = 3;
    PetscInt       sortedIndices[3], i, iFace;
    PetscBool      found                    = PETSC_FALSE;
    PetscInt       faceVerticesTriSorted[9] = {
      0, 3, 4, /* bottom */
      1, 4, 5, /* right */
      2, 3, 5, /* left */
    };
    PetscInt faceVerticesTri[9] = {
      0, 3, 4, /* bottom */
      1, 4, 5, /* right */
      2, 5, 3, /* left */
    };

    for (i = 0; i < faceSizeTri; ++i) sortedIndices[i] = indices[i];
    PetscCall(PetscSortInt(faceSizeTri, sortedIndices));
    for (iFace = 0; iFace < 3; ++iFace) {
      const PetscInt ii = iFace * faceSizeTri;
      PetscInt       fVertex, cVertex;

      if (sortedIndices[0] == faceVerticesTriSorted[ii + 0] && sortedIndices[1] == faceVerticesTriSorted[ii + 1]) {
        for (fVertex = 0; fVertex < faceSizeTri; ++fVertex) {
          for (cVertex = 0; cVertex < faceSizeTri; ++cVertex) {
            if (indices[cVertex] == faceVerticesTri[ii + fVertex]) {
              faceVertices[fVertex] = origVertices[cVertex];
              break;
            }
          }
        }
        found = PETSC_TRUE;
        break;
      }
    }
    PetscCheck(found == PETSC_TRUE, comm, PETSC_ERR_ARG_WRONG, "Invalid tri crossface");
    if (posOriented != NULL) *posOriented = PETSC_TRUE;
    PetscFunctionReturn(PETSC_SUCCESS);
  } else if (cellDim == 2 && numCorners == 9) {
    /* Quadratic quad (I hate this) */
    /* Edges are determined by the first 2 vertices (corners of edges) */
    const PetscInt faceSizeQuad = 3;
    PetscInt       sortedIndices[3], i, iFace;
    PetscBool      found                      = PETSC_FALSE;
    PetscInt       faceVerticesQuadSorted[12] = {
      0, 1, 4, /* bottom */
      1, 2, 5, /* right */
      2, 3, 6, /* top */
      0, 3, 7, /* left */
    };
    PetscInt faceVerticesQuad[12] = {
      0, 1, 4, /* bottom */
      1, 2, 5, /* right */
      2, 3, 6, /* top */
      3, 0, 7, /* left */
    };

    for (i = 0; i < faceSizeQuad; ++i) sortedIndices[i] = indices[i];
    PetscCall(PetscSortInt(faceSizeQuad, sortedIndices));
    for (iFace = 0; iFace < 4; ++iFace) {
      const PetscInt ii = iFace * faceSizeQuad;
      PetscInt       fVertex, cVertex;

      if (sortedIndices[0] == faceVerticesQuadSorted[ii + 0] && sortedIndices[1] == faceVerticesQuadSorted[ii + 1]) {
        for (fVertex = 0; fVertex < faceSizeQuad; ++fVertex) {
          for (cVertex = 0; cVertex < faceSizeQuad; ++cVertex) {
            if (indices[cVertex] == faceVerticesQuad[ii + fVertex]) {
              faceVertices[fVertex] = origVertices[cVertex];
              break;
            }
          }
        }
        found = PETSC_TRUE;
        break;
      }
    }
    PetscCheck(found == PETSC_TRUE, comm, PETSC_ERR_ARG_WRONG, "Invalid quad crossface");
    if (posOriented != NULL) *posOriented = PETSC_TRUE;
    PetscFunctionReturn(PETSC_SUCCESS);
  } else if (cellDim == 3 && numCorners == 8) {
    /* Hexes
       A hex is two oriented quads with the normal of the first
       pointing up at the second.

          7---6
         /|  /|
        4---5 |
        | 1-|-2
        |/  |/
        0---3

        Faces are determined by the first 4 vertices (corners of faces) */
    const PetscInt faceSizeHex = 4;
    PetscInt       sortedIndices[4], i, iFace;
    PetscBool      found                     = PETSC_FALSE;
    PetscInt       faceVerticesHexSorted[24] = {
      0, 1, 2, 3, /* bottom */
      4, 5, 6, 7, /* top */
      0, 3, 4, 5, /* front */
      2, 3, 5, 6, /* right */
      1, 2, 6, 7, /* back */
      0, 1, 4, 7, /* left */
    };
    PetscInt faceVerticesHex[24] = {
      1, 2, 3, 0, /* bottom */
      4, 5, 6, 7, /* top */
      0, 3, 5, 4, /* front */
      3, 2, 6, 5, /* right */
      2, 1, 7, 6, /* back */
      1, 0, 4, 7, /* left */
    };

    for (i = 0; i < faceSizeHex; ++i) sortedIndices[i] = indices[i];
    PetscCall(PetscSortInt(faceSizeHex, sortedIndices));
    for (iFace = 0; iFace < 6; ++iFace) {
      const PetscInt ii = iFace * faceSizeHex;
      PetscInt       fVertex, cVertex;

      if (sortedIndices[0] == faceVerticesHexSorted[ii + 0] && sortedIndices[1] == faceVerticesHexSorted[ii + 1] && sortedIndices[2] == faceVerticesHexSorted[ii + 2] && sortedIndices[3] == faceVerticesHexSorted[ii + 3]) {
        for (fVertex = 0; fVertex < faceSizeHex; ++fVertex) {
          for (cVertex = 0; cVertex < faceSizeHex; ++cVertex) {
            if (indices[cVertex] == faceVerticesHex[ii + fVertex]) {
              faceVertices[fVertex] = origVertices[cVertex];
              break;
            }
          }
        }
        found = PETSC_TRUE;
        break;
      }
    }
    PetscCheck(found == PETSC_TRUE, comm, PETSC_ERR_ARG_WRONG, "Invalid hex crossface");
    if (posOriented != NULL) *posOriented = PETSC_TRUE;
    PetscFunctionReturn(PETSC_SUCCESS);
  } else if (cellDim == 3 && numCorners == 10) {
    /* Quadratic tet */
    /* Faces are determined by the first 3 vertices (corners of faces) */
    const PetscInt faceSizeTet = 6;
    PetscInt       sortedIndices[6], i, iFace;
    PetscBool      found                     = PETSC_FALSE;
    PetscInt       faceVerticesTetSorted[24] = {
      0, 1, 2, 6, 7, 8, /* bottom */
      0, 3, 4, 6, 7, 9, /* front */
      1, 4, 5, 7, 8, 9, /* right */
      2, 3, 5, 6, 8, 9, /* left */
    };
    PetscInt faceVerticesTet[24] = {
      0, 1, 2, 6, 7, 8, /* bottom */
      0, 4, 3, 6, 7, 9, /* front */
      1, 5, 4, 7, 8, 9, /* right */
      2, 3, 5, 8, 6, 9, /* left */
    };

    for (i = 0; i < faceSizeTet; ++i) sortedIndices[i] = indices[i];
    PetscCall(PetscSortInt(faceSizeTet, sortedIndices));
    for (iFace = 0; iFace < 4; ++iFace) {
      const PetscInt ii = iFace * faceSizeTet;
      PetscInt       cVertex;

      if (sortedIndices[0] == faceVerticesTetSorted[ii + 0] && sortedIndices[1] == faceVerticesTetSorted[ii + 1] && sortedIndices[2] == faceVerticesTetSorted[ii + 2] && sortedIndices[3] == faceVerticesTetSorted[ii + 3]) {
        for (PetscInt fVertex = 0; fVertex < faceSizeTet; ++fVertex) {
          for (cVertex = 0; cVertex < faceSizeTet; ++cVertex) {
            if (indices[cVertex] == faceVerticesTet[ii + fVertex]) {
              faceVertices[fVertex] = origVertices[cVertex];
              break;
            }
          }
        }
        found = PETSC_TRUE;
        break;
      }
    }
    PetscCheck(found == PETSC_TRUE, comm, PETSC_ERR_ARG_WRONG, "Invalid tet crossface");
    if (posOriented != NULL) *posOriented = PETSC_TRUE;
    PetscFunctionReturn(PETSC_SUCCESS);
  } else if (cellDim == 3 && numCorners == 27) {
    /* Quadratic hexes (I hate this)
       A hex is two oriented quads with the normal of the first
       pointing up at the second.

         7---6
        /|  /|
       4---5 |
       | 3-|-2
       |/  |/
       0---1

       Faces are determined by the first 4 vertices (corners of faces) */
    const PetscInt faceSizeQuadHex = 9;
    PetscInt       sortedIndices[9], i, iFace;
    PetscBool      found                         = PETSC_FALSE;
    PetscInt       faceVerticesQuadHexSorted[54] = {
      0, 1, 2, 3, 8,  9,  10, 11, 24, /* bottom */
      4, 5, 6, 7, 12, 13, 14, 15, 25, /* top */
      0, 1, 4, 5, 8,  12, 16, 17, 22, /* front */
      1, 2, 5, 6, 9,  13, 17, 18, 21, /* right */
      2, 3, 6, 7, 10, 14, 18, 19, 23, /* back */
      0, 3, 4, 7, 11, 15, 16, 19, 20, /* left */
    };
    PetscInt faceVerticesQuadHex[54] = {
      3, 2, 1, 0, 10, 9,  8,  11, 24, /* bottom */
      4, 5, 6, 7, 12, 13, 14, 15, 25, /* top */
      0, 1, 5, 4, 8,  17, 12, 16, 22, /* front */
      1, 2, 6, 5, 9,  18, 13, 17, 21, /* right */
      2, 3, 7, 6, 10, 19, 14, 18, 23, /* back */
      3, 0, 4, 7, 11, 16, 15, 19, 20  /* left */
    };

    for (i = 0; i < faceSizeQuadHex; ++i) sortedIndices[i] = indices[i];
    PetscCall(PetscSortInt(faceSizeQuadHex, sortedIndices));
    for (iFace = 0; iFace < 6; ++iFace) {
      const PetscInt ii = iFace * faceSizeQuadHex;

      if (sortedIndices[0] == faceVerticesQuadHexSorted[ii + 0] && sortedIndices[1] == faceVerticesQuadHexSorted[ii + 1] && sortedIndices[2] == faceVerticesQuadHexSorted[ii + 2] && sortedIndices[3] == faceVerticesQuadHexSorted[ii + 3]) {
        for (PetscInt fVertex = 0; fVertex < faceSizeQuadHex; ++fVertex) {
          for (PetscInt cVertex = 0; cVertex < faceSizeQuadHex; ++cVertex) {
            if (indices[cVertex] == faceVerticesQuadHex[ii + fVertex]) {
              faceVertices[fVertex] = origVertices[cVertex];
              break;
            }
          }
        }
        found = PETSC_TRUE;
        break;
      }
    }
    PetscCheck(found == PETSC_TRUE, comm, PETSC_ERR_ARG_WRONG, "Invalid hex crossface");
    if (posOriented != NULL) *posOriented = PETSC_TRUE;
    PetscFunctionReturn(PETSC_SUCCESS);
  } else SETERRQ(comm, PETSC_ERR_ARG_WRONG, "Unknown cell type for faceOrientation().");
  if (posOrient == PETSC_FALSE) {
    if (debug) PetscCall(PetscPrintf(comm, "  Reversing initial face orientation\n"));
    for (f = 0; f < faceSize; ++f) faceVertices[f] = origVertices[faceSize - 1 - f];
  } else {
    if (debug) PetscCall(PetscPrintf(comm, "  Keeping initial face orientation\n"));
    for (f = 0; f < faceSize; ++f) faceVertices[f] = origVertices[f];
  }
  if (posOriented != NULL) *posOriented = posOrient;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  DMPlexGetOrientedFace - Given a cell and a face, as a set of vertices, return the oriented face, as a set of vertices,
  in faceVertices. The orientation is such that the face normal points out of the cell

  Not Collective

  Input Parameters:
+ dm           - The original mesh
. cell         - The cell mesh point
. faceSize     - The number of vertices on the face
. face         - The face vertices
. numCorners   - The number of vertices on the cell
. indices      - Local numbering of face vertices in cell cone
- origVertices - Original face vertices

  Output Parameters:
+ faceVertices - The face vertices properly oriented
- posOriented  - `PETSC_TRUE` if the face was oriented with outward normal

  Level: developer

.seealso: [](ch_unstructured), `DM`, `DMPLEX`, `DMPlexGetCone()`
@*/
PetscErrorCode DMPlexGetOrientedFace(DM dm, PetscInt cell, PetscInt faceSize, const PetscInt face[], PetscInt numCorners, PetscInt indices[], PetscInt origVertices[], PetscInt faceVertices[], PetscBool *posOriented)
{
  const PetscInt *cone = NULL;
  PetscInt        coneSize, v, f, v2;
  PetscInt        oppositeVertex = -1;

  PetscFunctionBegin;
  PetscCall(DMPlexGetConeSize(dm, cell, &coneSize));
  PetscCall(DMPlexGetCone(dm, cell, &cone));
  for (v = 0, v2 = 0; v < coneSize; ++v) {
    PetscBool found = PETSC_FALSE;

    for (f = 0; f < faceSize; ++f) {
      if (face[f] == cone[v]) {
        found = PETSC_TRUE;
        break;
      }
    }
    if (found == PETSC_TRUE) {
      indices[v2]      = v;
      origVertices[v2] = cone[v];
      ++v2;
    } else {
      oppositeVertex = v;
    }
  }
  PetscCall(DMPlexGetFaceOrientation(dm, cell, numCorners, indices, oppositeVertex, origVertices, faceVertices, posOriented));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*
  DMPlexInsertFace_Internal - Puts a face into the mesh

  Not Collective

  Input Parameters:
  + dm              - The `DMPLEX`
  . numFaceVertex   - The number of vertices in the face
  . faceVertices    - The vertices in the face for `dm`
  . subfaceVertices - The vertices in the face for subdm
  . numCorners      - The number of vertices in the `cell`
  . cell            - A cell in `dm` containing the face
  . subcell         - A cell in subdm containing the face
  . firstFace       - First face in the mesh
  - newFacePoint    - Next face in the mesh

  Output Parameter:
  . newFacePoint - Contains next face point number on input, updated on output

  Level: developer
*/
static PetscErrorCode DMPlexInsertFace_Internal(DM dm, DM subdm, PetscInt numFaceVertices, const PetscInt faceVertices[], const PetscInt subfaceVertices[], PetscInt numCorners, PetscInt cell, PetscInt subcell, PetscInt firstFace, PetscInt *newFacePoint)
{
  MPI_Comm        comm;
  DM_Plex        *submesh = (DM_Plex *)subdm->data;
  const PetscInt *faces;
  PetscInt        numFaces, coneSize;

  PetscFunctionBegin;
  PetscCall(PetscObjectGetComm((PetscObject)dm, &comm));
  PetscCall(DMPlexGetConeSize(subdm, subcell, &coneSize));
  PetscCheck(coneSize == 1, comm, PETSC_ERR_ARG_OUTOFRANGE, "Cone size of cell %" PetscInt_FMT " is %" PetscInt_FMT " != 1", cell, coneSize);
#if 0
  /* Cannot use this because support() has not been constructed yet */
  PetscCall(DMPlexGetJoin(subdm, numFaceVertices, subfaceVertices, &numFaces, &faces));
#else
  {
    PetscInt f;

    numFaces = 0;
    PetscCall(DMGetWorkArray(subdm, 1, MPIU_INT, (void **)&faces));
    for (f = firstFace; f < *newFacePoint; ++f) {
      PetscInt dof, off, d;

      PetscCall(PetscSectionGetDof(submesh->coneSection, f, &dof));
      PetscCall(PetscSectionGetOffset(submesh->coneSection, f, &off));
      /* Yes, I know this is quadratic, but I expect the sizes to be <5 */
      for (d = 0; d < dof; ++d) {
        const PetscInt p = submesh->cones[off + d];
        PetscInt       v;

        for (v = 0; v < numFaceVertices; ++v) {
          if (subfaceVertices[v] == p) break;
        }
        if (v == numFaceVertices) break;
      }
      if (d == dof) {
        numFaces               = 1;
        ((PetscInt *)faces)[0] = f;
      }
    }
  }
#endif
  PetscCheck(numFaces <= 1, comm, PETSC_ERR_ARG_WRONG, "Vertex set had %" PetscInt_FMT " faces, not one", numFaces);
  if (numFaces == 1) {
    /* Add the other cell neighbor for this face */
    PetscCall(DMPlexSetCone(subdm, subcell, faces));
  } else {
    PetscInt *indices, *origVertices, *orientedVertices, *orientedSubVertices, v, ov;
    PetscBool posOriented;

    PetscCall(DMGetWorkArray(subdm, 4 * numFaceVertices * sizeof(PetscInt), MPIU_INT, &orientedVertices));
    origVertices        = &orientedVertices[numFaceVertices];
    indices             = &orientedVertices[numFaceVertices * 2];
    orientedSubVertices = &orientedVertices[numFaceVertices * 3];
    PetscCall(DMPlexGetOrientedFace(dm, cell, numFaceVertices, faceVertices, numCorners, indices, origVertices, orientedVertices, &posOriented));
    /* TODO: I know that routine should return a permutation, not the indices */
    for (v = 0; v < numFaceVertices; ++v) {
      const PetscInt vertex = faceVertices[v], subvertex = subfaceVertices[v];
      for (ov = 0; ov < numFaceVertices; ++ov) {
        if (orientedVertices[ov] == vertex) {
          orientedSubVertices[ov] = subvertex;
          break;
        }
      }
      PetscCheck(ov != numFaceVertices, comm, PETSC_ERR_PLIB, "Could not find face vertex %" PetscInt_FMT " in orientated set", vertex);
    }
    PetscCall(DMPlexSetCone(subdm, *newFacePoint, orientedSubVertices));
    PetscCall(DMPlexSetCone(subdm, subcell, newFacePoint));
    PetscCall(DMRestoreWorkArray(subdm, 4 * numFaceVertices * sizeof(PetscInt), MPIU_INT, &orientedVertices));
    ++(*newFacePoint);
  }
#if 0
  PetscCall(DMPlexRestoreJoin(subdm, numFaceVertices, subfaceVertices, &numFaces, &faces));
#else
  PetscCall(DMRestoreWorkArray(subdm, 1, MPIU_INT, (void **)&faces));
#endif
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode DMPlexCreateSubmesh_Uninterpolated(DM dm, DMLabel vertexLabel, PetscInt value, DM subdm)
{
  MPI_Comm        comm;
  DMLabel         subpointMap;
  IS              subvertexIS, subcellIS;
  const PetscInt *subVertices, *subCells;
  PetscInt        numSubVertices, firstSubVertex, numSubCells;
  PetscInt       *subface, maxConeSize, numSubFaces = 0, firstSubFace, newFacePoint, nFV = 0;
  PetscInt        vStart, vEnd, c, f;

  PetscFunctionBegin;
  PetscCall(PetscObjectGetComm((PetscObject)dm, &comm));
  /* Create subpointMap which marks the submesh */
  PetscCall(DMLabelCreate(PETSC_COMM_SELF, "subpoint_map", &subpointMap));
  PetscCall(DMPlexSetSubpointMap(subdm, subpointMap));
  if (vertexLabel != NULL) PetscCall(DMPlexMarkSubmesh_Uninterpolated(dm, vertexLabel, value, subpointMap, &numSubFaces, &nFV, subdm));
  /* Setup chart */
  PetscCall(DMLabelGetStratumSize(subpointMap, 0, &numSubVertices));
  PetscCall(DMLabelGetStratumSize(subpointMap, 2, &numSubCells));
  PetscCall(DMPlexSetChart(subdm, 0, numSubCells + numSubFaces + numSubVertices));
  PetscCall(DMPlexSetVTKCellHeight(subdm, 1));
  /* Set cone sizes */
  firstSubVertex = numSubCells;
  firstSubFace   = numSubCells + numSubVertices;
  newFacePoint   = firstSubFace;
  PetscCall(DMLabelGetStratumIS(subpointMap, 0, &subvertexIS));
  if (subvertexIS != NULL) PetscCall(ISGetIndices(subvertexIS, &subVertices));
  PetscCall(DMLabelGetStratumIS(subpointMap, 2, &subcellIS));
  if (subcellIS != NULL) PetscCall(ISGetIndices(subcellIS, &subCells));
  for (c = 0; c < numSubCells; ++c) PetscCall(DMPlexSetConeSize(subdm, c, 1));
  for (f = firstSubFace; f < firstSubFace + numSubFaces; ++f) PetscCall(DMPlexSetConeSize(subdm, f, nFV));
  PetscCall(DMSetUp(subdm));
  PetscCall(DMLabelDestroy(&subpointMap));
  /* Create face cones */
  PetscCall(DMPlexGetDepthStratum(dm, 0, &vStart, &vEnd));
  PetscCall(DMPlexGetMaxSizes(dm, &maxConeSize, NULL));
  PetscCall(DMGetWorkArray(subdm, maxConeSize, MPIU_INT, (void **)&subface));
  for (c = 0; c < numSubCells; ++c) {
    const PetscInt cell    = subCells[c];
    const PetscInt subcell = c;
    PetscInt      *closure = NULL;
    PetscInt       closureSize, cl, numCorners = 0, faceSize = 0;

    PetscCall(DMPlexGetTransitiveClosure(dm, cell, PETSC_TRUE, &closureSize, &closure));
    for (cl = 0; cl < closureSize * 2; cl += 2) {
      const PetscInt point = closure[cl];
      PetscInt       subVertex;

      if (point >= vStart && point < vEnd) {
        ++numCorners;
        PetscCall(PetscFindInt(point, numSubVertices, subVertices, &subVertex));
        if (subVertex >= 0) {
          closure[faceSize] = point;
          subface[faceSize] = firstSubVertex + subVertex;
          ++faceSize;
        }
      }
    }
    PetscCheck(faceSize <= nFV, comm, PETSC_ERR_ARG_WRONG, "Invalid submesh: Too many vertices %" PetscInt_FMT " of an element on the surface", faceSize);
    if (faceSize == nFV) PetscCall(DMPlexInsertFace_Internal(dm, subdm, faceSize, closure, subface, numCorners, cell, subcell, firstSubFace, &newFacePoint));
    PetscCall(DMPlexRestoreTransitiveClosure(dm, cell, PETSC_TRUE, &closureSize, &closure));
  }
  PetscCall(DMRestoreWorkArray(subdm, maxConeSize, MPIU_INT, (void **)&subface));
  PetscCall(DMPlexSymmetrize(subdm));
  PetscCall(DMPlexStratify(subdm));
  /* Build coordinates */
  {
    PetscSection coordSection, subCoordSection;
    Vec          coordinates, subCoordinates;
    PetscScalar *coords, *subCoords;
    PetscInt     numComp, coordSize, v;
    const char  *name;

    PetscCall(DMGetCoordinateSection(dm, &coordSection));
    PetscCall(DMGetCoordinatesLocal(dm, &coordinates));
    PetscCall(DMGetCoordinateSection(subdm, &subCoordSection));
    PetscCall(PetscSectionSetNumFields(subCoordSection, 1));
    PetscCall(PetscSectionGetFieldComponents(coordSection, 0, &numComp));
    PetscCall(PetscSectionSetFieldComponents(subCoordSection, 0, numComp));
    PetscCall(PetscSectionSetChart(subCoordSection, firstSubVertex, firstSubVertex + numSubVertices));
    for (v = 0; v < numSubVertices; ++v) {
      const PetscInt vertex    = subVertices[v];
      const PetscInt subvertex = firstSubVertex + v;
      PetscInt       dof;

      PetscCall(PetscSectionGetDof(coordSection, vertex, &dof));
      PetscCall(PetscSectionSetDof(subCoordSection, subvertex, dof));
      PetscCall(PetscSectionSetFieldDof(subCoordSection, subvertex, 0, dof));
    }
    PetscCall(PetscSectionSetUp(subCoordSection));
    PetscCall(PetscSectionGetStorageSize(subCoordSection, &coordSize));
    PetscCall(VecCreate(PETSC_COMM_SELF, &subCoordinates));
    PetscCall(PetscObjectGetName((PetscObject)coordinates, &name));
    PetscCall(PetscObjectSetName((PetscObject)subCoordinates, name));
    PetscCall(VecSetSizes(subCoordinates, coordSize, PETSC_DETERMINE));
    PetscCall(VecSetType(subCoordinates, VECSTANDARD));
    if (coordSize) {
      PetscCall(VecGetArray(coordinates, &coords));
      PetscCall(VecGetArray(subCoordinates, &subCoords));
      for (v = 0; v < numSubVertices; ++v) {
        const PetscInt vertex    = subVertices[v];
        const PetscInt subvertex = firstSubVertex + v;
        PetscInt       dof, off, sdof, soff, d;

        PetscCall(PetscSectionGetDof(coordSection, vertex, &dof));
        PetscCall(PetscSectionGetOffset(coordSection, vertex, &off));
        PetscCall(PetscSectionGetDof(subCoordSection, subvertex, &sdof));
        PetscCall(PetscSectionGetOffset(subCoordSection, subvertex, &soff));
        PetscCheck(dof == sdof, comm, PETSC_ERR_PLIB, "Coordinate dimension %" PetscInt_FMT " on subvertex %" PetscInt_FMT ", vertex %" PetscInt_FMT " should be %" PetscInt_FMT, sdof, subvertex, vertex, dof);
        for (d = 0; d < dof; ++d) subCoords[soff + d] = coords[off + d];
      }
      PetscCall(VecRestoreArray(coordinates, &coords));
      PetscCall(VecRestoreArray(subCoordinates, &subCoords));
    }
    PetscCall(DMSetCoordinatesLocal(subdm, subCoordinates));
    PetscCall(VecDestroy(&subCoordinates));
  }
  /* Cleanup */
  if (subvertexIS != NULL) PetscCall(ISRestoreIndices(subvertexIS, &subVertices));
  PetscCall(ISDestroy(&subvertexIS));
  if (subcellIS != NULL) PetscCall(ISRestoreIndices(subcellIS, &subCells));
  PetscCall(ISDestroy(&subcellIS));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* TODO: Fix this to properly propagate up error conditions it may find */
static inline PetscInt DMPlexFilterPoint_Internal(PetscInt point, PetscInt firstSubPoint, PetscInt numSubPoints, const PetscInt subPoints[])
{
  PetscInt       subPoint;
  PetscErrorCode ierr;

  ierr = PetscFindInt(point, numSubPoints, subPoints, &subPoint);
  if (ierr) return -1;
  return subPoint < 0 ? subPoint : firstSubPoint + subPoint;
}

/* TODO: Fix this to properly propagate up error conditions it may find */
static inline PetscInt DMPlexFilterPointPerm_Internal(PetscInt point, PetscInt firstSubPoint, PetscInt numSubPoints, const PetscInt subPoints[], const PetscInt subIndices[])
{
  PetscInt       subPoint;
  PetscErrorCode ierr;

  ierr = PetscFindInt(point, numSubPoints, subPoints, &subPoint);
  if (ierr) return -1;
  return subPoint < 0 ? subPoint : firstSubPoint + (subIndices != NULL ? subIndices[subPoint] : subPoint);
}

static PetscErrorCode DMPlexFilterLabels_Internal(DM dm, const PetscInt numSubPoints[], const PetscInt *subpoints[], const PetscInt firstSubPoint[], DM subdm)
{
  DMLabel  depthLabel;
  PetscInt Nl, l, d;

  PetscFunctionBegin;
  // Reset depth label for fast lookup
  PetscCall(DMPlexGetDepthLabel(dm, &depthLabel));
  PetscCall(DMLabelMakeAllInvalid_Internal(depthLabel));
  PetscCall(DMGetNumLabels(dm, &Nl));
  for (l = 0; l < Nl; ++l) {
    DMLabel         label, newlabel;
    const char     *lname;
    PetscBool       isDepth, isDim, isCelltype, isVTK;
    IS              valueIS;
    const PetscInt *values;
    PetscInt        Nv, v;

    PetscCall(DMGetLabelName(dm, l, &lname));
    PetscCall(PetscStrcmp(lname, "depth", &isDepth));
    PetscCall(PetscStrcmp(lname, "dim", &isDim));
    PetscCall(PetscStrcmp(lname, "celltype", &isCelltype));
    PetscCall(PetscStrcmp(lname, "vtk", &isVTK));
    if (isDepth == PETSC_TRUE || isDim == PETSC_TRUE || isCelltype == PETSC_TRUE || isVTK == PETSC_TRUE) continue;
    PetscCall(DMCreateLabel(subdm, lname));
    PetscCall(DMGetLabel(dm, lname, &label));
    PetscCall(DMGetLabel(subdm, lname, &newlabel));
    PetscCall(DMLabelGetDefaultValue(label, &v));
    PetscCall(DMLabelSetDefaultValue(newlabel, v));
    PetscCall(DMLabelGetValueIS(label, &valueIS));
    PetscCall(ISGetLocalSize(valueIS, &Nv));
    PetscCall(ISGetIndices(valueIS, &values));
    for (v = 0; v < Nv; ++v) {
      IS              pointIS;
      const PetscInt *points;
      PetscInt        Np, p;

      PetscCall(DMLabelGetStratumIS(label, values[v], &pointIS));
      PetscCall(ISGetLocalSize(pointIS, &Np));
      PetscCall(ISGetIndices(pointIS, &points));
      for (p = 0; p < Np; ++p) {
        const PetscInt point = points[p];
        PetscInt       subp, subdepth;

        PetscCall(DMPlexGetPointDepth(dm, point, &d));
        PetscCall(DMPlexGetDepth(subdm, &subdepth));
        if (d > subdepth) continue;
        subp = DMPlexFilterPoint_Internal(point, firstSubPoint[d], numSubPoints[d], subpoints[d]);
        if (subp >= 0) PetscCall(DMLabelSetValue(newlabel, subp, values[v]));
      }
      PetscCall(ISRestoreIndices(pointIS, &points));
      PetscCall(ISDestroy(&pointIS));
    }
    PetscCall(ISRestoreIndices(valueIS, &values));
    PetscCall(ISDestroy(&valueIS));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode DMPlexCreateSubmeshGeneric_Interpolated(DM dm, DMLabel label, PetscInt value, PetscBool markedFaces, PetscBool isCohesive, PetscInt cellHeight, PetscBool ignoreLabelHalo, PetscBool sanitizeSubmesh, PetscSF *ownershipTransferSF, DM subdm)
{
  MPI_Comm         comm;
  DMLabel          subpointMap;
  IS              *subpointIS;
  const PetscInt **subpoints;
  PetscInt        *numSubPoints, *firstSubPoint, *coneNew, *orntNew;
  PetscInt         totSubPoints = 0, maxConeSize, dim, sdim, cdim, p, d, coordinate_type;
  PetscMPIInt      rank;

  PetscFunctionBegin;
  PetscCall(PetscObjectGetComm((PetscObject)dm, &comm));
  PetscCallMPI(MPI_Comm_rank(comm, &rank));
  /* Create subpointMap which marks the submesh */
  PetscCall(DMLabelCreate(PETSC_COMM_SELF, "subpoint_map", &subpointMap));
  PetscCall(DMPlexSetSubpointMap(subdm, subpointMap));
  if (cellHeight) {
    if (isCohesive == PETSC_TRUE) PetscCall(DMPlexMarkCohesiveSubmesh_Interpolated(dm, label, value, subpointMap, subdm));
    else PetscCall(DMPlexMarkSubmesh_Interpolated(dm, label, value, markedFaces, PETSC_TRUE, subpointMap, subdm));
  } else {
    DMLabel         depth;
    IS              pointIS;
    const PetscInt *points;
    PetscInt        numPoints = 0, pStart, pEnd;
    PetscBool      *isGhost   = NULL;

    PetscCall(DMPlexGetChart(dm, &pStart, &pEnd));
    PetscCall(DMPlexGetDepthLabel(dm, &depth));
    if (label != NULL) PetscCall(DMLabelGetStratumIS(label, value, &pointIS));
    else {
      PetscInt cStart, cEnd;

      PetscCall(DMPlexGetHeightStratum(dm, 0, &cStart, &cEnd));
      PetscCall(ISCreateStride(PETSC_COMM_SELF, cEnd - cStart, cStart, 1, &pointIS));
    }
    if (pointIS != NULL) {
      PetscCall(ISGetIndices(pointIS, &points));
      PetscCall(ISGetLocalSize(pointIS, &numPoints));
    }
    if (ignoreLabelHalo == PETSC_TRUE) {
      PetscSF         pointSF;
      PetscInt        nleaves;
      const PetscInt *ilocal = NULL;

      PetscCall(DMGetPointSF(dm, &pointSF));
      PetscCall(PetscSFGetGraph(pointSF, NULL, &nleaves, &ilocal, NULL));
      PetscCall(PetscMalloc1(pEnd - pStart, &isGhost));
      for (p = 0; p < pEnd - pStart; ++p) isGhost[p] = PETSC_FALSE;
      for (p = 0; p < nleaves; ++p) isGhost[(ilocal != NULL ? ilocal[p] : p) - pStart] = PETSC_TRUE;
    }
    for (p = 0; p < numPoints; ++p) {
      PetscInt *closure = NULL;
      PetscInt  closureSize, c, pdim;

      if (isGhost != NULL && isGhost[points[p] - pStart] == PETSC_TRUE) continue;
      PetscCall(DMPlexGetTransitiveClosure(dm, points[p], PETSC_TRUE, &closureSize, &closure));
      for (c = 0; c < closureSize * 2; c += 2) {
        PetscCall(DMLabelGetValue(depth, closure[c], &pdim));
        PetscCall(DMLabelSetValue(subpointMap, closure[c], pdim));
      }
      PetscCall(DMPlexRestoreTransitiveClosure(dm, points[p], PETSC_TRUE, &closureSize, &closure));
    }
    PetscCall(PetscFree(isGhost));
    if (pointIS != NULL) PetscCall(ISRestoreIndices(pointIS, &points));
    PetscCall(ISDestroy(&pointIS));
  }
  /* Setup chart */
  PetscCall(DMGetDimension(dm, &dim));
  PetscCall(DMGetCoordinateDim(dm, &cdim));
  PetscCall(PetscMalloc4(dim + 1, &numSubPoints, dim + 1, &firstSubPoint, dim + 1, &subpointIS, dim + 1, &subpoints));
  for (d = 0; d <= dim; ++d) {
    PetscCall(DMLabelGetStratumSize(subpointMap, d, &numSubPoints[d]));
    totSubPoints += numSubPoints[d];
  }
  // Determine submesh dimension
  PetscCall(DMGetDimension(subdm, &sdim));
  if (sdim > 0) {
    // Calling function knows what dimension to use, and we include neighboring cells as well
    sdim = dim;
  } else {
    // We reset the subdimension based on what is being selected
    for (sdim = dim; sdim >= 0; --sdim)
      if (numSubPoints[sdim]) break;
    PetscCallMPI(MPIU_Allreduce(MPI_IN_PLACE, &sdim, 1, MPIU_INT, MPI_MAX, comm));
    PetscCall(DMSetDimension(subdm, sdim));
    PetscCall(DMSetCoordinateDim(subdm, cdim));
  }
  PetscCall(DMPlexSetChart(subdm, 0, totSubPoints));
  PetscCall(DMPlexSetVTKCellHeight(subdm, cellHeight));
  /* Set cone sizes */
  firstSubPoint[sdim] = 0;
  firstSubPoint[0]    = firstSubPoint[sdim] + numSubPoints[sdim];
  if (sdim > 1) firstSubPoint[sdim - 1] = firstSubPoint[0] + numSubPoints[0];
  if (sdim > 2) firstSubPoint[sdim - 2] = firstSubPoint[sdim - 1] + numSubPoints[sdim - 1];
  for (d = 0; d <= sdim; ++d) {
    PetscCall(DMLabelGetStratumIS(subpointMap, d, &subpointIS[d]));
    if (subpointIS[d] != NULL) PetscCall(ISGetIndices(subpointIS[d], &subpoints[d]));
  }
  /* We do not want this label automatically computed, instead we compute it here */
  PetscCall(DMCreateLabel(subdm, "celltype"));
  for (d = 0; d <= sdim; ++d) {
    for (p = 0; p < numSubPoints[d]; ++p) {
      const PetscInt  point    = subpoints[d][p];
      const PetscInt  subpoint = firstSubPoint[d] + p;
      const PetscInt *cone;
      PetscInt        coneSize;

      PetscCall(DMPlexGetConeSize(dm, point, &coneSize));
      if (cellHeight && (d == sdim)) {
        PetscInt coneSizeNew, c, val;

        PetscCall(DMPlexGetCone(dm, point, &cone));
        for (c = 0, coneSizeNew = 0; c < coneSize; ++c) {
          PetscCall(DMLabelGetValue(subpointMap, cone[c], &val));
          if (val >= 0) coneSizeNew++;
        }
        PetscCall(DMPlexSetConeSize(subdm, subpoint, coneSizeNew));
        PetscCall(DMPlexSetCellType(subdm, subpoint, DM_POLYTOPE_FV_GHOST));
      } else {
        DMPolytopeType ct;

        PetscCall(DMPlexSetConeSize(subdm, subpoint, coneSize));
        PetscCall(DMPlexGetCellType(dm, point, &ct));
        PetscCall(DMPlexSetCellType(subdm, subpoint, ct));
      }
    }
  }
  PetscCall(DMLabelDestroy(&subpointMap));
  PetscCall(DMSetUp(subdm));
  /* Set cones */
  PetscCall(DMPlexGetMaxSizes(dm, &maxConeSize, NULL));
  PetscCall(PetscMalloc2(maxConeSize, &coneNew, maxConeSize, &orntNew));
  for (d = 0; d <= sdim; ++d) {
    for (p = 0; p < numSubPoints[d]; ++p) {
      const PetscInt  point    = subpoints[d][p];
      const PetscInt  subpoint = firstSubPoint[d] + p;
      const PetscInt *cone, *ornt;
      PetscInt        coneSize, subconeSize, coneSizeNew, c, subc, fornt = 0;

      if (d == sdim - 1) {
        const PetscInt *support, *cone, *ornt;
        PetscInt        supportSize, coneSize, s, subc;

        PetscCall(DMPlexGetSupport(dm, point, &support));
        PetscCall(DMPlexGetSupportSize(dm, point, &supportSize));
        for (s = 0; s < supportSize; ++s) {
          PetscBool isHybrid = PETSC_FALSE;

          PetscCall(DMPlexCellIsHybrid_Internal(dm, support[s], &isHybrid));
          if (isHybrid == PETSC_FALSE) continue;
          PetscCall(PetscFindInt(support[s], numSubPoints[d + 1], subpoints[d + 1], &subc));
          if (subc >= 0) {
            const PetscInt ccell = subpoints[d + 1][subc];

            PetscCall(DMPlexGetCone(dm, ccell, &cone));
            PetscCall(DMPlexGetConeSize(dm, ccell, &coneSize));
            PetscCall(DMPlexGetConeOrientation(dm, ccell, &ornt));
            for (c = 0; c < coneSize; ++c) {
              if (cone[c] == point) {
                fornt = ornt[c];
                break;
              }
            }
            break;
          }
        }
      }
      PetscCall(DMPlexGetConeSize(dm, point, &coneSize));
      PetscCall(DMPlexGetConeSize(subdm, subpoint, &subconeSize));
      PetscCall(DMPlexGetCone(dm, point, &cone));
      PetscCall(DMPlexGetConeOrientation(dm, point, &ornt));
      for (c = 0, coneSizeNew = 0; c < coneSize; ++c) {
        PetscCall(PetscFindInt(cone[c], numSubPoints[d - 1], subpoints[d - 1], &subc));
        if (subc >= 0) {
          coneNew[coneSizeNew] = firstSubPoint[d - 1] + subc;
          orntNew[coneSizeNew] = ornt[c];
          ++coneSizeNew;
        }
      }
      PetscCheck(coneSizeNew == subconeSize, comm, PETSC_ERR_PLIB, "Number of cone points located %" PetscInt_FMT " does not match subcone size %" PetscInt_FMT, coneSizeNew, subconeSize);
      PetscCall(DMPlexSetCone(subdm, subpoint, coneNew));
      PetscCall(DMPlexSetConeOrientation(subdm, subpoint, orntNew));
      if (fornt < 0) PetscCall(DMPlexOrientPoint(subdm, subpoint, fornt));
    }
  }
  PetscCall(PetscFree2(coneNew, orntNew));
  PetscCall(DMPlexSymmetrize(subdm));
  PetscCall(DMPlexStratify(subdm));
  /* Build coordinates */
  for (coordinate_type = 0; coordinate_type < 2; ++coordinate_type) {
    DM           coordDM = NULL, subCoordDM = NULL;
    PetscSection coordSection = NULL, subCoordSection = NULL;
    Vec          coordinates = NULL, subCoordinates = NULL;
    PetscScalar *coords = NULL, *subCoords = NULL;
    PetscInt     bs, numComp, coordSize, firstP, lastP, firstSubP = totSubPoints, lastSubP = -1, numFields;
    const char  *name;
    PetscBool    localized = (PetscBool)coordinate_type;

    if (dm->coordinates[coordinate_type].dm == NULL) continue;
    if (localized == PETSC_FALSE) {
      PetscCall(DMGetCoordinateDM(dm, &coordDM));
      PetscCall(DMGetCoordinateDM(subdm, &subCoordDM));
    } else {
      {
        PetscInt  localizationHeight;
        PetscBool sparseLocalize;

        PetscCall(DMGetSparseLocalize(dm, &sparseLocalize));
        PetscCall(DMSetSparseLocalize(subdm, sparseLocalize));
        PetscCall(DMGetCoordinateDM(dm, &coordDM));
        PetscCall(DMGetCoordinateDM(subdm, &subCoordDM));
        PetscCall(DMPlexGetMaxProjectionHeight(coordDM, &localizationHeight));
        PetscCall(DMPlexSetMaxProjectionHeight(subCoordDM, localizationHeight - (dim - sdim) - cellHeight));
        PetscUseTypeMethod(subdm, createcellcoordinatedm, &subCoordDM);
        PetscCall(DMSetCellCoordinateDM(subdm, subCoordDM));
        PetscCall(DMDestroy(&subCoordDM));
      }
      PetscCall(DMGetCellCoordinateDM(dm, &coordDM));
      PetscCall(DMGetCellCoordinateDM(subdm, &subCoordDM));
    }
    PetscCall(DMGetNumFields(coordDM, &numFields));
    if (numFields > 0) {
      PetscFE      fe = NULL;
      PetscSpace   P  = NULL;
      PetscClassId id;
      PetscInt     degree;

      PetscCall(DMGetField(coordDM, 0, NULL, (PetscObject *)&fe));
      PetscCall(PetscObjectGetClassId((PetscObject)fe, &id));
      if (id == PETSCFE_CLASSID) {
        if (sdim == dim && cellHeight == 0) {
          /* TODO: Handle Field labels correctly */
          PetscCall(DMSetField(subCoordDM, 0, NULL, (PetscObject)fe));
          PetscCall(DMCreateDS(subCoordDM));
        } else {
          /* TODO: Reconstruct the lower-dimensional FE more robustly */
          PetscCall(PetscFEGetBasisSpace(fe, &P));
          PetscCall(PetscSpaceGetDegree(P, &degree, NULL));
          PetscCall(DMPlexCreateCoordinateSpace(subdm, degree, localized, PETSC_FALSE));
        }
      }
    }
    if (localized == PETSC_FALSE) {
      PetscCall(DMGetCoordinateSection(dm, &coordSection));
      PetscCall(DMGetCoordinateSection(subdm, &subCoordSection));
      PetscCall(DMGetCoordinatesLocal(dm, &coordinates));
    } else {
      PetscCall(DMGetCellCoordinateSection(dm, &coordSection));
      PetscCall(DMGetCellCoordinateSection(subdm, &subCoordSection));
      PetscCall(DMGetCellCoordinatesLocal(dm, &coordinates));
    }
    PetscCall(PetscSectionSetNumFields(subCoordSection, 1));
    PetscCall(PetscSectionGetFieldComponents(coordSection, 0, &numComp));
    PetscCall(PetscSectionSetFieldComponents(subCoordSection, 0, numComp));
    PetscCall(PetscSectionGetChart(coordSection, &firstP, &lastP));
    for (d = 0; d <= sdim; ++d) {
      for (p = 0; p < numSubPoints[d]; ++p) {
        const PetscInt point    = subpoints[d][p];
        const PetscInt subpoint = firstSubPoint[d] + p;

        if (point >= firstP && point < lastP) {
          firstSubP = PetscMin(firstSubP, subpoint);
          lastSubP  = PetscMax(lastSubP, subpoint);
        }
      }
    }
    lastSubP += 1;
    if (firstSubP == totSubPoints) {
      /* Zero if there is no coordinate point. */
      firstSubP = 0;
      lastSubP  = 0;
    }
    PetscCall(PetscSectionSetChart(subCoordSection, firstSubP, lastSubP));
    for (d = 0; d <= sdim; ++d) {
      for (p = 0; p < numSubPoints[d]; ++p) {
        const PetscInt point    = subpoints[d][p];
        const PetscInt subpoint = firstSubPoint[d] + p;
        PetscInt       dof;

        if (point >= firstP && point < lastP) {
          PetscCall(PetscSectionGetDof(coordSection, point, &dof));
          PetscCall(PetscSectionSetDof(subCoordSection, subpoint, dof));
          PetscCall(PetscSectionSetFieldDof(subCoordSection, subpoint, 0, dof));
        }
      }
    }
    PetscCall(PetscSectionSetUp(subCoordSection));
    PetscCall(PetscSectionGetStorageSize(subCoordSection, &coordSize));
    PetscCall(VecCreate(PETSC_COMM_SELF, &subCoordinates));
    PetscCall(PetscObjectGetName((PetscObject)coordinates, &name));
    PetscCall(PetscObjectSetName((PetscObject)subCoordinates, name));
    PetscCall(VecSetSizes(subCoordinates, coordSize, PETSC_DETERMINE));
    PetscCall(VecGetBlockSize(coordinates, &bs));
    PetscCall(VecSetBlockSize(subCoordinates, bs));
    PetscCall(VecSetType(subCoordinates, VECSTANDARD));
    PetscCall(VecGetArray(coordinates, &coords));
    PetscCall(VecGetArray(subCoordinates, &subCoords));
    for (d = 0; d <= sdim; ++d) {
      for (p = 0; p < numSubPoints[d]; ++p) {
        const PetscInt point    = subpoints[d][p];
        const PetscInt subpoint = firstSubPoint[d] + p;
        PetscInt       dof, off, sdof, soff, d;

        if (point >= firstP && point < lastP) {
          PetscCall(PetscSectionGetDof(coordSection, point, &dof));
          PetscCall(PetscSectionGetOffset(coordSection, point, &off));
          PetscCall(PetscSectionGetDof(subCoordSection, subpoint, &sdof));
          PetscCall(PetscSectionGetOffset(subCoordSection, subpoint, &soff));
          PetscCheck(dof == sdof, comm, PETSC_ERR_PLIB, "Coordinate dimension %" PetscInt_FMT " on subpoint %" PetscInt_FMT ", point %" PetscInt_FMT " should be %" PetscInt_FMT, sdof, subpoint, point, dof);
          for (d = 0; d < dof; ++d) subCoords[soff + d] = coords[off + d];
        }
      }
    }
    PetscCall(VecRestoreArray(coordinates, &coords));
    PetscCall(VecRestoreArray(subCoordinates, &subCoords));
    switch (coordinate_type) {
    case 0:
      PetscCall(DMSetCoordinatesLocal(subdm, subCoordinates));
      break;
    case 1:
      PetscCall(DMSetCellCoordinatesLocal(subdm, subCoordinates));
      break;
    default:
      SETERRQ(PETSC_COMM_SELF, PETSC_ERR_SUP, "coordinate_type must be {0, 1}");
    }
    PetscCall(VecDestroy(&subCoordinates));
  }
  /* Build SF: We need this complexity because subpoints might not be selected on the owning process */
  // TODO parallel subcommunicators
  PetscMPIInt flag;
  PetscCallMPI(MPI_Comm_compare(PetscObjectComm((PetscObject)dm), PetscObjectComm((PetscObject)subdm), &flag));
  if (flag == MPI_CONGRUENT || flag == MPI_IDENT) {
    PetscSF            sfPoint, sfPointSub;
    IS                 subpIS;
    const PetscSFNode *remotePoints;
    PetscSFNode       *sremotePoints = NULL, *newLocalPoints = NULL, *newOwners = NULL;
    const PetscInt    *localPoints, *subpoints, *rootdegree;
    PetscInt          *slocalPoints = NULL, *sortedPoints = NULL, *sortedIndices = NULL;
    PetscInt           numRoots, numLeaves, numSubpoints = 0, numSubroots, numSubleaves = 0, l, sl = 0, ll = 0, pStart, pEnd, p;
    PetscMPIInt        rank, size;

    PetscCallMPI(MPI_Comm_rank(PetscObjectComm((PetscObject)dm), &rank));
    PetscCallMPI(MPI_Comm_size(PetscObjectComm((PetscObject)dm), &size));
    PetscCall(DMGetPointSF(dm, &sfPoint));
    PetscCall(DMGetPointSF(subdm, &sfPointSub));
    PetscCall(DMPlexGetChart(dm, &pStart, &pEnd));
    PetscCall(DMPlexGetChart(subdm, NULL, &numSubroots));
    PetscCall(DMPlexGetSubpointIS(subdm, &subpIS));
    if (subpIS != NULL) {
      PetscBool sorted = PETSC_TRUE;

      PetscCall(ISGetIndices(subpIS, &subpoints));
      PetscCall(ISGetLocalSize(subpIS, &numSubpoints));
      for (p = 1; p < numSubpoints; ++p) sorted = sorted == PETSC_TRUE && (subpoints[p] >= subpoints[p - 1]) ? PETSC_TRUE : PETSC_FALSE;
      if (sorted == PETSC_FALSE) {
        PetscCall(PetscMalloc2(numSubpoints, &sortedPoints, numSubpoints, &sortedIndices));
        for (p = 0; p < numSubpoints; ++p) sortedIndices[p] = p;
        PetscCall(PetscArraycpy(sortedPoints, subpoints, numSubpoints));
        PetscCall(PetscSortIntWithArray(numSubpoints, sortedPoints, sortedIndices));
      }
    }
    PetscCall(PetscSFGetGraph(sfPoint, &numRoots, &numLeaves, &localPoints, &remotePoints));
    if (numRoots >= 0) {
      PetscCall(PetscSFComputeDegreeBegin(sfPoint, &rootdegree));
      PetscCall(PetscSFComputeDegreeEnd(sfPoint, &rootdegree));
      PetscCall(PetscMalloc2(pEnd - pStart, &newLocalPoints, numRoots, &newOwners));
      for (PetscInt p = 0; p < pEnd - pStart; ++p) {
        newLocalPoints[p].rank  = -2;
        newLocalPoints[p].index = -2;
      }
      for (PetscInt r = 0; r < numRoots; ++r) {
        newOwners[r].rank  = -3;
        newOwners[r].index = -3;
      }
      if (sanitizeSubmesh == PETSC_TRUE) {
        /* A subpoint is forced to be owned by a rank that owns */
        /* a subcell that contains the subpoint in its closure. */
        PetscInt  cStart, cEnd, c, clSize, cl;
        PetscInt *ownedCells, *closure = NULL;

        /* claim ownership */
        for (p = 0; p < numSubpoints; ++p) {
          const PetscInt point = subpoints[p];

          newLocalPoints[point - pStart].rank  = rank;
          newLocalPoints[point - pStart].index = p;
        }
        PetscCall(DMGetDimension(subdm, &sdim));
        PetscCall(DMPlexGetDepthStratum(dm, sdim, &cStart, &cEnd));
        PetscCall(PetscMalloc1(cEnd - cStart, &ownedCells));
        for (c = cStart; c < cEnd; ++c) ownedCells[c - cStart] = 0;
        for (p = 0; p < numSubpoints; ++p) {
          c = subpoints[p];
          if (c >= cStart && c < cEnd) ownedCells[c - cStart] = 1;
        }
        for (l = 0; l < numLeaves; ++l) {
          c = localPoints != NULL ? localPoints[l] : l;
          if (c >= cStart && c < cEnd) ownedCells[c - cStart] = 0;
        }
        for (c = cStart; c < cEnd; ++c) {
          if (ownedCells[c - cStart] == 0) continue;
          PetscCall(DMPlexGetTransitiveClosure(dm, c, PETSC_TRUE, &clSize, &closure));
          for (cl = 0; cl < clSize * 2; cl += 2) {
            p = closure[cl];
            if (newLocalPoints[p - pStart].rank < size) newLocalPoints[p - pStart].rank += size;
          }
          PetscCall(DMPlexRestoreTransitiveClosure(dm, c, PETSC_TRUE, &clSize, &closure));
        }
        PetscCall(PetscFree(ownedCells));
        for (p = 0; p < numRoots; ++p) {
          newOwners[p].rank  = newLocalPoints[p].rank;
          newOwners[p].index = newLocalPoints[p].index;
        }
      } else {
        /* Set subleaves */
        for (PetscInt l = 0; l < numLeaves; ++l) {
          const PetscInt point    = localPoints != NULL ? localPoints[l] : l;
          const PetscInt subpoint = DMPlexFilterPointPerm_Internal(point, 0, numSubpoints, sortedPoints != NULL ? sortedPoints : subpoints, sortedIndices);

          if (subpoint < 0) continue;
          newLocalPoints[point - pStart].rank  = rank;
          newLocalPoints[point - pStart].index = subpoint;
          ++numSubleaves;
        }
        /* Must put in owned subpoints */
        for (p = 0; p < numSubpoints; ++p) {
          /* Hold on to currently owned points */
          if (rootdegree[subpoints[p] - pStart]) newOwners[subpoints[p] - pStart].rank = rank + size;
          else newOwners[subpoints[p] - pStart].rank = rank;
          newOwners[subpoints[p] - pStart].index = p;
        }
      }
      PetscCall(PetscSFReduceBegin(sfPoint, MPIU_SF_NODE, newLocalPoints, newOwners, MPI_MAXLOC));
      PetscCall(PetscSFReduceEnd(sfPoint, MPIU_SF_NODE, newLocalPoints, newOwners, MPI_MAXLOC));
      for (p = pStart; p < pEnd; ++p)
        if (newOwners[p - pStart].rank >= size) newOwners[p - pStart].rank -= size;
      if (ownershipTransferSF != NULL) {
        PetscSFNode *iremote1 = NULL, *newOwners1 = NULL;
        PetscInt    *ilocal1 = NULL;
        PetscInt     nleaves1, point;

        for (p = 0; p < numSubpoints; ++p) {
          point                                = subpoints[p];
          newLocalPoints[point - pStart].index = point;
        }
        PetscCall(PetscMalloc1(numRoots, &newOwners1));
        for (p = 0; p < numRoots; ++p) {
          newOwners1[p].rank  = -1;
          newOwners1[p].index = -1;
        }
        PetscCall(PetscSFReduceBegin(sfPoint, MPIU_SF_NODE, newLocalPoints, newOwners1, MPI_MAXLOC));
        PetscCall(PetscSFReduceEnd(sfPoint, MPIU_SF_NODE, newLocalPoints, newOwners1, MPI_MAXLOC));
        for (p = 0, nleaves1 = 0; p < numRoots; ++p) {
          if (newOwners[p].rank >= 0 && newOwners[p].rank != rank) ++nleaves1;
        }
        PetscCall(PetscMalloc1(nleaves1, &ilocal1));
        PetscCall(PetscMalloc1(nleaves1, &iremote1));
        for (p = 0, nleaves1 = 0; p < numRoots; ++p) {
          if (newOwners[p].rank >= 0 && newOwners[p].rank != rank) {
            ilocal1[nleaves1]        = pStart + p;
            iremote1[nleaves1].rank  = newOwners[p].rank;
            iremote1[nleaves1].index = newOwners1[p].index;
            ++nleaves1;
          }
        }
        PetscCall(PetscFree(newOwners1));
        PetscCall(PetscSFCreate(PetscObjectComm((PetscObject)sfPoint), ownershipTransferSF));
        PetscCall(PetscSFSetFromOptions(*ownershipTransferSF));
        PetscCall(PetscSFSetGraph(*ownershipTransferSF, pEnd - pStart, nleaves1, ilocal1, PETSC_OWN_POINTER, iremote1, PETSC_OWN_POINTER));
      }
      if (sanitizeSubmesh == PETSC_TRUE) {
        for (p = pStart; p < pEnd; ++p) {
          newLocalPoints[p - pStart].rank  = newOwners[p - pStart].rank;
          newLocalPoints[p - pStart].index = newOwners[p - pStart].index;
        }
      }
      PetscCall(PetscSFBcastBegin(sfPoint, MPIU_SF_NODE, newOwners, newLocalPoints, MPI_REPLACE));
      PetscCall(PetscSFBcastEnd(sfPoint, MPIU_SF_NODE, newOwners, newLocalPoints, MPI_REPLACE));
      if (sanitizeSubmesh == PETSC_TRUE) {
        for (p = 0; p < numSubpoints; ++p) {
          const PetscInt point = subpoints[p];

          if (newLocalPoints[point - pStart].rank >= 0 && newLocalPoints[point - pStart].rank != rank) ++sl;
        }
        PetscCall(PetscMalloc1(sl, &slocalPoints));
        PetscCall(PetscMalloc1(sl, &sremotePoints));
        for (p = 0, sl = 0; p < numSubpoints; ++p) {
          const PetscInt point = subpoints[p];

          if (newLocalPoints[point - pStart].rank >= 0 && newLocalPoints[point - pStart].rank != rank) {
            slocalPoints[sl]        = p;
            sremotePoints[sl].rank  = newLocalPoints[point - pStart].rank;
            sremotePoints[sl].index = newLocalPoints[point - pStart].index;
            PetscCheck(sremotePoints[sl].rank >= 0, PETSC_COMM_SELF, PETSC_ERR_PLIB, "Invalid remote rank");
            PetscCheck(sremotePoints[sl].index >= 0, PETSC_COMM_SELF, PETSC_ERR_PLIB, "Invalid remote subpoint");
            ++sl;
          }
        }
      } else {
        PetscCall(PetscMalloc1(numSubleaves, &slocalPoints));
        PetscCall(PetscMalloc1(numSubleaves, &sremotePoints));
        for (l = 0; l < numLeaves; ++l) {
          const PetscInt point    = localPoints != NULL ? localPoints[l] : l;
          const PetscInt subpoint = DMPlexFilterPointPerm_Internal(point, 0, numSubpoints, sortedPoints != NULL ? sortedPoints : subpoints, sortedIndices);

          if (subpoint < 0) continue;
          if (newLocalPoints[point].rank == rank) {
            ++ll;
            continue;
          }
          slocalPoints[sl]        = subpoint;
          sremotePoints[sl].rank  = newLocalPoints[point].rank;
          sremotePoints[sl].index = newLocalPoints[point].index;
          PetscCheck(sremotePoints[sl].rank >= 0, PETSC_COMM_SELF, PETSC_ERR_PLIB, "Invalid remote rank for local point %" PetscInt_FMT, point);
          PetscCheck(sremotePoints[sl].index >= 0, PETSC_COMM_SELF, PETSC_ERR_PLIB, "Invalid remote subpoint for local point %" PetscInt_FMT, point);
          ++sl;
        }
        PetscCheck(sl + ll == numSubleaves, PETSC_COMM_SELF, PETSC_ERR_PLIB, "Mismatch in number of subleaves %" PetscInt_FMT " + %" PetscInt_FMT " != %" PetscInt_FMT, sl, ll, numSubleaves);
      }
      PetscCall(PetscFree2(newLocalPoints, newOwners));
      PetscCall(PetscSFSetGraph(sfPointSub, numSubroots, sl, slocalPoints, PETSC_OWN_POINTER, sremotePoints, PETSC_OWN_POINTER));
    }
    if (subpIS != NULL) PetscCall(ISRestoreIndices(subpIS, &subpoints));
    PetscCall(PetscFree2(sortedPoints, sortedIndices));
  }
  /* Filter labels */
  PetscCall(DMPlexFilterLabels_Internal(dm, numSubPoints, subpoints, firstSubPoint, subdm));
  /* Cleanup */
  for (d = 0; d <= sdim; ++d) {
    if (subpointIS[d] != NULL) PetscCall(ISRestoreIndices(subpointIS[d], &subpoints[d]));
    PetscCall(ISDestroy(&subpointIS[d]));
  }
  PetscCall(PetscFree4(numSubPoints, firstSubPoint, subpointIS, subpoints));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode DMPlexCreateSubmesh_Interpolated(DM dm, DMLabel vertexLabel, PetscInt value, PetscBool markedFaces, DM subdm)
{
  PetscFunctionBegin;
  PetscCall(DMPlexCreateSubmeshGeneric_Interpolated(dm, vertexLabel, value, markedFaces, PETSC_FALSE, 1, PETSC_FALSE, PETSC_FALSE, NULL, subdm));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  DMPlexCreateSubmesh - Extract a hypersurface from the mesh using vertices defined by a label

  Input Parameters:
+ dm          - The original mesh
. vertexLabel - The `DMLabel` marking points contained in the surface
. value       - The label value to use
- markedFaces - `PETSC_TRUE` if surface faces are marked in addition to vertices, `PETSC_FALSE` if only vertices are marked

  Output Parameter:
. subdm - The surface mesh

  Level: developer

  Note:
  This function produces a `DMLabel` mapping original points in the submesh to their depth. This can be obtained using `DMPlexGetSubpointMap()`.

.seealso: [](ch_unstructured), `DM`, `DMPLEX`, `DMPlexGetSubpointMap()`, `DMGetLabel()`, `DMLabelSetValue()`
@*/
PetscErrorCode DMPlexCreateSubmesh(DM dm, DMLabel vertexLabel, PetscInt value, PetscBool markedFaces, DM *subdm)
{
  DMPlexInterpolatedFlag interpolated;
  PetscInt               dim, cdim;

  PetscFunctionBegin;
  PetscValidHeaderSpecific(dm, DM_CLASSID, 1);
  PetscAssertPointer(subdm, 5);
  PetscCall(DMGetDimension(dm, &dim));
  PetscCall(DMCreate(PetscObjectComm((PetscObject)dm), subdm));
  PetscCall(DMSetType(*subdm, DMPLEX));
  PetscCall(DMSetDimension(*subdm, dim - 1));
  PetscCall(DMGetCoordinateDim(dm, &cdim));
  PetscCall(DMSetCoordinateDim(*subdm, cdim));
  PetscCall(DMPlexIsInterpolated(dm, &interpolated));
  PetscCheck(interpolated != DMPLEX_INTERPOLATED_PARTIAL, PETSC_COMM_SELF, PETSC_ERR_ARG_WRONG, "Not for partially interpolated meshes");
  if (interpolated) {
    PetscCall(DMPlexCreateSubmesh_Interpolated(dm, vertexLabel, value, markedFaces, *subdm));
  } else {
    PetscCall(DMPlexCreateSubmesh_Uninterpolated(dm, vertexLabel, value, *subdm));
  }
  PetscCall(DMPlexCopy_Internal(dm, PETSC_TRUE, PETSC_TRUE, *subdm));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode DMPlexCreateCohesiveSubmesh_Uninterpolated(DM dm, PetscBool hasLagrange, const char label[], PetscInt value, DM subdm)
{
  MPI_Comm        comm;
  DMLabel         subpointMap;
  IS              subvertexIS;
  const PetscInt *subVertices;
  PetscInt        numSubVertices, firstSubVertex, numSubCells, *subCells = NULL;
  PetscInt       *subface, maxConeSize, numSubFaces, firstSubFace, newFacePoint, nFV;

  PetscFunctionBegin;
  PetscCall(PetscObjectGetComm((PetscObject)dm, &comm));
  /* Create subpointMap which marks the submesh */
  PetscCall(DMLabelCreate(PETSC_COMM_SELF, "subpoint_map", &subpointMap));
  PetscCall(DMPlexSetSubpointMap(subdm, subpointMap));
  PetscCall(DMPlexMarkCohesiveSubmesh_Uninterpolated(dm, hasLagrange, label, value, subpointMap, &numSubFaces, &nFV, &subCells, subdm));
  /* Setup chart */
  PetscCall(DMLabelGetStratumSize(subpointMap, 0, &numSubVertices));
  PetscCall(DMLabelGetStratumSize(subpointMap, 2, &numSubCells));
  PetscCall(DMPlexSetChart(subdm, 0, numSubCells + numSubFaces + numSubVertices));
  PetscCall(DMPlexSetVTKCellHeight(subdm, 1));
  /* Set cone sizes */
  firstSubVertex = numSubCells;
  firstSubFace   = numSubCells + numSubVertices;
  newFacePoint   = firstSubFace;
  PetscCall(DMLabelGetStratumIS(subpointMap, 0, &subvertexIS));
  if (subvertexIS != NULL) PetscCall(ISGetIndices(subvertexIS, &subVertices));
  for (PetscInt c = 0; c < numSubCells; ++c) PetscCall(DMPlexSetConeSize(subdm, c, 1));
  for (PetscInt f = firstSubFace; f < firstSubFace + numSubFaces; ++f) PetscCall(DMPlexSetConeSize(subdm, f, nFV));
  PetscCall(DMSetUp(subdm));
  PetscCall(DMLabelDestroy(&subpointMap));
  /* Create face cones */
  PetscCall(DMPlexGetMaxSizes(dm, &maxConeSize, NULL));
  PetscCall(DMGetWorkArray(subdm, maxConeSize, MPIU_INT, (void **)&subface));
  for (PetscInt c = 0; c < numSubCells; ++c) {
    const PetscInt  cell    = subCells[c];
    const PetscInt  subcell = c;
    const PetscInt *cone, *cells;
    PetscBool       isHybrid = PETSC_FALSE;
    PetscInt        numCells, subVertex, p, v;

    PetscCall(DMPlexCellIsHybrid_Internal(dm, cell, &isHybrid));
    if (isHybrid == PETSC_FALSE) continue;
    PetscCall(DMPlexGetCone(dm, cell, &cone));
    for (v = 0; v < nFV; ++v) {
      PetscCall(PetscFindInt(cone[v], numSubVertices, subVertices, &subVertex));
      subface[v] = firstSubVertex + subVertex;
    }
    PetscCall(DMPlexSetCone(subdm, newFacePoint, subface));
    PetscCall(DMPlexSetCone(subdm, subcell, &newFacePoint));
    PetscCall(DMPlexGetJoin(dm, nFV, cone, &numCells, &cells));
    /* Not true in parallel
    PetscCheck(numCells == 2,PETSC_COMM_SELF, PETSC_ERR_ARG_WRONG, "Cohesive cells should separate two cells"); */
    for (p = 0; p < numCells; ++p) {
      PetscInt  negsubcell;
      PetscBool isHybrid = PETSC_FALSE;

      PetscCall(DMPlexCellIsHybrid_Internal(dm, cells[p], &isHybrid));
      if (isHybrid == PETSC_TRUE) continue;
      /* I know this is a crap search */
      for (negsubcell = 0; negsubcell < numSubCells; ++negsubcell) {
        if (subCells[negsubcell] == cells[p]) break;
      }
      PetscCheck(negsubcell != numSubCells, PETSC_COMM_SELF, PETSC_ERR_ARG_WRONG, "Could not find negative face neighbor for cohesive cell %" PetscInt_FMT, cell);
      PetscCall(DMPlexSetCone(subdm, negsubcell, &newFacePoint));
    }
    PetscCall(DMPlexRestoreJoin(dm, nFV, cone, &numCells, &cells));
    ++newFacePoint;
  }
  PetscCall(DMRestoreWorkArray(subdm, maxConeSize, MPIU_INT, (void **)&subface));
  PetscCall(DMPlexSymmetrize(subdm));
  PetscCall(DMPlexStratify(subdm));
  /* Build coordinates */
  {
    PetscSection coordSection, subCoordSection;
    Vec          coordinates, subCoordinates;
    PetscScalar *coords, *subCoords;
    PetscInt     cdim, numComp, coordSize, v;
    const char  *name;

    PetscCall(DMGetCoordinateDim(dm, &cdim));
    PetscCall(DMGetCoordinateSection(dm, &coordSection));
    PetscCall(DMGetCoordinatesLocal(dm, &coordinates));
    PetscCall(DMGetCoordinateSection(subdm, &subCoordSection));
    PetscCall(PetscSectionSetNumFields(subCoordSection, 1));
    PetscCall(PetscSectionGetFieldComponents(coordSection, 0, &numComp));
    PetscCall(PetscSectionSetFieldComponents(subCoordSection, 0, numComp));
    PetscCall(PetscSectionSetChart(subCoordSection, firstSubVertex, firstSubVertex + numSubVertices));
    for (v = 0; v < numSubVertices; ++v) {
      const PetscInt vertex    = subVertices[v];
      const PetscInt subvertex = firstSubVertex + v;
      PetscInt       dof;

      PetscCall(PetscSectionGetDof(coordSection, vertex, &dof));
      PetscCall(PetscSectionSetDof(subCoordSection, subvertex, dof));
      PetscCall(PetscSectionSetFieldDof(subCoordSection, subvertex, 0, dof));
    }
    PetscCall(PetscSectionSetUp(subCoordSection));
    PetscCall(PetscSectionGetStorageSize(subCoordSection, &coordSize));
    PetscCall(VecCreate(PETSC_COMM_SELF, &subCoordinates));
    PetscCall(PetscObjectGetName((PetscObject)coordinates, &name));
    PetscCall(PetscObjectSetName((PetscObject)subCoordinates, name));
    PetscCall(VecSetSizes(subCoordinates, coordSize, PETSC_DETERMINE));
    PetscCall(VecSetBlockSize(subCoordinates, cdim));
    PetscCall(VecSetType(subCoordinates, VECSTANDARD));
    PetscCall(VecGetArray(coordinates, &coords));
    PetscCall(VecGetArray(subCoordinates, &subCoords));
    for (v = 0; v < numSubVertices; ++v) {
      const PetscInt vertex    = subVertices[v];
      const PetscInt subvertex = firstSubVertex + v;
      PetscInt       dof, off, sdof, soff, d;

      PetscCall(PetscSectionGetDof(coordSection, vertex, &dof));
      PetscCall(PetscSectionGetOffset(coordSection, vertex, &off));
      PetscCall(PetscSectionGetDof(subCoordSection, subvertex, &sdof));
      PetscCall(PetscSectionGetOffset(subCoordSection, subvertex, &soff));
      PetscCheck(dof == sdof, comm, PETSC_ERR_PLIB, "Coordinate dimension %" PetscInt_FMT " on subvertex %" PetscInt_FMT ", vertex %" PetscInt_FMT " should be %" PetscInt_FMT, sdof, subvertex, vertex, dof);
      for (d = 0; d < dof; ++d) subCoords[soff + d] = coords[off + d];
    }
    PetscCall(VecRestoreArray(coordinates, &coords));
    PetscCall(VecRestoreArray(subCoordinates, &subCoords));
    PetscCall(DMSetCoordinatesLocal(subdm, subCoordinates));
    PetscCall(VecDestroy(&subCoordinates));
  }
  /* Build SF */
  CHKMEMQ;
  {
    PetscSF            sfPoint, sfPointSub;
    const PetscSFNode *remotePoints;
    PetscSFNode       *sremotePoints, *newLocalPoints, *newOwners;
    const PetscInt    *localPoints;
    PetscInt          *slocalPoints;
    PetscInt           numRoots, numLeaves, numSubRoots = numSubCells + numSubFaces + numSubVertices, numSubLeaves = 0, l, sl, ll, pStart, pEnd, p, vStart, vEnd;
    PetscMPIInt        rank;

    PetscCallMPI(MPI_Comm_rank(PetscObjectComm((PetscObject)dm), &rank));
    PetscCall(DMGetPointSF(dm, &sfPoint));
    PetscCall(DMGetPointSF(subdm, &sfPointSub));
    PetscCall(DMPlexGetChart(dm, &pStart, &pEnd));
    PetscCall(DMPlexGetDepthStratum(dm, 0, &vStart, &vEnd));
    PetscCall(PetscSFGetGraph(sfPoint, &numRoots, &numLeaves, &localPoints, &remotePoints));
    if (numRoots >= 0) {
      /* Only vertices should be shared */
      PetscCall(PetscMalloc2(pEnd - pStart, &newLocalPoints, numRoots, &newOwners));
      for (p = 0; p < pEnd - pStart; ++p) {
        newLocalPoints[p].rank  = -2;
        newLocalPoints[p].index = -2;
      }
      /* Set subleaves */
      for (l = 0; l < numLeaves; ++l) {
        const PetscInt point    = localPoints[l];
        const PetscInt subPoint = DMPlexFilterPoint_Internal(point, firstSubVertex, numSubVertices, subVertices);

        PetscCheck(!(point < vStart) || !(point >= vEnd), PETSC_COMM_SELF, PETSC_ERR_ARG_OUTOFRANGE, "Should not be mapping anything but vertices, %" PetscInt_FMT, point);
        if (subPoint < 0) continue;
        newLocalPoints[point - pStart].rank  = rank;
        newLocalPoints[point - pStart].index = subPoint;
        ++numSubLeaves;
      }
      /* Must put in owned subpoints */
      for (p = pStart; p < pEnd; ++p) {
        const PetscInt subPoint = DMPlexFilterPoint_Internal(p, firstSubVertex, numSubVertices, subVertices);

        if (subPoint < 0) {
          newOwners[p - pStart].rank  = -3;
          newOwners[p - pStart].index = -3;
        } else {
          newOwners[p - pStart].rank  = rank;
          newOwners[p - pStart].index = subPoint;
        }
      }
      PetscCall(PetscSFReduceBegin(sfPoint, MPIU_SF_NODE, newLocalPoints, newOwners, MPI_MAXLOC));
      PetscCall(PetscSFReduceEnd(sfPoint, MPIU_SF_NODE, newLocalPoints, newOwners, MPI_MAXLOC));
      PetscCall(PetscSFBcastBegin(sfPoint, MPIU_SF_NODE, newOwners, newLocalPoints, MPI_REPLACE));
      PetscCall(PetscSFBcastEnd(sfPoint, MPIU_SF_NODE, newOwners, newLocalPoints, MPI_REPLACE));
      PetscCall(PetscMalloc1(numSubLeaves, &slocalPoints));
      PetscCall(PetscMalloc1(numSubLeaves, &sremotePoints));
      for (l = 0, sl = 0, ll = 0; l < numLeaves; ++l) {
        const PetscInt point    = localPoints[l];
        const PetscInt subPoint = DMPlexFilterPoint_Internal(point, firstSubVertex, numSubVertices, subVertices);

        if (subPoint < 0) continue;
        if (newLocalPoints[point].rank == rank) {
          ++ll;
          continue;
        }
        slocalPoints[sl]        = subPoint;
        sremotePoints[sl].rank  = newLocalPoints[point].rank;
        sremotePoints[sl].index = newLocalPoints[point].index;
        PetscCheck(sremotePoints[sl].rank >= 0, PETSC_COMM_SELF, PETSC_ERR_PLIB, "Invalid remote rank for local point %" PetscInt_FMT, point);
        PetscCheck(sremotePoints[sl].index >= 0, PETSC_COMM_SELF, PETSC_ERR_PLIB, "Invalid remote subpoint for local point %" PetscInt_FMT, point);
        ++sl;
      }
      PetscCall(PetscFree2(newLocalPoints, newOwners));
      PetscCheck(sl + ll == numSubLeaves, PETSC_COMM_SELF, PETSC_ERR_PLIB, "Mismatch in number of subleaves %" PetscInt_FMT " + %" PetscInt_FMT " != %" PetscInt_FMT, sl, ll, numSubLeaves);
      PetscCall(PetscSFSetGraph(sfPointSub, numSubRoots, sl, slocalPoints, PETSC_OWN_POINTER, sremotePoints, PETSC_OWN_POINTER));
    }
  }
  CHKMEMQ;
  /* Cleanup */
  if (subvertexIS != NULL) PetscCall(ISRestoreIndices(subvertexIS, &subVertices));
  PetscCall(ISDestroy(&subvertexIS));
  PetscCall(PetscFree(subCells));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode DMPlexCreateCohesiveSubmesh_Interpolated(DM dm, const char labelname[], PetscInt value, DM subdm)
{
  DMLabel label = NULL;

  PetscFunctionBegin;
  if (labelname != NULL) PetscCall(DMGetLabel(dm, labelname, &label));
  PetscCall(DMPlexCreateSubmeshGeneric_Interpolated(dm, label, value, PETSC_FALSE, PETSC_TRUE, 1, PETSC_FALSE, PETSC_FALSE, NULL, subdm));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  DMPlexCreateCohesiveSubmesh - Extract from a mesh with cohesive cells the hypersurface defined by one face of the cells. Optionally, a label can be given to restrict the cells.

  Input Parameters:
+ dm          - The original mesh
. hasLagrange - The mesh has Lagrange unknowns in the cohesive cells
. label       - A label name, or `NULL`
- value       - A label value

  Output Parameter:
. subdm - The surface mesh

  Level: developer

  Note:
  This function produces a `DMLabel` mapping original points in the submesh to their depth. This can be obtained using `DMPlexGetSubpointMap()`.

.seealso: [](ch_unstructured), `DM`, `DMPLEX`, `DMPlexGetSubpointMap()`, `DMPlexCreateSubmesh()`
@*/
PetscErrorCode DMPlexCreateCohesiveSubmesh(DM dm, PetscBool hasLagrange, const char label[], PetscInt value, DM *subdm)
{
  PetscInt dim, cdim, depth;

  PetscFunctionBegin;
  PetscValidHeaderSpecific(dm, DM_CLASSID, 1);
  PetscAssertPointer(subdm, 5);
  PetscCall(DMGetDimension(dm, &dim));
  PetscCall(DMPlexGetDepth(dm, &depth));
  PetscCall(DMCreate(PetscObjectComm((PetscObject)dm), subdm));
  PetscCall(DMSetType(*subdm, DMPLEX));
  PetscCall(DMSetDimension(*subdm, dim - 1));
  PetscCall(DMGetCoordinateDim(dm, &cdim));
  PetscCall(DMSetCoordinateDim(*subdm, cdim));
  if (depth == dim) {
    PetscCall(DMPlexCreateCohesiveSubmesh_Interpolated(dm, label, value, *subdm));
  } else {
    PetscCall(DMPlexCreateCohesiveSubmesh_Uninterpolated(dm, hasLagrange, label, value, *subdm));
  }
  PetscCall(DMPlexCopy_Internal(dm, PETSC_TRUE, PETSC_TRUE, *subdm));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  DMPlexReorderCohesiveSupports - Ensure that face supports for cohesive end caps are ordered

  Not Collective

  Input Parameter:
. dm - The `DM` containing cohesive cells

  Level: developer

  Note:
  For the negative size (first) face, the cohesive cell should be first in the support, and for
  the positive side (second) face, the cohesive cell should be second in the support.

.seealso: `DMPlexConstructCohesiveCells()`, `DMPlexCreateCohesiveSubmesh()`
@*/
PetscErrorCode DMPlexReorderCohesiveSupports(DM dm)
{
  PetscInt dim, cStart, cEnd;

  PetscFunctionBegin;
  PetscCall(DMGetDimension(dm, &dim));
  PetscCall(DMPlexGetTensorPrismBounds_Internal(dm, dim, &cStart, &cEnd));
  for (PetscInt c = cStart; c < cEnd; ++c) {
    const PetscInt *cone;
    PetscInt        coneSize;

    PetscCall(DMPlexGetConeSize(dm, c, &coneSize));
    PetscCall(DMPlexGetCone(dm, c, &cone));
    PetscCheck(coneSize >= 2, PETSC_COMM_SELF, PETSC_ERR_PLIB, "Hybrid cell %" PetscInt_FMT " cone size %" PetscInt_FMT " must be >= 2", c, coneSize);
    for (PetscInt s = 0; s < 2; ++s) {
      const PetscInt *supp;
      PetscInt        suppSize, newsupp[2];

      PetscCall(DMPlexGetSupportSize(dm, cone[s], &suppSize));
      PetscCall(DMPlexGetSupport(dm, cone[s], &supp));
      if (suppSize == 2) {
        /* Reorder hybrid end cap support */
        if (supp[s] == c) {
          newsupp[0] = supp[1];
          newsupp[1] = supp[0];
        } else {
          newsupp[0] = supp[0];
          newsupp[1] = supp[1];
        }
        PetscCheck(newsupp[1 - s] == c, PETSC_COMM_SELF, PETSC_ERR_PLIB, "Hybrid end cap %" PetscInt_FMT " support entry %" PetscInt_FMT " != %" PetscInt_FMT " hybrid cell", cone[s], newsupp[1 - s], c);
        PetscCall(DMPlexSetSupport(dm, cone[s], newsupp));
      }
    }
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  DMPlexFilter - Extract a subset of mesh cells defined by a label as a separate mesh

  Input Parameters:
+ dm              - The original mesh
. cellLabel       - The `DMLabel` marking cells contained in the new mesh
. value           - The label value to use
. ignoreLabelHalo - The flag indicating if labeled points that are in the halo are ignored
. sanitizeSubmesh - The flag indicating if a subpoint is forced to be owned by a rank that owns a subcell that contains that point in its closure
- comm            - The communicator you want the mesh on (currently supports only a sequential communicator or the same communicator of the original mesh)

  Output Parameters:
+ ownershipTransferSF - The `PetscSF` representing the ownership transfers between parent local meshes due to submeshing.
- subdm               - The new mesh

  Level: developer

  Note:
  This function produces a `DMLabel` mapping original points in the submesh to their depth. This can be obtained using `DMPlexGetSubpointMap()`.

  On a given rank, the leaves of the ownershipTransferSF are the points in the local mesh that this rank gives up ownership of (in the submesh), and
  the remote locations for these leaves are tuples of rank and point that represent the new owners.

.seealso: [](ch_unstructured), `DM`, `DMPLEX`, `DMPlexGetSubpointMap()`, `DMGetLabel()`, `DMLabelSetValue()`, `DMPlexCreateSubmesh()`
@*/
PetscErrorCode DMPlexFilter(DM dm, DMLabel cellLabel, PetscInt value, PetscBool ignoreLabelHalo, PetscBool sanitizeSubmesh, MPI_Comm comm, PetscSF *ownershipTransferSF, DM *subdm)
{
  PetscInt dim, overlap;

  PetscFunctionBegin;
  PetscValidHeaderSpecific(dm, DM_CLASSID, 1);
  if (ownershipTransferSF != NULL) PetscAssertPointer(ownershipTransferSF, 7);
  PetscAssertPointer(subdm, 8);
  PetscCall(DMGetDimension(dm, &dim));
  PetscCall(DMCreate(comm, subdm));
  PetscCall(DMSetType(*subdm, DMPLEX));
  /* Extract submesh in place, could be empty on some procs, could have inconsistency if procs do not both extract a shared cell */
  PetscCall(DMPlexCreateSubmeshGeneric_Interpolated(dm, cellLabel, value, PETSC_FALSE, PETSC_FALSE, 0, ignoreLabelHalo, sanitizeSubmesh, ownershipTransferSF, *subdm));
  PetscCall(DMPlexCopy_Internal(dm, PETSC_TRUE, PETSC_TRUE, *subdm));
  // It is possible to obtain a surface mesh where some faces are in SF
  //   We should either mark the mesh as having an overlap, or delete these from the SF
  PetscCall(DMPlexGetOverlap(dm, &overlap));
  if (!overlap) {
    PetscSF         sf;
    const PetscInt *leaves;
    PetscInt        cStart, cEnd, Nl;
    PetscBool       ghasSubcell = PETSC_FALSE;

    PetscCall(DMPlexGetHeightStratum(*subdm, 0, &cStart, &cEnd));
    PetscCall(DMGetPointSF(*subdm, &sf));
    PetscCall(PetscSFGetGraph(sf, NULL, &Nl, &leaves, NULL));
    for (PetscInt l = 0; l < Nl; ++l) {
      const PetscInt point = leaves != NULL ? leaves[l] : l;

      if (point >= cStart && point < cEnd) {
        ghasSubcell = PETSC_TRUE;
        break;
      }
    }
    PetscCallMPI(MPIU_Allreduce(MPI_IN_PLACE, &ghasSubcell, 1, MPI_C_BOOL, MPI_LOR, PetscObjectComm((PetscObject)dm)));
    if (ghasSubcell == PETSC_TRUE) PetscCall(DMPlexSetOverlap(*subdm, NULL, 1));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  DMPlexGetSubpointMap - Returns a `DMLabel` with point dimension as values

  Input Parameter:
. dm - The submesh `DM`

  Output Parameter:
. subpointMap - The `DMLabel` of all the points from the original mesh in this submesh, or `NULL` if this is not a submesh

  Level: developer

.seealso: [](ch_unstructured), `DM`, `DMPLEX`, `DMPlexCreateSubmesh()`, `DMPlexGetSubpointIS()`
@*/
PetscErrorCode DMPlexGetSubpointMap(DM dm, DMLabel *subpointMap)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(dm, DM_CLASSID, 1);
  PetscAssertPointer(subpointMap, 2);
  *subpointMap = ((DM_Plex *)dm->data)->subpointMap;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  DMPlexSetSubpointMap - Sets the `DMLabel` with point dimension as values

  Input Parameters:
+ dm          - The submesh `DM`
- subpointMap - The `DMLabel` of all the points from the original mesh in this submesh

  Level: developer

  Note:
  Should normally not be called by the user, since it is set in `DMPlexCreateSubmesh()`

.seealso: [](ch_unstructured), `DM`, `DMPLEX`, `DMPlexCreateSubmesh()`, `DMPlexGetSubpointIS()`
@*/
PetscErrorCode DMPlexSetSubpointMap(DM dm, DMLabel subpointMap)
{
  DM_Plex *mesh = (DM_Plex *)dm->data;
  DMLabel  tmp;

  PetscFunctionBegin;
  PetscValidHeaderSpecific(dm, DM_CLASSID, 1);
  tmp               = mesh->subpointMap;
  mesh->subpointMap = subpointMap;
  PetscCall(PetscObjectReference((PetscObject)mesh->subpointMap));
  PetscCall(DMLabelDestroy(&tmp));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode DMPlexCreateSubpointIS_Internal(DM dm, IS *subpointIS)
{
  DMLabel  spmap;
  PetscInt depth, d;

  PetscFunctionBegin;
  PetscCall(DMPlexGetSubpointMap(dm, &spmap));
  PetscCall(DMPlexGetDepth(dm, &depth));
  if (spmap != NULL && depth >= 0) {
    DM_Plex  *mesh = (DM_Plex *)dm->data;
    PetscInt *points, *depths;
    PetscInt  pStart, pEnd, p, off;

    PetscCall(DMPlexGetChart(dm, &pStart, &pEnd));
    PetscCheck(!pStart, PETSC_COMM_SELF, PETSC_ERR_ARG_WRONG, "Submeshes must start the point numbering at 0, not %" PetscInt_FMT, pStart);
    PetscCall(PetscMalloc1(pEnd, &points));
    PetscCall(DMGetWorkArray(dm, depth + 1, MPIU_INT, &depths));
    depths[0] = depth;
    depths[1] = 0;
    for (d = 2; d <= depth; ++d) depths[d] = depth + 1 - d;
    for (d = 0, off = 0; d <= depth; ++d) {
      const PetscInt dep = depths[d];
      PetscInt       depStart, depEnd, n;

      PetscCall(DMPlexGetDepthStratum(dm, dep, &depStart, &depEnd));
      PetscCall(DMLabelGetStratumSize(spmap, dep, &n));
      if ((d < 2 && depth > 1) || d == 1) { /* Only check vertices and cells for now since the map is broken for others */
        PetscCheck(n == depEnd - depStart, PETSC_COMM_SELF, PETSC_ERR_ARG_WRONG, "The number of mapped submesh points %" PetscInt_FMT " at depth %" PetscInt_FMT " should be %" PetscInt_FMT, n, dep, depEnd - depStart);
      } else {
        if (!n) {
          if (d == 0) {
            /* Missing cells */
            for (p = 0; p < depEnd - depStart; ++p, ++off) points[off] = -1;
          } else {
            /* Missing faces */
            for (p = 0; p < depEnd - depStart; ++p, ++off) points[off] = PETSC_INT_MAX;
          }
        }
      }
      if (n) {
        IS              is;
        const PetscInt *opoints;

        PetscCall(DMLabelGetStratumIS(spmap, dep, &is));
        PetscCall(ISGetIndices(is, &opoints));
        for (p = 0; p < n; ++p, ++off) points[off] = opoints[p];
        PetscCall(ISRestoreIndices(is, &opoints));
        PetscCall(ISDestroy(&is));
      }
    }
    PetscCall(DMRestoreWorkArray(dm, depth + 1, MPIU_INT, &depths));
    PetscCheck(off == pEnd, PETSC_COMM_SELF, PETSC_ERR_ARG_WRONG, "The number of mapped submesh points %" PetscInt_FMT " should be %" PetscInt_FMT, off, pEnd);
    PetscCall(ISCreateGeneral(PETSC_COMM_SELF, pEnd, points, PETSC_OWN_POINTER, subpointIS));
    PetscCall(PetscObjectStateGet((PetscObject)spmap, &mesh->subpointState));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  DMPlexGetSubpointIS - Returns an `IS` covering the entire subdm chart with the original points as data

  Input Parameter:
. dm - The submesh `DM`

  Output Parameter:
. subpointIS - The `IS` of all the points from the original mesh in this submesh, or `NULL` if this is not a submesh

  Level: developer

  Note:
  This `IS` is guaranteed to be sorted by the construction of the submesh. However, if the filtering operation removes an entire stratum, then the strata in the submesh can be in a different order, and the `subpointIS` will only be sorted within each stratum.

.seealso: [](ch_unstructured), `DM`, `DMPLEX`, `DMPlexCreateSubmesh()`, `DMPlexGetSubpointMap()`
@*/
PetscErrorCode DMPlexGetSubpointIS(DM dm, IS *subpointIS)
{
  DM_Plex         *mesh = (DM_Plex *)dm->data;
  DMLabel          spmap;
  PetscObjectState state;

  PetscFunctionBegin;
  PetscValidHeaderSpecific(dm, DM_CLASSID, 1);
  PetscAssertPointer(subpointIS, 2);
  PetscCall(DMPlexGetSubpointMap(dm, &spmap));
  if (spmap == NULL) {
    *subpointIS = NULL;
    PetscFunctionReturn(PETSC_SUCCESS);
  }
  PetscCall(PetscObjectStateGet((PetscObject)spmap, &state));
  if (state != mesh->subpointState || mesh->subpointIS == NULL) PetscCall(DMPlexCreateSubpointIS_Internal(dm, &mesh->subpointIS));
  *subpointIS = mesh->subpointIS;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  DMGetEnclosureRelation - Get the relationship between `dmA` and `dmB`

  Input Parameters:
+ dmA - The first `DM`
- dmB - The second `DM`

  Output Parameter:
. rel - The relation of `dmA` to `dmB`

  Level: intermediate

.seealso: [](ch_unstructured), `DM`, `DMPLEX`, `DMGetEnclosurePoint()`
@*/
PetscErrorCode DMGetEnclosureRelation(DM dmA, DM dmB, DMEnclosureType *rel)
{
  DM       plexA, plexB, sdm;
  DMLabel  spmap;
  PetscInt pStartA, pEndA, pStartB, pEndB, NpA, NpB;

  PetscFunctionBegin;
  PetscAssertPointer(rel, 3);
  *rel = DM_ENC_NONE;
  if (dmA == NULL || dmB == NULL) PetscFunctionReturn(PETSC_SUCCESS);
  PetscValidHeaderSpecific(dmA, DM_CLASSID, 1);
  PetscValidHeaderSpecific(dmB, DM_CLASSID, 2);
  if (dmA == dmB) {
    *rel = DM_ENC_EQUALITY;
    PetscFunctionReturn(PETSC_SUCCESS);
  }
  PetscCall(DMConvert(dmA, DMPLEX, &plexA));
  PetscCall(DMConvert(dmB, DMPLEX, &plexB));
  PetscCall(DMPlexGetChart(plexA, &pStartA, &pEndA));
  PetscCall(DMPlexGetChart(plexB, &pStartB, &pEndB));
  /* Assumption 1: subDMs have smaller charts than the DMs that they originate from
    - The degenerate case of a subdomain which includes all of the domain on some process can be treated as equality */
  if (pStartA == pStartB && pEndA == pEndB) {
    *rel = DM_ENC_EQUALITY;
    goto end;
  }
  NpA = pEndA - pStartA;
  NpB = pEndB - pStartB;
  if (NpA == NpB) goto end;
  sdm = NpA > NpB ? plexB : plexA; /* The other is the original, enclosing dm */
  PetscCall(DMPlexGetSubpointMap(sdm, &spmap));
  if (spmap == NULL) goto end;
  /* TODO Check the space mapped to by subpointMap is same size as dm */
  if (NpA > NpB) {
    *rel = DM_ENC_SUPERMESH;
  } else {
    *rel = DM_ENC_SUBMESH;
  }
end:
  PetscCall(DMDestroy(&plexA));
  PetscCall(DMDestroy(&plexB));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  DMGetEnclosurePoint - Get the point `pA` in `dmA` which corresponds to the point `pB` in `dmB`

  Input Parameters:
+ dmA   - The first `DM`
. dmB   - The second `DM`
. etype - The type of enclosure relation that `dmA` has to `dmB`
- pB    - A point of `dmB`

  Output Parameter:
. pA - The corresponding point of `dmA`

  Level: intermediate

.seealso: [](ch_unstructured), `DM`, `DMPLEX`, `DMGetEnclosureRelation()`
@*/
PetscErrorCode DMGetEnclosurePoint(DM dmA, DM dmB, DMEnclosureType etype, PetscInt pB, PetscInt *pA)
{
  DM              sdm;
  IS              subpointIS;
  const PetscInt *subpoints;
  PetscInt        numSubpoints;

  PetscFunctionBegin;
  /* TODO Cache the IS, making it look like an index */
  switch (etype) {
  case DM_ENC_SUPERMESH:
    sdm = dmB;
    PetscCall(DMPlexGetSubpointIS(sdm, &subpointIS));
    PetscCall(ISGetIndices(subpointIS, &subpoints));
    *pA = subpoints[pB];
    PetscCall(ISRestoreIndices(subpointIS, &subpoints));
    break;
  case DM_ENC_SUBMESH:
    sdm = dmA;
    PetscCall(DMPlexGetSubpointIS(sdm, &subpointIS));
    PetscCall(ISGetLocalSize(subpointIS, &numSubpoints));
    PetscCall(ISGetIndices(subpointIS, &subpoints));
    PetscCall(PetscFindInt(pB, numSubpoints, subpoints, pA));
    if (*pA < 0) {
      PetscCall(DMViewFromOptions(dmA, NULL, "-dm_enc_A_view"));
      PetscCall(DMViewFromOptions(dmB, NULL, "-dm_enc_B_view"));
      SETERRQ(PETSC_COMM_SELF, PETSC_ERR_ARG_OUTOFRANGE, "Point %" PetscInt_FMT " not found in submesh", pB);
    }
    PetscCall(ISRestoreIndices(subpointIS, &subpoints));
    break;
  case DM_ENC_EQUALITY:
  case DM_ENC_NONE:
    *pA = pB;
    break;
  case DM_ENC_UNKNOWN: {
    DMEnclosureType enc;

    PetscCall(DMGetEnclosureRelation(dmA, dmB, &enc));
    PetscCall(DMGetEnclosurePoint(dmA, dmB, enc, pB, pA));
  } break;
  default:
    SETERRQ(PetscObjectComm((PetscObject)dmA), PETSC_ERR_ARG_OUTOFRANGE, "Invalid enclosure type %d", (int)etype);
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}
