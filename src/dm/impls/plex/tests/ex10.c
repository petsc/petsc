static char help[] = "Test for mesh reordering\n\n";

#include <petscdmplex.h>

typedef struct {
  PetscInt  dim;             /* The topological mesh dimension */
  PetscReal refinementLimit; /* Maximum volume of a refined cell */
  PetscInt  numFields;       /* The number of section fields */
  PetscInt *numComponents;   /* The number of field components */
  PetscInt *numDof;          /* The dof signature for the section */
  PetscInt  numGroups;       /* If greater than 1, use grouping in test */
  char      orderType[256];  /* The ordering passed to DMPlexGetOrdering() */
} AppCtx;

PetscErrorCode ProcessOptions(AppCtx *options)
{
  PetscInt  len;
  PetscBool flg;

  PetscFunctionBegin;
  options->numFields     = 1;
  options->numComponents = NULL;
  options->numDof        = NULL;
  options->numGroups     = 0;
  PetscCall(PetscStrncpy(options->orderType, MATORDERINGRCM, sizeof(options->orderType)));

  PetscOptionsBegin(PETSC_COMM_SELF, "", "Meshing Problem Options", "DMPLEX");
  PetscCall(PetscOptionsBoundedInt("-num_fields", "The number of section fields", "ex10.c", options->numFields, &options->numFields, NULL, 1));
  if (options->numFields) {
    len = options->numFields;
    PetscCall(PetscCalloc1(len, &options->numComponents));
    PetscCall(PetscOptionsIntArray("-num_components", "The number of components per field", "ex10.c", options->numComponents, &len, &flg));
    PetscCheck(flg == PETSC_FALSE || !(len != options->numFields), PETSC_COMM_SELF, PETSC_ERR_ARG_WRONG, "Length of components array is %" PetscInt_FMT " should be %" PetscInt_FMT, len, options->numFields);
  }
  PetscCall(PetscOptionsBoundedInt("-num_groups", "Group permutation by this many label values", "ex10.c", options->numGroups, &options->numGroups, NULL, 0));
  PetscCall(PetscOptionsString("-order_type", "The ordering type, for example rcm or morton", "ex10.c", options->orderType, options->orderType, sizeof(options->orderType), NULL));
  PetscOptionsEnd();
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode CleanupContext(AppCtx *user)
{
  PetscFunctionBegin;
  PetscCall(PetscFree(user->numComponents));
  PetscCall(PetscFree(user->numDof));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* This mesh comes from~\cite{saad2003}, Fig. 2.10, p. 70. */
PetscErrorCode CreateTestMesh(MPI_Comm comm, DM *dm, AppCtx *options)
{
  const PetscInt  cells[16 * 3]  = {6, 7, 8, 7, 9, 10, 10, 11, 12, 11, 13, 14, 0, 6, 8, 6, 2, 7, 1, 8, 7, 1, 7, 10, 2, 9, 7, 10, 9, 4, 1, 10, 12, 10, 4, 11, 12, 11, 3, 3, 11, 14, 11, 4, 13, 14, 13, 5};
  const PetscReal coords[15 * 2] = {0, -3, 0, -1, 2, -1, 0, 1, 2, 1, 0, 3, 1, -2, 1, -1, 0, -2, 2, 0, 1, 0, 1, 1, 0, 0, 1, 2, 0, 2};

  PetscFunctionBegin;
  PetscCall(DMPlexCreateFromCellListPetsc(comm, 2, 16, 15, 3, PETSC_FALSE, cells, 2, coords, dm));
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode TestReordering(DM dm, AppCtx *user)
{
  DM              pdm;
  IS              perm;
  Mat             A, pA;
  PetscInt        bw, pbw;
  MatOrderingType order = user->orderType;

  PetscFunctionBegin;
  PetscCall(DMPlexGetOrdering(dm, order, NULL, &perm));
  PetscCall(DMPlexPermute(dm, perm, &pdm));
  PetscCall(PetscObjectSetOptionsPrefix((PetscObject)pdm, "perm_"));
  PetscCall(DMSetFromOptions(pdm));
  PetscCall(ISDestroy(&perm));
  PetscCall(DMViewFromOptions(dm, NULL, "-orig_dm_view"));
  PetscCall(DMViewFromOptions(pdm, NULL, "-dm_view"));
  PetscCall(DMCreateMatrix(dm, &A));
  PetscCall(DMCreateMatrix(pdm, &pA));
  PetscCall(MatComputeBandwidth(A, 0.0, &bw));
  PetscCall(MatComputeBandwidth(pA, 0.0, &pbw));
  PetscCall(MatViewFromOptions(A, NULL, "-orig_mat_view"));
  PetscCall(MatViewFromOptions(pA, NULL, "-perm_mat_view"));
  PetscCall(MatDestroy(&A));
  PetscCall(MatDestroy(&pA));
  PetscCall(DMDestroy(&pdm));
  if (pbw > bw) {
    PetscCall(PetscPrintf(PetscObjectComm((PetscObject)dm), "Ordering method %s increased bandwidth from %" PetscInt_FMT " to %" PetscInt_FMT "\n", order, bw, pbw));
  } else {
    PetscCall(PetscPrintf(PetscObjectComm((PetscObject)dm), "Ordering method %s reduced bandwidth from %" PetscInt_FMT " to %" PetscInt_FMT "\n", order, bw, pbw));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode CreateGroupLabel(DM dm, PetscInt numGroups, DMLabel *label, AppCtx *options)
{
  const PetscInt groupA[10] = {15, 3, 13, 12, 2, 10, 7, 6, 0, 4};
  const PetscInt groupB[6]  = {14, 11, 9, 1, 8, 5};

  PetscFunctionBegin;
  if (numGroups < 2) {
    *label = NULL;
    PetscFunctionReturn(PETSC_SUCCESS);
  }
  PetscCheck(numGroups == 2, PETSC_COMM_SELF, PETSC_ERR_ARG_OUTOFRANGE, "Test only coded for 2 groups, not %" PetscInt_FMT, numGroups);
  PetscCall(DMLabelCreate(PETSC_COMM_SELF, "groups", label));
  for (PetscInt c = 0; c < 10; ++c) PetscCall(DMLabelSetValue(*label, groupA[c], 101));
  for (PetscInt c = 0; c < 6; ++c) PetscCall(DMLabelSetValue(*label, groupB[c], 1001));
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode TestReorderingByGroup(DM dm, AppCtx *user)
{
  DM              pdm;
  DMLabel         label;
  Mat             A, pA;
  MatOrderingType order = user->orderType;
  IS              perm;

  PetscFunctionBegin;
  PetscCall(CreateGroupLabel(dm, user->numGroups, &label, user));
  PetscCall(DMPlexGetOrdering(dm, order, label, &perm));
  PetscCall(DMLabelDestroy(&label));
  PetscCall(DMPlexPermute(dm, perm, &pdm));
  PetscCall(PetscObjectSetOptionsPrefix((PetscObject)pdm, "perm_"));
  PetscCall(DMSetFromOptions(pdm));
  PetscCall(DMViewFromOptions(dm, NULL, "-orig_dm_view"));
  PetscCall(DMViewFromOptions(pdm, NULL, "-perm_dm_view"));
  PetscCall(ISDestroy(&perm));
  PetscCall(DMCreateMatrix(dm, &A));
  PetscCall(DMCreateMatrix(pdm, &pA));
  PetscCall(MatViewFromOptions(A, NULL, "-orig_mat_view"));
  PetscCall(MatViewFromOptions(pA, NULL, "-perm_mat_view"));
  PetscCall(MatDestroy(&A));
  PetscCall(MatDestroy(&pA));
  PetscCall(DMDestroy(&pdm));
  PetscFunctionReturn(PETSC_SUCCESS);
}

int main(int argc, char **argv)
{
  DM           dm;
  PetscSection s;
  AppCtx       user;
  PetscInt     dim;

  PetscFunctionBeginUser;
  PetscCall(PetscInitialize(&argc, &argv, NULL, help));
  PetscCall(ProcessOptions(&user));
  if (user.numGroups < 1) {
    PetscCall(DMCreate(PETSC_COMM_WORLD, &dm));
    PetscCall(DMSetType(dm, DMPLEX));
  } else {
    PetscCall(CreateTestMesh(PETSC_COMM_WORLD, &dm, &user));
  }
  PetscCall(DMSetFromOptions(dm));
  PetscCall(DMViewFromOptions(dm, NULL, "-dm_view"));
  PetscCall(DMGetDimension(dm, &dim));
  {
    PetscInt  len = (dim + 1) * PetscMax(1, user.numFields);
    PetscBool flg;

    PetscCall(PetscCalloc1(len, &user.numDof));
    PetscOptionsBegin(PETSC_COMM_SELF, "", "Meshing Problem Options", "DMPLEX");
    PetscCall(PetscOptionsIntArray("-num_dof", "The dof signature for the section", "ex10.c", user.numDof, &len, &flg));
    if (flg == PETSC_TRUE) PetscCheck(len == ((dim + 1) * PetscMax(1, user.numFields)), PETSC_COMM_SELF, PETSC_ERR_ARG_WRONG, "Length of dof array is %" PetscInt_FMT " should be %" PetscInt_FMT, len, (dim + 1) * PetscMax(1, user.numFields));
    PetscOptionsEnd();
  }
  if (user.numGroups < 1) {
    PetscCall(DMSetNumFields(dm, user.numFields));
    PetscCall(DMCreateDS(dm));
    PetscCall(DMPlexCreateSection(dm, NULL, user.numComponents, user.numDof, 0, NULL, NULL, NULL, NULL, &s));
    PetscCall(DMSetLocalSection(dm, s));
    PetscCall(PetscSectionDestroy(&s));
    PetscCall(TestReordering(dm, &user));
  } else {
    PetscCall(DMSetNumFields(dm, user.numFields));
    PetscCall(DMCreateDS(dm));
    PetscCall(DMPlexCreateSection(dm, NULL, user.numComponents, user.numDof, 0, NULL, NULL, NULL, NULL, &s));
    PetscCall(DMSetLocalSection(dm, s));
    PetscCall(PetscSectionDestroy(&s));
    PetscCall(TestReorderingByGroup(dm, &user));
  }
  PetscCall(DMDestroy(&dm));
  PetscCall(CleanupContext(&user));
  PetscCall(PetscFinalize());
  return 0;
}

/*TEST

  # Space-filling-curve ordering. Uses the same meshes as tests 1 and 3, so it exercises the
  # DMPLEXCURVEMORTON branch of DMPlexGetOrdering() in 2D and 3D.
  test:
    suffix: morton_2d
    args: -dm_plex_simplex 0 -num_dof 1,0,0 -mat_view -dm_coord_space 0 -order_type morton
  test:
    suffix: morton_3d
    args: -dm_plex_dim 3 -dm_plex_simplex 0 -num_dof 1,0,0,0 -mat_view -dm_coord_space 0 -order_type morton
  test:
    suffix: morton_refined
    args: -dm_plex_simplex 0 -dm_refine 2 -num_dof 1,0,0 -order_type morton
  # A periodic mesh with localized coordinates keeps a second, per-cell coordinate field. The
  # centroid of a cell that crosses the periodic boundary must come from that field, so this covers
  # the other branch of DMPlexGetCellCoordinates(). Four of the 16 cells cross the boundary.
  test:
    suffix: morton_periodic
    args: -dm_plex_simplex 0 -dm_plex_box_faces 4,4 -dm_plex_box_bd periodic,none -num_dof 1,0,0 -order_type morton

  # Two cell tests 0-3
  test:
    suffix: 0
    requires: triangle
    args: -dm_plex_simplex 1 -num_dof 1,0,0 -mat_view -dm_coord_space 0
  test:
    suffix: 1
    args: -dm_plex_simplex 0 -num_dof 1,0,0 -mat_view -dm_coord_space 0
  test:
    suffix: 2
    requires: ctetgen
    args: -dm_plex_dim 3 -dm_plex_simplex 1 -num_dof 1,0,0,0 -mat_view -dm_coord_space 0
  test:
    suffix: 3
    args: -dm_plex_dim 3 -dm_plex_simplex 0 -num_dof 1,0,0,0 -mat_view -dm_coord_space 0
  # Refined tests 4-7
  test:
    suffix: 4
    requires: triangle
    args: -dm_plex_simplex 1 -dm_refine_volume_limit_pre 0.00625 -num_dof 1,0,0
  test:
    suffix: 5
    args: -dm_plex_simplex 0 -dm_refine 1 -num_dof 1,0,0
  test:
    suffix: 6
    requires: ctetgen
    args: -dm_plex_dim 3 -dm_plex_simplex 1 -dm_refine_volume_limit_pre 0.00625 -num_dof 1,0,0,0
  test:
    suffix: 7
    args: -dm_plex_dim 3 -dm_plex_simplex 0 -dm_refine 1 -num_dof 1,0,0,0
  # Parallel tests
  # Grouping tests
  test:
    suffix: group_1
    args: -num_groups 1 -num_dof 1,0,0 -is_view -orig_mat_view -perm_mat_view
  test:
    suffix: group_2
    args: -num_groups 2 -num_dof 1,0,0 -is_view -perm_mat_view

TEST*/
