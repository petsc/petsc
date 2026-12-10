static char help[] = "Tests replacing the PetscDS of a discretized mesh\n\n";

/*
  -test_region_ds  the PetscDS of a mesh can be replaced with DMSetRegionDS() and the caller's reference destroyed
*/

#include <petscdmplex.h>
#include <petscds.h>

typedef struct {
  PetscBool regionDS;
} AppCtx;

static PetscErrorCode ProcessOptions(MPI_Comm comm, AppCtx *options)
{
  PetscFunctionBeginUser;
  options->regionDS = PETSC_FALSE;
  PetscOptionsBegin(comm, "", "PetscDS replacement options", "DMPLEX");
  PetscCall(PetscOptionsBool("-test_region_ds", "Test replacing the PetscDS of a mesh", "ex118.c", options->regionDS, &options->regionDS, NULL));
  PetscOptionsEnd();
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode CreateMesh(MPI_Comm comm, DM *dm)
{
  PetscFunctionBeginUser;
  PetscCall(DMCreate(comm, dm));
  PetscCall(DMSetType(*dm, DMPLEX));
  PetscCall(DMSetFromOptions(*dm));
  PetscCall(DMViewFromOptions(*dm, NULL, "-dm_view"));
  PetscFunctionReturn(PETSC_SUCCESS);
}

// Replace the PetscDS of a discretized mesh by a copy and destroy the caller's reference. The mesh keeps its own.
static PetscErrorCode TestRegionDS(DM dm)
{
  DM       dmF;
  PetscFE  fe;
  PetscDS  ds, dsNew;
  Vec      u;
  PetscInt dim, Nf, n;

  PetscFunctionBeginUser;
  PetscCall(DMGetDimension(dm, &dim));
  PetscCall(DMClone(dm, &dmF));
  PetscCall(PetscFECreateLagrange(PETSC_COMM_SELF, dim, dim, PETSC_FALSE, 1, 4, &fe));
  PetscCall(DMSetField(dmF, 0, NULL, (PetscObject)fe));
  PetscCall(DMCreateDS(dmF));
  PetscCall(DMGetDS(dmF, &ds));
  PetscCall(PetscDSCreate(PetscObjectComm((PetscObject)dm), &dsNew));
  PetscCall(PetscDSCopy(ds, PETSC_DETERMINE, PETSC_DETERMINE, dmF, dsNew));
  PetscCall(DMSetRegionDS(dmF, NULL, NULL, dsNew, NULL));
  PetscCall(PetscDSDestroy(&dsNew));
  PetscCall(DMGetDS(dmF, &ds));
  PetscCall(PetscDSGetNumFields(ds, &Nf));
  PetscCheck(Nf == 1, PETSC_COMM_WORLD, PETSC_ERR_PLIB, "The replaced PetscDS has %" PetscInt_FMT " fields, not 1", Nf);
  PetscCall(DMCreateGlobalVector(dmF, &u));
  PetscCall(VecGetSize(u, &n));
  PetscCheck(n > 0, PETSC_COMM_WORLD, PETSC_ERR_PLIB, "The global vector is empty");
  PetscCall(VecDestroy(&u));
  PetscCall(PetscFEDestroy(&fe));
  PetscCall(DMDestroy(&dmF));
  PetscFunctionReturn(PETSC_SUCCESS);
}

int main(int argc, char **argv)
{
  DM     dm;
  AppCtx user;

  PetscFunctionBeginUser;
  PetscCall(PetscInitialize(&argc, &argv, NULL, help));
  PetscCall(ProcessOptions(PETSC_COMM_WORLD, &user));
  PetscCall(CreateMesh(PETSC_COMM_WORLD, &dm));
  if (user.regionDS == PETSC_TRUE) PetscCall(TestRegionDS(dm));
  PetscCall(DMDestroy(&dm));
  PetscCall(PetscFinalize());
  return 0;
}

/*TEST

  testset:
    args: -dm_plex_simplex 0
    output_file: output/empty.out

    test:
      suffix: region_ds_quad
      args: -test_region_ds -dm_plex_dim 2 -dm_plex_box_faces 3,2

TEST*/
