#include <petsc/private/matimpl.h> /*I "petscmat.h"  I*/
#include <../src/mat/impls/aij/seq/aij.h>

static PetscErrorCode MatColoringCreateLexicalWeights(MatColoring mc, PetscReal *weights)
{
  PetscInt i, s, e;
  Mat      G = mc->mat;

  PetscFunctionBegin;
  PetscCall(MatGetOwnershipRange(G, &s, &e));
  for (i = s; i < e; i++) weights[i - s] = i;
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatColoringCreateRandomWeights(MatColoring mc, PetscReal *weights)
{
  PetscInt    i, s, e;
  PetscRandom rand;
  PetscReal   r;
  Mat         G = mc->mat;

  PetscFunctionBegin;
  /* each weight should be the degree plus a random perturbation */
  PetscCall(PetscRandomCreate(PetscObjectComm((PetscObject)mc), &rand));
  PetscCall(PetscRandomSetFromOptions(rand));
  PetscCall(MatGetOwnershipRange(G, &s, &e));
  for (i = s; i < e; i++) {
    PetscCall(PetscRandomGetValueReal(rand, &r));
    weights[i - s] = PetscAbsReal(r);
  }
  PetscCall(PetscRandomDestroy(&rand));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  MatColoringGetDegrees - Compute the number of vertices reachable in the graph within a given distance for each locally owned row.

  Collective

  Input Parameters:
+ G        - the graph matrix
- distance - the distance (in graph edges) used to define the neighborhood

  Output Parameter:
. degrees - array (of local size) of neighborhood sizes for each row

  Level: developer

.seealso: `MatColoring`, `MatColoringCreateWeights()`, `MatColoringSetWeights()`
@*/
PetscErrorCode MatColoringGetDegrees(Mat G, PetscInt distance, PetscInt *degrees)
{
  PetscInt        j, i, s, e, n, ln, lm, degree, bidx, idx, dist;
  Mat             lG, *lGs;
  IS              ris;
  PetscInt       *seen;
  const PetscInt *gidx;
  PetscInt       *idxbuf;
  PetscInt       *distbuf;
  PetscInt        ncols;
  const PetscInt *cols;
  PetscBool       isSEQAIJ;
  Mat_SeqAIJ     *aij;
  PetscInt       *Gi, *Gj;

  PetscFunctionBegin;
  PetscCall(MatGetOwnershipRange(G, &s, &e));
  n = e - s;
  PetscCall(ISCreateStride(PetscObjectComm((PetscObject)G), n, s, 1, &ris));
  PetscCall(MatIncreaseOverlap(G, 1, &ris, distance));
  PetscCall(ISSort(ris));
  PetscCall(MatCreateSubMatrices(G, 1, &ris, &ris, MAT_INITIAL_MATRIX, &lGs));
  lG = lGs[0];
  PetscCall(PetscObjectBaseTypeCompare((PetscObject)lG, MATSEQAIJ, &isSEQAIJ));
  PetscCheck(isSEQAIJ == PETSC_TRUE, PetscObjectComm((PetscObject)G), PETSC_ERR_SUP, "Requires an MPI/SEQAIJ Matrix");
  PetscCall(MatGetSize(lG, &ln, &lm));
  aij = (Mat_SeqAIJ *)lG->data;
  Gi  = aij->i;
  Gj  = aij->j;
  PetscCall(PetscMalloc3(lm, &seen, lm, &idxbuf, lm, &distbuf));
  for (i = 0; i < ln; i++) seen[i] = -1;
  PetscCall(ISGetIndices(ris, &gidx));
  for (i = 0; i < ln; i++) {
    if (gidx[i] >= e || gidx[i] < s) continue;
    bidx   = -1;
    ncols  = Gi[i + 1] - Gi[i];
    cols   = &Gj[Gi[i]];
    degree = 0;
    /* place the distance-one neighbors on the queue */
    for (j = 0; j < ncols; j++) {
      bidx++;
      seen[cols[j]] = i;
      distbuf[bidx] = 1;
      idxbuf[bidx]  = cols[j];
    }
    while (bidx >= 0) {
      /* pop */
      idx  = idxbuf[bidx];
      dist = distbuf[bidx];
      bidx--;
      degree++;
      if (dist < distance) {
        ncols = Gi[idx + 1] - Gi[idx];
        cols  = &Gj[Gi[idx]];
        for (j = 0; j < ncols; j++) {
          if (seen[cols[j]] != i) {
            bidx++;
            seen[cols[j]] = i;
            idxbuf[bidx]  = cols[j];
            distbuf[bidx] = dist + 1;
          }
        }
      }
    }
    degrees[gidx[i] - s] = degree;
  }
  PetscCall(ISRestoreIndices(ris, &gidx));
  PetscCall(ISDestroy(&ris));
  PetscCall(PetscFree3(seen, idxbuf, distbuf));
  PetscCall(MatDestroyMatrices(1, &lGs));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatColoringCreateLargestFirstWeights(MatColoring mc, PetscReal *weights)
{
  PetscInt    i, s, e, n, ncols;
  PetscRandom rand;
  PetscReal   r;
  PetscInt   *degrees;
  Mat         G = mc->mat;

  PetscFunctionBegin;
  /* each weight should be the degree plus a random perturbation */
  PetscCall(PetscRandomCreate(PetscObjectComm((PetscObject)mc), &rand));
  PetscCall(PetscRandomSetFromOptions(rand));
  PetscCall(MatGetOwnershipRange(G, &s, &e));
  n = e - s;
  PetscCall(PetscMalloc1(n, &degrees));
  PetscCall(MatColoringGetDegrees(G, mc->dist, degrees));
  for (i = s; i < e; i++) {
    PetscCall(MatGetRow(G, i, &ncols, NULL, NULL));
    PetscCall(PetscRandomGetValueReal(rand, &r));
    weights[i - s] = ncols + PetscAbsReal(r);
    PetscCall(MatRestoreRow(G, i, &ncols, NULL, NULL));
  }
  PetscCall(PetscRandomDestroy(&rand));
  PetscCall(PetscFree(degrees));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatColoringCreateSmallestLastWeights(MatColoring mc, PetscReal *weights)
{
  PetscInt       *degrees, *degb, *llprev, *llnext;
  PetscInt        j, i, s, e, n, ln, lm, degree, maxdegree = 0, bidx, idx, dist, distance = mc->dist;
  Mat             lG, *lGs;
  IS              ris;
  PetscInt       *seen;
  const PetscInt *gidx;
  PetscInt       *idxbuf;
  PetscInt       *distbuf;
  PetscInt        ncols, nxt, prv, cur;
  const PetscInt *cols;
  PetscBool       isSEQAIJ;
  Mat_SeqAIJ     *aij;
  PetscInt       *Gi, *Gj, *rperm;
  Mat             G = mc->mat;
  PetscReal      *lweights, r;
  PetscRandom     rand;

  PetscFunctionBegin;
  PetscCall(MatGetOwnershipRange(G, &s, &e));
  n = e - s;
  PetscCall(ISCreateStride(PetscObjectComm((PetscObject)G), n, s, 1, &ris));
  PetscCall(MatIncreaseOverlap(G, 1, &ris, distance + 1));
  PetscCall(ISSort(ris));
  PetscCall(MatCreateSubMatrices(G, 1, &ris, &ris, MAT_INITIAL_MATRIX, &lGs));
  lG = lGs[0];
  PetscCall(PetscObjectBaseTypeCompare((PetscObject)lG, MATSEQAIJ, &isSEQAIJ));
  PetscCheck(isSEQAIJ == PETSC_TRUE, PetscObjectComm((PetscObject)G), PETSC_ERR_ARG_WRONGSTATE, "Requires an MPI/SEQAIJ Matrix");
  PetscCall(MatGetSize(lG, &ln, &lm));
  aij = (Mat_SeqAIJ *)lG->data;
  Gi  = aij->i;
  Gj  = aij->j;
  PetscCall(PetscMalloc3(lm, &seen, lm, &idxbuf, lm, &distbuf));
  PetscCall(PetscMalloc1(lm, &degrees));
  PetscCall(PetscMalloc1(lm, &lweights));
  for (i = 0; i < ln; i++) {
    seen[i]     = -1;
    lweights[i] = 1.;
  }
  PetscCall(ISGetIndices(ris, &gidx));
  for (i = 0; i < ln; i++) {
    bidx   = -1;
    ncols  = Gi[i + 1] - Gi[i];
    cols   = &Gj[Gi[i]];
    degree = 0;
    /* place the distance-one neighbors on the queue */
    for (j = 0; j < ncols; j++) {
      bidx++;
      seen[cols[j]] = i;
      distbuf[bidx] = 1;
      idxbuf[bidx]  = cols[j];
    }
    while (bidx >= 0) {
      /* pop */
      idx  = idxbuf[bidx];
      dist = distbuf[bidx];
      bidx--;
      degree++;
      if (dist < distance) {
        ncols = Gi[idx + 1] - Gi[idx];
        cols  = &Gj[Gi[idx]];
        for (j = 0; j < ncols; j++) {
          if (seen[cols[j]] != i) {
            bidx++;
            seen[cols[j]] = i;
            idxbuf[bidx]  = cols[j];
            distbuf[bidx] = dist + 1;
          }
        }
      }
    }
    degrees[i] = degree;
    if (degree > maxdegree) maxdegree = degree;
  }
  /* bucket by degree by some random permutation */
  PetscCall(PetscRandomCreate(PetscObjectComm((PetscObject)mc), &rand));
  PetscCall(PetscRandomSetFromOptions(rand));
  PetscCall(PetscMalloc1(ln, &rperm));
  for (i = 0; i < ln; i++) {
    PetscCall(PetscRandomGetValueReal(rand, &r));
    lweights[i] = r;
    rperm[i]    = i;
  }
  PetscCall(PetscSortRealWithPermutation(lm, lweights, rperm));
  PetscCall(PetscMalloc1(maxdegree + 1, &degb));
  PetscCall(PetscMalloc2(ln, &llnext, ln, &llprev));
  for (i = 0; i < maxdegree + 1; i++) degb[i] = -1;
  for (i = 0; i < ln; i++) {
    llnext[i] = -1;
    llprev[i] = -1;
    seen[i]   = -1;
  }
  for (i = 0; i < ln; i++) {
    idx         = rperm[i];
    llnext[idx] = degb[degrees[idx]];
    if (degb[degrees[idx]] > 0) llprev[degb[degrees[idx]]] = idx;
    degb[degrees[idx]] = idx;
  }
  PetscCall(PetscFree(rperm));
  /* remove the lowest degree one */
  i = 0;
  while (i != maxdegree + 1) {
    for (i = 1; i < maxdegree + 1; i++) {
      if (degb[i] > 0) {
        cur          = degb[i];
        degrees[cur] = 0;
        degb[i]      = llnext[cur];
        bidx         = -1;
        ncols        = Gi[cur + 1] - Gi[cur];
        cols         = &Gj[Gi[cur]];
        /* place the distance-one neighbors on the queue */
        for (j = 0; j < ncols; j++) {
          if (cols[j] != cur) {
            bidx++;
            seen[cols[j]] = i;
            distbuf[bidx] = 1;
            idxbuf[bidx]  = cols[j];
          }
        }
        while (bidx >= 0) {
          /* pop */
          idx  = idxbuf[bidx];
          dist = distbuf[bidx];
          bidx--;
          nxt = llnext[idx];
          prv = llprev[idx];
          if (degrees[idx] > 0) {
            /* change up the degree of the neighbors still in the graph */
            if (lweights[idx] <= lweights[cur]) lweights[idx] = lweights[cur] + 1;
            if (nxt > 0) llprev[nxt] = prv;
            if (prv > 0) {
              llnext[prv] = nxt;
            } else {
              degb[degrees[idx]] = nxt;
            }
            degrees[idx]--;
            llnext[idx] = degb[degrees[idx]];
            llprev[idx] = -1;
            if (degb[degrees[idx]] >= 0) llprev[degb[degrees[idx]]] = idx;
            degb[degrees[idx]] = idx;
            if (dist < distance) {
              ncols = Gi[idx + 1] - Gi[idx];
              cols  = &Gj[Gi[idx]];
              for (j = 0; j < ncols; j++) {
                if (seen[cols[j]] != i) {
                  bidx++;
                  seen[cols[j]] = i;
                  idxbuf[bidx]  = cols[j];
                  distbuf[bidx] = dist + 1;
                }
              }
            }
          }
        }
        break;
      }
    }
  }
  for (i = 0; i < lm; i++) {
    if (gidx[i] >= s && gidx[i] < e) weights[gidx[i] - s] = lweights[i];
  }
  PetscCall(PetscRandomDestroy(&rand));
  PetscCall(PetscFree(degb));
  PetscCall(PetscFree2(llnext, llprev));
  PetscCall(PetscFree(degrees));
  PetscCall(PetscFree(lweights));
  PetscCall(ISRestoreIndices(ris, &gidx));
  PetscCall(ISDestroy(&ris));
  PetscCall(PetscFree3(seen, idxbuf, distbuf));
  PetscCall(MatDestroyMatrices(1, &lGs));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  MatColoringCreateWeights - Create per-row weights and, optionally, a decreasing-order permutation of them
  for a `MatColoring`, using the weight scheme set on the `MatColoring`.

  Collective

  Input Parameter:
. mc - the `MatColoring`

  Output Parameters:
+ weights - the array of per-row weights, or `NULL` if not needed
- lperm   - the permutation that sorts `weights` in decreasing order, or `NULL` if not needed

  Level: developer

  Note:
  Both output arrays are allocated by this routine and must be freed by the caller with `PetscFree()`.

.seealso: `MatColoring`, `MatColoringWeightType`, `MatColoringSetWeights()`, `MatColoringGetDegrees()`
@*/
PetscErrorCode MatColoringCreateWeights(MatColoring mc, PetscReal **weights, PetscInt **lperm)
{
  PetscInt   i, s, e, n;
  PetscReal *wts;

  PetscFunctionBegin;
  /* create weights of the specified type */
  PetscCall(MatGetOwnershipRange(mc->mat, &s, &e));
  n = e - s;
  PetscCall(PetscMalloc1(n, &wts));
  switch (mc->weight_type) {
  case MAT_COLORING_WEIGHT_RANDOM:
    PetscCall(MatColoringCreateRandomWeights(mc, wts));
    break;
  case MAT_COLORING_WEIGHT_LEXICAL:
    PetscCall(MatColoringCreateLexicalWeights(mc, wts));
    break;
  case MAT_COLORING_WEIGHT_LF:
    PetscCall(MatColoringCreateLargestFirstWeights(mc, wts));
    break;
  case MAT_COLORING_WEIGHT_SL:
    PetscCall(MatColoringCreateSmallestLastWeights(mc, wts));
    break;
  }
  if (lperm != NULL) {
    PetscCall(PetscMalloc1(n, lperm));
    for (i = 0; i < n; i++) (*lperm)[i] = i;
    PetscCall(PetscSortRealWithPermutation(n, wts, *lperm));
    for (i = 0; i < n / 2; i++) {
      PetscInt swp;
      swp                 = (*lperm)[i];
      (*lperm)[i]         = (*lperm)[n - 1 - i];
      (*lperm)[n - 1 - i] = swp;
    }
  }
  if (weights != NULL) *weights = wts;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  MatColoringSetWeights - Provide user weights (and optionally a permutation ordering) for a `MatColoring`.

  Collective

  Input Parameters:
+ mc      - the `MatColoring`
. weights - array of per-row weights, or `NULL` to clear any previously set weights
- lperm   - the permutation sorting `weights` in decreasing order, or `NULL` to have it computed

  Level: developer

  Note:
  The arrays are copied into the `MatColoring`; the caller retains ownership of `weights` and `lperm`.

.seealso: `MatColoring`, `MatColoringCreateWeights()`, `MatColoringGetDegrees()`
@*/
PetscErrorCode MatColoringSetWeights(MatColoring mc, PetscReal *weights, PetscInt *lperm)
{
  PetscInt i, s, e, n;

  PetscFunctionBegin;
  PetscCall(MatGetOwnershipRange(mc->mat, &s, &e));
  n = e - s;
  if (weights != NULL) {
    PetscCall(PetscMalloc2(n, &mc->user_weights, n, &mc->user_lperm));
    for (i = 0; i < n; i++) mc->user_weights[i] = weights[i];
    if (lperm == NULL) {
      for (i = 0; i < n; i++) mc->user_lperm[i] = i;
      PetscCall(PetscSortRealWithPermutation(n, mc->user_weights, mc->user_lperm));
      for (i = 0; i < n / 2; i++) {
        PetscInt swp;
        swp                       = mc->user_lperm[i];
        mc->user_lperm[i]         = mc->user_lperm[n - 1 - i];
        mc->user_lperm[n - 1 - i] = swp;
      }
    } else {
      for (i = 0; i < n; i++) mc->user_lperm[i] = lperm[i];
    }
  } else {
    mc->user_weights = NULL;
    mc->user_lperm   = NULL;
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}
