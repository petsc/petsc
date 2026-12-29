#include <petscsys.h>
#include <petscdraw.h> /*I "petscdraw.h"  I*/

#if defined(__GNUC__) && !defined(__clang__)
  #pragma GCC diagnostic push
  #pragma GCC diagnostic ignored "-Wclobbered"
#endif
/*@
  PetscDrawZoom - Allows one to provide a function that gets called for zooming in on a drawing using the mouse buttons

  Collective draw

  Input Parameters:
+ draw - the window where the graph will be made.
. func - users function that draws the graphic
- ctx  - pointer to any application required data

  Calling sequence of func:
+ draw - the `PetscDraw` object to zoom on
- ctx  - the context for the zooming operation

  Level: advanced

.seealso: `PetscDraw`, `PetscDrawCreate()`
@*/
PetscErrorCode PetscDrawZoom(PetscDraw draw, PetscErrorCode (*func)(PetscDraw draw, PetscCtx ctx), PetscCtx ctx)
{
  PetscDrawButton button;
  PetscReal       dpause, xc, yc, scale = 1.0, w, h, xr, xl, yr, yl, xmin, xmax, ymin, ymax;
  PetscBool       isnull;

  PetscFunctionBegin;
  PetscCall(PetscDrawIsNull(draw, &isnull));
  if (isnull == PETSC_TRUE) PetscFunctionReturn(PETSC_SUCCESS);

  PetscCall(PetscDrawCheckResizedWindow(draw));
  PetscCall(PetscDrawClear(draw));
  PetscDrawCollectiveBegin(draw);
  PetscCall((*func)(draw, ctx));
  PetscDrawCollectiveEnd(draw);
  PetscCall(PetscDrawFlush(draw));

  PetscCall(PetscDrawGetPause(draw, &dpause));
  if (dpause >= 0) {
    PetscCall(PetscSleep(dpause));
    goto theend;
  }
  if (dpause != -1) goto theend;

  PetscCall(PetscDrawGetMouseButton(draw, &button, &xc, &yc, NULL, NULL));
  PetscCall(PetscDrawGetCoordinates(draw, &xl, &yl, &xr, &yr));
  xmin = xl;
  xmax = xr;
  w    = xr - xl;
  ymin = yl;
  ymax = yr;
  h    = yr - yl;

  while (button != PETSC_BUTTON_NONE && button != PETSC_BUTTON_RIGHT) {
    switch (button) {
    case PETSC_BUTTON_LEFT:
      scale = 0.5;
      break;
    case PETSC_BUTTON_CENTER:
      scale = 2.0;
      break;
    case PETSC_BUTTON_WHEEL_UP:
      scale = 8 / 10.;
      break;
    case PETSC_BUTTON_WHEEL_DOWN:
      scale = 10 / 8.;
      break;
    default:
      scale = 1.0;
    }
    xl = scale * (xl + w - xc) + xc - w * scale;
    xr = scale * (xr - w - xc) + xc + w * scale;
    yl = scale * (yl + h - yc) + yc - h * scale;
    yr = scale * (yr - h - yc) + yc + h * scale;
    w *= scale;
    h *= scale;
    PetscCall(PetscDrawClear(draw));
    PetscCall(PetscDrawSetCoordinates(draw, xl, yl, xr, yr));
    PetscDrawCollectiveBegin(draw);
    PetscCall((*func)(draw, ctx));
    PetscDrawCollectiveEnd(draw);
    PetscCall(PetscDrawFlush(draw));
    PetscCall(PetscDrawGetMouseButton(draw, &button, &xc, &yc, NULL, NULL));
  }
  PetscCall(PetscDrawSetCoordinates(draw, xmin, ymin, xmax, ymax));
theend:
  PetscFunctionReturn(PETSC_SUCCESS);
}
#if defined(__GNUC__) && !defined(__clang__)
  #pragma GCC diagnostic pop
#endif
