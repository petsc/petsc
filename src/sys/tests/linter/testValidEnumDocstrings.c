#include <petscsystypes.h>

/*E
  WellFormedEnum - Lorem ipsum dolor sit amet, consectetur adipiscing elit, sed do eiusmod tempor

$ LOREM - A lorem
$ IPSUM - An ipsum
$ DOLOR - A dolor

  Level: advanced

.seealso: Lorem
E*/
typedef enum {
  LOREM,
  IPSUM,
  DOLOR
} WellFormedEnum;

/*E
  IllFormedEnum -

$ SIT- A sit
$ CONSECTETUR - A consectetur
 $ AMET - An amet
$ADAPISCING - an adapiscing
Level: advanced
*/
typedef enum {
  SIT,
  AMET,
  CONSECTETUR,
  ADAPISCING
} IllFormedEnum;

/*E
  bdSpllingenUm - Lorem ipsum dolor

  Not Collective

$ FOO - a foo

  Notes:
  a note

.seealso:                         IllFormedEnum,WellFormedEnum,WellFormedEnum,WellFormedEnum,BadSpellingEnum,BadSpellingEnum
*/
typedef enum {
  FOO
} BadSpellingEnum;

/*E
  ValuesListEnum - Lorem ipsum dolor sit amet

  Values:
+ `ALPHA` - an alpha
. `BETA`  - a beta
- `GAMMA` - a gamma

  Level: advanced

.seealso: `WellFormedEnum`
E*/
typedef enum {
  ALPHA,
  BETA,
  GAMMA
} ValuesListEnum;

/*E
  MisalignedValuesListEnum - Lorem ipsum dolor sit amet

  Values:
+ `DELTA` - a delta
. `EPSILON` - an epsilon
-  `ZETA` - a zeta

  Level: advanced

.seealso: `ValuesListEnum`
E*/
typedef enum {
  DELTA,
  EPSILON,
  ZETA
} MisalignedValuesListEnum;

/*E
  ValuesProseEnum - Lorem ipsum dolor sit amet

  Values:
+ `ETA`   - an eta
- `THETA` - a theta

  Level: advanced

  Note:
  Lorem ipsum dolor sit amet, consectetur adipiscing elit, sed do eiusmod tempor with the
  values `ETA` and `THETA`, ut labore et dolore magna aliqua.

.seealso: `ValuesListEnum`
E*/
typedef enum {
  ETA,
  THETA
} ValuesProseEnum;
