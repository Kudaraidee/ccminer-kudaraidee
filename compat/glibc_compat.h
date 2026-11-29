/* Force pre-C23 glibc symbol names/versions in host-side code.
 *
 * GCC 11 + glibc >= 2.38 redirect strtol/strtoul/sscanf/fscanf to
 * __isoc23_* symbols that only exist in glibc 2.38. HiveOS ships glibc 2.36,
 * so disable the C2X feature macros after features.h has been processed.
 * This keeps the release binary compatible with glibc 2.34+ images.
 */
#ifndef CCMINER_GLIBC_COMPAT_H
#define CCMINER_GLIBC_COMPAT_H

#include <features.h>

#undef _ISOC2X_SOURCE
#undef __GLIBC_USE_ISOC2X
#define __GLIBC_USE_ISOC2X 0

#undef __GLIBC_USE_C2X_STRTOL
#define __GLIBC_USE_C2X_STRTOL 0

#endif /* CCMINER_GLIBC_COMPAT_H */
