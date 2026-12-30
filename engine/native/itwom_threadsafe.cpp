/* SPLAT!'s ITM keeps intermediate results in function-scope `static` locals
 * (adiff, ascat, alos, lrprop, avar), so calling it from several threads at
 * once silently corrupts the path loss.  Give each thread its own copy without
 * patching the submodule.  Every `static` in that file is a local variable;
 * the headers are included first so the macro cannot reach them. */
#include <assert.h>
#include <complex>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define static static thread_local
#include "../../splat/itwom3.0.cpp"
