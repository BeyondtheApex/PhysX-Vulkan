// SPDX-License-Identifier: Apache-2.0
// Standalone host regression for CCD interpolation. Compile with the SDK's
// optimized floating-point flags, e.g. cl /O2 /fp:fast /DNDEBUG /I..\..\include SlerpRegression.cpp
#include "foundation/PxMathUtils.h"
#include <cstdio>

using namespace physx;

// Keep the input dynamic, as it is in the CCD sweep.
static PX_NOINLINE PxQuat interpolate(PxReal t, const PxQuat& a, const PxQuat& b)
{
    return PxSlerp(t, a, b);
}

static bool sameRotation(const PxQuat& a, const PxQuat& b)
{
    return a.isFinite() && a.isUnit() && PxAbs(a.dot(b)) >= 1.0f - 1.0e-6f;
}

int main()
{
    const PxQuat identity(PxIdentity);
    const PxQuat poses[] = {identity, PxQuat(0.5f, 0.5f, 0.5f, 0.5f)};
    const PxReal times[] = {0.0f, 0.30208334f, 0.5f, 1.0f};
    for(const PxQuat& pose : poses)
        for(PxReal t : times)
            if(!sameRotation(interpolate(t, pose, pose), pose) ||
               !sameRotation(interpolate(t, pose, -pose), pose))
            {
                std::fprintf(stderr, "Equivalent rotations produced an invalid pose at t=%g\n", double(t));
                return 1;
            }

    // Also exercise the nondegenerate path and shortest-arc selection.
    const PxQuat end(0.0f, 0.0f, 0.6f, 0.8f);
    const PxQuat middle = PxQuat(0.0f, 0.0f, 1.0f, 3.0f).getNormalized();
    if(!sameRotation(interpolate(0.5f, identity, end), middle) ||
       !sameRotation(interpolate(0.5f, identity, -end), middle))
        return 1;
    std::puts("CCD quaternion interpolation passed");
    return 0;
}
