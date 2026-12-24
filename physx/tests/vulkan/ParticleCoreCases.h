// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace particleCoreFixture {
using namespace physx;
constexpr PxU32 base=0x100u;
// Curved interior normals and signed distances are reference
// Gu::RefGjkEpa outputs, including the zero-depth center tie.
// Each core center is (3*i,0,0), rotations are identity.
struct Query { PxU32 kind; PxVec3 size,x; PxVec4 hit; };
const Query cases[]={
    {base,{0,0,0},{0,0,.0625f},{0,0,1,.0625f}},
    {base+1,{.5f,0,0},{.25f,.0625f,0},{0,1,0,.0625f}},
    {base+2,{.5f,.25f,.125f},{0,0,-.0625f},{0,0,-1,-.0625f}},
    {base+3,{.5f,.25f,.125f},{0,0,.0625f},
        {.0101505471f,-.0233001523f,.999676943f,-.062479809f}},
    {base+4,{.5f,.25f,0},{0,.1875f,0},
        {0,.999698877f,.024542343f,-.06248118f}},
    {base+5,{.5f,.5f,0},{0,.1875f,0},
        {.447186649f,.894373298f,-.010976064f,-.055898331f}},
    {base+3,{0,.25f,.125f},{.0625f,0,0},{1,0,0,.0625f}},
    {base+4,{0,.25f,0},{-.0625f,.125f,0},{-1,0,0,.0625f}},
    {base+5,{.5f,0,0},{0,0,.0625f},{0,0,1,.0625f}},
    {base+2,{.5f,0,0},{0,.0625f,0},{0,1,0,.0625f}},
    {base+3,{.5f,.25f,.125f},{0,0,0},{0,0,-1,0}},
    {base+4,{.5f,.25f,0},{-.46875f,.03125f,0},{-1,0,0,-.03125f}},
    {base+5,{.5f,.5f,0},{-.46875f,.125f,0},{-1,0,0,-.03125f}},
    {0,{.25f,0,0},{0,.3125f,0},{0,1,0,.0625f}}
};
constexpr PxU32 n=sizeof(cases)/sizeof(cases[0]);
}
