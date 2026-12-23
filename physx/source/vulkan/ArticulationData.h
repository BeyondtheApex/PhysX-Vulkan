// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <stdint.h>

namespace physx { namespace vk { namespace articulation {

struct Vec { float x,y,z,w; };
// Nonempty trees partition both arrays in order. A tree may have no DOFs.
struct Tree { uint32_t first,count,dof,dofs; };
enum LinkFlags : uint32_t { DisableGravity=1, HasAcceleration=2, RetainAcceleration=4 };
struct Link
{
    uint32_t tree,parent,dof,dofs; // global indices, root is its own parent
    uint32_t flags,reserved[3];
    Vec position,rotation,inverseInertiaMass,angular,linear,rw;
    Vec dampingLimits; // linear, angular, max linear speed squared, max angular speed squared
    Vec externalLinear,externalAngular;
};
// Motion column (local input or world), joint speed in angularSpeed.w.
// Local input carries the joint speed limit in linear.w.
struct Dof { Vec angularSpeed,linear; };
struct Motion { Vec angular,linear,rw; };
struct Spatial { Vec top,bottom; };
struct Inertia
{
    // Initial spatial matrix [0, m*Id; I, 0] in PhysX motion/force ordering.
    // Store its independent coefficients once, before subtree propagation.
    Vec column0Mass,column1,column2;
    Spatial coriolis,externalZ,internalZ,bias,isolatedZ,nextAcceleration;
};
enum InertiaStatus : uint32_t { BadTree=1, BadLink=2, BadDof=4, BadNumber=8, BadMass=16 };
static_assert(sizeof(Link)==176 && sizeof(Dof)==32 && sizeof(Tree)==16 && sizeof(Motion)==48 && sizeof(Inertia)==240,"Articulation ABI");

} } }
