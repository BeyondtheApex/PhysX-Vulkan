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
    uint32_t flags,jointType,fixedBase; // PxArticulationJointType, root only for fixedBase
    float cfmScale; // includes inverse length scale, as in the cached articulation
    Vec position,rotation,inverseInertiaMass,angular,linear,rw;
    Vec dampingLimits; // linear, angular, max linear speed squared, max angular speed squared
    Vec externalLinear,externalAngular;
};
// Motion column (local input or world), joint speed in angularSpeed.w.
// Local input carries the joint speed limit in linear.w.
struct Dof { Vec angularSpeed,linear,armatureEffort; }; // x armature, y applied force, z cached external effort
struct WorldColumn { Vec angularSpeed,linear; };
struct Motion { Vec angular,linear,rw; };
struct Spatial { Vec top,bottom; };
struct Inertia
{
    // Initial spatial matrix [0, m*Id; I, 0] in PhysX motion/force ordering.
    // Store its independent coefficients once, before subtree propagation.
    Vec column0Mass,column1,column2;
    Spatial coriolis,externalZ,internalZ,bias,isolatedZ,nextAcceleration;
};
// PhysX stores only three blocks. The lower right block is topLeft transposed.
struct Blocks { Vec topLeft[3],topRight[3],bottomLeft[3]; };
struct Subtree { Blocks inertia; Spatial externalZ,internalZ; };
struct Projection
{
    Spatial is,isInvD;
    Vec inverseRow; // row of inverse (S^T I S + armature)
    Vec forces; // qstZ, qstZIcInternal, external effort
};
// The SDK combines accelerations in the root's first field only.
struct Acceleration { Spatial motion,internal,velocity,transmitted; };
// Column-major PxSpatialMatrix layout (six columns, six floats each).
struct Response { float column[6][6]; Vec cfm; };
// Impulse top/bottom are linear/angular. Response top/bottom are angular/linear.
struct SelfImpulse { uint32_t a,b,pathBegin,pathCount; Spatial impulse0,impulse1; };
struct SelfDelta { Spatial velocity0,velocity1; };
static_assert(sizeof(SelfImpulse)==80 && sizeof(SelfDelta)==64,"Link pair ABI");
static_assert(sizeof(Response)==160,"Impulse response ABI");
static_assert(sizeof(Acceleration)==128,"Acceleration ABI");
enum InertiaStatus : uint32_t { BadTree=1, BadLink=2, BadDof=4, BadNumber=8, BadMass=16, BadJoint=32, BadPair=64, PathOverflow=128 };
static_assert(sizeof(WorldColumn)==32 && sizeof(Blocks)==144 && sizeof(Subtree)==208 && sizeof(Projection)==96,"Propagation ABI");
static_assert(sizeof(Link)==176 && sizeof(Dof)==48 && sizeof(Tree)==16 && sizeof(Motion)==48 && sizeof(Inertia)==240,"Articulation ABI");

} } }
