// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <stdint.h>
#include "TgsPrepData.h"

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
// Joint input buffer holds Frame[links], then Control[dofs]. Axes are
// packed in the same order as the motion columns, skipping locked axes.
struct Frame { Vec parentP,parentQ,childP,childQ; Spatial deltaMotion; };
struct Control
{
    uint32_t axis,motion,driveType,limitsAreForces;
    Vec state; // position, target position, target speed, legacy joint friction
    Vec gains; // stiffness, damping, max force, max effort
    Vec limits; // low, high, speed-effort gradient, velocity-dependent resistance
    Vec friction; // static effort, dynamic effort, viscous coefficient, maximum actuator velocity
};
// Optional tail of the joint input: one range per tree followed by all
// mimic constraints in solver order. Axis numbers are PxArticulationAxis.
struct MimicRange { uint32_t first,count,pad0,pad1; };
struct Mimic
{
    uint32_t linkA,axisA,linkB,axisB;
    Vec parameters; // gear ratio, offset, natural frequency, damping ratio
};
static_assert(sizeof(MimicRange)==16 && sizeof(Mimic)==32,"Mimic joint ABI");

// Tendons follow any mimic data, spatial before fixed in each tree.
// Link indices are global, node indices and child bits are tendon-local.
struct TendonRange { uint32_t first,count,begin,attachments; };
enum TendonKind : uint32_t { SpatialTendon=0, FixedTendon=1 };
struct Tendon
{
    uint32_t begin,count,kind,pad;
    Vec spring; // stiffness, damping, limit stiffness, offset
};
struct Attachment
{
    uint32_t link,parent,childrenLow,childrenHigh;
    // Spatial: relative offset (xyz), coefficient (w), leaf lengths.
    // Fixed: reciprocal coefficient (x), axis (y), coefficient (w),
    // and the tendon lengths in the root node.
    Vec relativeCoefficient,restLowHigh;
};
static_assert(sizeof(TendonRange)==16 && sizeof(Tendon)==32 && sizeof(Attachment)==48,"Tendon ABI");
struct JointRow
{
    Spatial row0,row1,deltaA,deltaB;
    Vec response; // unit response, reciprocal with CFM, legacy friction bound, drive impulse limit
    Vec limitError; // low, high, target position bias, reserved
    Vec drive; // target speed + bias, bias coefficient, velocity and impulse multipliers
    Vec impulses; // drive, friction, low, high
};
// Root impulse holds the accumulated deferred root Z. A non-root
// stores the solver impulse excluding its own joint constraints.
struct SolverLink { Spatial impulse,internal; Vec deferred; };
// One contiguous span of solver slabs per tree, in reduction order.
// references is the mass-splitting divisor. Zero selects the final
// sweep convention of counting nonempty slabs. Endpoints are tree-local.
// A slot with two endpoints (self contact or joint) counts only once.
struct ImpulseRange { uint32_t first,count,references,reserved; };
// next0/next1 specify readers of the next partition. Only used by
// recordPartitionVelocities. Consumption leaves these fields intact.
struct ImpulseSlab
{
    uint32_t link0,link1,next0,next1; // UINT32_MAX means unused
    Spatial z0,z1; // negative applied impulse, linear then angular, world space
};
static_assert(sizeof(ImpulseRange)==16 && sizeof(ImpulseSlab)==80,"External solver impulse ABI");
struct StepState
{
    Vec position,rotation,deltaRotation;
    Spatial deltaMotion,positionMotion;
};
static_assert(sizeof(StepState)==112,"Articulation pose ABI");
// Each bank holds TreeSleep[trees], then PublishedLink[links]. The
// previous bank stays valid until the new scratch status has been checked.
struct TreeSleep
{
    float threshold,wake;
    uint32_t flags,reserved;
};
struct PublishedLink
{
    Vec position,rotation,angularClamp,linearInvMass;
    Spatial acceleration,incoming; // world acceleration, child joint frame wrench
    Vec sleepLinearWake,sleepAngular;
};
static_assert(sizeof(TreeSleep)==16 && sizeof(PublishedLink)==160,"Articulation publication ABI");
struct SolverFeedback { Spatial deltaVelocity,constraintForces; };
static_assert(sizeof(SolverFeedback)==64,"Solver velocity ABI");
enum SolveOrder : uint32_t { Combined, BeforeContacts, AfterContacts };
struct Iteration
{
    float elapsed,bias;
    SolveOrder order;
    bool velocity;
};
static_assert(sizeof(SolverLink)==80,"Joint iteration ABI");
static_assert(sizeof(Frame)==96 && sizeof(Control)==80 && sizeof(JointRow)==192,"Joint setup ABI");
// Impulse top/bottom are linear/angular. Response top/bottom are angular/linear.
struct SelfImpulse { uint32_t a,b,pathBegin,pathCount; Spatial impulse0,impulse1; };
struct SelfDelta { Spatial velocity0,velocity1; };
// Extended contact input: TgsPrepBody[bodies], LinkContact[links],
// TgsManifold[patches], TgsPoint[points], TgsFrictionCache[patches].
// Body indices below bodies refer to rigid bodies (zero is static).
// The remaining indices address links in the current packed frame.
struct LinkContact { float clamp,slop; uint32_t reserved[2]; };
// The scratch tail holds ContactPatch[patches], ContactRow[points+4*patches].
// firstRow = firstPoint + 4*patch. Delta velocities include the sign on B.
// With activity enabled, data.reserved0 is the active flag and
// data.reserved1 holds the two kinematic endpoint bits.
struct ContactPatch
{
    TgsContactPatch data;
    float cfm,minNormalForce;
    uint32_t reserved[2];
};
struct ContactRow { TgsContactRow data; SelfDelta delta; };
// Solver work buffer: ContactRigid[bodies], ContactTask[patches],
// ContactResult[patches], then one reserved uint4 per external slot.
// GPU mass splitting appends one uint4 per body and tree (count in x).
// The separate active bitset is word-major with stride bodies+trees.
// Rigid motion is solver-space (delta velocity for PGS, full for TGS).
// Link motion always comes from the published velocity planes.
struct ContactRigid { Spatial velocity,displacement; };
struct ContactTask
{
    uint32_t references0,references1; // positive mass-splitting factors
    uint32_t slot0,slot1; // global slab indices, UINT32_MAX for non-link endpoints
};
struct ContactResult { Spatial velocity0,velocity1,impulse0,impulse1; };
static_assert(sizeof(ContactRigid)==64 && sizeof(ContactTask)==16 && sizeof(ContactResult)==128,"Contact solver ABI");
static_assert(sizeof(LinkContact)==16 && sizeof(ContactPatch)==144 && sizeof(ContactRow)==128,"Extended contact ABI");
static_assert(sizeof(SelfImpulse)==80 && sizeof(SelfDelta)==64,"Link pair ABI");
static_assert(sizeof(Response)==160,"Impulse response ABI");
static_assert(sizeof(Acceleration)==128,"Acceleration ABI");
enum InertiaStatus : uint32_t { BadTree=1, BadLink=2, BadDof=4, BadNumber=8, BadMass=16, BadJoint=32, BadPair=64, PathOverflow=128, BadControl=256, BadSequence=512, BadSleep=1024, BadMimic=2048, BadTendon=4096, BadImpulse=8192, BadContact=16384, BadReport=65536 };
static_assert(sizeof(WorldColumn)==32 && sizeof(Blocks)==144 && sizeof(Subtree)==208 && sizeof(Projection)==96,"Propagation ABI");
static_assert(sizeof(Link)==176 && sizeof(Dof)==48 && sizeof(Tree)==16 && sizeof(Motion)==48 && sizeof(Inertia)==240,"Articulation ABI");

} } }
