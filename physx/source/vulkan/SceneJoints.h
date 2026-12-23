// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "RigidPartition.h"
#include "TgsJointData.h"
#include "PxsSimpleIslandManager.h"
#include "PxsRigidBody.h"
#include "lowleveldynamics/src/DyConstraintPrep.h"
#include "../physxextensions/src/ExtD6Joint.h"

namespace physx { namespace vk {
// As in PxgCpuJointPrePrepTask, user and extension callbacks produce raw
// rows only. GPU-compatible shaders must use their own device producer.
class SceneJoints
{
    PxArray<PxU32> indices;
public:
    template<typename Allocate>
    bool prepare(IG::SimpleIslandManager& graph,const RigidPartition& partition,PxU32 start,PxU32 bodies,
                 TgsManifold* manifolds,Allocate allocate,PxU32 poolSize,PxU32& rowCount,PxU32& units,PxU32& d6,
                 const PxArray<PxU64>& owners,const RigidPartition::LinkPlan* plan=nullptr,
                 const RigidPartition::LinkRange* ranges=nullptr)
    {
        static_assert(TgsJointHeader::MaxRows==Dy::MAX_CONSTRAINT_ROWS,"1D row capacity");
        using Data=Ext::D6JointData;
        static_assert(sizeof(Data)==sizeof(TgsD6Input::data) && offsetof(Data,c2b)==16 &&
                      offsetof(Data,distanceLimit)==104 && offsetof(Data,linearLimitX)==124 &&
                      offsetof(Data,twistLimit)==196 && offsetof(Data,swingLimit)==220 &&
                      offsetof(Data,pyramidSwingLimit)==244 && offsetof(Data,drive)==276 &&
                      offsetof(Data,drivePosition)==372 && offsetof(Data,driveLinearVelocity)==400 &&
                      offsetof(Data,driveAngularVelocity)==412 && offsetof(Data,locked)==424 &&
                      offsetof(Data,mUseDistanceLimit)==440 && offsetof(Data,mUsePyramidLimits)==443 &&
                      sizeof(PxD6JointDrive)==16 && PxD6Drive::eSLERP==6 && PxConstraintFlag::eGPU_COMPATIBLE==1024 &&
                      PxConstraintSolveHint::eSLERP_SPRING==258 && PxConstraintSolveHint::eINEQUALITY==2049 &&
                      PxConstraintFlag::eENABLE_EXTENDED_LIMITS==512 && PxConstraintFlag::eDISABLE_CONSTRAINT==4096,
                      "D6 constant block ABI");
        const PxU32 count=plan?plan->jointLanes.size():partition.jointCount();
        const auto lane=[&](PxU32 i) { return plan?plan->jointLanes[i]:i; };
        const auto getEdge=[&](PxU32 i) {
            return plan?partition.linkEdge(plan->ids[lane(i)]):&partition.jointEdge(i);
        };
        d6=0;
        if(!indices.resize(count)) return false;
        // Validate the entire batch before invoking application code.
        for(PxU32 i=0;i<count;++i)
        {
            const auto* edge=getEdge(i);
            if(!edge) return false;
            const Dy::Constraint* c=graph.getConstraint(edge->getEdgeIndex());
            if(!c || c->index>=poolSize || !c->solverPrep ||
               !partition.routeJoint(*edge,partition.solverIndices(),partition.nodeCount(),start,bodies,i,0,manifolds[lane(i)],
                                     ranges,plan?plan->width:0))
                return false;
            if(c->flags&PxConstraintFlag::eGPU_COMPATIBLE)
            {
                if(!c->constantBlock || c->constantBlockSize!=sizeof(Data) ||
                   c->index>=owners.size() || !owners[c->index]) return false;
                ++d6;
            }
            indices[i]=c->index;
        }
        // Grow only the packed row tail. Preserve all prior callbacks without replay.
        const PxU64 headers=PxU64(count)*sizeof(TgsJointInput);
        auto* jobs=static_cast<TgsJointInput*>(allocate(headers,0));
        if(!jobs) return false;
        rowCount=units=0;
        for(PxU32 i=0;i<count;++i)
        {
            const auto& c=*graph.getConstraint(getEdge(i)->getEdgeIndex());
            if(c.flags&PxConstraintFlag::eGPU_COMPATIBLE) continue;
            const PxTransform pose0=c.body0 ? c.body0->getPose() : PxTransform(PxIdentity);
            const PxTransform pose1=c.body1 ? c.body1->getPose() : PxTransform(PxIdentity);
            PX_ALIGN(16,Px1DConstraint temp[Dy::MAX_CONSTRAINT_ROWS]);
            PxMemZero(temp,sizeof(temp));
            for(Px1DConstraint& row:temp)
            {
                row.minImpulse=-PX_MAX_F32;
                row.maxImpulse=PX_MAX_F32;
            }
            PxConstraintInvMassScale scales(1,1,1,1);
            PxVec3p offset(0.f),ra(0.f),rb(0.f);
            const PxU32 n=(c.flags&PxConstraintFlag::eDISABLE_CONSTRAINT) ? 0 :
                c.solverPrep(temp,offset,Dy::MAX_CONSTRAINT_ROWS,scales,c.constantBlock,pose0,pose1,
                             (c.flags&PxConstraintFlag::eENABLE_EXTENDED_LIMITS)!=0,ra,rb);
            if(n>Dy::MAX_CONSTRAINT_ROWS) return false;
            if(n)
            {
                const PxU64 used=headers+PxU64(rowCount)*sizeof(Px1DConstraint);
                jobs=static_cast<TgsJointInput*>(allocate(used+PxU64(n)*sizeof(Px1DConstraint),used));
                if(!jobs) return false;
                auto* rows=reinterpret_cast<Px1DConstraint*>(jobs+count);
                ra-=pose0.p;
                rb-=pose1.p;
                PxMemCopy(rows+rowCount,temp,n*sizeof(Px1DConstraint));
            }
            jobs[i]={{ra.x,ra.y,ra.z,c.linBreakForce},{rb.x,rb.y,rb.z,c.angBreakForce},
                     {scales.linear0,scales.angular0,scales.linear1,scales.angular1},rowCount,n,c.flags,0};
            manifolds[lane(i)].count=n;
            rowCount+=n;
            units+=TgsJointHeader::storage(n);
        }
        if(d6)
        {
            const PxU64 used=headers+PxU64(rowCount)*sizeof(Px1DConstraint);
            const PxU64 tail=used+PxU64(d6)*Dy::MAX_CONSTRAINT_ROWS*sizeof(Px1DConstraint);
            jobs=static_cast<TgsJointInput*>(allocate(tail+PxU64(d6)*sizeof(TgsD6Input),used));
            if(!jobs) return false;
            auto* packets=reinterpret_cast<TgsD6Input*>(reinterpret_cast<PxU8*>(jobs)+tail);
            for(PxU32 i=0;i<count;++i)
            {
                const auto& c=*graph.getConstraint(getEdge(i)->getEdgeIndex());
                if(!(c.flags&PxConstraintFlag::eGPU_COMPATIBLE)) continue;
                jobs[i]={{0,0,0,c.linBreakForce},{0,0,0,c.angBreakForce},{},rowCount,0,c.flags,0};
                packets->job=i;
                packets->constraintId=c.index;
                packets->ownerLo=PxU32(owners[c.index]);
                packets->ownerHi=PxU32(owners[c.index]>>32);
                PxMemCopy(packets->data,c.constantBlock,sizeof(Data));
                ++packets;
                rowCount+=Dy::MAX_CONSTRAINT_ROWS;
                units+=TgsJointHeader::storage(Dy::MAX_CONSTRAINT_ROWS);
            }
        }
        if(plan)
        {
            // Keep the inverse map on device for interleaved D6 jobs.
            // Solver rows follow solve order. Raw D6 rows follow the
            // callback pool, so their input offsets need not be monotone.
            PxU32 offset=0;
            for(PxU32 i=0;i<count;++i)
            {
                jobs[i].reserved=lane(i);
                manifolds[lane(i)].firstRow=offset;
                const PxU32 capacity=jobs[i].flags&PxConstraintFlag::eGPU_COMPATIBLE?
                    PxU32(Dy::MAX_CONSTRAINT_ROWS):jobs[i].count;
                if(capacity>rowCount-offset) return false;
                offset+=capacity;
            }
            if(offset!=rowCount) return false;
        }
        return true;
    }

    static bool valid(const PxU32* records,PxU32 job,PxU32 lane)
    {
        Dy::ConstraintWriteback report;
        PxMemCopy(&report,records+8*job,sizeof(report));
        return report.pad==lane+1 && report.broken<=1 && report.linearImpulse.isFinite() && report.angularImpulse.isFinite();
    }

    void publish(const PxU32* records,Dy::ConstraintWriteback* pool,const PxArray<PxU32>* lanes=nullptr) const
    {
        static_assert(sizeof(Dy::ConstraintWriteback)==32 && offsetof(Dy::ConstraintWriteback,broken)==12 &&
                      offsetof(Dy::ConstraintWriteback,angularImpulse)==16,"joint report layout");
        for(PxU32 i=0;i<indices.size();++i)
        {
            auto& dst=pool[indices[i]];
            const PxU32* src=lanes ? records+(*lanes)[i]*(sizeof(TgsFrictionCache)/4) : records+8*i;
            PxMemCopy(&dst,src,sizeof(dst));
            dst.pad=0;
        }
    }
};
} }
