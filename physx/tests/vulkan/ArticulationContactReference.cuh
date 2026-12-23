// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ArticulationContactCases.h"

namespace cudaArticulation {
using regression::articulation::ContactCases;
using physx::vk::TgsVector;
struct ContactBlock
{
    PxgBlockContactData input;
    PxgBlockContactPoint points[ContactCases::maximum];
    PxgBlockFrictionPatch patch;
    PxgBlockFrictionAnchorPatch anchors;
    PxgSolverExtBody2 a[32],b[32];
    PxgArticulationBlockResponse response[ContactCases::maximum+4];
    PxgBlockSolverContactHeader pHeader;
    PxgBlockSolverFrictionHeader pFriction;
    PxgBlockSolverContactPoint pPoints[ContactCases::maximum];
    PxgBlockSolverContactFriction pRows[4];
    PxgTGSBlockSolverContactHeader tHeader;
    PxgTGSBlockSolverFrictionHeader tFriction;
    PxgTGSBlockSolverContactPoint tPoints[ContactCases::maximum];
    PxgTGSBlockSolverContactFriction tRows[4];
    float2 torsion[32];
    ContactBlock():input(),points(),patch(),anchors(),a(),b(),response(),pHeader(),pFriction(),
                   pPoints(),pRows(),tHeader(),tFriction(),tPoints(),tRows(),torsion() {}
};
__global__ void prepContacts(ContactBlock* blocks,unsigned count,float dt,float step,bool tgs)
{
    const unsigned lane=threadIdx.x;
    if(blockIdx.x*32+lane>=count) return;
    ContactBlock& d=blocks[blockIdx.x];
    const auto& data=d.input.contactData[lane];
    const auto& a=d.a[lane];
    const auto& b=d.b[lane];
    const float slop=PxMax(a.offsetSlop,b.offsetSlop);
    if(tgs)
    {
        PxgTGSContactBlockParams params={&d.tHeader,&d.tFriction,d.tPoints,d.tRows};
        setupFinalizeExtSolverConstraintsBlock(d.input,d.points,data.mNumContacts,d.patch,d.anchors,a,b,
            1.f/step,step,1.f/dt,ContactCases::bounce,ContactCases::bias,lane,0,params,
            d.response,data,PX_MAX_F32,slop,d.torsion[lane],dt);
    }
    else
    {
        PxgContactBlockParams params={&d.pHeader,&d.pFriction,d.pPoints,d.pRows};
        setupFinalizeExtSolverConstraintsBlock(d.input,d.points,data.mNumContacts,d.patch,d.anchors,a,b,
            1.f/step,step,1.f/dt,ContactCases::bounce,ContactCases::bias,lane,0,params,
            d.response,data,PX_MAX_F32,slop,d.torsion[lane],dt);
    }
}

bool writeContacts(FILE* file,const regression::articulation::Batch& batch,const PxSpatialMatrix* matrices,
                   const Cm::UnAlignedSpatialVector* flat,const float* cfm,bool oblique)
{
    const ContactCases cases(batch,oblique);
    const PxU32 count=PxU32(cases.patches.size()),groups=(count+31)/32;
    Array<ContactBlock> storage(groups);
    auto populate=[&](PxgSolverExtBody2& dst,PxU32 id)
    {
        if(id>=cases.bodies.size())
        {
            const PxU32 i=id-PxU32(cases.bodies.size());
            const auto& src=batch.links[i];
            const auto q=src.rotation;
            dst.islandNodeIndex=PxNodeIndex(src.tree,i-batch.trees[src.tree].first);
            dst.body2World=PxTransform(xyz(src.position),PxQuat(q.x,q.y,q.z,q.w));
            dst.mSpatialResponse=matrices[i];
            dst.velocity=flat[i];
            dst.cfm=cfm[i];
            dst.penBiasClamp=cases.properties[i].clamp;
            dst.offsetSlop=cases.properties[i].slop;
            dst.maxImpulse=PX_MAX_F32;
            dst.isKinematic=0;
        }
        else
        {
            const auto& src=cases.bodies[id];
            const auto q=src.rotation;
            auto v=[](TgsVector x){return PxVec3(x.x,x.y,x.z);};
            dst.islandNodeIndex=id?PxNodeIndex(id):PxNodeIndex();
            dst.body2World=PxTransform(v(src.position),PxQuat(q.x,q.y,q.z,q.w));
            dst.velocity=Cm::UnAlignedSpatialVector(v(src.angularClamp),v(src.linearMass));
            dst.cfm=0;
            dst.penBiasClamp=id?src.angularClamp.w:-PX_MAX_F32;
            dst.offsetSlop=src.slop;
            dst.maxImpulse=src.maxImpulse;
            dst.isKinematic=PxU16(src.kinematic);
            if(id && !src.kinematic)
                dst.mSpatialResponse.initialize(PxMat33(v(src.inertia0),v(src.inertia1),v(src.inertia2)),src.linearMass.w);
            else std::memset(dst.mSpatialResponse.column,0,sizeof(dst.mSpatialResponse.column));
        }
    };
    auto f4=[](TgsVector v){return make_float4(v.x,v.y,v.z,v.w);};
    for(PxU32 i=0;i<count;++i)
    {
        auto& d=storage[i/32];
        const auto& m=cases.patches[i];
        const auto& f=cases.anchors[i];
        const unsigned k=i%32;
        populate(d.a[k],m.bodyA);
        populate(d.b[k],m.bodyB);
        d.torsion[k]=make_float2(m.torsionRadius,m.minRadius);
        d.input.mInvMassScale[k].lin0X_ang0Y_lin1Z_ang1W=f4(m.scales);
        d.input.normal_restitutionW[k]=f4(m.normalRestitution);
        d.input.damping[k]=m.material.w;
        d.input.contactData[k]={m.material.x,m.material.y,m.material.z,PxU8(m.count),PxU8(m.flags),0,0};
        d.patch.anchorCount[k]=f.count;
        for(PxU32 j=0;j<f.count;++j)
        {
            d.patch.contactID[j][k]=j?f.id1:f.id0;
            d.anchors.body0Anchors[j][k]=f4(f.localA[j]);
            d.anchors.body1Anchors[j][k]=f4(f.localB[j]);
        }
        for(PxU32 j=0;j<m.count;++j)
        {
            const auto& pt=cases.points[m.firstPoint+j];
            d.points[j].point_separationW[k]=f4(pt.positionSeparation);
            d.points[j].targetVel_maxImpulseW[k]=f4(pt.targetImpulse);
        }
    }
    prepContacts<<<groups,32>>>(storage.p,count,batch.gravityDt.w,batch.stepDt,batch.tgs);
    checkCuda(cudaGetLastError());
    checkCuda(cudaDeviceSynchronize());
    std::vector<ContactPatch> patches(count);
    std::vector<ContactRow> rows(cases.points.size()+4*count);
    auto packed=[](float4 x){return TgsVector{x.x,x.y,x.z,x.w};};
    for(PxU32 i=0;i<count;++i)
    {
        const auto& m=cases.patches[i];
        const auto& d=storage[i/32];
        const unsigned k=i%32;
        const bool t=batch.tgs;
        auto& patch=patches[i];
        auto& h=patch.data;
        h.bodyA=m.bodyA; h.bodyB=m.bodyB; h.slab=m.slab; h.flags=m.flags;
        h.outA=m.outA; h.outB=m.outB; h.firstRow=m.firstRow;
        h.normalCount=t?d.tHeader.numNormalConstr[k]:d.pHeader.numNormalConstr[k];
        h.frictionCount=t?d.tFriction.numFrictionConstr[k]:d.pFriction.numFrictionConstr[k];
        if(h.normalCount!=m.count) return false;
        if(!m.count) continue;
        h.mass=packed(t?d.tHeader.invMass0_1_angDom0_1[k]:d.pHeader.invMass0_1_angDom0_1[k]);
        h.normal=packed(t?d.tHeader.normal_staticFriction[k]:d.pHeader.normal_staticFriction[k]);
        h.tangent0=packed(t?d.tFriction.frictionNormals[0][k]:d.pFriction.frictionNormals[0][k]);
        h.tangent1=packed(t?d.tFriction.frictionNormals[1][k]:d.pFriction.frictionNormals[1][k]);
        h.tangent0.w=t?d.tFriction.dynamicFriction[k]:d.pFriction.dynamicFriction[k];
        h.tangent1.w=t && (h.frictionCount&1)?d.tFriction.torsionalFrictionScale[k]:0.f;
        h.bias={t?d.tHeader.maxPenBias[k]:PxMax(d.a[k].penBiasClamp,d.b[k].penBiasClamp),
            t?d.tHeader.restitutionXdt[k]:d.pHeader.restitution[k],
            t?d.tHeader.biasCoefficient[k]:ContactCases::bias,t?d.tFriction.biasCoefficient[k]:0.f};
        patch.cfm=t?d.tHeader.cfm[k]:d.pHeader.cfm[k];
        patch.minNormalForce=t?d.tHeader.minNormalForce[k]:d.pHeader.minNormalForce[k];
        for(PxU32 j=0;j<h.normalCount+h.frictionCount;++j)
        {
            auto& row=rows[h.firstRow+j];
            auto& v=row.data;
            const auto& r=d.response[j];
            row.delta.velocity0={{r.deltaRAAng_x[k],r.deltaRAAng_y[k],r.deltaRAAng_z[k],0},
                                 {r.deltaRALin_x[k],r.deltaRALin_y[k],r.deltaRALin_z[k],0}};
            row.delta.velocity1={{r.deltaRBAng_x[k],r.deltaRBAng_y[k],r.deltaRBAng_z[k],0},
                                 {r.deltaRBLin_x[k],r.deltaRBLin_y[k],r.deltaRBLin_z[k],0}};
            if(j<h.normalCount)
            {
                const auto& a=d.pPoints[j];
                const auto& b=d.tPoints[j];
                v.ra=packed(t?b.raXn_extraCoeff[k]:a.raXn_targetVelocity[k]);
                v.rb=packed(t?b.rbXn_targetVelW[k]:a.rbXn_maxImpulse[k]);
                v.responseA=t?b.resp0[k]:a.resp0[k]; v.responseB=t?b.resp1[k]:a.resp1[k];
                v.separation=t?b.separation[k]:a.coeff0[k];
                v.maxImpulse=t?b.maxImpulse[k]:a.coeff1[k];
                v.bias=t?b.biasCoefficient[k]:0.f;
            }
            else
            {
                const auto& a=d.pRows[j-h.normalCount];
                const auto& b=d.tRows[j-h.normalCount];
                v.ra=packed(t?b.raXn_error[k]:a.raXn_bias[k]);
                v.rb=packed(t?b.rbXn_targetVelW[k]:a.rbXn_targetVelW[k]);
                v.responseA=t?b.resp0[k]:a.resp0[k]; v.responseB=t?b.resp1[k]:a.resp1[k];
            }
        }
    }
    return writeArray(file,patches) && writeArray(file,rows);
}
} // namespace cudaArticulation
