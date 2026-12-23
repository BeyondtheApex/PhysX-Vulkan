// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ArticulationContactCases.h"
#include <memory>

extern "C" __global__ void computeAverageSolverBodyVelocityTGS(const PxgSolverCoreDesc*,const PxgSolverSharedDesc<IterativeSolveDataTGS>*);
extern "C" __global__ void computeAverageSolverBodyVelocity(const PxgSolverCoreDesc*,const PxgSolverSharedDesc<IterativeSolveData>*);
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
    uint2 references[32];
    uint3 objects[32];
    Cm::UnAlignedSpatialVector v0[32],v1[32],delta0[32],delta1[32];
    ContactBlock():input(),points(),patch(),anchors(),a(),b(),response(),pHeader(),pFriction(),
                   pPoints(),pRows(),tHeader(),tFriction(),tPoints(),tRows(),torsion(),references(),objects(),v0(),v1(),delta0(),delta1() {}
};
__global__ void prepContacts(ContactBlock* blocks,unsigned count,float dt,float step,bool tgs)
{
    const unsigned lane=threadIdx.x;
    if(blockIdx.x*blockDim.x+lane>=count) return;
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

using regression::articulation::ContactSample;
__global__ void markContacts(ContactBlock* blocks,unsigned count,float elapsed,unsigned pass,bool tgs,
                             PxgBlockConstraintBatch* batch,ContactSample* result,PxU32* bits,PxU32 stride,
                             Cm::UnAlignedSpatialVector current,bool coupled)
{
    const unsigned lane=threadIdx.x,i=blockIdx.x*32+lane;
    if(i>=count) return;
    ContactBlock& d=blocks[blockIdx.x];
    if(!d.input.contactData[lane].mNumContacts) return;
    if(coupled || pass>=6)
    {
        if(d.objects[lane].x==ContactCases::dynamicId) d.v0[lane]=current;
        if(d.objects[lane].y==ContactCases::dynamicId) d.v1[lane]=current;
    }
    if(pass==2)
    {
        if(tgs) concludeContactBlockTGS(*batch,lane,&d.tHeader,&d.tFriction,d.tPoints,d.tRows);
        else concludeContactBlock(*batch,lane,&d.pHeader,&d.pFriction,d.pPoints,d.pRows);
    }
    bool active=tgs?checkExtActiveContactBlockTGS(*batch,d.v0[lane],d.v1[lane],d.delta0[lane],d.delta1[lane],
                        lane,&d.tHeader,d.tPoints,d.response,elapsed,pass>=2?0.f:-PX_MAX_F32):
                    checkExtActiveContactBlock(*batch,d.v0[lane],d.v1[lane],&d.pHeader,d.pPoints,d.response,lane);
    result[i].active=active;
    if(active)
    {
        const uint3 ids=d.objects[lane];
        const PxU32 offset=(ids.z/32)*stride,bit=1u<<(ids.z%32);
        if(ids.x!=UINT32_MAX) atomicOr(bits+offset+ids.x,bit);
        if(ids.y!=UINT32_MAX) atomicOr(bits+offset+ids.y,bit);
    }
}
__global__ void solveContacts(ContactBlock* blocks,unsigned count,float elapsed,unsigned pass,bool tgs,PxgBlockConstraintBatch* batch,
                              ContactSample* result,const PxU32* bits,PxU32 stride,PxU32 slabs,
                              unsigned first,Cm::UnAlignedSpatialVector* split)
{
    const unsigned lane=threadIdx.x,i=(blockIdx.x+first/32)*32+lane;
    if(i<first || i>=count) return;
    ContactBlock& d=blocks[i/32];
    const auto n=d.input.contactData[lane].mNumContacts;
    if(!n) return;
    Cm::UnAlignedSpatialVector v0=d.v0[lane],v1=d.v1[lane];
    Cm::UnAlignedSpatialVector imp0,imp1;
    const auto m=tgs?d.tFriction.numFrictionConstr[lane]:d.pFriction.numFrictionConstr[lane];
    const uint3 ids=d.objects[lane];
    if(split)
    {
        if(ids.x==ContactCases::dynamicId) v0=split[ids.z];
        if(ids.y==ContactCases::dynamicId) v1=split[ids.z];
    }
    const uint2 active=make_uint2(ids.x==UINT32_MAX?1:countActiveSlabs(ids.x,slabs,stride,bits),
                                 ids.y==UINT32_MAX?1:countActiveSlabs(ids.y,slabs,stride,bits));
    result[i].ref0=active.x;
    result[i].ref1=active.y;
    const uint2 refs=split || pass>=4?active:pass==3?d.references[lane]:make_uint2(1+i%3,1+i%4);
    const float ref0=float(refs.x),ref1=float(refs.y);
    const auto& delta0=d.delta0[lane];
    const auto& delta1=d.delta1[lane];
    if(tgs)
        solveExtContactBlockTGS(*batch,v0,v1,delta0,delta1,lane,&d.tHeader,&d.tFriction,d.tPoints,d.tRows,d.response,
                                elapsed,pass>=2?0.f:-PX_MAX_F32,imp0,imp1,ref0,ref1);
    else
        solveExtContactsBlock(*batch,v0,v1,pass!=0,&d.pHeader,&d.pFriction,d.pPoints,d.pRows,d.response,
                              imp0,imp1,lane,ContactCases::bias,ref0,ref1);
    if(split)
    {
        if(ids.x==ContactCases::dynamicId) split[ids.z]=v0;
        if(ids.y==ContactCases::dynamicId) split[ids.z]=v1;
    }
    ContactSample& sample=result[i];
    ContactResult& out=sample.result;
    out.velocity0=pack(v0); out.velocity1=pack(v1); out.impulse0=pack(imp0); out.impulse1=pack(imp1);
    for(PxU32 j=0;j<n;++j) sample.forces[j]=tgs?d.tPoints[j].appliedForce[lane]:d.pPoints[j].appliedForce[lane];
    for(PxU32 j=0;j<m;++j) sample.forces[n+j]=tgs?d.tRows[j].appliedForce[lane]:d.pRows[j].appliedForce[lane];
    if(m) sample.broken=tgs?d.tFriction.broken[lane]:d.pFriction.broken[lane];
}
struct ContactBatch { PxgBlockConstraintBatch batch; ContactBatch():batch(){} };

#include "ArticulationContactPropagation.cuh"

// Solve the same ordinary row in each partition with the native SDK.
// Both contact families contribute to the mask before either reads it.
__global__ void ordinaryContact(ContactBlock* data,PxgBlockConstraintBatch* batch,PxU32* bits,
                                PxU32 stride,PxU32 width,Cm::UnAlignedSpatialVector* split,
                                bool marking,bool tgs,float elapsed,bool velocity)
{
    auto& d=data[blockIdx.x];
    const PxU32 id=ContactCases::dynamicId,s=d.objects[0].z;
    auto& a=split[s];
    auto& b=split[width+s];
    const auto& x=d.delta0[0];
    const auto& y=d.delta1[0];
    const float minPen=velocity?0.f:-PX_MAX_F32;
    if(marking)
    {
        if(velocity)
        {
            if(tgs) concludeContactBlockTGS(*batch,0,&d.tHeader,&d.tFriction,d.tPoints,d.tRows);
            else concludeContactBlock(*batch,0,&d.pHeader,&d.pFriction,d.pPoints,d.pRows);
        }
        const bool active=tgs?checkActiveContactBlockTGS(*batch,a.bottom,a.top,b.bottom,b.top,
            x.bottom,x.top,y.bottom,y.top,0,&d.tHeader,d.tPoints,elapsed,minPen):
            checkActiveContactBlock(*batch,a.bottom,a.top,b.bottom,b.top,0,&d.pHeader,d.pPoints);
        if(active)
        {
            const PxU32 index=id+(s/32)*stride,bit=1u<<(s%32);
            atomicOr(bits+index,bit);
            atomicOr(bits+index+1,bit);
        }
        return;
    }
    const float ra=float(countActiveSlabs(id,width,stride,bits)),rb=float(countActiveSlabs(id+1,width,stride,bits));
    if(tgs)
        solveContactBlockTGS(*batch,a.bottom,a.top,b.bottom,b.top,x.bottom,x.top,y.bottom,y.top,0,
                             &d.tHeader,&d.tFriction,d.tPoints,d.tRows,elapsed,minPen,ra,rb);
    else
        solveContactBlock(*batch,a.bottom,a.top,b.bottom,b.top,true,0,&d.pHeader,&d.pFriction,
                          d.pPoints,d.pRows,ContactCases::bias,ra,rb);
}

// Exercise the upstream internal traversal itself, including root,
// sibling and velocity-limit handling. One occupied warp lane per
// batch keeps the fixture independent of the Vulkan range generator.
__global__ void concludeInternalContacts(PxgBlockConstraintBatch* batches,IterativeSolveData p)
{
    concludeContactBlock(batches[blockIdx.x],0,p.blockContactHeaders,p.blockFrictionHeaders,
                         p.blockContactPoints,p.blockFrictions);
}

struct InternalContacts
{
    static constexpr PxU32 normal=ContactCases::maximum;
    static constexpr PxU32 span=normal+4;
    const PxU32 n;
    Array<PxgBlockConstraintBatch> batches;
    Array<PxgArticulationBlockResponse> response;
    Array<PxgBlockSolverContactHeader> ph;
    Array<PxgBlockSolverFrictionHeader> pf;
    Array<PxgBlockSolverContactPoint> pp;
    Array<PxgBlockSolverContactFriction> pr;
    Array<PxgTGSBlockSolverContactHeader> th;
    Array<PxgTGSBlockSolverFrictionHeader> tf;
    Array<PxgTGSBlockSolverContactPoint> tp;
    Array<PxgTGSBlockSolverContactFriction> tr;
    InternalContacts(PxU32 count):n(count),batches(n),response(n*span),ph(n),pf(n),pp(n*normal),pr(n*4),
                                 th(n),tf(n),tp(n*normal),tr(n*4) {}
    bool bind(const regression::articulation::Batch& b,const ContactCases& cases,ContactBlock* data,
              PxgArticulationBlockLinkData* links,IterativeSolveData& p,IterativeSolveDataTGS& t,bool self)
    {
        if(b.trees.size()>32 || cases.patches.size()!=n) return false;
        p.blockConstraintBatch=t.blockConstraintBatch=batches.p;
        p.artiResponse=t.artiResponse=response.p;
        p.blockContactHeaders=ph.p; p.blockFrictionHeaders=pf.p;
        p.blockContactPoints=pp.p; p.blockFrictions=pr.p;
        t.blockContactHeaders=th.p; t.blockFrictionHeaders=tf.p;
        t.blockContactPoints=tp.p; t.blockFrictions=tr.p;
        for(PxU32 i=0;i<n;++i)
        {
            const auto& m=cases.patches[i];
            const PxU32 link=PxMax(m.bodyA,m.bodyB)-PxU32(cases.bodies.size());
            const PxU32 a=b.links[link].tree;
            auto& l=links[link-b.trees[a].first];
            if(!self)
            {
                if(!l.mNbStaticContacts[a]) l.mStaticContactStartIndex[a]=i;
                ++l.mNbStaticContacts[a];
            }
            auto& d=data[i];
            auto& batch=batches[i];
            batch.mDescStride=1;
            batch.mask=1u<<a;
            batch.constraintType=PxgSolverConstraintDesc::eARTICULATION_CONTACT;
            batch.bodyANodeIndex[0]=d.a[0].islandNodeIndex;
            batch.bodyBNodeIndex[0]=d.b[0].islandNodeIndex;
            batch.mConstraintBatchIndex=i;
            batch.startConstraintIndex=i*normal;
            batch.startFrictionIndex=i*4;
            batch.mArticulationResponseIndex=i*span;
            ph[i]=d.pHeader; pf[i]=d.pFriction;
            th[i]=d.tHeader; tf[i]=d.tFriction;
            std::memcpy(pp.p+normal*i,d.pPoints,sizeof(d.pPoints));
            std::memcpy(pr.p+4*i,d.pRows,sizeof(d.pRows));
            std::memcpy(tp.p+normal*i,d.tPoints,sizeof(d.tPoints));
            std::memcpy(tr.p+4*i,d.tRows,sizeof(d.tRows));
            std::memcpy(response.p+span*i,d.response,sizeof(d.response));
        }
        return true;
    }
    bool write(FILE* file,bool tgs)
    {
        for(PxU32 i=0;i<n;++i)
        {
            const PxU32 normals=tgs?th[i].numNormalConstr[0]:ph[i].numNormalConstr[0];
            const PxU32 friction=tgs?tf[i].numFrictionConstr[0]:pf[i].numFrictionConstr[0];
            const PxU32 broken=friction?(tgs?tf[i].broken[0]:pf[i].broken[0]):0;
            const PxU32 counts[]={normals,friction,broken};
            if(std::fwrite(counts,sizeof(PxU32),3,file)!=3) return false;
            for(PxU32 j=0;j<normals+friction;++j)
            {
                const PxU32 x=i*normal+j,y=i*4+j-normals;
                float force=j<normals?(tgs?tp[x].appliedForce[0]:pp[x].appliedForce[0]):
                                      (tgs?tr[y].appliedForce[0]:pr[y].appliedForce[0]);
                if(std::fwrite(&force,sizeof(force),1,file)!=1) return false;
            }
        }
        return true;
    }
};

struct InternalContactInput
{
    InternalContacts& rows;
    PxgArticulationBlockLinkData* links;
    IterativeSolveData& pgs;
    IterativeSolveDataTGS& tgs;
    bool self;
};

bool writeContacts(FILE* file,const regression::articulation::Batch& batch,const PxSpatialMatrix* matrices,
                   const Cm::UnAlignedSpatialVector* flat,const float* cfm,bool oblique,
                   const PxgArticulationCoreDesc* source=nullptr,bool raw=false,bool mixed=false,InternalContactInput* internalContacts=nullptr)
{
    const bool coupled=source!=nullptr;
    ContactCases cases(batch,oblique,coupled,mixed);
    if(internalContacts) cases.makeInternal(batch,internalContacts->self);
    std::unique_ptr<ContactPropagation> propagation;
    if(coupled)
    {
        if(source->nbArticulations>32) return false;
        propagation.reset(new ContactPropagation(batch,cases,*source,flat));
        if(!propagation->checkPaths(!raw)) return false;
    }
    const PxU32 count=PxU32(cases.patches.size()),groups=internalContacts?count:(count+31)/32;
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
    auto motion=[&](PxU32 id,Cm::UnAlignedSpatialVector& v,Cm::UnAlignedSpatialVector& d)
    {
        auto unpack=[](Spatial s){return Cm::UnAlignedSpatialVector(xyz(s.top),xyz(s.bottom));};
        if(id>=cases.rigid.size())
        {
            PxU32 link=id-PxU32(cases.rigid.size());
            v=flat[link];
            d=unpack(batch.frames[link].deltaMotion);
        }
        else
        {
            v=unpack(cases.rigid[id].velocity);
            d=unpack(cases.rigid[id].displacement);
        }
    };
    auto f4=[](TgsVector v){return make_float4(v.x,v.y,v.z,v.w);};
    for(PxU32 i=0;i<count;++i)
    {
        auto& d=storage[internalContacts?i:i/32];
        const auto& m=cases.patches[i];
        const auto& f=cases.anchors[i];
        const unsigned k=internalContacts?0:i%32;
        populate(d.a[k],m.bodyA);
        populate(d.b[k],m.bodyB);
        motion(m.bodyA,d.v0[k],d.delta0[k]);
        motion(m.bodyB,d.v1[k],d.delta1[k]);
        auto object=[&](PxU32 id)->PxU32
        {
            if(id>=cases.bodies.size()) return PxU32(cases.bodies.size())+batch.links[id-cases.bodies.size()].tree;
            return id && !cases.bodies[id].kinematic?id:UINT32_MAX;
        };
        d.objects[k]=make_uint3(object(m.bodyA),object(m.bodyB),m.slab);
        d.references[k]=make_uint2(cases.tasks[i].references0,cases.tasks[i].references1);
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
    prepContacts<<<groups,internalContacts?1:32>>>(storage.p,count,batch.gravityDt.w,batch.stepDt,batch.tgs);
    checkCuda(cudaGetLastError());
    checkCuda(cudaDeviceSynchronize());
    std::vector<ContactPatch> patches(count);
    std::vector<ContactRow> rows(cases.points.size()+4*count);
    auto packed=[](float4 x){return TgsVector{x.x,x.y,x.z,x.w};};
    for(PxU32 i=0;i<count;++i)
    {
        const auto& m=cases.patches[i];
        const auto& d=storage[internalContacts?i:i/32];
        const unsigned k=internalContacts?0:i%32;
        const bool t=batch.tgs;
        auto& patch=patches[i];
        auto& h=patch.data;
        h.bodyA=m.bodyA; h.bodyB=m.bodyB; h.slab=m.slab; h.flags=m.flags;
        h.outA=m.outA; h.outB=m.outB; h.firstRow=m.firstRow;
        h.normalCount=t?d.tHeader.numNormalConstr[k]:d.pHeader.numNormalConstr[k];
        h.frictionCount=t?d.tFriction.numFrictionConstr[k]:d.pFriction.numFrictionConstr[k];
        if(h.normalCount!=m.count) return false;
        if(!m.count) continue;
        h.reserved1=internalContacts?0:d.a[k].isKinematic|(d.b[k].isKinematic<<1);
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
    if(!raw && (!writeArray(file,patches) || !writeArray(file,rows))) return false;
    if(internalContacts) return internalContacts->rows.bind(batch,cases,storage.p,internalContacts->links,internalContacts->pgs,internalContacts->tgs,internalContacts->self);
    Array<ContactSample> result(count);
    Array<ContactBatch> descriptors;
    const PxU32 stride=PxU32(cases.bodies.size()+batch.trees.size()),words=stride*((cases.groups+31)/32);
    const PxU32 id=ContactCases::dynamicId,nb=PxU32(cases.bodies.size());
    const PxU32 rounds=PxU32(cases.ordinary.size()),slots=PxU32(cases.firstLane.size());
    std::unique_ptr<Array<ContactBlock>> regular;
    if(mixed)
    {
        regular.reset(new Array<ContactBlock>(rounds));
        for(PxU32 r=0;r<rounds;++r)
        {
            auto& d=regular->p[r];
            d.objects[0].z=cases.ordinary[r];
            motion(id,d.v0[0],d.delta0[0]);
            motion(id+1,d.v1[0],d.delta1[0]);
            d.tHeader.numNormalConstr[0]=d.pHeader.numNormalConstr[0]=1;
            d.tHeader.normal_staticFriction[0]=d.pHeader.normal_staticFriction[0]=make_float4(1,0,0,0);
            d.tHeader.invMass0_1_angDom0_1[0]=d.pHeader.invMass0_1_angDom0_1[0]=make_float4(.5f,.5f,1,1);
            d.tHeader.maxPenBias[0]=-10;
            auto& t=d.tPoints[0];
            auto& p=d.pPoints[0];
            p.resp0[0]=p.resp1[0]=t.resp0[0]=t.resp1[0]=.5f;
            p.raXn_targetVelocity[0]=t.rbXn_targetVelW[0]=make_float4(0,0,0,cases.target);
            p.coeff0[0]=p.coeff1[0]=cases.target;
            p.rbXn_maxImpulse[0]=make_float4(0,0,0,cases.cap);
            t.maxImpulse[0]=cases.cap;
        }
    }
    Array<PxU32> bits(words),refs(slots);
    Array<Cm::UnAlignedSpatialVector> split(slots);
    Array<PxgSolverCoreDesc> core;
    Array<PxgIslandContext> island;
    Array<PxgSolverSharedDesc<IterativeSolveData>> pgs;
    Array<PxgSolverSharedDesc<IterativeSolveDataTGS>> tgs;
    const PxU32 tile=batch.tgs?96:64,base=tile*((slots+31)/32);
    Array<float4> v(base+3*nb);
    core.p->numSlabs=cases.groups;
    core.p->numBatches=core.p->numArticBatches=0;
    core.p->solverBodyReferences=reinterpret_cast<PxgSolverReferences*>(refs.p);
    core.p->islandContextPool=island.p;
    core.p->accumulatedBodyDeltaVOffset=base;
    island.p->mBodyStartIndex=id;
    island.p->mBodyCount=nb-id;
    island.p->mArticulationCount=stride-nb;
    tgs.p->iterativeData.solverBodyVelPool=pgs.p->iterativeData.solverBodyVelPool=v.p;
    tgs.p->iterativeData.solverEncodedReferenceCount=pgs.p->iterativeData.solverEncodedReferenceCount=bits.p;
    std::memcpy(refs.p,cases.firstLane.data(),slots*sizeof(PxU32));
    Cm::UnAlignedSpatialVector current,displacement;
    motion(id,current,displacement);
    Cm::UnAlignedSpatialVector other,otherDelta;
    if(mixed) motion(id+1,other,otherDelta);
    auto put=[&](PxU32 at,PxU32 step,const Cm::UnAlignedSpatialVector& value)
    {
        const auto a=value.top,l=value.bottom;
        v.p[at]=make_float4(l.x,l.y,l.z,batch.tgs?a.x:0);
        v.p[at+step]=batch.tgs?make_float4(a.y,a.z,displacement.bottom.x,displacement.bottom.y):make_float4(a.x,a.y,a.z,0);
    };
    for(unsigned iter=coupled?1:0;iter<(coupled?3:ContactCases::iterations);++iter)
    {
        const bool packed=coupled || iter>=6;
        if(coupled) propagation->begin(storage.p);
        std::memset(bits.p,0,words*sizeof(PxU32));
        if(iter==5) cases.seed(bits.p,stride);
        const float elapsed=PxMin(iter,4u)*batch.stepDt;
        if(packed) for(PxU32 i=0;i<cases.groups;++i) split.p[i]=current;
        if(mixed)
        {
            for(PxU32 i=cases.groups;i<slots;++i) split.p[i]=other;
            ordinaryContact<<<rounds,1>>>(regular->p,&descriptors.p->batch,bits.p,stride,cases.groups,split.p,
                                          true,batch.tgs,elapsed,iter>=2);
            checkCuda(cudaGetLastError());
        }
        markContacts<<<groups,32>>>(storage.p,count,elapsed,iter,batch.tgs,&descriptors.p->batch,result.p,bits.p,stride,current,coupled);
        checkCuda(cudaGetLastError());
        PxU32 first=0,round=0;
        for(PxU32 end:cases.ends)
        {
            if(!packed) end=count;
            if(mixed)
            {
                ordinaryContact<<<1,1>>>(regular->p+round,&descriptors.p->batch,bits.p,stride,cases.groups,split.p,
                                         false,batch.tgs,elapsed,iter>=2);
                checkCuda(cudaGetLastError());
            }
            solveContacts<<<(end+31)/32-first/32,32>>>(storage.p,end,elapsed,iter,batch.tgs,&descriptors.p->batch,
                result.p,bits.p,stride,cases.groups,first,packed?split.p:nullptr);
            checkCuda(cudaGetLastError());
            if(coupled && !propagation->advance(round++,storage.p,result.p,core.p,pgs.p,tgs.p)) return false;
            first=end;
            if(!packed) break;
        }
        checkCuda(cudaDeviceSynchronize());
        if(!raw && std::fwrite(bits.p,sizeof(PxU32),words,file)!=words) return false;
        if(std::fwrite(result.p,sizeof(ContactSample),count,file)!=count) return false;
        if(!packed) continue;
        put(base+id,nb,current);
        if(mixed) put(base+id+1,nb,other);
        for(PxU32 i=0;i<slots;++i)
        {
            if(refs.p[i]==UINT32_MAX) continue;
            const PxU32 j=cases.successor[i];
            put(tile*(j/32)+j%32,32,split.p[i]);
        }
        if(batch.tgs) computeAverageSolverBodyVelocityTGS<<<1,dim3(32,4)>>>(core.p,tgs.p);
        else computeAverageSolverBodyVelocity<<<1,dim3(32,4)>>>(core.p,pgs.p);
        checkCuda(cudaGetLastError());
        checkCuda(cudaDeviceSynchronize());
        const auto a=v.p[base+id],z=v.p[base+id+nb];
        current=Cm::UnAlignedSpatialVector(batch.tgs?PxVec3(a.w,z.x,z.y):PxVec3(z.x,z.y,z.z),PxVec3(a.x,a.y,a.z));
        const Spatial finalVelocity=pack(current);
        if(std::fwrite(&finalVelocity,sizeof(Spatial),1,file)!=1 ||
           (!raw && std::fwrite(bits.p,sizeof(PxU32),words,file)!=words)) return false;
        if(coupled && !propagation->write(file)) return false;
        if(mixed)
        {
            const auto u=v.p[base+id+1],w=v.p[base+id+1+nb];
            other=Cm::UnAlignedSpatialVector(batch.tgs?PxVec3(u.w,w.x,w.y):PxVec3(w.x,w.y,w.z),PxVec3(u.x,u.y,u.z));
            std::vector<Spatial> velocities={pack(other)};
            for(PxU32 i=0;i<slots;++i) if(refs.p[i]!=UINT32_MAX) velocities.push_back(pack(split.p[i]));
            std::vector<float> forces;
            for(PxU32 r=0;r<rounds;++r)
            {
                const auto& d=regular->p[r];
                forces.push_back(batch.tgs?d.tPoints[0].appliedForce[0]:d.pPoints[0].appliedForce[0]);
            }
            if(!writeArray(file,velocities) || !writeArray(file,forces)) return false;
        }
    }
    return true;
}
} // namespace cudaArticulation
