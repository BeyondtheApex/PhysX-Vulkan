// SPDX-License-Identifier: Apache-2.0
#pragma once
// Included after ContactCase inside the regression namespace. The source
// rows have SDK layout. Neither driver supplies sorted or projected rows.
inline void fillJoint(ContactCase& c,const physx::vk::TgsJointHeader& h,uint32_t i,uint32_t mode)
{
    using namespace physx;
    using F=Px1DConstraintFlag;
    using S=PxConstraintSolveHint;
    const PxVec3 axes[]={PxVec3(1,0,0),PxVec3(0,1,0),PxVec3(0,0,1)};
    auto& in=c.jointInputs[h.broken];
    in.anchorA={0,0.125f,0,i%3 ? 0.5f : PX_MAX_F32};
    in.anchorB={0.25f,0,0,i%3 ? 2.f : PX_MAX_F32};
    in.scales=i%17==9 ? Vec{} : Vec{1,0.5f,0.5f,1};
    if(mode==1) in.flags|=PxConstraintFlag::eDISABLE_PREPROCESSING;
    if(i%2) in.flags|=PxConstraintFlag::eDRIVE_LIMITS_ARE_FORCES;
    in.first=uint32_t(c.jointSource.size());
    in.count=h.count;
    for(unsigned k=0;k<h.count;++k)
    {
        const unsigned kind=(k*7+i)%20;
        Px1DConstraint r={};
        // PxVec3's default constructor deliberately leaves storage untouched.
        r.linear0=r.linear1=PxVec3(0);
        r.mods.spring.stiffness=r.mods.spring.damping=0;
        r.minImpulse=-0.75f;
        r.maxImpulse=0.875f;
        r.geometricError=(int(k%5)-2)*(1.f/1024);
        r.velocityTarget=(int(k%3)-1)*0.0625f;
        r.flags=F::eOUTPUT_FORCE;
        const bool spin=kind<3 || kind==6 || kind==10 || kind==12;
        const PxVec3 axis=axes[kind%3]+(kind%3 ? 0.125f*axes[0] : PxVec3(0));
        if(spin)
        {
            r.flags|=F::eANGULAR_CONSTRAINT;
            r.angular0=r.angular1=axis;
        }
        else
        {
            r.linear0=r.linear1=axis;
            r.angular0=PxVec3(0,0.125f,0).cross(axis);
            r.angular1=PxVec3(0.25f,0,0).cross(axis);
        }
        if(kind<6) r.solveHint=S::eEQUALITY;
        else if(kind<=8)
        {
            r.solveHint=S::eINEQUALITY;
            r.minImpulse=0;
            r.flags|=F::eKEEPBIAS;
        }
        else if(kind<=13)
        {
            r.flags|=PxU16(F::eSPRING|F::eHAS_DRIVE_LIMIT);
            if(kind%2) r.flags|=F::eACCELERATION_SPRING;
            r.solveHint=PxU16(kind%2 ? S::eACCELERATION1 : S::eNONE);
            r.mods.spring.stiffness=32.f+float(k);
            r.mods.spring.damping=2.f;
        }
        else if(kind<=17)
        {
            r.flags|=F::eRESTITUTION;
            r.linear0=r.linear1=axes[1];
            r.angular0=r.angular1=PxVec3(0);
            r.mods.bounce.restitution=0.25f;
            r.mods.bounce.velocityThreshold=kind==17 ? 4.f : 0.125f;
            r.geometricError=kind==16 ? 0.03125f : -0.03125f;
        }
        else r.flags=F::eHAS_DRIVE_LIMIT;
        c.jointSource.push_back(r);
    }
}
inline void rawJoints(ContactCase& c,uint32_t mode)
{
    using namespace physx;
    using H=vk::TgsJointHeader;
    c.jointBatches=c.ends.back();
    c.jointFrames.resize(c.bodies.size());
    c.jointInputs.resize(c.patches.size());
    c.rows.clear();
    if(mode>=4) for(unsigned i=0;i<c.p.start;i++)
    {
        auto& v=c.bodies[i];
        auto& f=c.jointFrames[i];
        v.rotation={0,0,0,1};
        v.inertia0=v.inertia1=v.inertia2={};
        v.linear=v.angular=v.deltaScale={};
        if(i)
        {
            f.kinematic=1;
            f.linearMass={0.5f,0.125f,-0.25f,0};
            f.angularClamp={0.25f,0,-0.125f,0};
        }
    }
    for(uint32_t i=c.p.start;i<c.bodies.size();++i)
    {
        auto& v=c.bodies[i];
        auto& f=c.jointFrames[i];
        v.rotation={0,0,0,1};
        v.inertia0={1,0.125f,0,0};
        v.inertia1={0.125f,0.75f,0,0};
        v.inertia2={0,0,0.5f,0};
        f.linearMass=v.linear;
        f.linearMass.w=(i&1) ? 1.f : 0.5f;
        f.inertia0=v.inertia0;
        f.inertia1=v.inertia1;
        f.inertia2=v.inertia2;
        f.angularClamp={0.125f*v.angular.y,0.75f*v.angular.y,0,0};
        if(mode==3 && !(i&1))
        {
            // Infinite-mass endpoint, prescribed motion only in the prep frame.
            f.kinematic=1;
            f.linearMass.w=0;
            f.inertia0=f.inertia1=f.inertia2={};
            v.inertia0=v.inertia1=v.inertia2={};
            v.linear=v.angular={};
            v.disableGravity=1;
        }
    }
    for(unsigned i=0;i<c.patches.size();++i)
    {
        auto& p=c.patches[i];
        if(p.bodyA==0xffffffffu) continue;
        H h={};
        h.bodyA=p.bodyA; h.bodyB=p.bodyB; h.slab=p.slab;
        h.outA=p.outA; h.outB=p.outB; h.flags=H::Joint;
        if(mode>=4)
        {
            const bool fixedA=mode!=6;
            auto& id=fixedA ? h.bodyA : h.bodyB;
            auto& dst=fixedA ? h.outA : h.outB;
            c.refs[id-c.p.start]=0xffffffffu;
            id=mode==4 ? 0 : 1+i%2;
            // The CUDA batch reads a zero dummy lane and writes it to itself.
            // The Vulkan solver leaves it untouched.
            dst=i/32*192+i%32+(fixedA ? 0 : 96);
            c.velocities[dst]=c.velocities[dst+32]=c.velocities[dst+64]={};
        }
        // Last partition in each slab targets the successor in the ring.
        if(h.outA>=c.p.averageBase && c.p.slabs>1)
        {
            h.outA=c.destination(h.bodyA,(h.slab+1)%c.p.slabs);
            h.outB=c.destination(h.bodyB,(h.slab+1)%c.p.slabs);
        }
        h.count=i ? (i*13)%21 : 20;
        h.firstRow=uint32_t(c.rows.size());
        h.units=H::storage(h.count);
        h.broken=uint32_t(c.jointInputs.size())-1-i;
        c.rows.resize(c.rows.size()+h.units);
        std::memcpy(&p,&h,sizeof(h));
        fillJoint(c,h,i,mode);
    }
}
template<typename Visitor> bool visitJointPrep(Visitor&& visit)
{
    for(unsigned n:{1u,31u,32u,33u,129u})
    for(unsigned mode=0;mode<7;++mode)
    {
        ContactCase c(n,mode==2 ? 3 : 1,mode==2 ? 2 : 1,true,true,mode==1 ? 1 : 4,mode==0 ? 0 : 2,mode!=1);
        rawJoints(c,mode);
        if(!visit(c)) return false;
    }
    return true;
}
