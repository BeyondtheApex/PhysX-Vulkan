// SPDX-License-Identifier: Apache-2.0
#pragma once
static bool testDirectRigid(vk::Context& ctx,std::istream& reference)
{
    using C=regression::DirectCase;
    using D=vk::DirectRigid;
    using R=PxRigidDynamicGPUAPIReadType;
    using W=PxRigidDynamicGPUAPIWriteType;
    const auto input=std::make_unique<C>(),expected=std::make_unique<C>();
    if(!reference.read(reinterpret_cast<char*>(expected.get()),sizeof(C)) ||
       std::memcmp(input->ids,expected->ids,sizeof(input->ids)) ||
       std::memcmp(&input->writes,&expected->writes,sizeof(C::Data))) return false;
    constexpr unsigned n=C::count,cap=C::capacity;
    constexpr size_t stride=sizeof(C::Data),bodyBytes=sizeof(input->bodies);
    constexpr size_t sceneBytes=bodyBytes+cap*sizeof(vk::TgsNode);
    struct Packets { unsigned guard; C::Data writes,before,after; unsigned tail; };
    static_assert(sizeof(Packets)==8+3*stride,"packed transfer");
    Inputs buffers(ctx),aux(ctx);
    auto& scene=buffers.v;
    auto& indices=buffers.r;
    auto& data=buffers.m;
    auto& state=aux.v;
    D pass(ctx);
    if(!pass.init() || !scene.create(ctx,sceneBytes,true) || !indices.create(ctx,4*(n+2),true) ||
       !data.create(ctx,sizeof(Packets),true) || !state.create(ctx,D::bytes(cap,true),true)) return false;
    auto* sim=static_cast<C::Body*>(scene.mapped);
    auto* nodes=reinterpret_cast<vk::TgsNode*>(sim+cap);
    auto* ids=static_cast<unsigned*>(indices.mapped)+1;
    auto* packets=static_cast<Packets*>(data.mapped);
    auto* status=static_cast<unsigned*>(state.mapped);
    auto* flags=status+D::flagsOffset(cap)/4;
    auto* history=status+D::historyOffset(cap)/4;
    std::memcpy(sim,input->bodies,bodyBytes);
    std::memset(nodes,0,cap*sizeof(*nodes));
    std::memset(state.mapped,0xcc,size_t(state.size));
    std::memcpy(history,input->previous,sizeof(input->previous));
    for(unsigned i=0;i<cap;++i)
    {
        nodes[i].linearAcceleration=input->acceleration[i].linear;
        nodes[i].angularAcceleration=input->acceleration[i].angular;
        flags[i]=D::live;
    }
    ids[-1]=ids[n]=~0u;
    std::memcpy(ids,input->ids,sizeof(input->ids));
    std::memset(packets,0xcc,sizeof(Packets));
    packets->writes=input->writes;
    auto prepare=[&](bool accel){ return pass.prepare(scene,indices,data,state,cap,accel); };
    if(pass.prepare(scene,indices,indices,state,cap,true) || pass.prepare(scene,indices,data,state,cap+1,true) ||
       !prepare(true) || !pass.begin() || !pass.resetStatus(pass.cmd)) return false;
    const auto cmd=pass.cmd;
    if(pass.read(cmd,R::eGLOBAL_POSE,n,2,4) || pass.read(cmd,R::eGLOBAL_POSE,n,4,6) ||
       pass.write(cmd,W::eFORCE,n,4,UINT64_MAX-3) || pass.write(cmd,W::eTORQUE,n,12,4) ||
       pass.write(cmd,W::eGLOBAL_POSE,UINT32_MAX,4,4) || !pass.read(cmd,R::eGLOBAL_POSE,0,4,4)) return false;
    // Fifteen ordered operations, one submit, no host inspection between passes.
    for(unsigned stage=0;stage<3;++stage)
    {
        VkDeviceSize offset=4+(stage==0 ? stride : stage==1 ? 0 : 2*stride);
        for(unsigned field=0;field<5;++field)
        {
            if(stage==1 ? !pass.write(cmd,W::Enum(field),n,4,offset) : !pass.read(cmd,R::Enum(field),n,4,offset))
                return false;
            offset+=n*(field ? 12 : 28);
        }
    }
    if(!pass.finish() || *status || ids[-1]!=~0u || ids[n]!=~0u || std::memcmp(ids,input->ids,sizeof(input->ids)) ||
       packets->guard!=0xccccccccu || packets->tail!=0xccccccccu ||
       std::memcmp(&packets->writes,&input->writes,stride) ||
       std::memcmp(history,expected->previous,sizeof(input->previous))) return false;
    float maxAbs=0;
    unsigned differing=0;
    auto compare=[&](const void* got,const void* want,size_t words)
    {
        for(size_t j=0;j<words;++j)
        {
            float a,b;
            std::memcpy(&a,static_cast<const char*>(got)+4*j,4);
            std::memcpy(&b,static_cast<const char*>(want)+4*j,4);
            float diff=std::abs(a-b);
            if(!(diff<=0.000002f))
            {
                std::fprintf(stderr,"Direct rigid word %zu: Vulkan %.9g CUDA %.9g\n",j,a,b);
                return false;
            }
            maxAbs=std::max(maxAbs,diff);
            differing+=diff!=0.f;
        }
        return true;
    };
    bool touched[cap]={};
    for(unsigned i=0;i<n;++i) touched[ids[i]]=true;
    for(unsigned i=0;i<cap;++i)
    {
        C::Body copy=sim[i];
        const auto& ref=expected->bodies[i];
        if(touched[i])
        {
            if(!compare(&copy.rotation,&ref.rotation,7) || !compare(&copy.externalAngular,&ref.externalAngular,3))
                return false;
            copy.rotation=ref.rotation;
            copy.position.x=ref.position.x; copy.position.y=ref.position.y; copy.position.z=ref.position.z;
            copy.externalAngular.x=ref.externalAngular.x;
            copy.externalAngular.y=ref.externalAngular.y;
            copy.externalAngular.z=ref.externalAngular.z;
        }
        if(flags[i]!=(touched[i] ? 63u : 1u) || std::memcmp(&copy,&ref,sizeof(copy)) ||
           std::memcmp(&nodes[i].linearAcceleration,&input->acceleration[i],sizeof(C::Pair))) return false;
    }
    auto check=[&](const C::Data& got,const C::Data& ref)
    {
        return compare(got.pose,ref.pose,7*n) && !std::memcmp(got.vectors,ref.vectors,sizeof(got.vectors));
    };
    if(!check(packets->before,expected->before) || !check(packets->after,expected->after)) return false;

    // Put the invalid lane in another workgroup. A successful earlier write
    // would be observable because these values differ from current velocities.
    packets->writes.vectors[0][0][0]=1234;
    std::vector<char> snapshot(sceneBytes),tracking(size_t(state.size)-size_t(D::flagsOffset(cap)));
    auto rejected=[&](unsigned error,W::Enum field,bool read=false)
    {
        std::memcpy(snapshot.data(),sim,sceneBytes);
        std::memcpy(tracking.data(),flags,tracking.size());
        Packets original=*packets;
        if(!pass.begin() || !pass.resetStatus(cmd)) return false;
        if(read ? !pass.read(cmd,R::eGLOBAL_POSE,n,4,4) :
           !pass.write(cmd,field,n,4,field==W::eGLOBAL_POSE ? 4 : 4+n*28)) return false;
        // Sticky failure must suppress later valid work on the same stream.
        return pass.write(cmd,W::eLINEAR_VELOCITY,1,4,4+n*28) && pass.finish() && *status==error &&
            !std::memcmp(sim,snapshot.data(),sceneBytes) && !std::memcmp(flags,tracking.data(),tracking.size()) &&
            !std::memcmp(packets,&original,sizeof(original));
    };
    ids[n-1]=ids[0];
    if(!rejected(D::duplicate,W::eLINEAR_VELOCITY)) return false;
    ids[n-1]=UINT32_MAX;
    if(!rejected(D::invalidNode,W::eLINEAR_VELOCITY) || !rejected(D::invalidNode,W::eGLOBAL_POSE,true)) return false;
    ids[n-1]=input->ids[n-1];
    flags[ids[n-1]]=0;
    if(!rejected(D::invalidNode,W::eLINEAR_VELOCITY)) return false;
    flags[ids[n-1]]=D::live;
    packets->writes.pose[n-1][0]=2.f;
    if(!rejected(D::invalidData,W::eGLOBAL_POSE)) return false;
    packets->writes.vectors[0][n-1][1]=std::numeric_limits<float>::quiet_NaN();
    if(!rejected(D::invalidData,W::eLINEAR_VELOCITY)) return false;
    packets->writes.vectors[0][n-1][1]=std::numeric_limits<float>::max();
    sim[ids[n-1]].linearMass.w=2;
    if(!rejected(D::invalidData,W::eFORCE)) return false;

    ids[1]=ids[0];
    if(!prepare(false) || !pass.begin() || !pass.resetStatus(cmd) ||
       pass.read(cmd,R::eLINEAR_ACCELERATION,1,4,4) || pass.read(cmd,R::eANGULAR_ACCELERATION,1,4,4) ||
       !pass.write(cmd,W::eLINEAR_VELOCITY,1,4,4+n*28) || !pass.read(cmd,R::eLINEAR_VELOCITY,2,4,4) ||
       !pass.finish() || *status || packets->writes.pose[0][0]!=1234 || packets->writes.pose[0][3]!=1234 ||
       std::memcmp(history,expected->previous,sizeof(input->previous))) return false;
    std::printf("Direct rigid CUDA comparison: %u sparse IDs, 15 operations, %u FP32 differences, max abs %.9g, guards passed\n",
                n,differing,maxAbs);
    return true;
}
