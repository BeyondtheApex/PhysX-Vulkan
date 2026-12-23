// SPDX-License-Identifier: Apache-2.0
#pragma once
namespace modification {
static PxFilterFlags filterPairs(PxFilterObjectAttributes,PxFilterData a,PxFilterObjectAttributes,PxFilterData b,
                                 PxPairFlags& flags,const void*,PxU32)
{
    flags=PxPairFlag::eCONTACT_DEFAULT|PxPairFlag::eNOTIFY_TOUCH_FOUND|PxPairFlag::eNOTIFY_TOUCH_PERSISTS|
          PxPairFlag::eNOTIFY_TOUCH_LOST|PxPairFlag::eNOTIFY_CONTACT_POINTS;
    if(!a.word0 && !b.word0) flags|=PxPairFlag::eMODIFY_CONTACTS;
    if(a.word1 || b.word1) flags|=PxPairFlag::eNOTIFY_THRESHOLD_FORCE_FOUND|
        PxPairFlag::eNOTIFY_THRESHOLD_FORCE_PERSISTS|PxPairFlag::eNOTIFY_THRESHOLD_FORCE_LOST;
    return PxFilterFlag::eDEFAULT;
}

enum Kind { Mixed, Single, Split, Corner, PaddedCorner, AverageSplit, Dynamic, Swap, Churn, Invalid };
struct Record
{
    PxRigidDynamic* body;
    PxShape* shape;
    unsigned edits,points,patches,events,faces;
    bool above;
    PxVec3 impulse;
    PxVec3 editedPoint,editedNormal;
    float editedSeparation;
};
struct Callback : ContactLog, PxContactModifyCallback
{
    std::vector<Record> data;
    unsigned frame=0;
    Kind kind=Mixed;
    void onContactModify(PxContactModifyPair* pairs,PxU32 count) override
    {
        for(unsigned j=0;j<count;j++) {
            auto& p=pairs[j];
            unsigned a=p.actor[0]->userData ? 0 : 1;
            uintptr_t tag=reinterpret_cast<uintptr_t>(p.actor[a]->userData);
            if(!tag || tag>data.size()) { valid=false; continue; }
            auto& r=data[tag-1];
            auto& c=p.contacts;
            r.edits++;
            valid &= r.body==p.actor[a] && r.shape==p.shape[a] && p.actor[1-a] && p.shape[1-a] &&
                p.transform[a].p.y==0.5f && p.transform[1-a].p.y==-0.5f && c.size()>0 &&
                c.getInvMassScale0()==1 && c.getInvMassScale1()==1 && c.getInvInertiaScale0()==1 &&
                c.getInvInertiaScale1()==1;
            if(!c.size()) continue;
            for(unsigned k=0;k<c.size();k++) {
                valid &= c.getPoint(k).isFinite() && c.getNormal(k).isNormalized() &&
                         c.getTargetVelocity(k).isZero() && c.getMaxImpulse(k)==8.f &&
                         c.getInternalFaceIndex0(k)==0xffffffffu;
                const auto face=c.getInternalFaceIndex1(k);
                if(kind==Corner || kind==PaddedCorner) {
                    if(face<2) r.faces|=1u<<face;
                    else valid=false;
                } else valid &= face==0xffffffffu;
            }
            if(kind==Invalid) { c.setNormal(0,PxVec3(0)); continue; }
            if(kind==Dynamic) {
                c.setInvMassScale0(a ? 0.75f : 0.25f);
                c.setInvMassScale1(a ? 0.25f : 0.75f);
                c.setInvInertiaScale0(0.5f);
                c.setInvInertiaScale1(0.5f);
                continue;
            }
            if(kind==Split || kind==AverageSplit) {
                valid &= c.size()==(kind==Split ? 4u : 5u);
                for(unsigned k=0;k<c.size();k++) {
                    c.setPoint(k,k==4 ? PxVec3(0) : PxVec3(k&1 ? 0.5f : -0.5f,0,k&2 ? 0.5f : -0.5f));
                    c.setSeparation(k,0);
                    c.setNormal(k,frame%2 ? PxVec3(0,1,0) :
                                k%2 ? PxVec3(0.6f,0.8f,0) : PxVec3(-0.6f,0.8f,0));
                    if(frame==11 || (frame%2 && k==0)) c.ignore(k);
                }
                if(frame%2==0) c.setInvMassScale0(0.5f);
                continue;
            }
            if(kind==Corner || kind==PaddedCorner) {
                valid &= r.faces==3 && c.size()==2;
                for(unsigned k=0;k<c.size();k++)
                    c.setMaxImpulse(k,c.getInternalFaceIndex1(k) ? 0.25f : 0.5f);
                continue;
            }
            valid &= c.size()==1 && c.getNormal(0).y==1.f;
            switch(kind==Mixed ? (frame==11 ? 0 : 1+(tag-1+frame)%11) : (tag-1+frame)%12) {
            case 0: c.ignore(0); break;
            case 1: c.setMaxImpulse(0,0.5f); break;
            case 2: c.setInvMassScale0(0.5f); break;
            case 3: c.setTargetVelocity(0,PxVec3(0,0.25f,0)); break;
            case 4: c.setNormal(0,PxVec3(0.6f,0.8f,0)); break;
            case 5: c.setSeparation(0,-1.f/64.f); break;
            case 6: c.setRestitution(0,0.5f); break;
            case 7:
                c.setStaticFriction(0,0.75f);
                c.setDynamicFriction(0,0.5f);
                c.setTargetVelocity(0,PxVec3(1,0,0));
                break;
            case 8:
                c.setPoint(0,c.getPoint(0)+PxVec3(0.125f,0,0));
                c.setInvInertiaScale0(0.5f);
                break;
            case 9:
                c.setInvMassScale0(0.25f);
                c.setMaxImpulse(0,0.75f);
                break;
            case 10: c.setTargetVelocity(0,PxVec3(0,-0.5f,0)); break;
            }
            r.editedPoint=c.getPoint(0);
            r.editedNormal=c.getNormal(0);
            r.editedSeparation=c.getSeparation(0);
        }
    }
    void onContact(const PxContactPairHeader& h,const PxContactPair* pairs,PxU32 count) override
    {
        uintptr_t tag=reinterpret_cast<uintptr_t>(h.actors[0]->userData ? h.actors[0]->userData : h.actors[1]->userData);
        if(!tag || tag>data.size() || count!=1) { valid=false; return; }
        auto& r=data[tag-1];
        auto& p=pairs[0];
        if(r.events) valid=false;
        r.events=PxU32(p.events);
        r.patches=p.patchCount;
        PxContactPairPoint pts[32];
        r.points=p.extractContacts(pts,32);
        valid &= p.contactCount==r.points;
        for(unsigned i=0;i<r.points;i++) {
            valid &= pts[i].impulse.isFinite();
            if(r.edits && (kind==Single || kind==Mixed || kind==Churn || kind==Swap))
                valid &= pts[i].position==r.editedPoint && pts[i].normal==r.editedNormal &&
                         pts[i].separation==r.editedSeparation;
            if(kind==Corner || kind==PaddedCorner) {
                unsigned face=PxMin(pts[i].internalFaceIndex0,pts[i].internalFaceIndex1);
                valid &= face<2 && pts[i].impulse.magnitude()==(face ? 0.25f : 0.5f);
            }
            r.impulse+=pts[i].impulse;
        }
    }
};
struct Motion { PxVec3 impulse,linear,spin; };
static bool test(PxPhysics& physics,DeviceContext& context,FILE* trace,Kind kind,Motion* baseline,Errors& errors,
                 PxSolverType::Enum solver)
{
    Callback callback;
    callback.kind=kind;
    const bool splitThresholds=kind==AverageSplit && !trace;
    Dispatcher dispatcher;
    PxSceneDesc desc(physics.getTolerancesScale());
    desc.cpuDispatcher=&dispatcher;
    desc.simulationEventCallback=&callback;
    desc.contactModifyCallback=&callback;
    desc.filterShader=filterPairs;
    desc.bounceThresholdVelocity=0.5f;
    desc.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS;
    if(kind==PaddedCorner || kind==AverageSplit) desc.flags|=PxSceneFlag::eENABLE_AVERAGE_POINT;
    desc.solverType=solver;
    desc.broadPhaseType=PxBroadPhaseType::eGPU;
#ifdef TEST_CUDA
    desc.cudaContextManager=&context;
    auto* scene=physics.createScene(desc);
#else
    auto* scene=PxCreateVulkanScene(physics,desc,context);
#endif
    if(!scene) return false;
    auto* material=physics.createMaterial(0,0,0);
    const PxTransform pose(PxVec3(0,-0.5f,0));
    auto* moving=kind==Dynamic ? physics.createRigidDynamic(pose) : nullptr;
    PxRigidActor* ground=moving ? static_cast<PxRigidActor*>(moving) : physics.createRigidStatic(pose);
    auto* slab=(kind==Corner || kind==PaddedCorner) ? triangleSurface(physics,*material,2) :
        moving ? physics.createShape(PxSphereGeometry(0.5f),*material) :
        physics.createShape(PxBoxGeometry(512,0.5f,3),*material);
    bool ok=ground->attachShape(*slab) && scene->addActor(*ground);
    slab->release();
    const unsigned n=(kind==Mixed || kind==Churn) ? 259 : 1;
    callback.data.resize(n);
    for(unsigned i=0;i<n;i++) {
        auto& r=callback.data[i];
        r.body=physics.createRigidDynamic(PxTransform(PxVec3(float(2*i)-float(n-1),0.5f,0)));
        r.body->userData=reinterpret_cast<void*>(uintptr_t(i+1));
        r.body->setMaxContactImpulse(8.f);
        r.shape=(kind==Split || kind==AverageSplit) ? physics.createShape(PxBoxGeometry(0.5f,0.5f,0.5f),*material) :
                              physics.createShape(PxSphereGeometry(0.5f),*material);
        if((kind==Mixed || kind==Churn) && i%7==6) r.shape->setSimulationFilterData(PxFilterData(1,0,0,0));
        if(kind==Churn || splitThresholds) {
            r.shape->setSimulationFilterData(PxFilterData(i%7==6,1,0,0));
            r.body->setContactReportThreshold(1.f);
        }
        r.above=false;
        ok &= r.body->attachShape(*r.shape) && scene->addActor(*r.body);
        r.shape->release();
    }
    unsigned failures=0;
    for(unsigned f=0;f<12 && ok;f++) {
        callback.frame=f;
        const bool muted=kind==Swap && f>=3 && f<8;
        if(kind==Swap) scene->setContactModifyCallback(muted ? nullptr : &callback);
        if(moving) {
            moving->setGlobalPose(pose);
            moving->setLinearVelocity(PxVec3(0,1,0));
        }
        for(unsigned i=0;i<n;i++) {
            auto& r=callback.data[i];
            r.edits=r.points=r.patches=r.events=r.faces=0;
            r.impulse=PxVec3(0);
            r.body->setGlobalPose(PxTransform(PxVec3(float(2*i)-float(n-1),0.5f,0)));
            r.body->setLinearVelocity(PxVec3((kind==Corner || kind==PaddedCorner) ? -1.f : 0.f,-2.f,0));
            r.body->setAngularVelocity(PxVec3(0));
        }
        PxU32 error=0;
        if(kind==Invalid) {
            errors.expectedCode=PxErrorCode::eINTERNAL_ERROR;
            errors.expectedError="contact modification";
            ok &= scene->simulate(1.f/64) && scene->fetchResults(true,&error);
            ok &= !errors.expectedError && error==PxU32(PxErrorCode::eINTERNAL_ERROR) && !callback.data[0].events;
            errors.expectedCode=PxErrorCode::eINVALID_OPERATION;
            errors.expectedError=nullptr;
            break;
        }
        ok &= scene->simulate(1.f/64) && scene->fetchResults(true,&error) && !error;
        for(unsigned i=0;i<n && ok;i++) {
            auto& r=callback.data[i];
            const bool edited=!muted && ((kind!=Mixed && kind!=Churn) || i%7!=6);
            auto v=r.body->getLinearVelocity(),w=r.body->getAngularVelocity();
            bool good=r.edits==unsigned(edited) && v.isFinite() && w.isFinite() && callback.valid;
            unsigned expected=f ? PxPairFlag::eNOTIFY_TOUCH_PERSISTS : PxPairFlag::eNOTIFY_TOUCH_FOUND;
            if(kind==Single) baseline[f]={r.impulse,v,w};
            if(kind==Churn || kind==Mixed || kind==Single || kind==Swap) {
                unsigned op=!edited ? 11 : kind==Mixed ? (f==11 ? 0 : 1+(i+f)%11) : (i+f)%12;
                good &= r.patches==unsigned(op!=0) && r.points==r.patches;
                if(kind==Churn || kind==Swap) {
                    const auto& ref=baseline[op];
                    if(kind==Churn) {
                        const bool above=ref.impulse.magnitude()>1.f/64;
                        expected|=above ? (r.above ? thresholds::persist : thresholds::found) :
                                         (r.above ? thresholds::lost : 0u);
                        r.above=above;
                    }
                    good &= (r.impulse-ref.impulse).abs().maxElement()<2e-6f &&
                            (v-ref.linear).abs().maxElement()<2e-6f && (w-ref.spin).abs().maxElement()<2e-6f;
                }
                if(op==0) good &= r.impulse.isZero() && v.y==-2;
                if(op==1) good &= r.impulse.y==0.5f && v.y==-1.5f;
                if(op==2) good &= r.impulse.y==4.f && v.y==0;
                if(op==3) good &= r.impulse.y==2.25f && v.y==0.25f;
                if(op==4) good &= v.x>0 && w.z>0;
                if(op==6) good &= v.y>0.9f;
                if(op==7) good &= v.x>0.75f && w.z>0;
                if(op==8) good &= w.z>0;
                if(op==9) good &= r.impulse.y==0.75f && v.y==-1.8125f;
                if(op==11) good &= r.impulse.y==2 && v.y==0;
            } else if(kind==Split || kind==AverageSplit) {
                unsigned points=kind==Split ? 4 : 5;
                good &= r.points==(f==11 ? 0 : points) && r.patches==(f==11 ? 0 : f%2 ? 1 : points);
                if(splitThresholds) {
                    // Final frame has no active solver entry for any shape.
                    expected|=f==11 ? thresholds::lost : f ? thresholds::persist : thresholds::found;
                    good &= f==11 ? r.impulse.isZero() : r.impulse.magnitude()>1.f/64;
                }
            } else if(kind==Dynamic) {
                good &= v.y==-1.25f && moving->getLinearVelocity().y==-1.25f && PxAbs(r.impulse.y)==3;
            } else good &= r.points==2 && r.patches==2 && r.faces==3 && v==PxVec3(-0.75f,-1.5f,0);
            good &= r.events==expected;
            if(!good && ++failures<3) std::fprintf(stderr,"Modify mismatch %u/%u/%u: edits %u events %x expected %x points %u patches %u valid %u\n",
                kind,f,i,r.edits,r.events,expected,r.points,r.patches,unsigned(callback.valid));
            if(trace) {
                std::fprintf(trace,"%c %u %u %u %u %u %u %u %u",solver==PxSolverType::ePGS ? 'M' : 'm',
                             kind,f,i,r.edits,r.events,r.points,r.patches,r.faces);
                for(auto x : {r.impulse,v,w}) std::fprintf(trace," %.9g %.9g %.9g",x.x,x.y,x.z);
                std::fprintf(trace,"\n");
            }
        }
    }
    if(trace) std::fflush(trace);
    std::printf("Modify %u: failures %u, valid %u\n",kind,failures,unsigned(ok));
    for(auto& r:callback.data) r.body->release();
    ground->release();
    material->release();
    scene->release();
    return ok && !failures;
}
}
