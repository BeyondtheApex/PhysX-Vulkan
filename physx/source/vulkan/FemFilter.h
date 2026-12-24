// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ScGPUActorSim.h"
#include "ScNPhaseCore.h"
#include "ScScene.h"
#include "ScShapeInteraction.h"

namespace physx { namespace vk {
// PxgNphaseImplementationContext registers FEM kernels only for discrete
// pairs without contact modification. They write FEM constraints directly
// and do not use the rigid solver or publish rigid touch reports.
inline bool useFemContact(PxU32 flags)
{
    return (flags&PxPairFlag::eDETECT_DISCRETE_CONTACT)!=0 && !(flags&PxPairFlag::eMODIFY_CONTACTS);
}

// The scene's narrow phase owns filter callbacks, pair IDs, eKILL,
// suppressed markers and statusChange. Read the live interaction once
// broad phase has finished, without invoking the application a second time.
inline PxU32 femPairFlags(const Sc::ShapeSimBase& a,const Sc::ShapeSimBase& b)
{
    const auto* pair=a.getActor().getScene().getNPhaseCore()->findInteraction(&a,&b);
    if(!pair || pair->getType()!=Sc::InteractionType::eOVERLAP) return 0;
    return static_cast<const Sc::ShapeInteraction*>(pair)->getPairFlags();
}

inline PxU32 femPairFlags(const Sc::ActorCore& a,const Sc::ActorCore& b)
{
    const auto* first=static_cast<const Sc::GPUActorSim*>(a.getSim());
    const auto* second=static_cast<const Sc::GPUActorSim*>(b.getSim());
    return first && second?femPairFlags(first->getShapeSim(),second->getShapeSim()):0;
}

inline PxU32 femRigidFlags(const Sc::ActorCore& a,const Sc::ActorCore& b,const PxShape& shape)
{
    const auto* first=static_cast<const Sc::GPUActorSim*>(a.getSim());
    const auto* second=b.getSim();
    if(first && second) for(PxU32 i=0;i<second->getNbElements();++i)
    {
        const auto& rigid=*static_cast<const Sc::ShapeSimBase*>(second->getElements()[i]);
        if(rigid.getPxShape()==&shape) return femPairFlags(first->getShapeSim(),rigid);
    }
    return 0;
}
} }
