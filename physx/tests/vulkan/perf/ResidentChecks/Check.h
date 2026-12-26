// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <PxPhysicsAPI.h>
#include "RegressionDevice.h"
#include <atomic>
#include <cstdio>
#include <cstring>

namespace {
using namespace physx;
struct Errors : PxDefaultErrorCallback
{
    std::atomic<bool> failed{false};
    void reportError(PxErrorCode::Enum code,const char* msg,const char* file,int line) override
    {
        if(code!=PxErrorCode::eDEBUG_INFO) failed=true;
        PxDefaultErrorCallback::reportError(code,msg,file,line);
    }
};

bool options(int argc,char** argv,int required)
{
    if(argc>required && !std::strcmp(argv[argc-1],"--validation"))
    {
        regressionDevice::config.enableValidation=true;
        --argc;
    }
    if(!regressionDevice::parse(argc,argv,required)) return false;
    std::printf("CONFIG device=%s validation=%d\n",argc==required?"auto":argv[required+1],
                int(regressionDevice::config.enableValidation));
    std::fflush(stdout);
    return true;
}
}
