// SPDX-FileCopyrightText: Copyright (c) 2008-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "ParticleParameters.h"
#include "foundation/PxVec3.h"
#include "lowleveldynamics/shared/DyCpuGpuBiasCoefficient.h"
#include <cmath>

namespace physx { namespace vk {
namespace {
// For large contact/rest ratios skip empty leading rows and columns.
// Search against the same rounded distances as the inclusion test.
template<class Inside>
PxI32 startIndex(PxI32 dim,Inside inside)
{
    if(dim<=8) return -dim;
    PxI32 lo=-dim,hi=0;
    while(lo<hi)
    {
        const PxI32 mid=lo+(hi-lo)/2;
        if(inside(mid)) hi=mid;
        else lo=mid+1;
    }
    return lo;
}

// Same host-side calibration as PxgParticleSystemCore::updateParticleSystemData.
// Preserve TightPack3D sample order, cap and FP32 operation order. These
// samples define kernel constants and never access the simulated particles.
PxU32 TightPack3D(float h,float spacing,PxVec3* points,PxU32 maxPoints)
{
    const float extent=ceilf(h/spacing);
    const PxI32 dim=PxI32(extent);
    PxU32 samples=0;
    auto yz=[&](PxI32 i) { return float(i)*sqrtf(.75f)*spacing; };
    for(PxI32 z=-dim;z<=dim && samples<maxPoints;++z)
    {
        const float pz=yz(z);
        const PxI32 y0=startIndex(dim,[&](PxI32 i){ return PxVec3(0,yz(i),pz).magnitude()<=h; });
        for(PxI32 y=y0;y<=dim && samples<maxPoints;++y)
        {
            const float py=yz(y);
            const float shift=((y^z)&1)?spacing*.5f:0.f;
            auto point=[&](PxI32 i){ return PxVec3(float(i)*spacing+shift,py,pz); };
            const PxI32 x0=startIndex(dim,[&](PxI32 i){ return point(i).magnitude()<=h; });
            for(PxI32 x=x0;x<=dim && samples<maxPoints;++x)
            {
                const PxVec3 p=point(x);
                if(p.magnitudeSquared()==0.f) continue;
                const float d=p.magnitude();
                if(d>h)
                {
                    if(x>=0) break;
                    continue;
                }
                points[samples++]=p;
            }
        }
    }
    return samples;
}

const PxReal kPi = 3.141592653589f;

inline float sqr(float x) { return x * x; }

inline float W(float x, float h)
{
    // Clavet et al. unnormalized spike
    const float k = 15.0f / (kPi*h*h*h);
    return k * sqr(1.0f - x / h);
}

inline float dWdx(float x, float h)
{
    const float k = 15.0f / (kPi*h*h*h);
    return -k * 2.0f*(1.0f - x / h) / h;
}

// calculate the rest density for given radius and rest distance
// rho is the rest density, rhoDeriv is the scaling factor for the density constraint
inline void CalculateRestDensity(float restDistance, float h, float& rho, float& rhoDeriv, float& surfaceDeriv)
{
    PxVec3 samples[2048];

    PxU32 n = TightPack3D(h, restDistance, &samples[0], 2048);

    rho = 0.0f;
    rhoDeriv = 0.0f;

    float a = 0.0f;
    float b = 0.0f;

    // calculate rest density given fixed samples
    for (PxU32 i = 0; i < n; ++i)
    {
        float d = samples[i].magnitude();

        rho += W(d, h);
        rhoDeriv += sqr(dWdx(d, h));

        if (samples[i].y <= 0.0f)
        {
            float cosTheta = samples[i].y / samples[i].magnitude();

            a += dWdx(d, h)*cosTheta;
            b -= samples[i].magnitude() * cosTheta;
        }
    }

    surfaceDeriv = b>0.f ? a/b : 0.f;
}
}

bool ParticleCalibration::calibrate(float h,float rest)
{
    const float spacing=2.f*rest;
    const float extent=ceilf(h/spacing);
    if(!std::isfinite(extent) || extent>=2147483648.f) return false;
    const float k=15.f/(kPi*h*h*h),k2=30.f/(kPi*h*h*h*h);
    if(!std::isfinite(k) || !std::isfinite(k2) || k<=0.f || k2<=0.f) return false;
    float rho,deriv,surface;
    CalculateRestDensity(spacing,h,rho,deriv,surface);
    if(!(deriv>0.f)) return false;
    const float lambda=1.f/deriv;
    const float scales[]={rho,surface,lambda};
    for(float v:scales) if(!(v>0.f) || !std::isfinite(v)) return false;
    cached={h,rest,rho,surface,k,k2,lambda,0.f,false,false};
    return true;
}

bool ParticleCalibration::configure(ParticleStep& step,const ParticleParameters& p,float dt,
    PxU32 positions,PxU32 velocities,bool tgs,bool forcesEachIteration)
{
    const float positive[]={p.contact,p.solid,p.rest,p.neighborhoodScale,dt};
    for(float v:positive) if(!std::isfinite(v) || v<=0.f) return false;
    const float radius=2.f*p.contact,cell=radius*p.neighborhoodScale;
    if(!positions || positions>255 || velocities>255 || !p.maxNeighbors || (p.locks&~7u) ||
       !p.x || !p.y || !p.z || (p.x&(p.x-1)) || (p.y&(p.y-1)) || (p.z&(p.z-1)) ||
       PxU64(p.x)*p.y>PX_MAX_U32/p.z || p.contact<=PxMax(p.solid,p.rest) ||
       !std::isfinite(p.shapeContactDistance) || p.shapeContactDistance<0.f ||
       p.neighborhoodScale<1.f || !std::isfinite(cell) || !std::isfinite(p.maxVelocity) ||
       p.maxVelocity<0.f || !std::isfinite(p.boundaryScale) || p.boundaryScale<0.f) return false;
    const float substep=tgs?dt/float(positions):dt;
    if(substep<=0.f || !std::isfinite(1.f/substep)) return false;
    if((cached.radius!=radius || cached.restOffset!=p.rest) && !calibrate(radius,p.rest)) return false;
    const float boundary=cached.restDensity*p.boundaryScale;
    if(!std::isfinite(boundary)) return false;
    Dy::BiasCoefficientCollection coefficients;
    coefficients.set(true,tgs,positions);
    const float bias=coefficients.particlesAndDeformables;
    step.grid.x=p.x;
    step.grid.y=p.y;
    step.grid.z=p.z;
    step.grid.flags=tgs?PxU32(ParticleGrid::eTGS):0;
    if(tgs && forcesEachIteration) step.grid.flags|=ParticleGrid::eFORCES_EACH_ITERATION;
    // A scene disabling self collision skips neighborhood generation
    // as well as the density and Jacobi passes. Low-level callers can
    // still run those passes independently on an explicit neighborhood.
    if(p.disableSelfCollision) step.grid.flags|=ParticleGrid::eDISABLE_NEIGHBORS;
    step.grid.dt=dt;
    step.grid.cell=cell;
    step.contactDistance=p.shapeContactDistance;
    step.speculative=p.speculative;
    step.maxNeighbors=p.maxNeighbors;
    step.solidRestOffset=p.solid;
    step.fluid=cached;
    step.fluid.boundary=boundary;
    step.fluid.potentials=p.potentials;
    step.fluid.disabled=p.disableSelfCollision;
    step.iterations={substep,bias,1.f,positions+velocities,false,positions};
    step.motion={substep,p.maxVelocity,bias,0.f,p.locks,tgs?positions:0};
    return true;
}
} }
