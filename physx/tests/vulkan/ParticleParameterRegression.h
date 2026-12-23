// SPDX-License-Identifier: Apache-2.0
bool checkParticleParameters()
{
    // MSVC 14.44 /O2 /fp:fast. Evaluate the unmodified CalculateRestDensity in
    // 4f5f4773 PxgParticleSystemCore.cpp with spacing 2*rest and h 2*contact.
    // The last vector hits the 2048-sample limit.
    struct Vector { float contact,rest; U density,lambda,surface; };
    constexpr Vector controls[]={
        {.1f+.001f,.1f*.6f,0x448ef428,0x32844501,0x4603a7c3},
        {.01f,.006f,0x498a9799,0x252a252b,0x4e4a00b8},
        {.1f,.098f,0x4018ca13,0x36eb7f3e,0x441840cc},
        {.1f,.06f,0x448deb1a,0x327d8943,0x46046271},
        {.1f,.05f,0x4508cc24,0x3203837a,0x45a4ad04},
        {.1f,.02f,0x47209dfd,0x2fe00512,0x460d4501},
        {.1f,.01f,0x47c33b26,0x2f384d1f,0x46090c88}
    };
    vk::ParticleCalibration calibration;
    vk::ParticleParameters p;
    vk::ParticleStep step={};
    constexpr float dt=1.f/60;
    for(auto c:controls)
    {
        p.contact=c.contact;
        p.rest=p.solid=c.rest;
        if(!calibration.configure(step,p,dt,4,1,false,false)) return false;
        const auto& f=step.fluid;
        if(word(f.restDensity)!=c.density || word(f.lambdaScale)!=c.lambda || word(f.surfaceScale)!=c.surface)
        {
            std::printf("Calibration rest %.9g got %08x %08x %08x\n",c.rest,word(f.restDensity),word(f.lambdaScale),word(f.surfaceScale));
            return false;
        }
        if(step.iterations.updates!=5 || step.iterations.coefficient!=.7f || step.iterations.dt!=dt ||
           step.motion.positionIterations || step.maxNeighbors!=96 || step.grid.cell!=2.f*p.contact*1.01f) return false;
    }
    struct Schedule { U count,bias; };
    const Schedule schedules[]={{1,0x3f666666},{4,0x3f666666},{5,0x3f64f92e},
                                {8,0x3f3504f3},{16,0x3f000000},{255,0x3e004030}};
    p.boundaryScale=.25f;
    for(auto s:schedules)
    {
        if(!calibration.configure(step,p,dt,s.count,255,true,true) || word(step.motion.velocityScale)!=s.bias ||
           word(step.iterations.coefficient)!=s.bias || step.motion.positionIterations!=s.count ||
           step.motion.dt!=dt/float(s.count) || step.iterations.updates!=s.count+255 ||
           step.grid.flags!=3 || step.fluid.boundary!=.25f*step.fluid.restDensity) return false;
    }
    for(float value:{0.f,p.contact,.11f,INFINITY,1.e-40f})
    {
        p.rest=value;
        if(calibration.configure(step,p,dt,4,1,true,false) || step.iterations.updates!=510) return false;
    }
    p=vk::ParticleParameters();
    if(calibration.configure(step,p,dt,0,1,false,false) || calibration.configure(step,p,dt,256,1,true,false) ||
       calibration.configure(step,p,dt,4,256,true,false) || !calibration.configure(step,p,dt,4,0,true,false) ||
       word(step.fluid.restDensity)!=controls[0].density) return false;
    std::puts("Particle calibration: 7 upstream FP32 controls, 6 TGS schedules, invalid inputs and recovery passed");
    return true;
}
