// SPDX-License-Identifier: Apache-2.0
// Diagnostic process-local sampler. No timing scores from this executable.
#pragma once
#if !defined(_WIN64) || !defined(_M_X64)
#error JointSampler requires Windows x64
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <winternl.h>
#include <tlhelp32.h>
#include <dbghelp.h>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <thread>
#include <vector>

#pragma comment(lib,"Dbghelp.lib")

namespace cpuTrace {
class Probe
{
    using U64 = unsigned long long;
    static constexpr DWORD invalid=0xffffffffu;
    static constexpr DWORD stackBytes=4096;
    struct Stamp
    {
        U64 q=0,cycles=0,kernel=0,user=0;
        DWORD valid=0;
    };
    struct Worker
    {
        DWORD tid=0;
        HANDLE handle=nullptr;
        Stamp initial,final;
        U64 last=0,prior=0;
        DWORD state=invalid,reason=invalid,firstCS=invalid,lastCS=invalid;
        DWORD skipped=0;
    };
    struct Hit
    {
        CONTEXT context;
        U64 before,after,prior,cycles;
        DWORD tid,bytes;
        bool blocked;
        unsigned char stack[stackBytes];
    };
    struct State
    {
        U64 begin,end;
        DWORD tid,state,reason,switches;
    };
    struct Marker { U64 q; DWORD tid; unsigned frame,phase; };
    using Query=decltype(&NtQuerySystemInformation);
    Query query=nullptr;
    std::vector<Worker> workers;
    std::vector<Hit> hits;
    std::vector<State> states;
    std::vector<Marker> markers;
    std::vector<unsigned char> buffer;
    std::thread sampler;
    std::atomic<bool> done{false};
    std::FILE* output=nullptr;
    DWORD pid=0,owner=0;
    U64 frequency=0,begin=0,end=0;
    size_t used=0,stateCount=0,markCount=0;
    unsigned interval=0,snapshot=0,openErrors=0,stateErrors=0,contextErrors=0;
    unsigned dropped=0,droppedState=0,droppedMark=0;
    bool success=false;
    static inline thread_local const Hit* reading=nullptr;
    static U64 clockNow()
    {
        LARGE_INTEGER q;
        QueryPerformanceCounter(&q);
        return U64(q.QuadPart);
    }
    static U64 fileTime(FILETIME f) { return (U64(f.dwHighDateTime)<<32)|f.dwLowDateTime; }
    static Stamp stamp(HANDLE h)
    {
        Stamp s;
        FILETIME creation,exitTime,kernel,user;
        if(GetThreadTimes(h,&creation,&exitTime,&kernel,&user))
        {
            s.kernel=fileTime(kernel);
            s.user=fileTime(user);
            s.valid|=1;
        }
        if(QueryThreadCycleTime(h,&s.cycles)) s.valid|=2;
        s.q=clockNow();
        return s;
    }
    bool enumerate()
    {
        HANDLE snap=CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD,0);
        if(snap==INVALID_HANDLE_VALUE) return false;
        THREADENTRY32 row={};
        row.dwSize=sizeof(row);
        if(Thread32First(snap,&row)) do
        {
            if(row.th32OwnerProcessID!=pid) continue;
            Worker w;
            w.tid=row.th32ThreadID;
            w.handle=OpenThread(THREAD_QUERY_INFORMATION|THREAD_GET_CONTEXT|THREAD_SUSPEND_RESUME,FALSE,w.tid);
            if(!w.handle || GetProcessIdOfThread(w.handle)!=pid)
            {
                if(w.handle) CloseHandle(w.handle);
                ++openErrors;
                continue;
            }
            workers.push_back(w);
        } while(Thread32Next(snap,&row));
        CloseHandle(snap);
        return !workers.empty();
    }
    bool readStates(bool grow)
    {
        if(!query) return false;
        // Optional native snapshot. Reserved3 is interpreted only as a
        // candidate switch counter on this Windows x64 layout. Never use
        // this field to infer running time or the number of GPU waits.
        static_assert(sizeof(SYSTEM_PROCESS_INFORMATION)==256 && sizeof(SYSTEM_THREAD_INFORMATION)==80 &&
                      offsetof(SYSTEM_THREAD_INFORMATION,Reserved3)==64,"unexpected native thread layout");
        ULONG size=0;
        U64 a=0,b=0;
        for(;;)
        {
            a=clockNow();
            const NTSTATUS status=query(SystemProcessInformation,buffer.data(),ULONG(buffer.size()),&size);
            b=clockNow();
            if(status>=0) break;
            if(!grow || size<=buffer.size() || size>32u*1024u*1024u) return false;
            buffer.resize(size+1024u*1024u);
        }
        if(size>buffer.size()) return false;
        size_t at=0;
        while(at+sizeof(SYSTEM_PROCESS_INFORMATION)<=size)
        {
            const auto* p=reinterpret_cast<const SYSTEM_PROCESS_INFORMATION*>(buffer.data()+at);
            const size_t bytes=p->NextEntryOffset ? p->NextEntryOffset : size-at;
            if(bytes<sizeof(*p) || bytes>size-at) return false;
            if(ULONG_PTR(p->UniqueProcessId)==pid)
            {
                const auto* rows=reinterpret_cast<const SYSTEM_THREAD_INFORMATION*>(p+1);
                if(p->NumberOfThreads>(bytes-sizeof(*p))/sizeof(*rows)) return false;
                for(auto& w:workers) w.state=w.reason=invalid;
                for(ULONG i=0;i<p->NumberOfThreads;++i)
                {
                    const auto& r=rows[i];
                    if(ULONG_PTR(r.ClientId.UniqueProcess)!=pid) continue;
                    const DWORD tid=DWORD(ULONG_PTR(r.ClientId.UniqueThread));
                    for(auto& w:workers) if(tid==w.tid)
                    {
                        w.state=r.ThreadState;
                        w.reason=w.state==5 ? r.WaitReason : invalid;
                        if(w.firstCS==invalid) w.firstCS=r.Reserved3;
                        w.lastCS=r.Reserved3;
                        if(stateCount<states.size()) states[stateCount++]={a,b,w.tid,w.state,w.reason,w.lastCS};
                        else ++droppedState;
                        break;
                    }
                }
                return true;
            }
            if(!p->NextEntryOffset) break;
            at+=bytes;
        }
        return false;
    }
    void record(Worker& w,U64 q,U64 delta,bool blocked)
    {
        if(used==hits.size()) { ++dropped; return; }
        Hit& h=hits[used];
        h.context.ContextFlags=CONTEXT_CONTROL|CONTEXT_INTEGER;
        h.tid=w.tid;
        h.prior=q;
        h.cycles=delta;
        h.blocked=blocked;
        const HANDLE self=GetCurrentProcess();
        SIZE_T copied=0;
        h.before=clockNow();
        const DWORD suspended=SuspendThread(w.handle);
        if(suspended==invalid) { ++contextErrors; return; }
        // No allocator, logging, module lookup, DbgHelp or C++ locks while
        // another thread might hold loader/allocator/driver locks.
        const BOOL ok=!suspended && GetThreadContext(w.handle,&h.context);
        if(ok)
        {
            const auto* sp=reinterpret_cast<const void*>(h.context.Rsp);
            if(!ReadProcessMemory(self,sp,h.stack,stackBytes,&copied) && !copied)
                ReadProcessMemory(self,sp,h.stack,4096u-(h.context.Rsp&4095u),&copied);
        }
        const DWORD resumed=ResumeThread(w.handle);
        h.after=clockNow();
        if(!ok || resumed==invalid) { ++contextErrors; return; }
        h.bytes=DWORD(copied);
        ++used;
    }
    void collect()
    {
        HANDLE timer=CreateWaitableTimerExW(nullptr,nullptr,2u,TIMER_ALL_ACCESS);
        unsigned seed=57321;
        size_t first=0;
        U64 nextState=begin+frequency*snapshot/1000000;
        while(!done.load(std::memory_order_relaxed))
        {
            seed=seed*1664525u+1013904223u;
            LARGE_INTEGER delay;
            delay.QuadPart=-LONGLONG(U64(interval)*(8u+seed%5u));
            if(timer && SetWaitableTimer(timer,&delay,0,nullptr,nullptr,FALSE)) WaitForSingleObject(timer,100);
            else Sleep(1);
            if(done.load(std::memory_order_relaxed)) break;
            bool fresh=false;
            if(query && snapshot && clockNow()>=nextState)
            {
                fresh=readStates(false);
                if(!fresh) ++stateErrors;
                nextState=clockNow()+frequency*snapshot/1000000;
            }
            unsigned active=0,idle=0;
            for(size_t i=0;i<workers.size();++i)
            {
                if(done.load(std::memory_order_relaxed)) break;
                Worker& w=workers[(first+i)%workers.size()];
                U64 cycles=0;
                if(!QueryThreadCycleTime(w.handle,&cycles)) continue;
                const U64 delta=cycles-w.last,prior=w.prior;
                w.last=cycles;
                w.prior=clockNow();
                if(delta>=60000)
                {
                    if(active==4) { ++w.skipped; continue; }
                    ++active;
                    record(w,prior,delta,false);
                }
                else if(fresh && w.state==5 && !idle &&
                        (w.tid==owner || cycles-w.initial.cycles>=500000))
                {
                    ++idle;
                    record(w,prior,delta,true);
                }
            }
            first=(first+1)%workers.size();
        }
        if(timer) CloseHandle(timer);
    }
    static BOOL WINAPI readMemory(HANDLE process,DWORD64 address,PVOID dst,DWORD bytes,LPDWORD got)
    {
        if(got) *got=0;
        if(reading && address>=reading->context.Rsp)
        {
            const DWORD64 offset=address-reading->context.Rsp;
            if(offset<=reading->bytes && bytes<=reading->bytes-offset)
            {
                std::memcpy(dst,reading->stack+offset,bytes);
                if(got) *got=bytes;
                return TRUE;
            }
        }
        // Exception tables and code are read after the region. Never
        // substitute current live stack bytes for missing snapshot bytes.
        MEMORY_BASIC_INFORMATION info={};
        const auto* where=reinterpret_cast<const void*>(address);
        if(!VirtualQuery(where,&info,sizeof(info)) || info.Type!=MEM_IMAGE || info.State!=MEM_COMMIT ||
           address-DWORD64(info.BaseAddress)>info.RegionSize ||
           bytes>info.RegionSize-(address-DWORD64(info.BaseAddress))) return FALSE;
        SIZE_T actual=0;
        const BOOL ok=ReadProcessMemory(process,where,dst,bytes,&actual);
        if(got) *got=DWORD(actual);
        return ok;
    }
    static std::string clean(const char* s)
    {
        std::string out=s && *s ? s : "?";
        for(auto& c:out) if(c=='\t' || c=='\n' || c=='\r') c=' ';
        return out;
    }
    void symbolize()
    {
        HANDLE self=GetCurrentProcess(),p=nullptr;
        if(!DuplicateHandle(self,self,self,&p,0,FALSE,DUPLICATE_SAME_ACCESS)) return;
        const DWORD options=SymGetOptions();
        SymSetOptions(options|SYMOPT_DEFERRED_LOADS|SYMOPT_UNDNAME|SYMOPT_LOAD_LINES|SYMOPT_FAIL_CRITICAL_ERRORS|
                      SYMOPT_NO_PROMPTS|SYMOPT_EXACT_SYMBOLS);
        char paths[32768]={};
        const DWORD size=GetEnvironmentVariableA("JOINT_SYMBOLS",paths,DWORD(sizeof(paths)));
        const bool loaded=SymInitialize(p,size && size<sizeof(paths) ? paths : ".",TRUE)!=FALSE;
        std::fprintf(output,"SYMBOLS\t%u\n",unsigned(loaded));
        std::map<DWORD64,unsigned> addresses;
        for(size_t i=0;i<used;++i)
        {
            const auto& h=hits[i];
            HANDLE thread=nullptr;
            for(const auto& w:workers) if(w.tid==h.tid) { thread=w.handle; break; }
            std::fprintf(output,"SAMPLE\t%zu\t%lu\t%llu\t%llu\t%llu\t%llu\t%lu\t%u",
                i,h.tid,h.prior,h.before,h.after,h.cycles,h.bytes,unsigned(h.blocked));
            CONTEXT ctx=h.context;
            STACKFRAME64 f={};
            f.AddrPC.Mode=f.AddrStack.Mode=f.AddrFrame.Mode=AddrModeFlat;
            f.AddrPC.Offset=ctx.Rip;
            f.AddrFrame.Offset=ctx.Rbp;
            f.AddrStack.Offset=ctx.Rsp;
            reading=&h;
            auto emit=[&](DWORD64 ip) {
                const auto id=addresses.emplace(ip,unsigned(addresses.size())).first->second;
                std::fprintf(output,"\t%u",id);
            };
            emit(ctx.Rip);
            DWORD64 last=ctx.Rip,sp=ctx.Rsp;
            for(unsigned level=0;loaded && h.bytes && level<16;++level)
            {
                if(!StackWalk64(IMAGE_FILE_MACHINE_AMD64,p,thread,&f,&ctx,&readMemory,
                                SymFunctionTableAccess64,SymGetModuleBase64,nullptr)) break;
                if(!f.AddrPC.Offset || f.AddrStack.Offset<h.context.Rsp ||
                   f.AddrStack.Offset-h.context.Rsp>h.bytes) break;
                if(f.AddrPC.Offset==last && f.AddrStack.Offset==sp)
                {
                    if(!level) continue;
                    break;
                }
                last=f.AddrPC.Offset;
                sp=f.AddrStack.Offset;
                emit(last);
            }
            reading=nullptr;
            std::fprintf(output,"\n");
        }
        for(const auto& entry:addresses)
        {
            const auto ip=entry.first;
            alignas(SYMBOL_INFO) unsigned char storage[sizeof(SYMBOL_INFO)+MAX_SYM_NAME]={};
            auto* symbol=reinterpret_cast<SYMBOL_INFO*>(storage);
            symbol->SizeOfStruct=sizeof(SYMBOL_INFO);
            symbol->MaxNameLen=MAX_SYM_NAME;
            DWORD64 off=0;
            DWORD lineOff=0;
            IMAGEHLP_LINE64 line={};
            line.SizeOfStruct=sizeof(line);
            IMAGEHLP_MODULE64 mod={};
            mod.SizeOfStruct=sizeof(mod);
            if(loaded)
            {
                SymFromAddr(p,ip,&off,symbol);
                SymGetModuleInfo64(p,ip,&mod);
                SymGetLineFromAddr64(p,ip,&lineOff,&line);
            }
            std::fprintf(output,"IP\t%u\t%llx\t%s\t%llx\t%s\t%llx\t%s\t%lu\t%u\n",entry.second,ip,
                clean(mod.ModuleName).c_str(),ip-mod.BaseOfImage,clean(symbol->Name).c_str(),off,
                clean(line.FileName).c_str(),line.LineNumber,unsigned(mod.SymType));
        }
        if(loaded) SymCleanup(p);
        SymSetOptions(options);
        CloseHandle(p);
    }
public:
    bool start(const char* path,unsigned intervalUs=1000,unsigned stateUs=12000)
    {
        if(!path || pid || intervalUs<250 || intervalUs>50000 || (stateUs && stateUs<1000)) return false;
        if(fopen_s(&output,path,"wbx") || !output) return false;
        pid=GetCurrentProcessId();
        owner=GetCurrentThreadId();
        interval=intervalUs;
        snapshot=stateUs;
        LARGE_INTEGER q;
        QueryPerformanceFrequency(&q);
        frequency=U64(q.QuadPart);
        if(!enumerate()) { std::fclose(output); output=nullptr; return false; }
        hits.resize(8192);
        states.resize(65536);
        markers.resize(32768);
        const auto ntdll=GetModuleHandleW(L"ntdll.dll");
        if(ntdll)
        {
            const auto address=GetProcAddress(ntdll,"NtQuerySystemInformation");
            static_assert(sizeof(address)==sizeof(query),"native function pointer");
            std::memcpy(&query,&address,sizeof(query));
        }
        buffer.resize(1024u*1024u);
        if(query && !readStates(true)) { ++stateErrors; query=nullptr; }
        for(auto& w:workers)
        {
            w.initial=stamp(w.handle);
            w.last=w.initial.cycles;
            w.prior=w.initial.q;
        }
        begin=clockNow();
        sampler=std::thread([this]{collect();});
        return true;
    }
    // Single producer, normally the caller that owns the step loop.
    void mark(unsigned frame,unsigned phase)
    {
        if(markCount<markers.size()) markers[markCount++]={clockNow(),GetCurrentThreadId(),frame,phase};
        else ++droppedMark;
    }
    bool stop()
    {
        if(!sampler.joinable()) return success;
        end=clockNow();
        done.store(true,std::memory_order_relaxed);
        sampler.join();
        for(auto& w:workers) w.final=stamp(w.handle);
        if(query && !readStates(false)) ++stateErrors;
        std::fprintf(output,"INFO\t%llu\t%llu\t%llu\t%lu\t%lu\t%u\t%u\t%zu\t%zu\t%zu\n",
                     frequency,begin,end,pid,owner,interval,snapshot,used,stateCount,markCount);
        std::fprintf(output,"LOSS\t%u\t%u\t%u\t%u\t%u\t%u\n",openErrors,stateErrors,contextErrors,dropped,droppedState,droppedMark);
        for(const auto& w:workers)
        {
            const auto& a=w.initial;
            const auto& b=w.final;
            std::fprintf(output,"THREAD\t%lu\t%llu\t%llu\t%llu\t%llu\t%llu\t%llu\t%llu\t%llu\t%lu\t%lu\t%lu\t%lu\t%lu\n",
                w.tid,a.q,b.q,a.cycles,b.cycles,a.kernel,b.kernel,a.user,b.user,w.firstCS,w.lastCS,
                a.valid,b.valid,w.skipped);
        }
        for(size_t i=0;i<markCount;++i)
        {
            const auto& m=markers[i];
            std::fprintf(output,"MARK\t%llu\t%lu\t%u\t%u\n",m.q,m.tid,m.frame,m.phase);
        }
        for(size_t i=0;i<stateCount;++i)
        {
            const auto& s=states[i];
            std::fprintf(output,"STATE\t%llu\t%llu\t%lu\t%lu\t%lu\t%lu\n",s.begin,s.end,s.tid,s.state,s.reason,s.switches);
        }
        symbolize();
        for(auto& w:workers) CloseHandle(w.handle);
        const bool ok=!std::ferror(output);
        success=std::fclose(output)==0 && ok && used && !dropped && !droppedState && !droppedMark;
        output=nullptr;
        return success;
    }
    ~Probe() { stop(); }
};
}
