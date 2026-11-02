#include "ns3/core-module.h"
#include "ns3/network-module.h"
#include "ns3/internet-module.h"
#include "ns3/point-to-point-module.h"
#include "gpu-rpc.h"
#include "runtime/resource-manager.h"
#include <algorithm>
#include <fstream>
#include <limits>
#include <map>
#include <set>
#include <sstream>

using namespace ns3;

class DagRuntime {
 public:
  struct Stage {
    size_t job;Json::Value spec;std::vector<size_t> dependencies;std::string state="pending",lastWait;
    bool ready=false;uint64_t readyPs=0,startPs=0,finishPs=0;
    std::map<std::string,HostDemand> borrowedHosts;
    std::vector<std::string> chosen;size_t remainingRanks=0;
    Ptr<Socket> listener,tx,rx;uint64_t sent=0,received=0;std::string source;
  };
  struct Job {Json::Value spec;std::vector<size_t> stages;bool arrived=false,done=false,leaseActive=false,leaseReleased=false;uint64_t finishPs=0,leaseStartPs=0,leaseEndPs=0;std::string leaseWait;std::map<std::string,HostDemand> stageUsed;};
  struct Worker {std::unique_ptr<Rpc> rpc;uint64_t edges=0,cycles=0,activePs=0,reservedPs=0;int64_t currentStage=-1;bool rankActive=false;};
  explicit DagRuntime(Json::Value config):config(std::move(config)),resources(this->config) {
    for(const auto& j:this->config["jobs"]) {
      size_t ji=jobs.size();Job job;job.spec=j;std::map<std::string,size_t> names;
      for(const auto& spec:j["stages"]) {
        size_t si=stages.size();Stage stage;stage.job=ji;stage.spec=spec;
        stages.push_back(stage);job.stages.push_back(si);names.emplace(spec["id"].asString(),si);
      }
      for(size_t si:job.stages)for(const auto& dep:stages[si].spec["depends_on"])stages[si].dependencies.push_back(names.at(dep.asString()));
      jobs.push_back(job);localStageIds.push_back(names);
    }
    if(jobs.empty())throw std::runtime_error("empty runtime workload");
    eventStream.open("events.jsonl");
    if(!eventStream)throw std::runtime_error("cannot open runtime event stream");
  }
  void Setup() {
    Time::SetResolution(Time::PS);
    NodeContainer physical;
    for(const auto& n:config["nodes"]) {auto node=CreateObject<Node>();nodes[n["id"].asString()]=node;physical.Add(node);}
    InternetStackHelper internet;internet.Install(physical);
    unsigned subnet=0;
    for(const auto& l:config["links"]) {
      auto src=l["src"].asString(),dst=l["dst"].asString();PointToPointHelper p2p;
      p2p.SetDeviceAttribute("DataRate",DataRateValue(DataRate(l["rate_bps"].asUInt64())));
      p2p.SetChannelAttribute("Delay",TimeValue(PicoSeconds(l["delay_ps"].asUInt64())));
      auto devices=p2p.Install(nodes.at(src),nodes.at(dst));Ipv4AddressHelper helper;
      std::string base="10."+std::to_string(1+subnet/254)+"."+std::to_string(subnet%254)+".0";
      helper.SetBase(base.c_str(),"255.255.255.0");auto iface=helper.Assign(devices);
      if(!addresses.count(src))addresses[src]=iface.GetAddress(0);
      if(!addresses.count(dst))addresses[dst]=iface.GetAddress(1);
      subnet++;
    }
    Ipv4GlobalRoutingHelper::PopulateRoutingTables();
    for(const auto& g:config["gpus"]) {
      const auto id=g["id"].asString();Worker worker;
      if(config["gpu_ports"].isMember(id))worker.rpc=std::make_unique<Rpc>(config["gpu_ports"][id].asUInt());
      workers.emplace(id,std::move(worker));
    }
    for(size_t ji=0;ji<jobs.size();ji++)Simulator::Schedule(PicoSeconds(jobs[ji].spec["arrival_ps"].asUInt64()),&DagRuntime::Arrive,this,ji);
    Simulator::Stop(PicoSeconds(config["time_limit_ps"].asUInt64()));
    Event("runtime_started");
  }
  bool Complete() const {return finishedJobs==jobs.size() && resources.Empty();}
  Json::Value Report(const std::string& error="") const {
    Json::Value result;result["passed"]=Complete() && error.empty();result["error"]=error;
    result["time_unit"]="ps";result["scheduler"]="fcfs_feasible";result["transport"]="tcp";
    result["clock_mode"]="native_edge_reference";result["resources_final"]=resources.Snapshot();
    result["events"]=events;result["jobs"]=Json::Value(Json::arrayValue);result["stages"]=Json::Value(Json::arrayValue);
    uint64_t first=std::numeric_limits<uint64_t>::max();std::vector<uint64_t> jcts;long double sum=0;
    for(const auto& job:jobs) {
      Json::Value j;j["id"]=job.spec["id"];j["tenant"]=job.spec["tenant"];j["arrival_ps"]=job.spec["arrival_ps"];
      first=std::min(first,job.spec["arrival_ps"].asUInt64());j["status"]=job.done?"done":(job.arrived?"unfinished":"not_arrived");
      if(job.spec.isMember("lease")) {
        j["lease"]["gpu_group"]=job.spec["lease"]["gpu_group"];
        j["lease"]["stage_host_budget"]=job.spec["lease"]["stage_host_budget"];
        j["lease"]["status"]=job.leaseReleased?"released":(job.leaseActive?"active":"waiting");
        if(job.leaseActive || job.leaseReleased)j["lease"]["start_ps"]=Json::UInt64(job.leaseStartPs);
        if(job.leaseReleased)j["lease"]["release_ps"]=Json::UInt64(job.leaseEndPs);
      }
      if(job.done) {
        uint64_t jct=job.finishPs-job.spec["arrival_ps"].asUInt64();j["finish_ps"]=Json::UInt64(job.finishPs);j["jct_ps"]=Json::UInt64(jct);jcts.push_back(jct);sum+=jct;
        auto tenant=job.spec["tenant"].asString();result["tenants"][tenant]["completed_jobs"]=result["tenants"][tenant]["completed_jobs"].asUInt64()+1;
        if(job.spec.isMember("deadline_ps"))j["deadline_missed"]=job.finishPs>job.spec["deadline_ps"].asUInt64();
      }
      result["jobs"].append(j);
    }
    for(const auto& stage:stages) {
      Json::Value s;s["job"]=jobs[stage.job].spec["id"];s["id"]=stage.spec["id"];s["kind"]=stage.spec["kind"];s["status"]=stage.state;
      if(stage.ready)s["ready_ps"]=Json::UInt64(stage.readyPs);
      if(stage.state!="pending") {s["start_ps"]=Json::UInt64(stage.startPs);s["queue_wait_ps"]=Json::UInt64(stage.startPs-stage.readyPs);}
      if(stage.state=="done")s["finish_ps"]=Json::UInt64(stage.finishPs);
      if(!stage.chosen.empty()){s["gpus"]=Json::Value(Json::arrayValue);for(auto& g:stage.chosen)s["gpus"].append(g);}
      if(stage.spec["kind"].asString()=="network") {s["received_bytes"]=Json::UInt64(stage.received);s["sent_bytes"]=Json::UInt64(stage.sent);s["source_node"]=stage.source;}
      result["stages"].append(s);
    }
    uint64_t now=Now();uint64_t window=now>=first?now-first:0;
    result["metrics"]["completed_jobs"]=Json::UInt64(finishedJobs);result["metrics"]["total_jobs"]=Json::UInt64(jobs.size());
    result["metrics"]["unfinished_jobs"]=Json::UInt64(jobs.size()-finishedJobs);result["metrics"]["observation_window_ps"]=Json::UInt64(window);
    if(!jcts.empty()) {
      result["metrics"]["mean_jct_ps"]=static_cast<double>(sum/jcts.size());std::sort(jcts.begin(),jcts.end());
      result["metrics"]["p95_jct_ps"]=Quantile(jcts,.95);result["metrics"]["p99_jct_ps"]=Quantile(jcts,.99);
      result["metrics"]["quantile_definition"]="linear_interpolation; small-sample diagnostics only";
    }
    if(window)result["metrics"]["jobs_per_simulated_second"]=static_cast<double>(finishedJobs)*1e12/window;
    for(const auto& entry:workers) {
      Json::Value g;g["internal_edges"]=Json::UInt64(entry.second.edges);g["core_cycles"]=Json::UInt64(entry.second.cycles);
      g["active_execution_ps"]=Json::UInt64(entry.second.activePs);g["reserved_ps"]=Json::UInt64(entry.second.reservedPs);
      if(window)g["execution_busy_fraction"]=static_cast<double>(entry.second.activePs)/window;
      result["gpu_metrics"][entry.first]=g;
    }
    return result;
  }
 private:
  std::ofstream eventStream;
  Json::Value config,events{Json::arrayValue};ResourceManager resources;std::vector<Job> jobs;std::vector<Stage> stages;
  std::vector<std::map<std::string,size_t>> localStageIds;std::map<std::string,Ptr<Node>> nodes;
  std::map<std::string,Ipv4Address> addresses;std::map<std::string,Worker> workers;
  std::map<Socket*,size_t> socketStage;std::map<uint16_t,size_t> listenerStage;size_t finishedJobs=0;bool pumpQueued=false;
  static uint64_t Now(){return Simulator::Now().GetPicoSeconds();}
  static double Quantile(const std::vector<uint64_t>& v,double q){double rank=(v.size()-1)*q;size_t low=rank;size_t high=std::min(low+1,v.size()-1);return v[low]+(v[high]-v[low])*(rank-low);}
  void Event(const std::string& type,int64_t si=-1,const std::string& detail="") {
    Json::Value e;e["time_ps"]=Json::UInt64(Now());e["sequence"]=Json::UInt64(events.size());e["event"]=type;
    if(si>=0){e["job"]=jobs[stages[si].job].spec["id"];e["stage"]=stages[si].spec["id"];}
    if(!detail.empty())e["detail"]=detail;
    e["resources"]=resources.Snapshot();events.append(e);
    Json::StreamWriterBuilder writer;writer["indentation"]="";
    eventStream<<Json::writeString(writer,e)<<"\n";eventStream.flush();
    if(!eventStream)throw std::runtime_error("runtime event stream write failed");
  }
  void RequestPump(){if(!pumpQueued){pumpQueued=true;Simulator::ScheduleNow(&DagRuntime::Pump,this);}}
  void Arrive(size_t ji){jobs[ji].arrived=true;Event("job_arrived",jobs[ji].stages.front());RequestPump();}
  std::string Source(size_t si) {
    const auto& spec=stages[si].spec;if(spec.isMember("src"))return spec["src"].asString();
    auto& predecessor=stages[localStageIds[stages[si].job].at(spec["src_stage"].asString())];
    return resources.gpus.at(predecessor.chosen.at(spec["src_rank"].asUInt())).node;
  }
  size_t LeaseOwner(size_t ji) const {return stages.size()+ji;}
  void TryLeases() {
    std::vector<size_t> pending;
    for(size_t ji=0;ji<jobs.size();ji++)if(jobs[ji].arrived && !jobs[ji].done && jobs[ji].spec.isMember("lease") && !jobs[ji].leaseActive)pending.push_back(ji);
    std::stable_sort(pending.begin(),pending.end(),[&](size_t a,size_t b){return jobs[a].spec["arrival_ps"].asUInt64()<jobs[b].spec["arrival_ps"].asUInt64();});
    for(auto ji:pending) {
      auto& job=jobs[ji];const auto& l=job.spec["lease"];Reservation request;request.vram=l["vram_bytes_per_gpu"].asUInt64();
      for(const auto& g:l["gpu_group"]) {
        auto id=g.asString();request.gpus.push_back(id);auto& host=request.hosts[resources.gpus.at(id).node];
        host.cpu+=l["cpu_cores_per_gpu"].asUInt64();host.ram+=l["ram_bytes_per_gpu"].asUInt64();
      }
      for(const auto& node:l["stage_host_budget"].getMemberNames()) {
        auto& host=request.hosts[node];host.cpu+=l["stage_host_budget"][node]["cpu"].asUInt64();host.ram+=l["stage_host_budget"][node]["ram"].asUInt64();
      }
      std::string reason;
      if(resources.Reserve(LeaseOwner(ji),request,reason)) {
        job.leaseActive=true;job.leaseStartPs=Now();Event("lease_acquired",job.stages.front());
      } else if(job.leaseWait!=reason) {job.leaseWait=reason;Event("lease_wait",job.stages.front(),reason);}
    }
  }
  bool ReserveStage(size_t si,const Reservation& request,std::string& reason) {
    auto& stage=stages[si];auto& job=jobs[stage.job];
    if(!job.leaseActive)return resources.Reserve(si,request,reason);
    for(const auto& entry:request.hosts) {
      const auto& budget=job.spec["lease"]["stage_host_budget"][entry.first];const auto& used=job.stageUsed[entry.first];
      if(entry.second.cpu>budget["cpu"].asUInt64()-used.cpu){reason="lease_cpu:"+entry.first;return false;}
      if(entry.second.ram>budget["ram"].asUInt64()-used.ram){reason="lease_ram:"+entry.first;return false;}
    }
    Reservation empty;
    if(!resources.Reserve(si,empty,reason))return false;
    stage.borrowedHosts=request.hosts;
    for(const auto& entry:request.hosts){job.stageUsed[entry.first].cpu+=entry.second.cpu;job.stageUsed[entry.first].ram+=entry.second.ram;}
    return true;
  }
  void Pump() {
    pumpQueued=false;TryLeases();std::vector<size_t> candidates;
    for(size_t si=0;si<stages.size();si++) {
      auto& st=stages[si];if(st.state!="pending" || !jobs[st.job].arrived)continue;
      if(!std::all_of(st.dependencies.begin(),st.dependencies.end(),[&](size_t dep){return stages[dep].state=="done";}))continue;
      if(!st.ready){st.ready=true;st.readyPs=Now();Event("stage_ready",si);}
      candidates.push_back(si);
    }
    std::stable_sort(candidates.begin(),candidates.end(),[&](size_t a,size_t b){return stages[a].readyPs<stages[b].readyPs;});
    for(auto si:candidates) {
      auto& st=stages[si];auto& job=jobs[st.job];std::string reason;bool granted=false;Reservation request;
      if(job.spec.isMember("lease") && !job.leaseActive) {
        if(st.lastWait!="job_lease"){st.lastWait="job_lease";Event("resource_wait",si,"job_lease");}continue;
      }
      auto kind=st.spec["kind"].asString();
      if(kind=="gpu") {
        for(const auto& group:st.spec["gpu_groups"]) {
          request=Reservation();request.vram=st.spec["vram_bytes_per_gpu"].asUInt64();
          for(const auto& id:group) {
            auto g=id.asString();request.gpus.push_back(g);auto& host=request.hosts[resources.gpus.at(g).node];
            host.cpu+=st.spec["cpu_cores_per_gpu"].asUInt64();host.ram+=st.spec["ram_bytes_per_gpu"].asUInt64();
          }
          auto chosen=request.gpus;
          if(job.leaseActive) {
            bool free=true;
            for(const auto& id:chosen) {
              if(!resources.Owns(LeaseOwner(st.job),id))throw std::runtime_error("GPU is not owned by this job lease");
              if(workers.at(id).currentStage!=-1){free=false;reason="gpu_executing:"+id;break;}
            }
            if(!free)continue;
            request.gpus.clear();request.vram=0;  // Borrow resident GPUs; never charge VRAM twice.
          }
          if(ReserveStage(si,request,reason)){st.chosen=chosen;granted=true;break;}
        }
      } else {
        std::string node=kind=="cpu"?st.spec["node"].asString():Source(si);
        request.hosts[node]={st.spec["cpu_cores"].asUInt64(),st.spec["ram_bytes"].asUInt64()};
        granted=ReserveStage(si,request,reason);
      }
      if(!granted){if(st.lastWait!=reason){st.lastWait=reason;Event("resource_wait",si,reason);}continue;}
      st.state="running";st.startPs=Now();Event("stage_start",si);
      if(kind=="cpu") {
        auto duration=st.spec["duration_ps"].asUInt64();
        if(duration>static_cast<uint64_t>(std::numeric_limits<int64_t>::max())-Now())throw std::runtime_error("CPU timestamp overflow");
        Simulator::Schedule(PicoSeconds(duration),&DagRuntime::Finish,this,si);
      }
      else if(kind=="gpu")StartGpu(si);
      else StartNetwork(si);
    }
  }
  void Finish(size_t si) {
    auto& st=stages.at(si);if(st.state!="running")throw std::runtime_error("duplicate or premature stage finish");
    for(const auto& entry:st.borrowedHosts) {
      auto& used=jobs[st.job].stageUsed.at(entry.first);
      if(used.cpu<entry.second.cpu || used.ram<entry.second.ram)throw std::runtime_error("leased stage resource underflow");
      used.cpu-=entry.second.cpu;used.ram-=entry.second.ram;
    }
    resources.Release(si);st.state="done";st.finishPs=Now();
    for(auto& id:st.chosen){auto& w=workers.at(id);if(!jobs[st.job].leaseActive)w.reservedPs+=Now()-st.startPs;w.currentStage=-1;}
    Event("stage_done",si);
    auto& job=jobs[st.job];
    if(std::all_of(job.stages.begin(),job.stages.end(),[&](size_t s){return stages[s].state=="done";})) {
      if(job.done)throw std::runtime_error("duplicate job completion");job.done=true;job.finishPs=Now();finishedJobs++;
      if(job.leaseActive) {
        for(const auto& entry:job.stageUsed)if(entry.second.cpu || entry.second.ram)throw std::runtime_error("job released with active stage resources");
        resources.Release(LeaseOwner(st.job));job.leaseActive=false;job.leaseReleased=true;job.leaseEndPs=Now();
        for(const auto& g:job.spec["lease"]["gpu_group"])workers.at(g.asString()).reservedPs+=Now()-job.leaseStartPs;
        Event("lease_released",si);
      }
      Event("job_done",si);
    }
    if(Complete()){Event("runtime_done");Simulator::Stop();}else RequestPump();
  }
  void StartGpu(size_t si) {
    auto& st=stages[si];st.remainingRanks=st.chosen.size();
    for(size_t rank=0;rank<st.chosen.size();rank++) {
      auto id=st.chosen[rank];auto& w=workers.at(id);
      if(!w.rpc || w.currentStage!=-1)throw std::runtime_error("GPU service unavailable or already active");
      w.currentStage=si;w.rankActive=true;
      Json::Value request;request["cmd"]="submit";request["task_id"]=Token(si,rank);request["trace"]=st.spec["trace"];request["submit_ps"]=Json::UInt64(Now());
      w.rpc->Call(request,"submitted");request=Json::Value();request["cmd"]="peek";
      ScheduleGpu(id,w.rpc->Call(request,"peeked").back());
    }
  }
  std::string Token(size_t si,size_t rank) const {return jobs[stages[si].job].spec["id"].asString()+"/"+stages[si].spec["id"].asString()+"/rank"+std::to_string(rank);}
  void ScheduleGpu(std::string id,const Json::Value& ack) {
    if(!ack["pending"].asBool())return;
    uint64_t next=ack["next_ps"].asUInt64();if(next<Now())throw std::runtime_error("GPU event in past");
    Simulator::Schedule(PicoSeconds(next-Now()),&DagRuntime::StepGpu,this,id);
  }
  void StepGpu(std::string id) {
    auto& w=workers.at(id);if(w.currentStage<0 || !w.rankActive)throw std::runtime_error("orphan GPU event");
    size_t si=w.currentStage;auto& st=stages[si];Json::Value request;request["cmd"]="step";request["at_ps"]=Json::UInt64(Now());
    auto events=w.rpc->Call(request,"stepped");auto ack=events.back();
    if(ack["now_ps"].asUInt64()!=Now())throw std::runtime_error("GPU/NS-3 clock mismatch");
    w.edges+=ack["internal_edges"].asUInt64();w.cycles+=ack["advanced_cycles"].asUInt64();
    for(const auto& event:events)if(event["event"].asString()=="done") {
      size_t rank=std::find(st.chosen.begin(),st.chosen.end(),id)-st.chosen.begin();
      if(event["finish_ps"].asUInt64()!=Now() || event["task_id"].asString()!=Token(si,rank) || !w.rankActive)throw std::runtime_error("invalid GPU completion");
      w.rankActive=false;w.activePs+=Now()-st.startPs;Event("rank_done",si,id);
      if(--st.remainingRanks==0)Finish(si);
    }
    if(!w.rankActive && ack["pending"].asBool())throw std::runtime_error("unexpected trailing GPU work");
    ScheduleGpu(id,ack);
  }
  void StartNetwork(size_t si) {
    auto& st=stages[si];st.source=Source(si);auto dst=st.spec["dst"].asString();uint16_t port=10000+si;
    listenerStage[port]=si;st.listener=Socket::CreateSocket(nodes.at(dst),TcpSocketFactory::GetTypeId());
    if(st.listener->Bind(InetSocketAddress(Ipv4Address::GetAny(),port))!=0 || st.listener->Listen()!=0)throw std::runtime_error("TCP listener failed");
    st.listener->SetAcceptCallback(MakeCallback(&DagRuntime::AcceptRequest,this),MakeCallback(&DagRuntime::Accepted,this));
    st.tx=Socket::CreateSocket(nodes.at(st.source),TcpSocketFactory::GetTypeId());socketStage[PeekPointer(st.tx)]=si;
    st.tx->SetConnectCallback(MakeCallback(&DagRuntime::Connected,this),MakeCallback(&DagRuntime::ConnectFailed,this));
    st.tx->SetSendCallback(MakeCallback(&DagRuntime::Writable,this));
    if(st.tx->Connect(InetSocketAddress(addresses.at(dst),port))!=0)throw std::runtime_error("TCP connect setup failed");
  }
  bool AcceptRequest(Ptr<Socket>,const Address&){return true;}
  void Accepted(Ptr<Socket> sock,const Address&) {
    Address local;sock->GetSockName(local);size_t si=listenerStage.at(InetSocketAddress::ConvertFrom(local).GetPort());
    auto& st=stages[si];if(st.rx)throw std::runtime_error("duplicate TCP connection");st.rx=sock;socketStage[PeekPointer(sock)]=si;
    sock->SetRecvCallback(MakeCallback(&DagRuntime::Received,this));
  }
  void Connected(Ptr<Socket> sock){Event("tcp_connected",socketStage.at(PeekPointer(sock)));Write(sock);}
  void ConnectFailed(Ptr<Socket>){throw std::runtime_error("TCP connection failed");}
  void Writable(Ptr<Socket> sock,uint32_t){Write(sock);}
  void Write(Ptr<Socket> sock) {
    auto& st=stages[socketStage.at(PeekPointer(sock))];if(st.state!="running")return;
    uint64_t total=st.spec["bytes"].asUInt64();
    while(st.sent<total && sock->GetTxAvailable()) {
      uint32_t size=std::min<uint64_t>(1024,std::min<uint64_t>(sock->GetTxAvailable(),total-st.sent));
      int sent=sock->Send(Create<Packet>(size));
      if(sent<0){if(sock->GetErrno()==Socket::ERROR_AGAIN)return;throw std::runtime_error("TCP send failure");}
      if(sent==0)return;st.sent+=sent;
    }
  }
  void Received(Ptr<Socket> sock) {
    size_t si=socketStage.at(PeekPointer(sock));auto& st=stages[si];
    while(auto packet=sock->Recv()){if(packet->GetSize()==0)break;st.received+=packet->GetSize();}
    uint64_t total=st.spec["bytes"].asUInt64();if(st.received>total)throw std::runtime_error("TCP byte overrun");
    if(st.received==total && st.state=="running") {
      if(st.sent!=total)throw std::runtime_error("received before bytes were submitted");
      sock->Close();st.tx->Close();st.listener->Close();Finish(si);
    }
  }
};

int main(int argc,char** argv) {
  std::string scenario,output="runtime-result.json";CommandLine cmd;cmd.AddValue("scenario","Normalized runtime scenario",scenario);cmd.AddValue("output","Result JSON",output);cmd.Parse(argc,argv);
  std::unique_ptr<DagRuntime> runtime;int code=0;Json::Value report;
  try {
    std::ifstream input(scenario);if(!input)throw std::runtime_error("scenario missing");Json::Value config;input>>config;
    runtime=std::make_unique<DagRuntime>(config);runtime->Setup();Simulator::Run();
    if(!runtime->Complete())throw std::runtime_error("simulation time limit reached with unfinished jobs");
    report=runtime->Report();
  }catch(const std::exception& error){code=1;report=runtime?runtime->Report(error.what()):Json::Value();report["passed"]=false;report["error"]=error.what();std::cerr<<error.what()<<"\n";}
  std::ofstream file(output);if(!file){std::cerr<<"cannot write runtime result\n";return 1;}file<<report<<"\n";
  Simulator::Destroy();return code;
}
