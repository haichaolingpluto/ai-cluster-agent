#include "ns3/core-module.h"
#include "ns3/network-module.h"
#include "ns3/internet-module.h"
#include "ns3/point-to-point-module.h"
#include <jsoncpp/json/json.h>
#include <arpa/inet.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ns3;

#include "gpu-rpc.h"

class Experiment {
 public:
  Experiment(uint16_t port0,uint16_t port1,const std::string& trace,uint64_t rate)
      : gpu0(port0),gpu1(port1),trace(trace),rateMbps(rate) {}
  Json::Value results{Json::objectValue};
  void Setup() {
    Time::SetResolution(Time::PS);
    NodeContainer nodes; nodes.Create(3); InternetStackHelper internet; internet.Install(nodes);
    PointToPointHelper link;
    link.SetDeviceAttribute("DataRate",StringValue(std::to_string(rateMbps)+"Mbps"));
    link.SetChannelAttribute("Delay",TimeValue(MicroSeconds(10)));
    auto inputDevices=link.Install(nodes.Get(0),nodes.Get(1));
    auto outputDevices=link.Install(nodes.Get(1),nodes.Get(2));
    Ipv4AddressHelper addresses;addresses.SetBase("10.1.0.0","255.255.255.0");
    auto inputIf=addresses.Assign(inputDevices);addresses.SetBase("10.2.0.0","255.255.255.0");
    auto outputIf=addresses.Assign(outputDevices);
    Ipv4GlobalRoutingHelper::PopulateRoutingTables();
    inputRx=Socket::CreateSocket(nodes.Get(1),UdpSocketFactory::GetTypeId());
    inputRx->Bind(InetSocketAddress(Ipv4Address::GetAny(),9000));
    inputRx->SetRecvCallback(MakeCallback(&Experiment::InputArrived,this));
    outputRx=Socket::CreateSocket(nodes.Get(2),UdpSocketFactory::GetTypeId());
    outputRx->Bind(InetSocketAddress(Ipv4Address::GetAny(),9001));
    outputRx->SetRecvCallback(MakeCallback(&Experiment::OutputArrived,this));
    inputTx=Socket::CreateSocket(nodes.Get(0),UdpSocketFactory::GetTypeId());
    inputTx->Connect(InetSocketAddress(inputIf.GetAddress(1),9000));
    outputTx=Socket::CreateSocket(nodes.Get(1),UdpSocketFactory::GetTypeId());
    outputTx->Connect(InetSocketAddress(outputIf.GetAddress(1),9001));
    // Pace slower than the wire to avoid overflowing queues in this loss-free reference case.
    packetGapPs=(1200ULL*8ULL*1000000ULL+rateMbps-1)/rateMbps;
    results["rate_mbps"]=Json::UInt64(rateMbps);
    results["transport"]="paced_udp_validation_only";
    results["time_unit"]="ps";
    results["mode"]="one_native_clock_edge_per_ns3_event";
    Simulator::Schedule(MilliSeconds(1),&Experiment::Start,this);
    Simulator::Stop(Seconds(1));
  }
  bool Complete() const { return bDone && cDone; }
 private:
  Rpc gpu0,gpu1; std::string trace;uint64_t rateMbps,packetGapPs=0;
  Ptr<Socket> inputRx,outputRx,inputTx,outputTx;
  uint32_t inputBytes=0,outputBytes=0;
  bool aSubmitted=false,bSubmitted=false,bDone=false,cDone=false;
  uint64_t coreCycles[2]={0,0},edgeCount[2]={0,0};
  static uint64_t Now(){ return Simulator::Now().GetPicoSeconds(); }
  void Log(const std::string& name) {
    results[name]=Json::UInt64(Now());std::cout<<name<<" ps="<<Now()<<"\n";
  }
  Rpc& Gpu(unsigned index){ return index==0 ? gpu0 : gpu1; }
  void Submit(unsigned index,const std::string& task) {
    Json::Value request;request["cmd"]="submit";request["task_id"]=task;
    request["trace"]=trace;request["submit_ps"]=Json::UInt64(Now());
    Gpu(index).Call(request,"submitted");
    request=Json::Value();request["cmd"]="peek";
    auto ack=Gpu(index).Call(request,"peeked").back();ScheduleEdge(index,ack);
  }
  void ScheduleEdge(unsigned index,const Json::Value& ack) {
    if(!ack["pending"].asBool()) return;
    uint64_t next=ack["next_ps"].asUInt64();
    if(next<Now()) throw std::runtime_error("GPU event scheduled into NS-3 past");
    Simulator::Schedule(PicoSeconds(next-Now()),&Experiment::Step,this,index);
  }
  void Step(unsigned index) {
    Json::Value request;request["cmd"]="step";request["at_ps"]=Json::UInt64(Now());
    auto events=Gpu(index).Call(request,"stepped");
    auto ack=events.back();
    if(ack["now_ps"].asUInt64()!=Now()) throw std::runtime_error("clock mismatch");
    coreCycles[index]+=ack["advanced_cycles"].asUInt64();edgeCount[index]++;
    for(const auto& e:events) if(e["event"].asString()=="done") {
      if(e["finish_ps"].asUInt64()!=Now()) throw std::runtime_error("late completion event");
      const auto task=e["task_id"].asString();
      if(task=="a") {Log("a_finish_ps");SendOutput(0);}
      else if(task=="b") {Log("b_finish_ps");bDone=true;}
      else if(task=="c") {Log("c_finish_ps");cDone=true;}
      else throw std::runtime_error("unknown task completion");
    }
    ScheduleEdge(index,ack);
    if(Complete()) {
      results["core_cycles_gpu0"]=Json::UInt64(coreCycles[0]);
      results["core_cycles_gpu1"]=Json::UInt64(coreCycles[1]);
      results["edges_gpu0"]=Json::UInt64(edgeCount[0]);
      results["edges_gpu1"]=Json::UInt64(edgeCount[1]);
      Simulator::Stop();
    }
  }
  void Start() { Log("input_start_ps");Submit(1,"c");SendInput(0); }
  void SendInput(uint32_t index) {
    if(inputTx->Send(Create<Packet>(1024))!=1024) throw std::runtime_error("input send failed");
    if(index+1<4) Simulator::Schedule(PicoSeconds(packetGapPs),&Experiment::SendInput,this,index+1);
  }
  void SendOutput(uint32_t index) {
    if(outputTx->Send(Create<Packet>(1024))!=1024) throw std::runtime_error("output send failed");
    if(index+1<64) Simulator::Schedule(PicoSeconds(packetGapPs),&Experiment::SendOutput,this,index+1);
  }
  void InputArrived(Ptr<Socket> sock) {
    while(auto packet=sock->Recv()) inputBytes+=packet->GetSize();
    if(inputBytes==4096 && !aSubmitted) {aSubmitted=true;Log("a_submit_ps");Submit(0,"a");}
  }
  void OutputArrived(Ptr<Socket> sock) {
    while(auto packet=sock->Recv()) outputBytes+=packet->GetSize();
    if(outputBytes==65536 && !bSubmitted) {bSubmitted=true;Log("transfer_finish_ps");Log("b_submit_ps");Submit(1,"b");}
  }
};

int main(int argc,char**argv) {
  uint16_t port0=5555,port1=5556;uint64_t rateMbps=1000;std::string trace,output="causal-result.json";
  CommandLine cmd;cmd.AddValue("port0","GPU0 control port",port0);cmd.AddValue("port1","GPU1 control port",port1);
  cmd.AddValue("trace","Verified trace commandlist",trace);cmd.AddValue("rateMbps","Both link rates",rateMbps);
  cmd.AddValue("output","Result JSON",output);cmd.Parse(argc,argv);
  try {
    if(trace.empty() || rateMbps==0) throw std::runtime_error("trace and positive rate required");
    Experiment experiment(port0,port1,trace,rateMbps);experiment.Setup();Simulator::Run();
    if(!experiment.Complete()) throw std::runtime_error("incomplete causal experiment (loss/timeout)");
    experiment.results["passed"]=true;
    std::ofstream file(output);if(!file) throw std::runtime_error("cannot save result");
    file<<experiment.results<<"\n";Simulator::Destroy();return 0;
  } catch(const std::exception& error) {
    std::cerr<<"CAUSAL TEST FAILED: "<<error.what()<<"\n";Simulator::Destroy();return 1;
  }
}
